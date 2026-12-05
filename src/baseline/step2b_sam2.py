#!/usr/bin/env python3
"""Step2-b（sam2 环境）: 逐人掩码 = 几何归属 ∩ SAM2 提示分割。

关键：先用几何 Z-buffer 算出**每个像素归谁**（owner），SAM2 只在这个人的领地内
把衣物/头发等"超出人体网格"的部分补上。这样既不会串到旁边那个人，也不需要事后再拆。

输入: gt/camA/00000.png, masks/geom.npz (inst / z_person_{0,1} / K / w2c), masks/geom.json
输出: masks/person_{0,1}.png, masks/masks.json, assets_3dgs/person_{0,1}_ref.png (840×504 可见像素白底)
"""
import json
import os
import sys

import cv2
import numpy as np

from step2d_occlusion_recon import crop_visible

sys.path.insert(0, "/mnt/d/yunfei/LiveCrowd/third_party/sam2")
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
CKPT = os.path.join(WORK, "third_party/sam2/sam2.1_hiera_large.pt")
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
PERSONS = ["person_0", "person_1"]


def owner_map(z0, z1):
    """每像素归属：0/1；两具网格都没覆盖的地方用像素距离就近。"""
    fin0, fin1 = np.isfinite(z0), np.isfinite(z1)
    own = np.full(z0.shape, -1, np.int8)
    own[fin0 & ~fin1] = 0
    own[fin1 & ~fin0] = 1
    both = fin0 & fin1
    own[both] = (z1[both] < z0[both]).astype(np.int8)  # 近者胜
    none = ~fin0 & ~fin1
    if none.any():
        d0 = cv2.distanceTransform((~fin0).astype(np.uint8), cv2.DIST_L2, 3)
        d1 = cv2.distanceTransform((~fin1).astype(np.uint8), cv2.DIST_L2, 3)
        own[none] = (d1[none] < d0[none]).astype(np.int8)
    return own


def main():
    img = cv2.imread(os.path.join(OUT, "gt/camA/00000.png"))
    H, W = img.shape[:2]
    g = np.load(os.path.join(OUT, "masks/geom.npz"))
    inst = g["inst"]
    meta = json.load(open(os.path.join(OUT, "masks/geom.json")))
    own = owner_map(g["z_person_0"], g["z_person_1"])

    model = build_sam2(CFG, CKPT, device="cuda")
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    info, masks = {}, {}
    for k, p in enumerate(PERSONS):
        m_k = inst == k
        ys, xs = np.where(m_k)
        bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        pad = int(0.08 * max(bx1 - bx0, by1 - by0))
        box = np.array([max(0, bx0 - pad), max(0, by0 - pad), min(W - 1, bx1 + pad), min(H - 1, by1 + pad)], np.float32)

        j = np.array(meta[p]["joints"])
        pts = [[u, v] for u, v, _ in j
               if 0 <= int(round(u)) < W and 0 <= int(round(v)) < H and inst[int(round(v)), int(round(u))] == k]
        pts = np.array(pts, np.float32) if pts else None
        lab = np.ones(len(pts), np.int32) if pts is not None else None

        out_masks, scores, _ = predictor.predict(point_coords=pts, point_labels=lab, box=box[None], multimask_output=True)
        ious = [float(((m > 0.5) & m_k).sum() / max(((m > 0.5) | m_k).sum(), 1)) for m in out_masks]
        best = int(np.argmax(ious))
        sam = out_masks[best] > 0.5

        # 几何门控（允许衣物外扩 30px）+ 只在自己的领地
        gate = cv2.dilate(m_k.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        m = ((sam | m_k) & gate & (own == k)).astype(np.uint8)

        n_lab, lab_img, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n_lab > 1:
            keep = np.zeros_like(m)
            for ci in range(1, n_lab):
                cc = lab_img == ci
                if (cc & m_k).sum() / max(cc.sum(), 1) >= 0.35:  # 与人体网格重合足够多的连通域才留
                    keep |= cc
            m = keep.astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        ff = m.copy()
        cv2.floodFill(ff, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 1)
        m = m | (1 - ff)  # 补洞

        masks[p] = m > 0
        info[p] = dict(sam_score=float(scores[best]), iou_vs_geom=float(ious[best]),
                       box=box.tolist(), n_pos=0 if pts is None else int(len(pts)),
                       area=int((m > 0).sum()),
                       coverage_of_geom=float(((m > 0) & m_k).sum() / max(m_k.sum(), 1)))
        print(f"{p}: sam={scores[best]:.3f} IoU(geom)={ious[best]:.3f} area={int((m>0).sum())} "
              f"cover_geom={info[p]['coverage_of_geom']:.3f}")

    print("overlap px:", int((masks['person_0'] & masks['person_1']).sum()))

    # 补洞可能造成少量重叠 → 按深度最终裁决，保证互斥
    ov = masks["person_0"] & masks["person_1"]
    if ov.any():
        z0, z1 = g["z_person_0"], g["z_person_1"]
        ys, xs = np.where(ov)
        a, b = z0[ys, xs], z1[ys, xs]
        to0 = np.isfinite(a) & (~np.isfinite(b) | (a <= b))
        masks["person_0"][ys[to0], xs[to0]] = True
        masks["person_1"][ys[to0], xs[to0]] = False
        masks["person_1"][ys[~to0], xs[~to0]] = True
        masks["person_0"][ys[~to0], xs[~to0]] = False
        print("resolved overlap ->", int((masks['person_0'] & masks['person_1']).sum()))

    os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)
    for p in PERSONS:
        cv2.imwrite(os.path.join(OUT, "masks", f"{p}.png"), (masks[p] * 255).astype(np.uint8))

    # ---- LHM++ 参考图：只保留可见像素，遮挡区域留白，由人体先验补全 ----
    ref_dir = os.path.join(OUT, "assets_3dgs")
    os.makedirs(ref_dir, exist_ok=True)
    for p in PERSONS:
        ref, K_crop, crop = crop_visible(img, masks[p], "dcr")
        cv2.imwrite(os.path.join(ref_dir, f"{p}_ref.png"), ref)
        crop = dict(crop, side=max(crop["width"], crop["height"]))
        info[p].update(
            ref_crop=crop,
            focal=[float(K_crop[0, 0]), float(K_crop[1, 1])],
            princpt=[float(K_crop[0, 2]), float(K_crop[1, 2])],
            img_size_wh=[int(ref.shape[1]), int(ref.shape[0])], pad_ratio=0.1,
        )
        print(f"{p}: visible-only ref {ref.shape[1]}×{ref.shape[0]} focal={np.round(info[p]['focal'],1).tolist()} "
              f"princpt={np.round(info[p]['princpt'],1).tolist()}")

    json.dump(info, open(os.path.join(OUT, "masks/masks.json"), "w"), indent=1)

    qc = img.copy()
    qc[masks["person_0"]] = (0.45 * qc[masks["person_0"]] + 0.55 * np.array([255, 120, 0])).astype(np.uint8)
    qc[masks["person_1"]] = (0.45 * qc[masks["person_1"]] + 0.55 * np.array([0, 200, 0])).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "qc/step2_masks_camA000.png"), qc)
    print("done")


if __name__ == "__main__":
    main()
