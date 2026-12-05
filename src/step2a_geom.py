#!/usr/bin/env python3
"""Step2-a（lhmpp 环境）: 在 camA 首帧上做几何侧准备。

  1. 用 Step1 的 SMPL-X 参数生成所有人第 0 帧网格；
  2. Z-buffer 光栅化 → 每像素深度 + 实例 id（谁在前）；
  3. 导出每人 2D 关节点 / bbox / 专有区域（供 SAM2 做正负点提示）。

输出: outputs/01_hugging_clip0/masks/geom.npz + geom.json
"""
import json
import os

import cv2
import numpy as np
import torch
import yaml
import smplx

from raster_utils import rasterize_instances
from pipeline_utils import discover_persons, get_out_root, palette_bgr

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


def main():
    cfg = yaml.safe_load(open(os.environ.get("LIVECROWD_CONFIG", os.path.join(WORK, "configs/harmony4d_01_hugging.yaml"))))
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    c = cams["cams"]["camA"]
    K = np.array(c["K_out"], np.float64)
    w2c = np.array(c["w2c"], np.float64)
    H, W = c["out_size"][1], c["out_size"][0]
    dev = "cuda"

    sm = smplx.create(os.path.join(WORK, "data/body_models"), model_type="smplx", gender="neutral",
                      use_pca=False, flat_hand_mean=True, batch_size=1).to(dev)
    faces = sm.faces.astype(np.int64)

    os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)
    img = cv2.imread(os.path.join(OUT, "gt/camA/00000.png"))

    verts, joints2d, depth_maps = [], {}, []
    for p in PERSONS:
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        o = sm(
            betas=torch.tensor(z["betas"][:1], device=dev),
            global_orient=torch.tensor(z["global_orient"][:1], device=dev).unsqueeze(1),
            body_pose=torch.tensor(z["body_pose"][:1], device=dev).unsqueeze(1),
            transl=torch.tensor(z["transl"][:1], device=dev),
            left_hand_pose=torch.tensor(z["left_hand_pose"][:1], device=dev),
            right_hand_pose=torch.tensor(z["right_hand_pose"][:1], device=dev),
        )
        v = o.vertices[0].detach().cpu().numpy()
        j = o.joints[0].detach().cpu().numpy()
        verts.append(v)
        # 关节投影
        xyz = (w2c[:3, :3] @ j.T).T + w2c[:3, 3]
        uu = K[0, 0] * xyz[:, 0] / xyz[:, 2] + K[0, 2]
        vv = K[1, 1] * xyz[:, 1] / xyz[:, 2] + K[1, 2]
        joints2d[p] = np.stack([uu, vv, xyz[:, 2]], 1).astype(np.float32)

    depth, inst = rasterize_instances(verts, faces, w2c, K, H, W, device=dev)
    # 每人单独的米制深度（供 SAM2 阶段区分重叠区前后关系，避免 sam2 env 依赖 smplx/open3d）
    z_each = {}
    for p, v in zip(PERSONS, verts):
        inst_p, z_p, nrm_p = __import__("raster_utils").trace([v], faces, w2c, K, H, W)
        z_each[p] = z_p
    print("inst counts:", {int(k): int((inst == k).sum()) for k in range(-1, len(PERSONS))})
    print("depth range:", float(depth[inst >= 0].min()), float(depth[inst >= 0].max()))

    # 每人的专有区域（inst==k）与 bbox
    meta = {}
    for k, p in enumerate(PERSONS):
        m = inst == k
        ys, xs = np.where(m)
        meta[p] = dict(
            box=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else [],
            area=int(m.sum()),
            joints=joints2d[p].tolist(),
        )
        print(f"{p}: box={meta[p]['box']} area={meta[p]['area']}")

    # 几何深度 vs 相机系 z 的比例标定（判断 zbuf 语义）
    k0 = 0
    ys, xs = np.where(inst == k0)
    i = len(ys) // 2
    vsel = verts[k0][::64]
    xyz = (w2c[:3, :3] @ vsel.T).T + w2c[:3, 3]
    print("sanity: zbuf median=%.3f, cam-z median=%.3f" % (np.median(depth[inst >= 0]), np.median(xyz[:, 2])))

    np.savez_compressed(
        os.path.join(OUT, "masks/geom.npz"),
        inst=inst, depth=depth, K=K, w2c=w2c,
        **{f"z_{p}": z_each[p].astype(np.float32) for p in PERSONS},
        **{f"verts_{p}": v.astype(np.float32) for p, v in zip(PERSONS, verts)},
    )
    json.dump(meta, open(os.path.join(OUT, "masks/geom.json"), "w"), indent=1)

    # QC: 实例着色
    qc = img.copy()
    colors = {k: col for k, col in enumerate(palette_bgr(len(PERSONS)))}
    for k, col in colors.items():
        m = inst == k
        qc[m] = (0.5 * qc[m] + 0.5 * np.array(col)).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "qc/step2_geom_inst_camA000.png"), qc)
    print("wrote geom.npz / geom.json")


if __name__ == "__main__":
    main()
