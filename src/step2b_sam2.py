#!/usr/bin/env python3
"""Step2-b: N-person geometry-gated SAM2 masks with one owner per pixel."""
import argparse
import json
import os
import sys

import cv2
import numpy as np

from step2d_occlusion_recon import crop_visible
from pipeline_utils import discover_persons, get_out_root, palette_bgr

sys.path.insert(0, "/mnt/d/yunfei/LiveCrowd/third_party/sam2")
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = str(get_out_root())
CKPT = os.path.join(WORK, "third_party/sam2/sam2.1_hiera_large.pt")
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
PERSONS = discover_persons(OUT)


def owner_map(z_maps, geom_inst=None):
    stack = np.stack(z_maps)
    valid = np.isfinite(stack)
    depth = np.where(valid, stack, np.inf)
    own = np.argmin(depth, axis=0).astype(np.int16)
    none = ~valid.any(axis=0)
    if geom_inst is not None:
        geometric = geom_inst >= 0
        own[geometric] = geom_inst[geometric]
        none &= ~geometric
    if none.any():
        distances = np.stack([
            cv2.distanceTransform((~item).astype(np.uint8), cv2.DIST_L2, 3)
            for item in valid
        ])
        own[none] = np.argmin(distances, axis=0)[none]
    own[~valid.any(axis=0) & ((geom_inst < 0) if geom_inst is not None else True)] = -1
    return own


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anti-bleed-dilate", type=int, default=0,
                        help="ellipse kernel size used to grow other-person masks "
                             "before excluding them from each visible mask")
    return parser.parse_args()


def anti_bleed_masks(masks, persons, kernel_size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    hardened, grown_others = {}, {}
    for person in persons:
        others = np.zeros_like(masks[person])
        for other in persons:
            if other != person:
                others |= masks[other]
        grown = cv2.dilate(others.astype(np.uint8), kernel) > 0
        hardened[person] = masks[person] & ~grown
        grown_others[person] = grown
    return hardened, grown_others


def main():
    args = parse_args()
    img = cv2.imread(os.path.join(OUT, "gt/camA/00000.png"))
    if img is None:
        raise FileNotFoundError(os.path.join(OUT, "gt/camA/00000.png"))
    H, W = img.shape[:2]
    g = np.load(os.path.join(OUT, "masks/geom.npz"))
    inst = g["inst"]
    meta = json.load(open(os.path.join(OUT, "masks/geom.json")))
    z_maps = [g[f"z_{person}"] for person in PERSONS]
    own = owner_map(z_maps, inst)
    box_path = os.path.join(OUT, "masks/sam_boxes.json")
    source_boxes = json.load(open(box_path)) if os.path.exists(box_path) else {}

    model = build_sam2(CFG, CKPT, device="cuda")
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    info, masks = {}, {}
    for k, person in enumerate(PERSONS):
        geom_mask = inst == k
        ys, xs = np.where(geom_mask)
        if len(xs) == 0:
            masks[person] = np.zeros((H, W), bool)
            info[person] = dict(area=0, coverage_of_geom=0.0, box=[])
            print(f"{person}: empty geometry", flush=True)
            continue
        bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        pad = int(0.08 * max(bx1 - bx0, by1 - by0))
        box = np.array([max(0, bx0 - pad), max(0, by0 - pad),
                        min(W - 1, bx1 + pad), min(H - 1, by1 + pad)], np.float32)
        supplied_box = source_boxes.get(person, {}).get("camA")
        if supplied_box is not None:
            supplied = np.asarray(supplied_box[:4], np.float32)
            if np.isfinite(supplied).all():
                box = supplied

        joints = np.asarray(meta[person]["joints"])
        points = [[u, v] for u, v, _ in joints
                  if 0 <= int(round(u)) < W and 0 <= int(round(v)) < H
                  and inst[int(round(v)), int(round(u))] == k]
        point_labels = [1] * len(points)
        for other_index, other_person in enumerate(PERSONS):
            if other_index == k:
                continue
            other_geom = inst == other_index
            ys_other, xs_other = np.where(other_geom)
            if len(xs_other) > 64:
                selected = np.linspace(0, len(xs_other) - 1, 64).astype(int)
                xs_other, ys_other = xs_other[selected], ys_other[selected]
            points.extend(np.stack([xs_other, ys_other], axis=1).tolist())
            point_labels.extend([0] * len(xs_other))
        pts = np.asarray(points, np.float32) if points else None
        labels = np.asarray(point_labels, np.int32) if pts is not None else None
        out_masks, scores, _ = predictor.predict(
            point_coords=pts, point_labels=labels, box=box[None], multimask_output=True)
        ious = [float(((mask > 0.5) & geom_mask).sum() /
                     max(((mask > 0.5) | geom_mask).sum(), 1)) for mask in out_masks]
        best = int(np.argmax(ious))
        sam = out_masks[best] > 0.5
        gate = cv2.dilate(geom_mask.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        mask = (((sam & gate) | geom_mask) & (own == k)).astype(np.uint8)

        n_lab, lab_img, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n_lab > 1:
            keep = np.zeros_like(mask)
            for component in range(1, n_lab):
                cc = lab_img == component
                if (cc & geom_mask).sum() / max(cc.sum(), 1) >= 0.35:
                    keep |= cc
            mask = keep.astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        ff = mask.copy()
        cv2.floodFill(ff, np.zeros((H + 2, W + 2), np.uint8), (0, 0), 1)
        mask = (mask | (1 - ff)).astype(np.uint8)

        masks[person] = mask > 0
        info[person] = dict(sam_score=float(scores[best]), iou_vs_geom=float(ious[best]),
                            box=box.tolist(), n_pos=0 if pts is None else int(len(pts)),
                            area=int((mask > 0).sum()),
                            coverage_of_geom=float(((mask > 0) & geom_mask).sum() /
                                                   max(geom_mask.sum(), 1)))
        print(f"{person}: sam={scores[best]:.3f} IoU(geom)={ious[best]:.3f} "
              f"area={int((mask > 0).sum())} cover_geom={info[person]['coverage_of_geom']:.3f}",
              flush=True)

    overlap_count = np.stack([masks[person] for person in PERSONS]).sum(axis=0)
    overlap = overlap_count > 1
    if overlap.any():
        ys, xs = np.where(overlap)
        candidates = np.stack([masks[person][ys, xs] for person in PERSONS])
        depths = np.stack([np.where(candidates[k], z_maps[k][ys, xs], np.inf)
                           for k in range(len(PERSONS))])
        winner = np.argmin(depths, axis=0)
        geometric_owner = inst[ys, xs]
        for k in range(len(PERSONS)):
            use_geometry = (geometric_owner == k) & candidates[k]
            winner[use_geometry] = k
        for k, person in enumerate(PERSONS):
            masks[person][ys, xs] = winner == k
        print("resolved overlap ->", int((np.stack(list(masks.values())).sum(axis=0) > 1).sum()))

    os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)
    if args.anti_bleed_dilate > 1:
        os.makedirs(os.path.join(OUT, "masks/raw"), exist_ok=True)
        os.makedirs(os.path.join(OUT, "masks/others_dilated"), exist_ok=True)
        raw_masks = {person: masks[person].copy() for person in PERSONS}
        hardened, grown = anti_bleed_masks(masks, PERSONS, args.anti_bleed_dilate)
        for person in PERSONS:
            cv2.imwrite(os.path.join(OUT, "masks/raw", f"{person}.png"),
                        (raw_masks[person] * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(OUT, "masks/others_dilated", f"{person}.png"),
                        (grown[person] * 255).astype(np.uint8))
            removed = int(raw_masks[person].sum() - hardened[person].sum())
            info[person]["anti_bleed"] = {
                "kernel": args.anti_bleed_dilate,
                "removed_pixels": removed,
                "raw_area": int(raw_masks[person].sum()),
                "hardened_area": int(hardened[person].sum())}
            print(f"{person}: anti-bleed kernel {args.anti_bleed_dilate} "
                  f"removed {removed} px", flush=True)
        masks = hardened
    for person in PERSONS:
        cv2.imwrite(os.path.join(OUT, "masks", f"{person}.png"),
                    (masks[person] * 255).astype(np.uint8))

    ref_dir = os.path.join(OUT, "assets_3dgs")
    os.makedirs(ref_dir, exist_ok=True)
    for person in PERSONS:
        if not masks[person].any():
            continue
        ref, K_crop, crop = crop_visible(img, masks[person], "dcr")
        cv2.imwrite(os.path.join(ref_dir, f"{person}_ref.png"), ref)
        crop = dict(crop, side=max(crop["width"], crop["height"]))
        info[person].update(
            ref_crop=crop,
            focal=[float(K_crop[0, 0]), float(K_crop[1, 1])],
            princpt=[float(K_crop[0, 2]), float(K_crop[1, 2])],
            img_size_wh=[int(ref.shape[1]), int(ref.shape[0])], pad_ratio=0.1)
        print(f"{person}: visible-only ref {ref.shape[1]}×{ref.shape[0]} "
              f"focal={np.round(info[person]['focal'], 1).tolist()} "
              f"princpt={np.round(info[person]['princpt'], 1).tolist()}")

    json.dump(info, open(os.path.join(OUT, "masks/masks.json"), "w"), indent=1)
    qc = img.copy()
    for person, color in zip(PERSONS, palette_bgr(len(PERSONS))):
        mask = masks[person]
        qc[mask] = (0.45 * qc[mask] + 0.55 * np.asarray(color)).astype(np.uint8)
    os.makedirs(os.path.join(OUT, "qc"), exist_ok=True)
    cv2.imwrite(os.path.join(OUT, "qc/step2_masks_camA000.png"), qc)
    print("done")


if __name__ == "__main__":
    main()
