#!/usr/bin/env python3
"""Generate per-frame SMPL-X-prompted & silhouette-guarded SAM2 evaluation masks.

Runs in the `sam2` conda environment (requires only numpy, cv2, torch, sam2).
Reads precomputed 3D SMPL-X vertices and joints from `smplx_seq.npz` and camera
parameters from `cameras.json`, producing frozen `eval_masks/<cam>/<frame:05d>.png`
for post-decode evaluation only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "third_party/sam2"))
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

CKPT = WORK / "third_party/sam2/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def project_points(pts_world: np.ndarray, w2c: np.ndarray, K: np.ndarray) -> np.ndarray:
    xyz = (w2c[:3, :3] @ pts_world.T).T + w2c[:3, 3]
    z = np.maximum(xyz[:, 2], 1e-6)
    u = K[0, 0] * xyz[:, 0] / z + K[0, 2]
    v = K[1, 1] * xyz[:, 1] / z + K[1, 2]
    return np.stack([u, v, xyz[:, 2]], axis=1)


def _fill_true_internal_holes(binary_u8: np.ndarray) -> np.ndarray:
    """Fill only enclosed interior holes; regions touching any image border stay background."""
    h, w = binary_u8.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:h + 1, 1:w + 1] = np.where(binary_u8 > 0, 255, 0)
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), dtype=np.uint8), (0, 0), 255)
    interior_holes = (flood[1:h + 1, 1:w + 1] == 0)
    return ((binary_u8 > 0) | interior_holes).astype(np.uint8)


def rasterize_vertex_guard(uvz: np.ndarray, h: int, w: int, max_dilate_px: int = 26) -> np.ndarray:
    valid = (uvz[:, 2] > 0.05) & (uvz[:, 0] >= 0) & (uvz[:, 0] < w) & (uvz[:, 1] >= 0) & (uvz[:, 1] < h)
    canvas = np.zeros((h, w), dtype=np.uint8)
    if not np.any(valid):
        return canvas, canvas
    us = np.clip(np.round(uvz[valid, 0]).astype(np.int32), 0, w - 1)
    vs = np.clip(np.round(uvz[valid, 1]).astype(np.int32), 0, h - 1)
    canvas[vs, us] = 255
    # Close vertex gaps into solid body silhouette, then dilate adaptively for skirts/hair/sleeves
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    solid = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, k_close, iterations=2)
    solid = _fill_true_internal_holes(solid) * 255
    body_area = float((solid > 0).sum())
    dilate_px = int(np.clip(0.08 * np.sqrt(body_area), 10, max_dilate_px))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    guard = cv2.dilate(solid, k_dil, iterations=1)
    return (guard > 0).astype(np.uint8), (solid > 0).astype(np.uint8)


def clean_person_mask(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    if int(m.sum()) == 0:
        return m
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    # Keep components with at least 8% of largest component area (preserves separated limbs)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep = np.zeros_like(m)
        for cid in range(1, num):
            if stats[cid, cv2.CC_STAT_AREA] >= max(64, int(0.08 * max_area)):
                keep[labels == cid] = 1
        m = keep
    return _fill_true_internal_holes(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", type=Path, required=True)
    ap.add_argument("--guard-dilate", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    clip = args.clip_dir.resolve()
    cams_data = json.loads((clip / "cameras.json").read_text(encoding="utf-8"))["cams"]
    seq = np.load(clip / "smplx_seq.npz")
    verts_all = seq["vertices"]      # (P, T, 10475, 3)
    joints_all = seq["joints_3d"]    # (P, T, J, 3)
    num_persons, num_frames = verts_all.shape[:2]

    eval_root = clip / "eval_masks"
    stats_path = eval_root / "mask_stats.json"
    if stats_path.exists() and not args.force:
        print(f"[eval_masks] skip existing {stats_path}")
        return

    t0 = time.time()
    model = build_sam2(CFG, str(CKPT), device="cuda")
    predictor = SAM2ImagePredictor(model)

    summary = {"clip": str(clip), "persons": int(num_persons), "frames": int(num_frames), "views": {}}

    for tag, cam in cams_data.items():
        K = np.asarray(cam["K_out"], dtype=np.float64)
        w2c = np.asarray(cam["w2c"], dtype=np.float64)
        w, h = int(cam["out_size"][0]), int(cam["out_size"][1])
        out_cam = eval_root / tag
        out_cam.mkdir(parents=True, exist_ok=True)

        areas, ious_vs_body, fallbacks = [], [], 0
        for f_idx in range(num_frames):
            img_bgr = cv2.imread(str(clip / "gt" / tag / f"{f_idx:05d}.png"), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(clip / "gt" / tag / f"{f_idx:05d}.png")
            predictor.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

            person_uvz = [project_points(verts_all[p, f_idx], w2c, K) for p in range(num_persons)]
            joint_uvz = [project_points(joints_all[p, f_idx, :22], w2c, K) for p in range(num_persons)]
            guards_and_bodies = [rasterize_vertex_guard(person_uvz[p], h, w, args.guard_dilate) for p in range(num_persons)]

            union = np.zeros((h, w), dtype=np.uint8)
            body_union = np.zeros((h, w), dtype=np.uint8)
            for p in range(num_persons):
                body_union |= guards_and_bodies[p][1]
            bg_safe = (cv2.dilate(body_union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) == 0)

            for p in range(num_persons):
                guard_p, body_p = guards_and_bodies[p]
                ys, xs = np.where(body_p > 0)
                if len(xs) < 25:
                    continue
                bw, bh = float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
                pad_x, pad_y = max(10.0, 0.08 * bw), max(10.0, 0.08 * bh)
                bx0, by0 = int(max(0.0, xs.min() - pad_x)), int(max(0.0, ys.min() - pad_y))
                bx1, by1 = int(min(float(w - 1), xs.max() + pad_x)), int(min(float(h - 1), ys.max() + pad_y))
                box = np.array([bx0, by0, bx1, by1], dtype=np.float32)

                pts, labels = [], []
                j_own = joint_uvz[p]
                for u, v, z in j_own[::2]:
                    ui, vi = int(round(u)), int(round(v))
                    if z > 0.05 and 0 <= ui < w and 0 <= vi < h:
                        pts.append([u, v])
                        labels.append(1)
                for q in range(num_persons):
                    if q == p:
                        continue
                    for u, v, z in joint_uvz[q][::3]:
                        ui, vi = int(round(u)), int(round(v))
                        if z > 0.05 and 0 <= ui < w and 0 <= vi < h and body_p[vi, ui] == 0:
                            pts.append([u, v])
                            labels.append(0)
                # Sample deterministic background negative points inside box & outside all humans
                bg_ys, bg_xs = np.where(bg_safe[by0:by1 + 1, bx0:bx1 + 1])
                if len(bg_xs) >= 12:
                    step = max(1, len(bg_xs) // 12)
                    for idx_bg in range(0, len(bg_xs), step)[:12]:
                        pts.append([float(bx0 + bg_xs[idx_bg]), float(by0 + bg_ys[idx_bg])])
                        labels.append(0)

                pt_arr = np.asarray(pts, dtype=np.float32) if pts else None
                lb_arr = np.asarray(labels, dtype=np.int32) if labels else None

                with torch.inference_mode():
                    cands, scores, _ = predictor.predict(
                        point_coords=pt_arr,
                        point_labels=lb_arr,
                        box=box[None],
                        multimask_output=True,
                    )

                box_area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
                best_mask = None
                best_rank = -1e9
                for c_mask, sc in zip(cands, scores):
                    cm = (c_mask > 0.5).astype(np.uint8)
                    if cm.shape != (h, w):
                        cm = cv2.resize(cm, (w, h), interpolation=cv2.INTER_NEAREST)
                    cm_guarded = cm & guard_p
                    fill = float(cm.sum()) / box_area
                    inter = float((cm_guarded & body_p).sum())
                    uni = float((cm_guarded | body_p).sum())
                    iou = inter / max(uni, 1.0)
                    outside_frac = float((cm_guarded & (body_p == 0)).sum()) / max(float(cm_guarded.sum()), 1.0)
                    penalty = (2.0 if fill > 0.90 else 0.0) + 2.5 * max(0.0, outside_frac - 0.36)
                    rank = 0.70 * iou + 0.30 * float(sc) - penalty
                    if rank > best_rank:
                        best_rank = rank
                        best_mask = cm_guarded

                if best_mask is None or float((best_mask & body_p).sum()) / max(float(body_p.sum()), 1.0) < 0.30:
                    fallbacks += 1
                    best_mask = cv2.dilate(body_p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                else:
                    best_mask = clean_person_mask(best_mask) & guard_p

                union |= best_mask

            cv2.imwrite(str(out_cam / f"{f_idx:05d}.png"), (union * 255).astype(np.uint8))
            areas.append(float(union.mean()))
            inter_u = float((union & body_union).sum())
            uni_u = float((union | body_union).sum())
            ious_vs_body.append(inter_u / max(uni_u, 1.0))

        summary["views"][tag] = {
            "frames": num_frames,
            "mean_fg_fraction": round(float(np.mean(areas)), 5),
            "min_fg_fraction": round(float(np.min(areas)), 5),
            "max_fg_fraction": round(float(np.max(areas)), 5),
            "mean_iou_vs_smplx_silhouette": round(float(np.mean(ious_vs_body)), 4),
            "person_frame_fallbacks": int(fallbacks),
        }
        print(f"[{clip.name}:{tag}] mean_fg={summary['views'][tag]['mean_fg_fraction']:.4f} "
              f"iou_smplx={summary['views'][tag]['mean_iou_vs_smplx_silhouette']:.4f} fallbacks={fallbacks}", flush=True)

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
