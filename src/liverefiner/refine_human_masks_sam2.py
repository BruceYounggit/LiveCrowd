#!/usr/bin/env python3
"""Build human masks with instance geometry as the silhouette authority.

SAM2 supplies semantic support inside each SMPL-X instance, but cannot expand
beyond the instance silhouette. Small interior holes are filled; large
background concavities remain excluded.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "third_party/sam2"))
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

CKPT = WORK / "third_party/sam2/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
COND = WORK / "outputs/liverefiner/v4_heldout_eval/ar/conditions"
OUT = WORK / "outputs/liverefiner/v4_heldout_eval/mask_audit/human_masks_v3"


def sample_points(mask, count):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    if len(xs) > count:
        pick = np.linspace(0, len(xs) - 1, count).astype(int)
        xs, ys = xs[pick], ys[pick]
    return np.stack([xs, ys], axis=1).astype(np.float32)


def drop_small(mask, min_area=64):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros(mask.shape, bool)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= min_area:
            keep |= labels == index
    return keep


def largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros(mask.shape, bool)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index


def fill_holes(mask):
    inverse = np.pad((~mask).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(inverse, None, (0, 0), 2)
    return inverse[1:-1, 1:-1] != 2


def hole_area(mask):
    return int((fill_holes(mask) & ~mask).sum())


def fill_small_holes(mask, max_area=256):
    holes = fill_holes(mask) & ~mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] <= max_area:
            mask |= labels == index
    return mask


def smooth_silhouette(mask):
    mask = largest_component(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    mask = cv2.medianBlur(mask.astype(np.uint8), 3) > 0
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.6) > 0.5


def geometry_silhouette(mask):
    mask = drop_small(mask, 30)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0


def smooth_boundary(mask):
    mask = cv2.medianBlur(mask.astype(np.uint8), 3) > 0
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.8) > 0.5


def prompt_person(predictor, instance, pid, other_ids, prop_neg):
    own = instance == pid
    if own.sum() < 30:
        return None, 0.0, "empty_instance"
    ys, xs = np.where(own)
    pad = int(0.10 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 4)
    box = np.array([max(0, xs.min() - pad), max(0, ys.min() - pad),
                    min(instance.shape[1] - 1, xs.max() + pad),
                    min(instance.shape[0] - 1, ys.max() + pad)], np.float32)
    points = [sample_points(own, 32)]
    labels = [np.ones(len(points[0]), np.int32)]
    for other in other_ids:
        other_pixels = sample_points(instance == other, 12)
        if len(other_pixels):
            points.append(other_pixels)
            labels.append(np.zeros(len(other_pixels), np.int32))
    region = np.zeros(instance.shape, bool)
    x0, y0 = int(box[0]), int(box[1])
    x1, y1 = min(int(box[2]) + 1, instance.shape[1]), min(int(box[3]) + 1, instance.shape[0])
    region[y0:y1, x0:x1] = True
    prop_pixels = sample_points(prop_neg & region, 24)
    if len(prop_pixels):
        points.append(prop_pixels)
        labels.append(np.zeros(len(prop_pixels), np.int32))
    coords = np.concatenate(points)
    point_labels = np.concatenate(labels)
    masks, scores, _ = predictor.predict(point_coords=coords, point_labels=point_labels,
                                         box=box[None], multimask_output=True)
    masks = [mask > 0.5 for mask in masks]
    ious = [float((mask & own).sum() / max((mask | own).sum(), 1)) for mask in masks]
    best = int(np.argmax(ious))
    if ious[best] < 0.35:
        fallback = cv2.dilate(own.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        return fallback, ious[best], "instance_fallback"
    mask = cv2.morphologyEx(masks[best].astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((5, 5), np.uint8)) > 0
    return mask, ious[best], "sam2"


def refine_frame(predictor, gt_bgr, current, instance, instance_pad, sam_pad):
    ids = [int(value) for value in np.unique(instance) if value != 0]
    predictor.set_image(cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB))
    body = cv2.dilate((instance > 0).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    prop_neg = current & ~body
    union = np.zeros(current.shape, bool)
    info = {}
    for pid in ids:
        other_ids = [other for other in ids if other != pid]
        mask, iou, source = prompt_person(predictor, instance, pid, other_ids, prop_neg)
        if mask is None:
            info[str(pid)] = {"source": source, "iou": iou, "area": 0}
            continue
        own = instance == pid
        sam = smooth_silhouette(mask)
        sam_cap = cv2.dilate(own.astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                       (2 * sam_pad + 1,
                                                        2 * sam_pad + 1))) > 0
        union |= geometry_silhouette(own) | (sam & sam_cap)
        info[str(pid)] = {"source": source, "iou": round(iou, 4), "area": int(mask.sum())}
    union = drop_small(union)
    cap = cv2.dilate((instance > 0).astype(np.uint8),
                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (2 * instance_pad + 1, 2 * instance_pad + 1))) > 0
    final = drop_small(union & current & cap)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    final = cv2.morphologyEx(final.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    final = drop_small(fill_small_holes(final) & current & cap)
    tight_cap = cv2.dilate((instance > 0).astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    final = drop_small(smooth_boundary(final) & current & tight_cap)
    return final, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=["hugging", "legoassemble"])
    parser.add_argument("--cams", nargs="+", default=["camA", "camB"])
    parser.add_argument("--frames", default="all", help="'all' or comma-separated indices")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--instance-pad", type=int, default=20)
    parser.add_argument("--sam-pad", type=int, default=0,
                        help="SAM2 expansion beyond each instance in pixels")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()

    model = build_sam2(CFG, str(CKPT), device=args.device)
    predictor = SAM2ImagePredictor(model)
    summary = {}
    for scene in args.scenes:
        for cam in args.cams:
            base = COND / scene / cam
            mask_paths = sorted((base / "masks").glob("*.png"))
            gt_paths = sorted((base / "gt_rgb").glob("*.png"))
            inst_paths = sorted((base / "instance").glob("*.png"))
            total = len(mask_paths)
            if not (len(gt_paths) == len(inst_paths) == total):
                raise AssertionError(f"{scene}/{cam}: frame count mismatch")
            frames = range(total) if args.frames == "all" else [int(x) for x in args.frames.split(",")]
            out_dir = args.out_dir / scene / cam
            out_dir.mkdir(parents=True, exist_ok=True)
            records = []
            for index in frames:
                current = cv2.imread(str(mask_paths[index]), cv2.IMREAD_GRAYSCALE) > 127
                gt = cv2.imread(str(gt_paths[index]))
                instance = cv2.imread(str(inst_paths[index]), cv2.IMREAD_GRAYSCALE)
                final, person_info = refine_frame(predictor, gt, current, instance,
                                                  args.instance_pad, args.sam_pad)
                cv2.imwrite(str(out_dir / f"{index:05d}.png"), (final * 255).astype(np.uint8))
                removed = int((current & ~final).sum())
                records.append({"frame": index,
                                "current_area": int(current.sum()),
                                "final_area": int(final.sum()),
                                "removed_area": removed,
                                "removed_frac": round(removed / max(int(current.sum()), 1), 4),
                                "old_hole_area": hole_area(current),
                                "new_hole_area": hole_area(final),
                                "persons": person_info})
            summary[f"{scene}/{cam}"] = records
            mean_removed = float(np.mean([row["removed_frac"] for row in records]))
            fallbacks = sum(1 for row in records for item in row["persons"].values()
                            if item["source"] != "sam2")
            print(f"{scene}/{cam}: {len(records)} frames, mean removed "
                  f"{mean_removed * 100:.1f}%, non-sam2 prompts {fallbacks}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "refine_summary.json").write_text(json.dumps(summary, indent=1),
                                                      encoding="utf-8")


if __name__ == "__main__":
    main()
