#!/usr/bin/env python3
"""Re-run SAM2 for collapsed two-person masks using SMPL-X exclusive regions.

The V4 ROI builder detects frames where the two SAM2 person masks overlap more
than 85% while the SMPL-X instance projections stay separated. For those frames
the own mask is re-prompted with positive points inside the person's exclusive
instance region and negative points inside the other person's region. Results go
to masks_sam2_<cam>/frames_repaired/ so frozen per-frame SAM2 assets stay intact.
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


def sample_points(mask, count=64):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    if len(xs) > count:
        pick = np.linspace(0, len(xs) - 1, count).astype(int)
        xs, ys = xs[pick], ys[pick]
    return np.stack([xs, ys], axis=1).astype(np.float32)


def repair_frame(predictor, image, instance, person_id, other_ids):
    own = instance == person_id
    others = np.isin(instance, other_ids)
    if own.sum() < 50:
        return None
    points = [sample_points(own)]
    labels = [np.ones(len(points[0]), np.int32)]
    for other_id in other_ids:
        other = sample_points(instance == other_id, 32)
        points.append(other)
        labels.append(np.zeros(len(other), np.int32))
    coords = np.concatenate(points)
    point_labels = np.concatenate(labels)
    ys, xs = np.where(own)
    pad = int(0.1 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 4)
    box = np.array([max(0, xs.min() - pad), max(0, ys.min() - pad),
                    min(instance.shape[1] - 1, xs.max() + pad),
                    min(instance.shape[0] - 1, ys.max() + pad)], np.float32)
    masks, scores, _ = predictor.predict(point_coords=coords, point_labels=point_labels,
                                         box=box[None], multimask_output=True)
    ious = [float(((mask > 0.5) & own).sum() / max(((mask > 0.5) | own).sum(), 1))
            for mask in masks]
    best = int(np.argmax(ious))
    result = masks[best] > 0.5
    result = cv2.morphologyEx(result.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8)) > 0
    if (result & others).sum() > 0.25 * max(result.sum(), 1):
        return None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True,
                        help="json file: [{clip, cam, persons: [id], frames: [i]}]")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    tasks = json.loads(args.tasks.read_text())
    if not tasks:
        print(json.dumps({"tasks": 0}))
        return
    model = build_sam2(CFG, str(CKPT), device=args.device)
    predictor = SAM2ImagePredictor(model)
    summary = []
    for task in tasks:
        clip = Path(task["clip"])
        cam = task["cam"]
        persons = task["persons"]
        out_dir = clip / f"masks_sam2_{cam}" / "frames_repaired"
        out_dir.mkdir(parents=True, exist_ok=True)
        repaired, failed = [], []
        for frame in task["frames"]:
            image = cv2.imread(str(clip / f"gt/{cam}/{frame:05d}.png"))
            instance = cv2.imread(str(clip / f"liverefiner_conditions/{cam}/instance_id/"
                                             f"{frame:05d}.png"), cv2.IMREAD_GRAYSCALE)
            if image is None or instance is None:
                failed.append(frame)
                continue
            predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            masks = {}
            for person_id in persons:
                result = repair_frame(predictor, image, instance, person_id,
                                      [other for other in persons if other != person_id])
                if result is None:
                    break
                masks[person_id] = result
            if len(masks) != len(persons):
                failed.append(frame)
                continue
            union = np.zeros_like(next(iter(masks.values())))
            for person_id, mask in masks.items():
                cv2.imwrite(str(out_dir / f"{frame:05d}_person_{person_id - 1}.png"),
                            mask.astype(np.uint8) * 255)
                union |= mask
            cv2.imwrite(str(out_dir / f"{frame:05d}_union.png"),
                        union.astype(np.uint8) * 255)
            repaired.append(frame)
        summary.append({"clip": str(clip), "cam": cam, "repaired": repaired,
                        "failed": failed})
        print(json.dumps(summary[-1]), flush=True)
    (Path(args.tasks).parent / "repair_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
