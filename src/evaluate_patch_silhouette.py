#!/usr/bin/env python3
"""Measure frame-0 Cam A silhouette recovery for patched writebacks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline_utils import discover_persons, get_out_root, load_sam2_rgb_masks, union_mask
from step2e_evaluate_occlusion import render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--person", default="person_1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = get_out_root()
    persons = discover_persons(out)
    masks = load_sam2_rgb_masks(out, "camA", 0, persons, required=True)
    target = masks[args.person]
    other = union_mask([mask for person, mask in masks.items() if person != args.person])
    valid = target & ~other
    asset = np.load(args.input_dir / f"{args.person}.npz")
    cam = json.loads((out / "gt/cameras.json").read_text())["cams"]["camA"]
    rgb, alpha = render(asset["xyz"], asset["quat"], asset["scale"], asset["opacity"],
                        asset["color"], np.asarray(cam["w2c"], np.float32),
                        np.asarray(cam["K_out"], np.float32), cam["out_size"],
                        np.full((cam["out_size"][1], cam["out_size"][0], 3), 255, np.uint8))
    pred = alpha > 0.5
    target_area = int(target.sum())
    pred_area = int(pred.sum())
    outside = pred & ~cv2.dilate(target.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), 8)
    floaters = int(sum(1 for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= 16))
    gt = cv2.cvtColor(cv2.imread(str(out / "gt/camA/00000.png")), cv2.COLOR_BGR2RGB)
    result = dict(person=args.person, input_dir=str(args.input_dir), sam2_area=target_area,
                  pred_area=pred_area, area_deviation=(pred_area - target_area) / target_area,
                  outside_dilated_target=int(outside.sum()), outside_ratio=float(outside.sum() / max(pred_area, 1)),
                  floater_components_ge16px=floaters,
                  alpha_iou=float((pred & target).sum() / max((pred | target).sum(), 1)),
                  psnr_visible=float(cv2.PSNR((rgb * 255).astype(np.uint8)[valid], gt[valid])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1))
    overlay = cv2.imread(str(out / "gt/camA/00000.png"))
    overlay[target] = (0.35 * overlay[target] + 0.65 * np.asarray([0, 255, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
    cv2.putText(overlay, f"{args.person} area {result['area_deviation']:+.1%} | floaters {floaters}",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(args.output.with_suffix(".jpg")), overlay)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
