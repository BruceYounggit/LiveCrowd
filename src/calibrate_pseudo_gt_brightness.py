#!/usr/bin/env python3
"""Calibrate pseudo-GT sRGB foreground means to each person's Cam A I0."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline_utils import discover_persons, get_out_root, load_sam2_rgb_masks, union_mask


def foreground_srgb_mean(rgb, mask):
    return float(rgb[mask].mean())


def scale_srgb(rgb, gain):
    return np.clip(rgb * gain, 0, 1)


def calibrate(person, input_root, output_root, gain_min, gain_max, force, asset_root):
    src = input_root / person
    dst = output_root / person
    dst.mkdir(parents=True, exist_ok=True)
    target_mask = load_sam2_rgb_masks(get_out_root(), "camA", 0, [person], required=True)[person]
    others = load_sam2_rgb_masks(get_out_root(), "camA", 0, discover_persons(get_out_root()), required=True)
    other_union = union_mask([mask for name, mask in others.items() if name != person])
    target_mask &= ~other_union
    target_mask = cv2.erode(target_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    i0 = cv2.imread(str(get_out_root() / "gt/camA/00000.png"))[:, :, ::-1].astype(np.float32) / 255.0
    target = foreground_srgb_mean(i0, target_mask)
    rows = []
    for image_path in sorted(src.glob("view_*/pseudo_gt_rgb.jpg")):
        out_path = dst / image_path.parent.name / "pseudo_gt_rgb.jpg"
        if out_path.exists() and not force:
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb = cv2.imread(str(image_path))[:, :, ::-1].astype(np.float32) / 255.0
        alpha_path = asset_root / person / image_path.parent.name / "alpha.png"
        alpha = cv2.imread(str(alpha_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.erode((alpha > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if not mask.any():
            raise ValueError(f"empty pseudo foreground: {image_path}")
        before = foreground_srgb_mean(rgb, mask)
        raw_gain = target / max(before, 1e-6)
        gain = float(np.clip(raw_gain, gain_min, gain_max))
        calibrated = scale_srgb(rgb, gain)
        after = foreground_srgb_mean(calibrated, mask)
        cv2.imwrite(str(out_path), (calibrated[:, :, ::-1] * 255).round().astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append(dict(view=image_path.parent.name, target=target, before=before,
                         after=after, raw_gain=raw_gain, gain=gain,
                         before_delta=before - target, after_delta=after - target))
    summary = dict(person=person, target_srgb_foreground_mean=target, gain_min=gain_min,
                   gain_max=gain_max, metric="sRGB foreground mean on eroded foreground masks",
                   views=rows, mean_abs_before_delta=float(np.mean([abs(r["before_delta"]) for r in rows])),
                   mean_abs_after_delta=float(np.mean([abs(r["after_delta"]) for r in rows])))
    (dst / "brightness_calibration.json").write_text(json.dumps(summary, indent=1))
    print(person, {k: round(v, 6) for k, v in summary.items() if isinstance(v, float)}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="all")
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--gain-min", type=float, default=0.65)
    parser.add_argument("--gain-max", type=float, default=1.15)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = get_out_root()
    input_root = args.input_root or out / "multiview_refiner_pseudo_gt"
    output_root = args.output_root or out / "multiview_refiner_pseudo_gt_patched"
    asset_root = args.asset_root or out / "multiview_refiner_inputs"
    output_root.mkdir(parents=True, exist_ok=True)
    persons = discover_persons(out) if args.person == "all" else (args.person,)
    for person in persons:
        calibrate(person, input_root, output_root, args.gain_min, args.gain_max, args.force, asset_root)
    (output_root / "calibration_summary.json").write_text(json.dumps(dict(
        input_root=str(input_root), output_root=str(output_root), gain_min=args.gain_min,
        gain_max=args.gain_max, frozen_checkpoint="checkpoints_v2/best.pt", training_steps=0), indent=1))


if __name__ == "__main__":
    main()
