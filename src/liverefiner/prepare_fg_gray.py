#!/usr/bin/env python3
"""Build pure-128-gray foreground assets for the AR-FG round without rerendering.

Coarse renders satisfy  coarse = fg*a + bg*(1-a)  exactly (verified: fully
transparent pixels equal the background plate bit-for-bit), so the FG-on-gray
render is recovered algebraically:

    fg_gray = coarse + (1 - a) * (128 - bg)

Camera A used a real SD-inpainted plate (run_bg_strict/camA_i0_inpaint.png);
camera B used neutral gray 128 already, so its transform is the identity.

Foreground masks for the GT cutout and FG metrics come from the render alpha
silhouette (a >= 1, 3x3 close): the SAM2 union masks are unusable on hugging
camA (door/tripod segmented as person; union-vs-alpha recall 0.42, precision
0.43), and an alpha-anchored mask is identical across the coarse/MultiDiffusion/
AR methods being compared. SAM2 overlap stays in the audit report only.
Nothing here overwrites frozen render or GT assets.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

GRAY = 128.0


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    root = args.scene_root
    out = args.out_dir
    render_root = root / f"coarse_renders_backdistilled_v2{args.suffix}"
    bg_plate_path = root / "runs/run_bg_strict/camA_i0_inpaint.png"
    bg_plate = read_rgb(bg_plate_path).astype(np.float32) if bg_plate_path.exists() else None
    report = {"scene_root": str(root), "frames": args.frames,
              "bg_plate": str(bg_plate_path) if bg_plate is not None else None,
              "mask_source": "render_alpha_ge1_closed3x3", "cams": {}}

    for cam in ("A", "B"):
        coarse_dir = render_root / f"cam{cam}/coarse"
        sam2_dir = root / f"masks_sam2_cam{cam}/frames"
        gt_dir = root / f"gt/cam{cam}"
        fg_dir = out / f"coarse_fggray/cam{cam}"
        gt_fg_dir = out / f"gt_fg/cam{cam}"
        mask_out_dir = out / f"masks/cam{cam}"
        stats = {"transparent_frac": [], "max_alpha": 0, "mask_frac": [],
                 "transparent_gray_absmean": None,
                 "sam2_vs_alpha_recall": [], "sam2_vs_alpha_precision": []}
        kernel = np.ones((3, 3), np.uint8)
        for index in range(args.frames):
            coarse = read_rgb(coarse_dir / f"{index:05d}.png").astype(np.float32)
            alpha = cv2.imread(str(coarse_dir / f"alpha_{index:05d}.png"),
                               cv2.IMREAD_GRAYSCALE)
            if alpha is None:
                raise FileNotFoundError(coarse_dir / f"alpha_{index:05d}.png")
            alpha = alpha.astype(np.float32)
            a = alpha / 255.0
            stats["max_alpha"] = max(stats["max_alpha"], int(alpha.max()))
            stats["transparent_frac"].append(float((alpha < 1).mean()))
            if cam == "A":
                if bg_plate is None:
                    raise FileNotFoundError("camA needs the SD-inpainted background plate")
                if bg_plate.shape != coarse.shape:
                    raise AssertionError(f"bg plate {bg_plate.shape} != coarse {coarse.shape}")
                gray = coarse + (1.0 - a)[..., None] * (GRAY - bg_plate)
                if stats["transparent_gray_absmean"] is None:
                    transparent = alpha < 1
                    residual = np.abs(gray[transparent] - GRAY)
                    stats["transparent_gray_absmean"] = float(residual.mean()) if residual.size else 0.0
            else:
                gray = coarse.copy()
                if stats["transparent_gray_absmean"] is None:
                    stats["transparent_gray_absmean"] = float(
                        np.abs(gray[alpha < 1] - GRAY).mean()) if (alpha < 1).any() else 0.0
            fg = np.clip(np.round(gray), 0, 255).astype(np.uint8)
            write_rgb(fg_dir / f"{index:05d}.png", fg)

            mask = cv2.morphologyEx((alpha >= 1).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            stats["mask_frac"].append(float(mask.mean()))

            gt_path = gt_dir / f"{index:05d}.png"
            if not gt_path.exists():
                raise FileNotFoundError(gt_path)
            gt = read_rgb(gt_path)
            gt_fg = np.where(mask[..., None] > 0, gt, np.uint8(GRAY)).astype(np.uint8)
            write_rgb(gt_fg_dir / f"{index:05d}.png", gt_fg)
            mask_out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mask_out_dir / f"{index:05d}.png"), mask * 255)

            sam2_path = sam2_dir / f"{index:05d}_union.png"
            if sam2_path.exists():
                sam2 = cv2.imread(str(sam2_path), cv2.IMREAD_GRAYSCALE) > 127
                if sam2.any():
                    stats["sam2_vs_alpha_recall"].append(
                        float((sam2 & (mask > 0)).sum() / max((mask > 0).sum(), 1)))
                    stats["sam2_vs_alpha_precision"].append(
                        float((sam2 & (mask > 0)).sum() / max(sam2.sum(), 1)))
        stats["transparent_frac"] = {"min": float(np.min(stats["transparent_frac"])),
                                     "max": float(np.max(stats["transparent_frac"]))}
        stats["mask_frac"] = {"min": float(np.min(stats["mask_frac"])),
                              "max": float(np.max(stats["mask_frac"]))}
        for key in ("sam2_vs_alpha_recall", "sam2_vs_alpha_precision"):
            values = stats[key]
            stats[key] = {"mean": float(np.mean(values)), "min": float(np.min(values))} if values else None
        report["cams"][cam] = stats

    ref_src = out / "gt_fg/camA/00000.png"
    ref_dst = out / "ref_i0_fg.png"
    ref_dst.write_bytes(ref_src.read_bytes())
    report["ref_i0_fg"] = str(ref_dst)
    report["outputs"] = {"coarse_fggray": str(out / "coarse_fggray"),
                         "gt_fg": str(out / "gt_fg"), "masks": str(out / "masks")}
    (out / "prepare_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
