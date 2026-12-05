#!/usr/bin/env python3
"""Render QC rows for V4 ROI pairs: GT | coarse | mask | depth | normal | instance."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def row_for(record, frame, tile_w, tile_h):
    gt = read_rgb(Path(record["gt_rgb_dir"]) / f"{frame:05d}.png")
    coarse = read_rgb(Path(record["coarse_rgb_dir"]) / f"{frame:05d}.png")
    mask = read_gray(Path(record["fg_mask_dir"]) / f"{frame:05d}_union.png")
    depth = cv2.cvtColor(read_gray(Path(record["depth_dir"]) / f"{frame:05d}.png"), cv2.COLOR_GRAY2BGR)
    normal = read_rgb(Path(record["normal_dir"]) / f"{frame:05d}.png")
    instance = read_rgb(Path(record["instance_dir"]) / f"{frame:05d}.png")
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    tiles = []
    for tile in (gt, coarse, mask_bgr, depth, normal, instance):
        tiles.append(cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
    row = np.concatenate(tiles, axis=1)
    bg = gt[mask == 0]
    exact = float(np.mean(np.all(bg == 128, axis=1))) if len(bg) else 1.0
    roi = record.get("roi", {})
    mag = roi.get("latent_linear_magnification_vs_full")
    label = (f"{record['pair_id']} | {record['view']} | {record['view_type']} | f{frame:02d} | "
             f"bg128={exact:.3f} | latent_mag={mag}")
    cv2.putText(row, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
    cv2.putText(row, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    header = np.full((26, row.shape[1], 3), 32, np.uint8)
    cv2.putText(header, "GT_fg | coarse_fg | fg_mask | depth | normal | instance",
                (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return np.vstack([header, row])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", default="0,5,10,15,20")
    parser.add_argument("--rows", type=int, default=0)
    parser.add_argument("--tile-width", type=int, default=416)
    parser.add_argument("--tile-height", type=int, default=240)
    args = parser.parse_args()
    records = []
    for path in args.manifest:
        records += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
    records = records[:args.rows] if args.rows else records
    frames = [int(item) for item in args.frames.split(",") if item]
    rows = []
    for record in records:
        count = len(list(Path(record["fg_mask_dir"]).glob("*_union.png")))
        if count != 21:
            raise ValueError(f"{record['pair_id']} has {count} masks")
        for frame in frames:
            rows.append(row_for(record, frame, args.tile_width, args.tile_height))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(json.dumps({"pairs": len(records), "rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
