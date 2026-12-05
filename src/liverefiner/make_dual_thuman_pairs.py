#!/usr/bin/env python3
"""Composite two THuman orbit pairs into a same-frame occlusion orbit.

Both subjects already rotate through a 21-frame 360-degree orbit. We shift the
second subject so the two silhouettes overlap, paste front-over-back with the
per-frame scan masks, and emit coarse/GT/depth/normal/instance/fg_mask in the
same layout as build_thuman_orbits.py so build_v4_pairs.py can convert them.
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

GRAY = 128
PALETTE = [(0, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 0)]


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def read_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 127


def shift(mask, dx, dy=0):
    out = np.zeros_like(mask)
    h, w = mask.shape
    x0, x1 = max(0, dx), min(w, w + dx)
    y0, y1 = max(0, dy), min(h, h + dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    out[y0:y1, x0:x1] = mask[sy0:sy1, sx0:sx1]
    return out


def shift_rgb(image, dx):
    out = np.full_like(image, 128)
    h, w = image.shape[:2]
    x0, x1 = max(0, dx), min(w, w + dx)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    out[:, x0:x1] = image[:, sx0:sx1]
    return out


def shift_gray(image, dx, fill=0):
    out = np.full_like(image, fill)
    h, w = image.shape[:2]
    x0, x1 = max(0, dx), min(w, w + dx)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    out[:, x0:x1] = image[:, sx0:sx1]
    return out


def load_pair(pair_dir, frames):
    if not (pair_dir / "gt_rgb").exists():
        raise FileNotFoundError(pair_dir / "gt_rgb")
    count = len(list((pair_dir / "gt_rgb").glob("*.png")))
    if count != frames:
        raise ValueError(f"{pair_dir} has {count} frames, expected {frames}")
    return {
        "gt": [read_rgb(pair_dir / "gt_rgb" / f"{i:05d}.png") for i in range(frames)],
        "coarse": [read_rgb(pair_dir / "coarse_rgb" / f"{i:05d}.png") for i in range(frames)],
        "depth": [cv2.imread(str(pair_dir / "depth" / f"{i:05d}.png"),
                              cv2.IMREAD_GRAYSCALE) for i in range(frames)],
        "normal": [read_rgb(pair_dir / "normal" / f"{i:05d}.png") for i in range(frames)],
        "mask": [read_mask(pair_dir / "fg_mask" / f"{i:05d}_union.png")
                 for i in range(frames)],
    }


def bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("empty mask")
    return xs.min(), ys.min(), xs.max(), ys.max()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="output jsonl for composited dual pairs")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--categories", default="a,b,c,d,e,f",
                        help="comma separated categories stored in metadata")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.pair_manifest.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    pair_dirs = [Path(row["gt_rgb_dir"]).parent for row in rows]
    if len(pair_dirs) < 2:
        raise ValueError("need at least two orbit pairs")
    rng = random.Random(args.seed)
    args.output_root.mkdir(parents=True, exist_ok=True)
    records = []
    used = set()
    attempts = 0
    while len(records) < args.count and attempts < args.count * 20:
        attempts += 1
        a, b = rng.sample(pair_dirs, 2)
        if (a.name, b.name) in used:
            continue
        used.add((a.name, b.name))
        front = rng.random() < 0.5
        data_a, data_b = load_pair(a, args.frames), load_pair(b, args.frames)
        x0, y0, x1, y1 = bbox(data_a["mask"][0])
        width = data_a["gt"][0].shape[1]
        bx0, _, bx1, _ = bbox(data_b["mask"][0])
        wa, wb = x1 - x0, bx1 - bx0
        overlap = rng.uniform(0.25, 0.45)
        separation = (wa + wb) / 2 - overlap * min(wa, wb)
        side = -1 if rng.random() < 0.5 else 1
        target_center = (x0 + x1) / 2 + side * separation
        dx = int(round(target_center - (bx0 + bx1) / 2))
        dx = max(-width // 2, min(width // 2, dx))
        pair_id = f"thuman21_dual_{a.name.split('_')[1]}_{b.name.split('_')[1]}_{len(records):03d}"
        pair_dir = args.output_root / pair_id
        for name in ("gt_rgb", "coarse_rgb", "depth", "normal", "instance", "fg_mask"):
            (pair_dir / name).mkdir(parents=True, exist_ok=True)
        back, fg = (data_b, data_a) if front else (data_a, data_b)
        back_dx = dx if back is data_b else 0
        fg_dx = 0 if front else dx
        for i in range(args.frames):
            gt = np.full_like(back["gt"][i], GRAY)
            coarse = np.full_like(back["coarse"][i], GRAY)
            depth = np.zeros_like(back["depth"][i])
            normal = np.zeros_like(back["normal"][i])
            instance = np.zeros_like(back["gt"][i])
            for layer, offset, color in ((back, back_dx, PALETTE[2]),
                                         (fg, fg_dx, PALETTE[1])):
                mask = shift(layer["mask"][i], offset)
                gt[mask] = shift_rgb(layer["gt"][i], offset)[mask]
                coarse[mask] = shift_rgb(layer["coarse"][i], offset)[mask]
                depth[mask] = shift_gray(layer["depth"][i], offset)[mask]
                normal[mask] = shift_rgb(layer["normal"][i], offset)[mask]
                instance[mask] = color
            union = shift(data_a["mask"][i], 0) | shift(data_b["mask"][i], dx)
            write_rgb(pair_dir / "gt_rgb" / f"{i:05d}.png", gt)
            write_rgb(pair_dir / "coarse_rgb" / f"{i:05d}.png", coarse)
            cv2.imwrite(str(pair_dir / "depth" / f"{i:05d}.png"), depth)
            write_rgb(pair_dir / "normal" / f"{i:05d}.png", normal)
            write_rgb(pair_dir / "instance" / f"{i:05d}.png", instance)
            cv2.imwrite(str(pair_dir / "fg_mask" / f"{i:05d}_union.png"), union.astype(np.uint8) * 255)
        write_rgb(pair_dir / "source_rgb.png", read_rgb(pair_dir / "gt_rgb" / "00000.png"))
        record = {
            "pair_id": pair_id, "split": "train", "dataset": "THuman2.1",
            "sequence": f"dual_{a.name}_{b.name}", "view": "orbit_0_360",
            "view_type": "cross_view", "source_pair": str(pair_dir),
            "source_a": str(a), "source_b": str(b), "front": "a" if front else "b",
            "shift_px": dx, "resolution": [data_a["gt"][0].shape[1], data_a["gt"][0].shape[0]],
        }
        (pair_dir / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(json.dumps({"composited": len(records), "manifest": str(args.manifest)}, indent=2))


if __name__ == "__main__":
    main()
