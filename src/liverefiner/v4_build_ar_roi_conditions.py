"""Build V4 ROI tight-crop conditions for 81-frame AR-FG and 48-frame orbit.

Clip mode reads the pure-128-gray assets already produced by prepare_fg_gray.py
(coarse_fggray / gt_fg / masks) plus depth/normal/instance renders, computes one
joint crowd bbox over all frames, and writes 832x480 crops for the frozen V4
contract. Orbit mode reads the Cam C conditions folder (coarse + alpha, depth,
normal, instance) and derives masks from the render alpha.

Nothing here touches frozen renders, GT or checkpoints; outputs are new files
under the eval directory.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.build_v4_pairs import (crop_box, read_mask, read_rgb, resize_gray,
                                       resize_mask, resize_rgb, write_rgb)

GRAY = 128
DIRS = ("gt_rgb", "coarse_rgb", "depth", "normal", "instance", "masks")


def build_clip(fg_root, render_root, views, frames, out, margin):
    meta = {"mode": "clip", "fg_root": str(fg_root), "render_root": str(render_root),
            "frames": frames, "margin": margin, "cams": {}}
    for cam_index, cam in enumerate(views):
        masks = [read_mask(fg_root / f"masks/{cam}/{i:05d}.png") for i in range(frames)]
        x0, y0, x1, y1 = crop_box(masks, margin)
        crop = (slice(y0, y1), slice(x0, x1))
        cam_out = out / cam
        dirs = {name: cam_out / name for name in DIRS}
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        for index in range(frames):
            mask_crop = resize_mask(masks[index][crop], 832, 480)
            gt = resize_rgb(read_rgb(fg_root / f"gt_fg/{cam}/{index:05d}.png")[crop], 832, 480)
            coarse = resize_rgb(
                read_rgb(fg_root / f"coarse_fggray/{cam}/{index:05d}.png")[crop], 832, 480)
            gt[mask_crop == 0] = GRAY
            coarse[mask_crop == 0] = GRAY
            write_rgb(dirs["gt_rgb"] / f"{index:05d}.png", gt)
            write_rgb(dirs["coarse_rgb"] / f"{index:05d}.png", coarse)
            depth = cv2.imread(str(render_root / f"{cam}/depth/{index:05d}.png"),
                               cv2.IMREAD_GRAYSCALE)
            normal = read_rgb(render_root / f"{cam}/normal/{index:05d}.png")
            instance = read_rgb(render_root / f"{cam}/instance/{index:05d}.png")
            if depth is None:
                raise FileNotFoundError(render_root / f"{cam}/depth/{index:05d}.png")
            depth_out = resize_gray(depth[crop], 832, 480)
            normal_out = resize_gray(normal[crop], 832, 480)
            depth_out[mask_crop == 0] = 0
            normal_out[mask_crop == 0] = 0
            cv2.imwrite(str(dirs["depth"] / f"{index:05d}.png"), depth_out)
            write_rgb(dirs["normal"] / f"{index:05d}.png", normal_out)
            write_rgb(dirs["instance"] / f"{index:05d}.png",
                      resize_mask(instance[crop], 832, 480))
            cv2.imwrite(str(dirs["masks"] / f"{index:05d}.png"), mask_crop * 255)
        meta["cams"][cam] = {"crop_box_xyxy": [x0, y0, x1, y1],
                             "crop_scale_xy": [832 / (x1 - x0), 480 / (y1 - y0)]}
    ref = read_rgb(out / f"camA/gt_rgb/00000.png")
    write_rgb(out / "ref_i0_fg.png", ref)
    (out / "roi_conditions.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


def build_orbit(orbit_root, frames, out, margin):
    kernel = np.ones((3, 3), np.uint8)
    alphas = []
    for index in range(frames):
        alpha = cv2.imread(str(orbit_root / f"coarse/alpha_{index:05d}.png"),
                           cv2.IMREAD_GRAYSCALE)
        if alpha is None:
            raise FileNotFoundError(orbit_root / f"coarse/alpha_{index:05d}.png")
        alphas.append(cv2.morphologyEx((alpha >= 1).astype(np.uint8), cv2.MORPH_CLOSE, kernel))
    x0, y0, x1, y1 = crop_box(alphas, margin)
    crop = (slice(y0, y1), slice(x0, x1))
    dirs = {name: out / name for name in ("coarse_rgb", "depth", "normal", "instance", "masks")}
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    for index in range(frames):
        mask_crop = resize_mask(alphas[index][crop], 832, 480)
        coarse = resize_rgb(read_rgb(orbit_root / f"coarse/{index:05d}.png")[crop], 832, 480)
        coarse[mask_crop == 0] = GRAY
        write_rgb(dirs["coarse_rgb"] / f"{index:05d}.png", coarse)
        depth = cv2.imread(str(orbit_root / f"depth/{index:05d}.png"), cv2.IMREAD_GRAYSCALE)
        normal = read_rgb(orbit_root / f"normal/{index:05d}.png")
        instance = read_rgb(orbit_root / f"instance/{index:05d}.png")
        depth_out = resize_gray(depth[crop], 832, 480)
        normal_out = resize_gray(normal[crop], 832, 480)
        depth_out[mask_crop == 0] = 0
        normal_out[mask_crop == 0] = 0
        cv2.imwrite(str(dirs["depth"] / f"{index:05d}.png"), depth_out)
        write_rgb(dirs["normal"] / f"{index:05d}.png", normal_out)
        write_rgb(dirs["instance"] / f"{index:05d}.png",
                  resize_mask(instance[crop], 832, 480))
        cv2.imwrite(str(dirs["masks"] / f"{index:05d}.png"), mask_crop * 255)
    meta = {"mode": "orbit", "orbit_root": str(orbit_root), "frames": frames,
            "margin": margin, "crop_box_xyxy": [x0, y0, x1, y1],
            "crop_scale_xy": [832 / (x1 - x0), 480 / (y1 - y0)]}
    (out / "roi_conditions.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("clip", "orbit"), required=True)
    parser.add_argument("--fg-root", type=Path)
    parser.add_argument("--render-root", type=Path)
    parser.add_argument("--orbit-root", type=Path)
    parser.add_argument("--views", default="camA,camB")
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "clip":
        views = [item.strip() for item in args.views.split(",") if item.strip()]
        build_clip(args.fg_root, args.render_root, views, args.frames, args.out, args.margin)
    else:
        build_orbit(args.orbit_root, args.frames, args.out, args.margin)


if __name__ == "__main__":
    main()
