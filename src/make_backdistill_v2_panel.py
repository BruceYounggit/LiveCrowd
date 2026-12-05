#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"
sys.path.insert(0, str(WORK / "src"))
from step5_evaluate import neutral_gt, person_masks, crop_bbox


def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf" if bold else "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_bgr(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def make_panel(output, columns, frames, instance_root):
    tile_w, tile_h = 620, 680
    label_h = 34
    canvas = Image.new("RGB", (len(columns) * tile_w + 20, 3 * (tile_h + label_h + 8) + 50), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Cam B fixed crop | " + " | ".join(name for name, _ in columns), font=font(20, bold=True), fill=(255, 255, 255))
    for frame in [0, 40, 80]:
        name = f"{frame:05d}.png"
        inst = load_bgr(instance_root / "camB/instance" / name)
        gt = neutral_gt(load_bgr(OUT / "gt/camB" / name), inst, 128)
        images = []
        for _, root in columns:
            if root is None:
                images.append(gt)
            else:
                image_path = root / "camB/frames" / name if root.name == "livecrowd_zs_01_hugging" else root / "camB/coarse" / name
                images.append(load_bgr(image_path))
        row = [0, 40, 80].index(frame)
        for col, image_bgr in enumerate(images):
            crop = image_bgr[20:360, 268:578]
            panel = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            y = 50 + row * (tile_h + label_h + 8)
            canvas.paste(panel, (6 + col * tile_w, y))
        draw.text((8, 50 + row * (tile_h + label_h + 8) + tile_h + 4), f"frame {frame:03d}", font=font(17), fill=(255, 255, 255))
    canvas.save(output, quality=95)


def make_ab_panel(output, frozen_root, scale_root):
    columns = [("Old Coarse", OUT / "coarse_renders_strict"),
               ("v2 frozen scale", Path(frozen_root)),
               ("v2 unfreezed scale", Path(scale_root)), ("GT", None)]
    tile_w, tile_h = 420, 460
    canvas = Image.new("RGB", (4 * tile_w + 20, 4 * (tile_h + 34) + 50), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Refiner v2 writeback | frame 000 | local A/B", font=font(20, bold=True), fill=(255, 255, 255))
    row = 0
    for view in ("camA", "camB"):
        inst = load_bgr(OUT / "coarse_renders_strict" / view / "instance/00000.png")
        gt_image = load_bgr(OUT / "gt" / view / "00000.png")
        if view == "camB":
            gt_image = neutral_gt(gt_image, inst, 128)
        for person_index, mask in enumerate(person_masks(inst)):
            images = []
            for _, root in columns:
                image = gt_image if root is None else load_bgr(root / view / "coarse/00000.png")
                images.append(crop_bbox(image, mask, pad=0.18))
            for col, image in enumerate(images):
                panel = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                y = 50 + row * (tile_h + 34)
                canvas.paste(panel, (6 + col * tile_w, y))
            draw.text((8, 50 + row * (tile_h + 34) + tile_h + 4), f"{view} person_{person_index}", font=font(17), fill=(255, 255, 255))
            row += 1
    canvas.save(output, quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-root", default=str(OUT / "coarse_renders_backdistilled_v2"))
    parser.add_argument("--v2-scale-root", default="")
    parser.add_argument("--frozen-root", default="")
    parser.add_argument("--output", default=str(OUT / "eval/panel_backdistill_v2_camB_edge.jpg"))
    args = parser.parse_args()
    if Path(args.v2_root).exists():
        make_panel(args.output, [
            ("Old Coarse", OUT / "coarse_renders_strict"),
            ("Back-Distilled v1", OUT / "coarse_renders_backdistilled"),
            ("Back-Distilled v2 (Ours)", Path(args.v2_root)),
            ("LiveCrowd-ZS", WORK / "baselines/livecrowd_zs_01_hugging"),
            ("GT", None),
        ], [0, 40, 80], Path(args.v2_root))
    if args.frozen_root and args.v2_scale_root:
        make_ab_panel(str(Path(args.output).with_name("panel_backdistill_v2_writeback_ab.jpg")),
                      args.frozen_root, args.v2_scale_root)
    if args.v2_scale_root and all((Path(root) / f"camB/instance/{frame:05d}.png").exists() for root in (args.v2_root, args.v2_scale_root) for frame in (0, 40, 80)):
        make_panel(str(Path(args.output).with_name("panel_backdistill_v2_scale_ab.jpg")), [
            ("Back-Distilled v2", Path(args.v2_root)),
            ("v2 + scale unfreeze", Path(args.v2_scale_root)),
            ("GT", None),
        ], [0, 40, 80], Path(args.v2_root))


if __name__ == "__main__":
    main()
