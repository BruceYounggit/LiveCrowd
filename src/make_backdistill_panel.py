#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from step5_evaluate import neutral_gt

OUT = WORK / "outputs/01_hugging_clip0"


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


def main():
    old_root = OUT / "coarse_renders_strict"
    new_root = OUT / "coarse_renders_backdistilled"
    zs_root = WORK / "baselines/livecrowd_zs_01_hugging/camB/frames"
    crop = (268, 20, 578, 360)
    frames = [0, 40, 80]
    tile_w, tile_h = 620, 680
    label_h = 34
    canvas = Image.new("RGB", (4 * tile_w + 20, 3 * (tile_h + label_h + 8) + 8), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    title_font = font(22, bold=True)
    label_font = font(18)
    columns = ["Old Coarse 4DGS", "Back-Distilled 4DGS (Ours)", "LiveCrowd-ZS", "GT"]
    for col, title in enumerate(columns):
        draw.text((6 + col * tile_w, 4), title, font=title_font, fill=(255, 255, 255))
    for row, frame in enumerate(frames):
        name = f"{frame:05d}.png"
        inst = load_bgr(new_root / "camB/instance" / name)
        gt = neutral_gt(load_bgr(OUT / "gt/camB" / name), inst, 128)
        images = [
            load_bgr(old_root / "camB/coarse" / name),
            load_bgr(new_root / "camB/coarse" / name),
            load_bgr(zs_root / name),
            gt,
        ]
        y = 34 + row * (tile_h + label_h + 8)
        for col, image_bgr in enumerate(images):
            x0, y0, x1, y1 = crop
            crop_bgr = image_bgr[y0:y1, x0:x1]
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            panel = Image.fromarray(crop_rgb).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
            canvas.paste(panel, (6 + col * tile_w, y))
        draw.text((8, y + tile_h + 4), f"Cam B frame {frame:03d} | crop={crop}", font=label_font, fill=(255, 255, 255))
    output = OUT / "eval/panel_backdistill_camB_edge.jpg"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)
    print(output)


if __name__ == "__main__":
    main()
