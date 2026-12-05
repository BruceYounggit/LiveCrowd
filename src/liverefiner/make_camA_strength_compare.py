#!/usr/bin/env python3
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/mnt/d/yunfei/LiveCrowd")
PAIRS = WORK / "outputs/liverefiner/test_eval/pairs"
V1 = WORK / "outputs/liverefiner/phase2/eval_step1000_cfg6/test"
V2_S10 = WORK / "outputs/liverefiner/v2_coarse_anchored/eval_step1000_cfg6/test"
V2_S08 = WORK / "outputs/liverefiner/v2_coarse_anchored/eval_step1000_s080/test"
OUT = WORK / "outputs/liverefiner/phase3/gate_v2/camA_s10_vs_s08_check.jpg"

CASES = {
    "test_hugging_camA": (380, 220, 660, 440),
    "test_legoassemble_camA": (400, 210, 760, 450),
}
FRAMES = (5, 10, 15, 20)
LABELS = ("v1 step1000 (s=1.0)", "v2 step1000 (s=1.0)", "v2 step1000 (s=0.80)", "GT")
CELL = (400, 300)


def font(size, bold=False):
    for path in [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf" if bold
        else "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def crop(image, box):
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]


def main():
    rows = []
    for pair_id, box in CASES.items():
        for frame in FRAMES:
            paths = [
                V1 / pair_id / "pred_rgb" / f"{frame:05d}.png",
                V2_S10 / pair_id / "pred_rgb" / f"{frame:05d}.png",
                V2_S08 / pair_id / "pred_rgb" / f"{frame:05d}.png",
                PAIRS / pair_id / "gt_rgb" / f"{frame:05d}.png",
            ]
            tiles = [crop(load_rgb(p), box) for p in paths]
            tiles = [Image.fromarray(t).resize(CELL, Image.Resampling.LANCZOS) for t in tiles]
            rows.append((pair_id, frame, tiles))
    width, height = CELL
    header = 96
    row_h = height + 30
    canvas = Image.new("RGB", (4 * width + 24, header + len(rows) * row_h + 8), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), "Cam A waist zoom | v1(s=1.0) vs v2(s=1.0) vs v2(s=0.80) vs GT",
              font=font(22, bold=True), fill=(255, 255, 255))
    draw.text((12, 42), "Crop focuses on the left person's lower back; no GT is read during inference.",
              font=font(14), fill=(205, 205, 205))
    x = 12
    for label in LABELS:
        draw.text((x, 68), label, font=font(16), fill=(255, 255, 255))
        x += width
    draw.line([(0, header - 4), (4 * width + 24, header - 4)], fill=(90, 90, 90), width=2)
    for row, (pair_id, frame, tiles) in enumerate(rows):
        y = header + row * row_h
        for col, tile in enumerate(tiles):
            canvas.paste(tile, (12 + col * width, y))
        draw.text((12, y + height + 2), f"{pair_id} | f{frame:03d}",
                  font=font(14), fill=(255, 220, 80))
    canvas.save(OUT, quality=95)
    print("saved", OUT)


if __name__ == "__main__":
    main()
