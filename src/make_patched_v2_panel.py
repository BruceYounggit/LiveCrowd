#!/usr/bin/env python3
"""Build patched-v2 comparison panel and person_1 area audit."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pipeline_utils import get_out_root, load_sam2_rgb_masks, union_mask


def font(size, bold=False):
    paths = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else
             "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def neutral_cam_b(image, masks):
    alpha = cv2.GaussianBlur(union_mask(masks.values()).astype(np.float32), (0, 0), 1.2)[..., None]
    return np.clip(image.astype(np.float32) * alpha + 128 * (1 - alpha), 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patched-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = get_out_root()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    persons = ["person_0", "person_1", "person_2"]
    methods = [("Coarse 4DGS", out / "coarse_renders_strict"),
               ("Old Back-Distilled v2", out / "coarse_renders_backdistilled_v2"),
               ("Patched Back-Distilled v2", args.patched_root)]
    tile_w, tile_h, label_h = 416, 240, 28
    canvas = Image.new("RGB", (4 * tile_w + 20, 2 * 3 * (tile_h + label_h + 6) + 58), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "EgoHumans 3-person patch comparison | Cam A / Cam B | f000 / f040 / f080",
              font=font(18, True), fill=(255, 255, 255))
    for col, title in enumerate([name for name, _ in methods] + ["GT (SAM2-aligned)"]):
        draw.text((8 + col * tile_w, 36), title, font=font(15, True), fill=(120, 220, 255))
    row = 0
    for view in ("camA", "camB"):
        for frame in (0, 40, 80):
            name = f"{frame:05d}.png"
            gt = cv2.imread(str(out / f"gt/{view}/{name}"))
            if view == "camB":
                masks = load_sam2_rgb_masks(out, view, frame, persons, required=True)
                gt = neutral_cam_b(gt, masks)
            images = [cv2.imread(str(root / view / "coarse" / name)) for _, root in methods] + [gt]
            for col, image in enumerate(images):
                if image is None:
                    raise FileNotFoundError(methods[col][1] / view / "coarse" / name)
                tile = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize(
                    (tile_w, tile_h), Image.Resampling.LANCZOS)
                y = 58 + row * (tile_h + label_h + 6)
                canvas.paste(tile, (6 + col * tile_w, y))
            draw.text((8, 58 + row * (tile_h + label_h + 6) + tile_h + 4),
                      f"{view} f{frame:03d}", font=font(15), fill=(255, 255, 255))
            row += 1
    canvas.save(args.output_dir / "panel_ego_patch_compare.jpg", quality=95)

    area_path = args.output_dir / "person_1_rendered_area.json"
    area_rows = json.loads(area_path.read_text()) if area_path.exists() else {}
    (args.output_dir / "person_1_area_audit.json").write_text(json.dumps(area_rows, indent=1))
    print(json.dumps(area_rows, indent=1))


if __name__ == "__main__":
    main()
