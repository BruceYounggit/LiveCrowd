#!/usr/bin/env python3
"""ROI tight-crop gain check for V4 (no rendering, no training).

For each scene, measures the crowd union bbox on camA frame 0 and compares:
  - full-frame 832x480 gray foreground (current protocol)
  - crowd-bbox tight crop upscaled to 832x480 (same latent grid)
  - combined with a 1152x640 output grid (if the resolution probe allows it)
Outputs outputs/liverefiner/v4_prep/roi_crop_resolution_check.jpg and JSON.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
W, H = 832, 480
ASPECT = W / H
MARGIN = 0.12


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def mask_bbox(mask):
    ys, xs = np.nonzero(mask > 0)
    if xs.size == 0:
        raise ValueError("empty crowd mask")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def expand_to_aspect(x0, y0, x1, y1, image_w, image_h, margin):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = (x1 - x0) * (1 + 2 * margin), (y1 - y0) * (1 + 2 * margin)
    if w / h < ASPECT:
        w = h * ASPECT
    else:
        h = w / ASPECT
    while w > image_w or h > image_h:
        w *= 0.98
        h *= 0.98
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    x1, y1 = x0 + int(round(w)), y0 + int(round(h))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(image_w, x1), min(image_h, y1)
    return x0, y0, x1, y1


def label_strip(width, height, text, size=0.6):
    strip = np.full((34, width, 3), 18, np.uint8)
    cv2.putText(strip, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, size,
                (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([strip, np.full((height - 34, width, 3), 18, np.uint8)])


def pad_to(image, width, height, title):
    canvas = np.full((height, width, 3), 18, np.uint8)
    scale = min(width / image.shape[1], (height - 34) / image.shape[0])
    thumb = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    y = 34 + (height - 34 - thumb.shape[0]) // 2
    x = (width - thumb.shape[1]) // 2
    canvas[y:y + thumb.shape[0], x:x + thumb.shape[1]] = thumb
    cv2.putText(canvas, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def head_box(mask, bbox):
    x0, y0, x1, y1 = bbox
    band = mask[y0:y0 + max(1, int((y1 - y0) * 0.28))]
    ys, xs = np.nonzero(band > 0)
    if xs.size == 0:
        xs, ys = np.nonzero(mask > 0)
    hx0, hx1 = int(xs.min()), int(xs.max()) + 1
    hh = max(24, int((y1 - y0) * 0.30))
    cy = y0 + hh // 2
    return hx0, max(0, cy - hh), hx1, min(mask.shape[0], cy + hh)


def scene_row(scene, cond, out_json, margin):
    gt = read_rgb(cond / "gt_fg/camA/00000.png")
    mask = cv2.imread(str(cond / "masks/camA/00000.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(cond / "masks/camA/00000.png")
    bbox = mask_bbox(mask)
    bx0, by0, bx1, by1 = bbox
    crop = expand_to_aspect(bx0, by0, bx1, by1, gt.shape[1], gt.shape[0], margin)
    cx0, cy0, cx1, cy1 = crop
    crop_w, crop_h = cx1 - cx0, cy1 - cy0
    sx, sy = W / crop_w, H / crop_h
    area_mult = sx * sy
    area_mult_hi = (1152 / crop_w) * (640 / crop_h)

    full = np.full_like(gt, 128)
    full[:] = gt
    crop_native = gt[cy0:cy1, cx0:cx1]
    crop_832 = cv2.resize(crop_native, (W, H), interpolation=cv2.INTER_CUBIC)

    hb = head_box(mask, bbox)
    hx0, hy0, hx1, hy1 = hb
    head_full = cv2.resize(full[hy0:hy1, hx0:hx1], (300, 300), interpolation=cv2.INTER_CUBIC)
    lx0 = int(round((hx0 - cx0) * sx))
    lx1 = int(round((hx1 - cx0) * sx))
    ly0 = int(round((hy0 - cy0) * sy))
    ly1 = int(round((hy1 - cy0) * sy))
    lx0, lx1 = max(0, lx0), min(W, lx1)
    ly0, ly1 = max(0, ly0), min(H, ly1)
    head_crop = cv2.resize(crop_832[ly0:ly1, lx0:lx1], (300, 300),
                           interpolation=cv2.INTER_CUBIC) if ly1 > ly0 and lx1 > lx0 else \
        np.full((300, 300, 3), 128, np.uint8)

    full_draw = full.copy()
    cv2.rectangle(full_draw, (cx0, cy0), (cx1 - 1, cy1 - 1), (0, 200, 0), 2)
    cv2.rectangle(full_draw, (hx0, hy0), (hx1 - 1, hy1 - 1), (255, 200, 0), 1)

    panel_h = H + 34
    col_full = pad_to(full_draw, W, panel_h, f"full-frame {W}x{H} (current protocol)")
    col_native = pad_to(crop_native, W, panel_h,
                        f"ROI crop native {crop_w}x{crop_h}")
    col_832 = pad_to(crop_832, W, panel_h,
                     f"ROI -> {W}x{H} (x{sx:.2f},{sy:.2f}; area x{area_mult:.2f})")
    head_header = np.full((28, 600, 3), 18, np.uint8)
    cv2.putText(head_header, "full-frame head", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(head_header, "ROI head", (308, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (240, 240, 240), 1, cv2.LINE_AA)
    head_pair = np.vstack([head_header, np.hstack([head_full, head_crop])])
    col_head = pad_to(head_pair, W, panel_h,
                      f"head zoom | area x{area_mult:.2f} | bbox {bx1-bx0}x{by1-by0}")
    row = np.hstack([col_full, col_native, col_832, col_head])
    header = np.full((40, row.shape[1], 3), 12, np.uint8)
    text = (f"{scene}  CamA f000 | crowd bbox {bx1-bx0}x{by1-by0}px "
            f"({(bx1-bx0)*(by1-by0)/(W*H)*100:.1f}% of frame) | crop {crop_w}x{crop_h} "
            f"| area x{area_mult:.2f} @832x480 | x{area_mult_hi:.2f} @1152x640")
    cv2.putText(header, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 1, cv2.LINE_AA)
    out_json[scene] = {
        "bbox_px": [bx0, by0, bx1, by1], "bbox_wh": [bx1 - bx0, by1 - by0],
        "bbox_frame_frac": (bx1 - bx0) * (by1 - by0) / (W * H),
        "crop_px": [cx0, cy0, cx1, cy1], "crop_wh": [crop_w, crop_h],
        "scale_xy_832": [sx, sy], "area_mult_832": area_mult,
        "area_mult_1152x640": area_mult_hi,
        "head_box_px": [hx0, hy0, hx1, hy1],
    }
    return np.vstack([header, row])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=WORK / "outputs/liverefiner/v4_prep")
    parser.add_argument("--margin", type=float, default=MARGIN)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = WORK / "outputs/liverefiner/phase3/video_ar_fg_v2_81f/_conditions"
    rows, info = [], {}
    for scene in ("hugging", "legoassemble"):
        rows.append(scene_row(scene, root / scene, info, args.margin))
        rows.append(np.full((14, rows[-1].shape[1], 3), 255, np.uint8))
    panel = np.vstack(rows[:-1])
    out = args.out_dir / "roi_crop_resolution_check.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
    (args.out_dir / "roi_crop_metrics.json").write_text(
        json.dumps({"margin": args.margin, "output_832": [W, H], "output_hi": [1152, 640],
                    "scenes": info}, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)
    print(out)


if __name__ == "__main__":
    main()
