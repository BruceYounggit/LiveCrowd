#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"
sys.path.insert(0, str(WORK / "src"))
from refiner_sd_turbo.model import SDTurboRefiner


def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf" if bold else "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0


def lapvar(image, mask):
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_64F)[mask].var())


def i0_brightness(person):
    image = load_rgb(OUT / "gt/camA/00000.png")
    mask = load_mask(OUT / f"masks/{person}.png")
    return float(image[mask].mean())


def make_panel(path, records, summary):
    tile = 256
    label_h = 32
    width = 4 * tile + 20
    height = 110 + len(records) * (tile + label_h + 8) + 8
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), "Refiner v2 pseudo-GT gate | 01_hugging", font=font(22, bold=True), fill=(255, 255, 255))
    for person, values in summary.items():
        draw.text((10, 42 if person == "person_0" else 72),
                  f"{person}: sharpness Coarse {values['sharpness']['coarse']:.1f} / v1 {values['sharpness']['v1']:.1f} / v2 {values['sharpness']['v2']:.1f}; v2/coarse {values['sharpness_ratio_v2']:.2f}; brightness {values['brightness']['v2']:.1f} (I0 {values['brightness']['i0']:.1f})",
                  font=font(15), fill=(255, 255, 255))
    for row, record in enumerate(records):
        y = 110 + row * (tile + label_h + 8)
        for col, image in enumerate([record["coarse"], record["v1"], record["v2"]]):
            panel = Image.fromarray(image).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(panel, (10 + col * tile, y))
        zoom = Image.fromarray(record["zoom"]).resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(zoom, (10 + 3 * tile, y))
        draw.text((12, y + tile + 4), f"{record['person']} {record['angle']:.1f} deg | v2 zoom", font=font(14), fill=(255, 255, 255))
    canvas.save(path, quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(WORK / "outputs/thuman21_refiner/checkpoints_v2/best.pt"))
    parser.add_argument("--output-dir", default=str(OUT / "multiview_refiner_pseudo_gt_v2"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = SDTurboRefiner().to(device)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["generator"], strict=False)
    model.eval()
    summary = {}
    records = []
    for person in ["person_0", "person_1"]:
        coarse_images, v1_images, normal_images, masks = [], [], [], []
        for view in range(16):
            coarse_images.append(load_rgb(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/coarse_rgb.jpg"))
            v1_images.append(load_rgb(OUT / f"multiview_refiner_pseudo_gt/{person}/view_{view:02d}/pseudo_gt_rgb.jpg"))
            normal_images.append(load_rgb(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/smplx_normal.png"))
            masks.append(load_mask(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/mask.png"))
        preds = []
        with torch.inference_mode():
            for start in range(0, 16, 4):
                coarse = torch.from_numpy(np.stack(coarse_images[start:start + 4]).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
                normal = torch.from_numpy(np.stack(normal_images[start:start + 4]).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
                preds.extend(model.infer(coarse, normal).float().cpu().numpy())
        person_dir = output_dir / person
        person_dir.mkdir(parents=True, exist_ok=True)
        laps = {"coarse": [], "v1": [], "v2": []}
        brightness = {"v1": [], "v2": []}
        for view, (coarse, v1, pred, mask) in enumerate(zip(coarse_images, v1_images, preds, masks)):
            pred_u8 = (np.clip(pred, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
            cv2.imwrite(str(person_dir / f"view_{view:02d}.png"), cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR))
            laps["coarse"].append(lapvar(coarse, mask))
            laps["v1"].append(lapvar(v1, mask))
            laps["v2"].append(lapvar(pred_u8, mask))
            brightness["v1"].append(float(v1[mask].mean()))
            brightness["v2"].append(float(pred_u8[mask].mean()))
            if view in [0, 4, 8, 12]:
                ys, xs = np.where(mask)
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                cx = (x0 + x1) // 2
                zoom = pred_u8[y0:min(y1, y0 + int((y1 - y0) * 0.62)), max(0, cx - int((x1 - x0) * 0.38)):min(pred_u8.shape[1], cx + int((x1 - x0) * 0.38))]
                records.append({"person": person, "angle": view * 22.5, "coarse": coarse, "v1": v1, "v2": pred_u8, "zoom": zoom})
        sharp = {key: float(np.mean(values)) for key, values in laps.items()}
        bright = {key: float(np.mean(values)) for key, values in brightness.items()}
        bright["i0"] = i0_brightness(person)
        summary[person] = {"sharpness": sharp, "sharpness_ratio_v2": sharp["v2"] / sharp["coarse"],
                           "sharpness_ratio_v1": sharp["v1"] / sharp["coarse"], "brightness": bright}
    make_panel(OUT / "eval/backdistill_attribution/panel_v2_pseudo_gate.jpg", records, summary)
    result = {"checkpoint": args.checkpoint, "summary": summary,
              "gate": {
                  "sharpness_ratio_min": 1.0,
                  "brightness_range": [43.0, 51.0],
                  "pass": all(v["sharpness_ratio_v2"] > 1.0 and 43.0 <= v["brightness"]["v2"] <= 51.0 for v in summary.values())
              }}
    (OUT / "eval/backdistill_attribution/v2_pseudo_gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
