#!/usr/bin/env python3
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/liverefiner/phase3/gate"
PRED_ROOT = WORK / "outputs/liverefiner/phase2/eval_step1000_cfg6/test"
PAIR_ROOT = WORK / "outputs/liverefiner/test_eval/pairs"
ZS_HUGGING = WORK / "outputs/01_hugging_clip0/runs/run_wan_md_81_20261128"
ZS_LEGO = WORK / "outputs/liverefiner/baselines/livecrowd_zs_legoassemble_21"

COARSE_LABEL = "Patched v2 4DGS"
ZS_LABEL = "LiveCrowd-ZS (frozen s=0.55)"
OURS_LABEL = "LiveRefiner Ours (step1000)"


def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf" if bold
        else "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 127


def psnr(pred, target, mask=None):
    error = pred.astype(np.float64) - target.astype(np.float64)
    if mask is not None:
        error = error[mask]
    return float(10.0 * np.log10(255.0 ** 2 / max(float(np.mean(error * error)), 1e-12)))


def resolve_cases():
    caches = {}
    for line in (WORK / "outputs/liverefiner/latent_cache_test/cache_manifest.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            caches[record["pair_id"]] = record["cache_path"]
    cases = {}
    for sequence, zs_root, man_name in [
        ("hugging", ZS_HUGGING, "pairs_test_hugging.jsonl"),
        ("legoassemble", ZS_LEGO, "pairs_test_legoassemble.jsonl"),
    ]:
        records = {}
        for line in (PAIR_ROOT / man_name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                record["cache_path"] = caches[record["pair_id"]]
                records[record["pair_id"]] = record
        cases[sequence] = {"records": records, "zs_root": zs_root}
    return cases


def audit_cache(record):
    cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
    y = cache["y_inpaint"]
    info = {
        "pair_id": record["pair_id"],
        "view_type": record["view_type"],
        "ref_file_path": record["ref_file_path"],
        "start_file_path": record["start_file_path"],
        "cache_path": record["cache_path"],
        "y_inpaint_shape": list(y.shape),
        "ref_is_camA_i0": "/camA/00000" in record["ref_file_path"],
        "ref_is_gt_frame": "/gt/" in record["ref_file_path"],
    }
    if record["view_type"] == "cross_view":
        info["control_absmax"] = float(y[:48].abs().max())
        info["control_matches_z_depth"] = bool(
            torch.allclose(y[:48].float(), cache["z_depth"].float(), atol=1e-2, rtol=1e-2))
        info["masked_video_absmax"] = float(y[52:].abs().max())
        info["start_is_none"] = record["start_file_path"] is None
        if not info["ref_is_camA_i0"] or not info["start_is_none"]:
            raise AssertionError(f"camB leakage guard failed: {record['pair_id']}")
        if info["masked_video_absmax"] > 0:
            raise AssertionError(f"camB cross-view masked video is not neutral: {record['pair_id']}")
        if not info["control_matches_z_depth"]:
            raise AssertionError(f"camB control block mismatch: {record['pair_id']}")
    else:
        mask = y[48:52].float()
        info["mask_frame_means"] = [float(mask[:, i].mean()) for i in range(mask.shape[1])]
        info["frame0_kept"] = bool(mask[:, 0].max() < 1e-6)
        info["later_generated"] = bool(mask[:, 1:].min() > 1 - 1e-6)
        if not info["frame0_kept"] or not info["later_generated"]:
            raise AssertionError(f"same-view mask invariant failed: {record['pair_id']}")
    return info


def zs_dir(zs_root, cam):
    if zs_root == ZS_HUGGING:
        return zs_root / f"{cam}_s0.55" / "frames"
    return zs_root / f"{cam}_s0.55" / "frames"


def frame_paths(record, cam, zs_root):
    pair = PAIR_ROOT / record["pair_id"]
    return {
        "coarse": pair / "coarse_rgb",
        "gt": pair / "gt_rgb",
        "mask": Path(record["fg_mask_dir"]),
        "zs": zs_dir(zs_root, cam),
        "ours": PRED_ROOT / record["pair_id"] / "pred_rgb",
    }


def compose_columns(paths, index):
    return [
        load_rgb(paths["coarse"] / f"{index:05d}.png"),
        load_rgb(paths["zs"] / f"{index:05d}.png"),
        load_rgb(paths["ours"] / f"{index:05d}.png"),
        load_rgb(paths["gt"] / f"{index:05d}.png"),
    ]


def cell_size(image, width, height):
    return Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS)


def draw_header(draw, width, title, subtitle):
    draw.text((12, 10), title, font=font(24, bold=True), fill=(255, 255, 255))
    draw.text((12, 44), subtitle, font=font(16), fill=(210, 210, 210))
    x = 12
    for label in [COARSE_LABEL, ZS_LABEL, OURS_LABEL, "GT (review only)"]:
        draw.text((x, 70), label, font=font(17), fill=(255, 255, 255))
        x += width
    draw.line([(0, 94), (4 * width + 24, 94)], fill=(90, 90, 90), width=2)


def overview_sheet(sequence, cam, record, paths, out_path):
    indices = [0, 5, 10, 15, 20]
    width, height = 416, 240
    canvas = Image.new("RGB", (4 * width + 24, 100 + len(indices) * (height + 26) + 8),
                       (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    title = f"Phase 3 gate | {sequence} | {cam} | 21-frame clip"
    subtitle = "Four columns, full frame. Cam B GT is displayed for review only and is never read during inference."
    draw_header(draw, width, title, subtitle)
    for row, index in enumerate(indices):
        y = 100 + row * (height + 26)
        images = compose_columns(paths, index)
        for col, image in enumerate(images):
            canvas.paste(cell_size(image, width, height), (12 + col * width, y))
        draw.text((12, y + height + 2), f"f{index:03d}", font=font(15), fill=(255, 220, 80))
    canvas.save(out_path, quality=95)


def contact_sheets(sequence, cam, paths, out_dir):
    width, height = 320, 185
    per_sheet = 7
    for sheet in range(3):
        indices = list(range(sheet * per_sheet, sheet * per_sheet + per_sheet))
        canvas = Image.new("RGB", (4 * width + 24, 100 + len(indices) * (height + 24) + 8),
                           (24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        draw_header(draw, width, f"Phase 3 gate | {sequence} | {cam} | frames {indices[0]:02d}-{indices[-1]:02d}", "")
        for row, index in enumerate(indices):
            y = 100 + row * (height + 24)
            for col, image in enumerate(compose_columns(paths, index)):
                canvas.paste(cell_size(image, width, height), (12 + col * width, y))
            draw.text((12, y + height + 1), f"f{index:03d}", font=font(14), fill=(255, 220, 80))
        canvas.save(out_dir / f"sheet_{sequence}_{cam}_f{indices[0]:02d}_{indices[-1]:02d}.jpg",
                    quality=94)


def zoom_box(mask, pad=36, aspect=16 / 9):
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()) - pad, int(xs.max()) + pad
    y0, y1 = int(ys.min()) - pad, int(ys.max()) + pad
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    H, W = mask.shape
    x0 = int(max(0, min(W - w, cx - w / 2)))
    y0 = int(max(0, min(H - h, cy - h / 2)))
    x1, y1 = int(min(W, x0 + w)), int(min(H, y0 + h))
    return x0, y0, x1, y1


def zoom_sheet(sequence, cam, record, paths, out_path):
    indices = [0, 10, 20]
    width, height = 416, 234
    canvas = Image.new("RGB", (4 * width + 24, 100 + len(indices) * (height + 26) + 8),
                       (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"Phase 3 gate | {sequence} | {cam} | foreground zoom",
              font=font(24, bold=True), fill=(255, 255, 255))
    draw.text((12, 44), "Crop from the union foreground mask; Cam A columns are still rendered full frame.",
              font=font(16), fill=(210, 210, 210))
    x = 12
    for label in [COARSE_LABEL, ZS_LABEL, OURS_LABEL, "GT (review only)"]:
        draw.text((x, 70), label, font=font(17), fill=(255, 255, 255))
        x += width
    draw.line([(0, 94), (4 * width + 24, 94)], fill=(90, 90, 90), width=2)
    for row, index in enumerate(indices):
        y = 100 + row * (height + 26)
        mask = load_mask(paths["mask"] / f"{index:05d}_union.png")
        box = zoom_box(mask)
        for col, image in enumerate(compose_columns(paths, index)):
            crop = image[box[1]:box[3], box[0]:box[2]]
            canvas.paste(cell_size(crop, width, height), (12 + col * width, y))
        draw.text((12, y + height + 2), f"f{index:03d}", font=font(15), fill=(255, 220, 80))
    canvas.save(out_path, quality=95)


def evaluate(paths):
    frames = sorted(paths["gt"].glob("*.png"))
    metrics = {key: {"psnr": [], "fg_psnr": [], "mean_rgb": []}
               for key in ["coarse", "livecrowd_zs", "ours_step1000"]}
    for index in range(len(frames)):
        gt = load_rgb(paths["gt"] / f"{index:05d}.png")
        mask = load_mask(paths["mask"] / f"{index:05d}_union.png")
        for key, directory in [("coarse", paths["coarse"]), ("livecrowd_zs", paths["zs"]),
                               ("ours_step1000", paths["ours"])]:
            image = load_rgb(directory / f"{index:05d}.png")
            metrics[key]["psnr"].append(psnr(image, gt))
            metrics[key]["fg_psnr"].append(psnr(image, gt, mask))
            metrics[key]["mean_rgb"].append(float(image.mean()))
    summary = {}
    for key, values in metrics.items():
        summary[key] = {
            "psnr": float(np.mean(values["psnr"])),
            "fg_psnr": float(np.mean(values["fg_psnr"])),
            "mean_rgb": float(np.mean(values["mean_rgb"])),
            "per_frame_psnr": [round(v, 3) for v in values["psnr"]],
            "per_frame_fg_psnr": [round(v, 3) for v in values["fg_psnr"]],
        }
    return summary


def main():
    cases = resolve_cases()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": str(WORK / "outputs/liverefiner/phase2/checkpoint_step1000.pt"),
              "checkpoint_step": 1000, "strength": 1.0, "denoise_steps": 50,
              "guidance_scale": 6.0, "cases": {}}
    for sequence, case in cases.items():
        for cam in ["camA", "camB"]:
            pair_id = f"test_{sequence}_{cam}"
            record = case["records"][pair_id]
            paths = frame_paths(record, cam, case["zs_root"])
            count = len(sorted(paths["gt"].glob("*.png")))
            for key in ["coarse", "zs", "ours"]:
                found = len(sorted(paths[key].glob("*.png")))
                if found < count:
                    raise ValueError(f"{pair_id}: {key} has {found}/{count} frames")
            audit = audit_cache(record)
            metrics = evaluate(paths)
            overview_sheet(sequence, cam, record, paths, OUT / f"overview_{sequence}_{cam}.jpg")
            contact_sheets(sequence, cam, paths, OUT)
            zoom_sheet(sequence, cam, record, paths, OUT / f"zoom_{sequence}_{cam}.jpg")
            report["cases"][pair_id] = {
                "view_type": record["view_type"],
                "frames": count,
                "zs_source": str(paths["zs"]),
                "metrics": metrics,
                "leakage_audit": audit,
            }
            print(pair_id, json.dumps({k: {m: round(v[m], 3) for m in ["psnr", "fg_psnr", "mean_rgb"]}
                                       for k, v in metrics.items()}), flush=True)
    (OUT / "gate_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
