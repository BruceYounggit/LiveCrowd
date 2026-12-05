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
sys.path.insert(0, str(WORK / "src"))
from liverefiner.contracts import build_y_blocks

PAIR_ROOT = WORK / "outputs/liverefiner/test_eval/pairs"
ZS_HUGGING = WORK / "outputs/01_hugging_clip0/runs/run_wan_md_81_20261128"
ZS_LEGO = WORK / "outputs/liverefiner/baselines/livecrowd_zs_legoassemble_21"

COARSE_LABEL = "Patched v2 4DGS"
ZS_LABEL = "LiveCrowd-ZS (frozen s=0.55)"
OURS_LABEL = "LiveRefiner (Ours)"
OURS_V2_LABEL = "LiveRefiner v2 (Ours)"
OURS_V21_LABEL = "LiveRefiner v2.1 (Ours)"
OURS_V22_LABEL = "LiveRefiner v2.2 (Ours)"

WAIST_BOX = {
    ("hugging", "camA"): (380, 220, 660, 440),
    ("legoassemble", "camA"): (400, 210, 760, 450),
    ("hugging", "camB"): (320, 200, 560, 430),
    ("legoassemble", "camB"): (170, 100, 720, 430),
}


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


def audit_cache(record, y_rgb_mode="coarse_anchored"):
    cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
    z_coarse = cache["z_coarse"][None]
    y_inpaint = cache["y_inpaint"][None]
    y = build_y_blocks(record["view_type"], z_coarse, y_inpaint, y_rgb_mode=y_rgb_mode)
    info = {
        "pair_id": record["pair_id"],
        "view_type": record["view_type"],
        "y_rgb_mode": y_rgb_mode,
        "ref_file_path": record["ref_file_path"],
        "start_file_path": record["start_file_path"],
        "cache_path": record["cache_path"],
        "y_v2_shape": list(y.shape),
        "ref_is_camA_i0": "/camA/00000" in record["ref_file_path"],
        "ref_is_gt_frame": "/gt/" in record["ref_file_path"],
        "video_vs_gt_allclose": bool(
            torch.allclose(y[0, 4:].float(), cache["z_gt"].float(), atol=1e-3, rtol=1e-3)),
    }
    if info["video_vs_gt_allclose"]:
        raise AssertionError(f"y_rgb leaked GT: {record['pair_id']}")
    if record["view_type"] == "cross_view":
        info["mask_min"] = float(y[0, :4].float().min())
        info["mask_max"] = float(y[0, :4].float().max())
        info["video_matches_z_coarse"] = bool(
            torch.equal(y[0, 4:], cache["z_coarse"]))
        if not info["ref_is_camA_i0"] or record["start_file_path"] is not None:
            raise AssertionError(f"camB leakage guard failed: {record['pair_id']}")
        if info["mask_min"] < 1.0 - 1e-3:
            raise AssertionError(f"camB mask must be all 1.0: {record['pair_id']}")
        if not info["video_matches_z_coarse"]:
            raise AssertionError(f"camB y_rgb must equal z_coarse: {record['pair_id']}")
    else:
        mask_v2 = y[0, :4].float()
        info["mask_frame_means"] = [float(mask_v2[:, i].mean()) for i in range(y.shape[2])]
        info["frame0_kept"] = bool(mask_v2[:, 0].max() < 1e-3)
        info["later_generated"] = bool(mask_v2[:, 1:].min() > 1.0 - 1e-3)
        info["video_f1_zero"] = bool(
            torch.equal(y[0, 4:, 1:], torch.zeros_like(y[0, 4:, 1:])))
        info["video_f1_matches_z_coarse"] = bool(
            torch.equal(y[0, 4:, 1:], cache["z_coarse"][:, 1:]))
        if not info["frame0_kept"] or not info["later_generated"]:
            raise AssertionError(f"same-view mask invariant failed: {record['pair_id']}")
        if y_rgb_mode == "asymmetric":
            if not info["video_f1_zero"]:
                raise AssertionError(f"asymmetric same-view y_rgb f1.. must be zero: {record['pair_id']}")
        elif not info["video_f1_matches_z_coarse"]:
            raise AssertionError(f"same-view y_rgb f1.. must equal z_coarse: {record['pair_id']}")
    return info


def zs_dir(zs_root, cam):
    return zs_root / f"{cam}_s0.55" / "frames"


def frame_paths(record, cam, zs_root, pred_root):
    pair = PAIR_ROOT / record["pair_id"]
    return {
        "coarse": pair / "coarse_rgb",
        "gt": pair / "gt_rgb",
        "mask": Path(record["fg_mask_dir"]),
        "zs": zs_dir(zs_root, cam),
        "ours": pred_root / record["pair_id"] / "pred_rgb",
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


def draw_header(draw, width, title, subtitle, ours_label=OURS_LABEL):
    draw.text((12, 10), title, font=font(24, bold=True), fill=(255, 255, 255))
    draw.text((12, 44), subtitle, font=font(16), fill=(210, 210, 210))
    x = 12
    for label in [COARSE_LABEL, ZS_LABEL, ours_label, "GT (review only)"]:
        draw.text((x, 70), label, font=font(17), fill=(255, 255, 255))
        x += width
    draw.line([(0, 94), (4 * width + 24, 94)], fill=(90, 90, 90), width=2)


def overview_sheet(sequence, cam, paths, out_path, tag="v2", ours_label=OURS_LABEL):
    indices = [0, 5, 10, 15, 20]
    width, height = 416, 240
    canvas = Image.new("RGB", (4 * width + 24, 100 + len(indices) * (height + 26) + 8),
                       (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    title = f"Phase 3 gate {tag} | {sequence} | {cam} | 21-frame clip"
    subtitle = "Four columns, full frame. Cam B GT is displayed for review only and is never read during inference."
    draw_header(draw, width, title, subtitle, ours_label)
    for row, index in enumerate(indices):
        y = 100 + row * (height + 26)
        images = compose_columns(paths, index)
        for col, image in enumerate(images):
            canvas.paste(cell_size(image, width, height), (12 + col * width, y))
        draw.text((12, y + height + 2), f"f{index:03d}", font=font(15), fill=(255, 220, 80))
    canvas.save(out_path, quality=95)


def contact_sheets(sequence, cam, paths, out_dir, tag="v2", ours_label=OURS_LABEL):
    width, height = 320, 185
    per_sheet = 7
    for sheet in range(3):
        indices = list(range(sheet * per_sheet, sheet * per_sheet + per_sheet))
        if indices[-1] >= 21:
            indices = [i for i in indices if i < 21]
        canvas = Image.new("RGB", (4 * width + 24, 100 + len(indices) * (height + 24) + 8),
                           (24, 24, 24))
        draw = ImageDraw.Draw(canvas)
        draw_header(draw, width, f"Phase 3 gate {tag} | {sequence} | {cam} | frames {indices[0]:02d}-{indices[-1]:02d}", "",
                    ours_label)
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


def zoom_sheet(sequence, cam, paths, out_path, tag="v2", ours_label=OURS_LABEL):
    indices = [0, 10, 20]
    width, height = 416, 234
    canvas = Image.new("RGB", (4 * width + 24, 100 + len(indices) * (height + 26) + 8),
                       (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"Phase 3 gate {tag} | {sequence} | {cam} | foreground zoom",
              font=font(24, bold=True), fill=(255, 255, 255))
    draw.text((12, 44), "Crop from the union foreground mask; Cam A columns are still rendered full frame.",
              font=font(16), fill=(210, 210, 210))
    x = 12
    for label in [COARSE_LABEL, ZS_LABEL, ours_label, "GT (review only)"]:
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


def waist_sheet(sequence, cam, paths, out_path, tag="v2", ours_label=OURS_LABEL):
    indices = [5, 10, 15, 20]
    box = WAIST_BOX[(sequence, cam)]
    width, height = 400, 300
    canvas = Image.new("RGB", (4 * width + 24, 100 + len(indices) * (height + 26) + 8),
                       (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"Phase 3 gate {tag} | {sequence} | {cam} | waist zoom (fist-ghost check)",
              font=font(24, bold=True), fill=(255, 255, 255))
    draw.text((12, 44), f"Fixed crop {box}; Cam A fist-ghost inspection region.",
              font=font(16), fill=(210, 210, 210))
    x = 12
    for label in [COARSE_LABEL, ZS_LABEL, ours_label, "GT (review only)"]:
        draw.text((x, 70), label, font=font(17), fill=(255, 255, 255))
        x += width
    draw.line([(0, 94), (4 * width + 24, 94)], fill=(90, 90, 90), width=2)
    for row, index in enumerate(indices):
        y = 100 + row * (height + 26)
        for col, image in enumerate(compose_columns(paths, index)):
            crop = image[box[1]:box[3], box[0]:box[2]]
            canvas.paste(cell_size(crop, width, height), (12 + col * width, y))
        draw.text((12, y + height + 2), f"f{index:03d}", font=font(15), fill=(255, 220, 80))
    canvas.save(out_path, quality=95)


def evaluate(paths):
    frames = sorted(paths["gt"].glob("*.png"))
    metrics = {key: {"psnr": [], "fg_psnr": [], "mean_rgb": []}
               for key in ["coarse", "livecrowd_zs", "ours"]}
    for index in range(len(frames)):
        gt = load_rgb(paths["gt"] / f"{index:05d}.png")
        mask = load_mask(paths["mask"] / f"{index:05d}_union.png")
        for key, directory in [("coarse", paths["coarse"]), ("livecrowd_zs", paths["zs"]),
                               ("ours", paths["ours"])]:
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


def resolve_ours_label(tag):
    if tag.startswith("v2.2"):
        return OURS_V22_LABEL
    if tag.startswith("v2.1"):
        return OURS_V21_LABEL
    if tag.startswith("v2"):
        return OURS_V2_LABEL
    return OURS_LABEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, default=None,
                        help="fallback inference root containing <pair_id>/pred_rgb")
    parser.add_argument("--pred-root-camA", type=Path, default=None)
    parser.add_argument("--pred-root-camB", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path,
                        default=WORK / "outputs/liverefiner/phase3/gate_v2_1")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--strength-camA", type=float, default=1.0)
    parser.add_argument("--strength-camB", type=float, default=0.80)
    parser.add_argument("--tag", default="v2.1")
    parser.add_argument("--y-rgb-mode", default="coarse_anchored",
                        choices=("coarse_anchored", "asymmetric"))
    args = parser.parse_args()
    if args.pred_root is None and (args.pred_root_camA is None or args.pred_root_camB is None):
        raise ValueError("provide --pred-root or both --pred-root-camA/--pred-root-camB")
    pred_roots = {
        "camA": args.pred_root_camA or args.pred_root,
        "camB": args.pred_root_camB or args.pred_root,
    }
    strengths = {"camA": args.strength_camA, "camB": args.strength_camB}
    ours_label = resolve_ours_label(args.tag)
    out = args.output_dir
    if out.resolve() in {
        (WORK / "outputs/liverefiner/phase3/gate").resolve(),
        (WORK / "outputs/liverefiner/phase3/gate_v2").resolve(),
    }:
        raise ValueError(f"refusing to overwrite existing gate directory: {out}")
    cases = resolve_cases()
    out.mkdir(parents=True, exist_ok=True)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_step": payload["step"],
              "tag": args.tag, "y_rgb_mode": args.y_rgb_mode,
              "strength": {cam: strengths[cam] for cam in ("camA", "camB")},
              "denoise_steps": 50, "guidance_scale": 6.0,
              "pred_roots": {cam: str(pred_roots[cam]) for cam in ("camA", "camB")},
              "cases": {}}
    for sequence, case in cases.items():
        for cam in ["camA", "camB"]:
            pair_id = f"test_{sequence}_{cam}"
            record = case["records"][pair_id]
            paths = frame_paths(record, cam, case["zs_root"], pred_roots[cam])
            count = len(sorted(paths["gt"].glob("*.png")))
            for key in ["coarse", "zs", "ours"]:
                found = len(sorted(paths[key].glob("*.png")))
                if found < count:
                    raise ValueError(f"{pair_id}: {key} has {found}/{count} frames")
            audit = audit_cache(record, y_rgb_mode=args.y_rgb_mode)
            metrics = evaluate(paths)
            overview_sheet(sequence, cam, paths, out / f"overview_{sequence}_{cam}.jpg",
                           tag=args.tag, ours_label=ours_label)
            contact_sheets(sequence, cam, paths, out, tag=args.tag, ours_label=ours_label)
            zoom_sheet(sequence, cam, paths, out / f"zoom_{sequence}_{cam}.jpg",
                       tag=args.tag, ours_label=ours_label)
            waist_sheet(sequence, cam, paths, out / f"waist_{sequence}_{cam}.jpg",
                        tag=args.tag, ours_label=ours_label)
            report["cases"][pair_id] = {
                "view_type": record["view_type"],
                "frames": count,
                "strength": strengths[cam],
                "zs_source": str(paths["zs"]),
                "ours_source": str(paths["ours"]),
                "metrics": metrics,
                "leakage_audit": audit,
            }
            print(pair_id, json.dumps({k: {m: round(v[m], 3) for m in ["psnr", "fg_psnr", "mean_rgb"]}
                                       for k, v in metrics.items()}), flush=True)
    (out / "gate_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
