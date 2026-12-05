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
from liverefiner.contracts import build_y_blocks, lowpass_video

PAIR_ROOT = WORK / "outputs/liverefiner/test_eval/pairs"
ZS_HUGGING = WORK / "outputs/01_hugging_clip0/runs/run_wan_md_81_20261128"
ZS_LEGO = WORK / "outputs/liverefiner/baselines/livecrowd_zs_legoassemble_21"

V1_ROOT = WORK / "outputs/liverefiner/phase2/eval_step1000_cfg6/test"
V2_ROOT = WORK / "outputs/liverefiner/v2_coarse_anchored/eval_step1000_s080/test"

WAIST_BOX = {
    ("hugging", "camA"): (380, 220, 660, 440),
    ("legoassemble", "camA"): (400, 210, 760, 450),
    ("hugging", "camB"): (320, 200, 560, 430),
    ("legoassemble", "camB"): (170, 100, 720, 430),
}

LABELS = ["Patched v2 4DGS", "LiveRefiner v1 (CamA ref)", "LiveRefiner v2 (CamB ref)",
          "LiveRefiner v3 (Ours, s=1.0)", "GT (review only)"]
METRIC_KEYS = ["coarse", "v1", "v2", "ours"]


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


def fg_color_drift(pred, target, mask):
    return float(np.abs(pred.astype(np.float64)[mask].mean(axis=0)
                        - target.astype(np.float64)[mask].mean(axis=0)).mean())


def fg_sharpness(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian[mask].std())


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


def audit_cache(record, y_rgb_mode="v3_lowpass"):
    cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
    z_coarse = cache["z_coarse"][None]
    y_inpaint = cache["y_inpaint"][None]
    y = build_y_blocks(record["view_type"], z_coarse, y_inpaint, y_rgb_mode=y_rgb_mode)
    video = y[0, 4:].float()
    info = {
        "pair_id": record["pair_id"],
        "view_type": record["view_type"],
        "y_rgb_mode": y_rgb_mode,
        "ref_file_path": record["ref_file_path"],
        "start_file_path": record["start_file_path"],
        "cache_path": record["cache_path"],
        "y_shape": list(y.shape),
        "ref_is_camA_i0": "/camA/00000" in record["ref_file_path"],
        "ref_is_gt_frame": "/gt/" in record["ref_file_path"],
        "video_vs_gt_allclose": bool(
            torch.allclose(video, cache["z_gt"].float(), atol=1e-3, rtol=1e-3)),
    }
    if info["video_vs_gt_allclose"]:
        raise AssertionError(f"y_rgb leaked GT: {record['pair_id']}")
    if record["view_type"] == "cross_view":
        expected = lowpass_video(z_coarse)[0].float()
        info["mask_min"] = float(y[0, :4].float().min())
        info["video_matches_lowpass_z_coarse"] = bool(
            torch.allclose(video, expected, atol=1e-3, rtol=1e-3))
        info["video_matches_raw_z_coarse"] = bool(
            torch.allclose(video, z_coarse[0].float(), atol=1e-3, rtol=1e-3))
        info["lowpass_max_abs_diff"] = float((expected - z_coarse[0].float()).abs().max())
        if not info["ref_is_camA_i0"] or record["start_file_path"] is not None:
            raise AssertionError(f"camB leakage guard failed: {record['pair_id']}")
        if info["mask_min"] < 1.0 - 1e-3:
            raise AssertionError(f"camB mask must be all 1.0: {record['pair_id']}")
        if not info["video_matches_lowpass_z_coarse"]:
            raise AssertionError(f"camB y_rgb must equal lowpass(z_coarse): {record['pair_id']}")
        if info["video_matches_raw_z_coarse"]:
            raise AssertionError(f"camB y_rgb still carries raw z_coarse: {record['pair_id']}")
    else:
        mask_v3 = y[0, :4].float()
        info["mask_frame_means"] = [float(mask_v3[:, i].mean()) for i in range(y.shape[2])]
        info["frame0_kept"] = bool(mask_v3[:, 0].max() < 1e-3)
        info["later_generated"] = bool(mask_v3[:, 1:].min() > 1.0 - 1e-3)
        info["video_f1_zero"] = bool(
            torch.equal(video[:, 1:], torch.zeros_like(video[:, 1:])))
        info["frame0_matches_kept_i0"] = bool(torch.allclose(
            video[:, :1], y_inpaint[0, -48:][:, :1].float(), atol=1e-3, rtol=1e-3))
        if not info["frame0_kept"] or not info["later_generated"]:
            raise AssertionError(f"same-view mask invariant failed: {record['pair_id']}")
        if not info["video_f1_zero"]:
            raise AssertionError(f"same-view y_rgb f1.. must be zero: {record['pair_id']}")
        if not info["frame0_matches_kept_i0"]:
            raise AssertionError(f"same-view y_rgb f0 must equal kept I0: {record['pair_id']}")
    return info


def frame_paths(record, cam, zs_root, ours_root):
    pair = PAIR_ROOT / record["pair_id"]
    return {
        "coarse": pair / "coarse_rgb",
        "gt": pair / "gt_rgb",
        "mask": Path(record["fg_mask_dir"]),
        "v1": V1_ROOT / record["pair_id"] / "pred_rgb",
        "v2": V2_ROOT / record["pair_id"] / "pred_rgb",
        "ours": ours_root / record["pair_id"] / "pred_rgb",
    }


def compose_columns(paths, index):
    return [
        load_rgb(paths["coarse"] / f"{index:05d}.png"),
        load_rgb(paths["v1"] / f"{index:05d}.png"),
        load_rgb(paths["v2"] / f"{index:05d}.png"),
        load_rgb(paths["ours"] / f"{index:05d}.png"),
        load_rgb(paths["gt"] / f"{index:05d}.png"),
    ]


def cell_size(image, width, height):
    return Image.fromarray(image).resize((width, height), Image.Resampling.LANCZOS)


def draw_header(draw, width, title, subtitle):
    draw.text((12, 10), title, font=font(24, bold=True), fill=(255, 255, 255))
    draw.text((12, 44), subtitle, font=font(15), fill=(210, 210, 210))
    x = 12
    for label in LABELS:
        draw.text((x, 70), label, font=font(16), fill=(255, 255, 255))
        x += width
    draw.line([(0, 94), (5 * width + 24, 94)], fill=(90, 90, 90), width=2)


def sheet(sequence, cam, paths, out_path, *, title_tail, subtitle, indices,
          width, height, crop_fn=None):
    canvas = Image.new("RGB", (5 * width + 24, 100 + len(indices) * (height + 26) + 8),
                       (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw_header(draw, width, f"Phase 3 gate v3 | {sequence} | {cam} | {title_tail}", subtitle)
    for row, index in enumerate(indices):
        y = 100 + row * (height + 26)
        images = compose_columns(paths, index)
        box = crop_fn(index) if crop_fn else None
        for col, image in enumerate(images):
            if box:
                image = image[box[1]:box[3], box[0]:box[2]]
            canvas.paste(cell_size(image, width, height), (12 + col * width, y))
        draw.text((12, y + height + 2), f"f{index:03d}", font=font(15), fill=(255, 220, 80))
    canvas.save(out_path, quality=95)


def contact_sheets(sequence, cam, paths, out_dir):
    width, height = 256, 148
    per_sheet = 7
    for sheet_index in range(3):
        indices = [i for i in range(sheet_index * per_sheet, sheet_index * per_sheet + per_sheet)
                   if i < 21]
        sheet(sequence, cam, paths, out_dir / f"sheet_{sequence}_{cam}_f{indices[0]:02d}_{indices[-1]:02d}.jpg",
              title_tail=f"frames {indices[0]:02d}-{indices[-1]:02d}", subtitle="",
              indices=indices, width=width, height=height)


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


def evaluate(paths):
    frames = sorted(paths["gt"].glob("*.png"))
    metrics = {key: {"psnr": [], "fg_psnr": [], "mean_rgb": [], "color_drift": [],
                     "fg_sharpness": []} for key in METRIC_KEYS}
    for index in range(len(frames)):
        gt = load_rgb(paths["gt"] / f"{index:05d}.png")
        mask = load_mask(paths["mask"] / f"{index:05d}_union.png")
        gt_sharp = fg_sharpness(gt, mask)
        for key in METRIC_KEYS:
            image = load_rgb(paths[key] / f"{index:05d}.png")
            metrics[key]["psnr"].append(psnr(image, gt))
            metrics[key]["fg_psnr"].append(psnr(image, gt, mask))
            metrics[key]["mean_rgb"].append(float(image.mean()))
            metrics[key]["color_drift"].append(fg_color_drift(image, gt, mask))
            metrics[key]["fg_sharpness"].append(fg_sharpness(image, mask) / max(gt_sharp, 1e-9))
    summary = {}
    for key, values in metrics.items():
        summary[key] = {
            "psnr": float(np.mean(values["psnr"])),
            "fg_psnr": float(np.mean(values["fg_psnr"])),
            "mean_rgb": float(np.mean(values["mean_rgb"])),
            "fg_color_drift": float(np.mean(values["color_drift"])),
            "fg_sharpness_ratio_vs_gt": float(np.mean(values["fg_sharpness"])),
            "per_frame_psnr": [round(v, 3) for v in values["psnr"]],
            "per_frame_fg_psnr": [round(v, 3) for v in values["fg_psnr"]],
        }
    return summary


def hard_checks(report):
    hugging_a = report["cases"]["test_hugging_camA"]["metrics"]
    checks = {
        "camA_hugging_fg_psnr": {
            "value": hugging_a["ours"]["fg_psnr"], "threshold": 25.0,
            "pass": hugging_a["ours"]["fg_psnr"] >= 25.0},
        "camA_hugging_vs_v1_fg_psnr": {
            "v3": hugging_a["ours"]["fg_psnr"], "v1": hugging_a["v1"]["fg_psnr"],
            "pass": hugging_a["ours"]["fg_psnr"] >= hugging_a["v1"]["fg_psnr"] - 1e-6},
    }
    for pair_id in ("test_hugging_camB", "test_legoassemble_camB"):
        metrics = report["cases"][pair_id]["metrics"]
        checks[f"{pair_id}_color_drift_vs_gt"] = {
            "v3": metrics["ours"]["fg_color_drift"], "v1": metrics["v1"]["fg_color_drift"],
            "coarse": metrics["coarse"]["fg_color_drift"],
            "v3_locked_vs_v1": bool(metrics["ours"]["fg_color_drift"] <= metrics["v1"]["fg_color_drift"] + 1.0),
            "v3_locked_vs_coarse": bool(metrics["ours"]["fg_color_drift"] <= metrics["coarse"]["fg_color_drift"] + 1.0)}
        checks[f"{pair_id}_sharpness_vs_coarse"] = {
            "v3": metrics["ours"]["fg_sharpness_ratio_vs_gt"],
            "coarse": metrics["coarse"]["fg_sharpness_ratio_vs_gt"],
            "gt": 1.0,
            "sharper_than_coarse": bool(metrics["ours"]["fg_sharpness_ratio_vs_gt"]
                                        > metrics["coarse"]["fg_sharpness_ratio_vs_gt"])}
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, required=True,
                        help="inference root with <pair_id>/pred_rgb (all views, s=1.0)")
    parser.add_argument("--output-dir", type=Path,
                        default=WORK / "outputs/liverefiner/phase3/gate_v3")
    parser.add_argument("--y-rgb-mode", default="v3_lowpass", choices=("v3_lowpass",))
    args = parser.parse_args()
    out = args.output_dir
    frozen = {(WORK / f"outputs/liverefiner/phase3/{name}").resolve()
              for name in ("gate", "gate_v2", "gate_v2_1", "gate_v2_2")}
    if out.resolve() in frozen:
        raise ValueError(f"refusing to overwrite existing gate directory: {out}")
    cases = resolve_cases()
    out.mkdir(parents=True, exist_ok=True)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    report = {"checkpoint": str(args.checkpoint), "checkpoint_step": payload["step"],
              "tag": "v3", "y_rgb_mode": args.y_rgb_mode,
              "strength": {"camA": 1.0, "camB": 1.0},
              "denoise_steps": 50, "guidance_scale": 6.0,
              "pred_root": str(args.pred_root), "cases": {}}
    for sequence, case in cases.items():
        for cam in ["camA", "camB"]:
            pair_id = f"test_{sequence}_{cam}"
            record = case["records"][pair_id]
            paths = frame_paths(record, cam, case["zs_root"], args.pred_root)
            count = len(sorted(paths["gt"].glob("*.png")))
            for key in ("coarse", "v1", "v2", "ours"):
                found = len(sorted(paths[key].glob("*.png")))
                if found < count:
                    raise ValueError(f"{pair_id}: {key} has {found}/{count} frames")
            audit = audit_cache(record, y_rgb_mode=args.y_rgb_mode)
            metrics = evaluate(paths)
            sheet(sequence, cam, paths, out / f"overview_{sequence}_{cam}.jpg",
                  title_tail="21-frame clip", subtitle=(
                      "Five columns. Camera B GT is shown for review only and is never read "
                      "during inference."), indices=[0, 5, 10, 15, 20], width=336, height=194)
            contact_sheets(sequence, cam, paths, out)
            sheet(sequence, cam, paths, out / f"zoom_{sequence}_{cam}.jpg",
                  title_tail="foreground zoom",
                  subtitle="Crop from the union foreground mask.",
                  indices=[0, 10, 20], width=336, height=189,
                  crop_fn=lambda index: zoom_box(
                      load_mask(paths["mask"] / f"{index:05d}_union.png")))
            box = WAIST_BOX[(sequence, cam)]
            sheet(sequence, cam, paths, out / f"waist_{sequence}_{cam}.jpg",
                  title_tail="waist zoom (fist-ghost check)",
                  subtitle=f"Fixed crop {box}.",
                  indices=[5, 10, 15, 20], width=320, height=240,
                  crop_fn=lambda index, box=box: box)
            report["cases"][pair_id] = {
                "view_type": record["view_type"],
                "frames": count,
                "z_mask_video_sources": {"v1": str(paths["v1"]), "v2": str(paths["v2"]),
                                         "ours": str(paths["ours"])},
                "metrics": metrics,
                "leakage_audit": audit,
            }
            print(pair_id, json.dumps({k: {m: round(v[m], 3) for m in
                                           ["psnr", "fg_psnr", "fg_color_drift",
                                            "fg_sharpness_ratio_vs_gt"]}
                                       for k, v in metrics.items()}), flush=True)
    report["hard_checks"] = hard_checks(report)
    (out / "gate_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["hard_checks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
