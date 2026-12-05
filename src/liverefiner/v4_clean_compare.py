"""Four-way same-contract comparison: Coarse 4DGS | Frozen V4 | Clean V4 | GT.

Reads two v4_heldout_eval.py run directories that used the same cache manifest,
so no model is loaded here. Reports FG-PSNR / FG-SSIM / FG-LPIPS / CLIP-I /
foreground Laplacian sharpness ratio (pred/GT) / background deviation from the
gray-128 plate, plus four-column panels and face / lower-body / silhouette-edge
zooms. CLIP is the local openai/clip-vit-large-patch14 snapshot; no network.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.infer import psnr
from liverefiner.summarize_heldout_eval import (clip_embed, composite, load_frames,
                                                lpips_batch, sharpness)

TILE_W, TILE_H = 416, 240
GRAY = 128
METHODS = ("coarse", "frozen", "clean")
LABELS = {"coarse": "Coarse 4DGS", "frozen": "Frozen V4 (666)", "clean": "Clean V4 (542)"}


def label_row(row, text):
    cv2.putText(row, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return row


def build_panel(cells, tag, out_dir):
    header = np.zeros((34, TILE_W * 4, 3), np.uint8)
    for column, name in enumerate(METHODS + ("gt",)):
        text = LABELS.get(name, "GT")
        cv2.putText(header, text, (column * TILE_W + 10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    rows = [header]
    for frame_label, tiles in cells:
        row = np.concatenate([cv2.cvtColor(cv2.resize(tile, (TILE_W, TILE_H),
                                                      interpolation=cv2.INTER_AREA),
                                           cv2.COLOR_RGB2BGR) for tile in tiles], axis=1)
        rows.append(label_row(row, frame_label))
    path = out_dir / f"panel_{tag}.jpg"
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def band_crop(image, mask, band):
    ys, xs = np.where(mask)
    if not len(xs):
        return image
    pad = 24
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, image.shape[1])
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    height = y1 - y0
    if band == "face":
        y0, y1 = y0, y0 + int(height * 0.5)
    else:
        y0, y1 = y0 + int(height * 0.4), y1
    return image[max(y0 - pad // 2, 0):y1 + pad // 2, x0:x1]


def edge_crop(image, mask, side, window=96):
    """Square window centred on the left or right silhouette extreme."""
    ys, xs = np.where(mask)
    if not len(xs):
        return image
    column = int(xs.min()) if side == "left" else int(xs.max())
    rows = ys[xs == column]
    centre_y = int(rows.mean())
    half = window // 2
    y0 = min(max(centre_y - half, 0), max(image.shape[0] - window, 0))
    x0 = min(max(column - half, 0), max(image.shape[1] - window, 0))
    return image[y0:y0 + window, x0:x0 + window]


def build_zoom(rows, tag, out_dir):
    header = np.zeros((34, TILE_W * 4, 3), np.uint8)
    for column, name in enumerate(METHODS + ("gt",)):
        text = LABELS.get(name, "GT")
        cv2.putText(header, text, (column * TILE_W + 10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    tiles = [header]
    for frame_label, band_label, images in rows:
        row = np.concatenate([cv2.cvtColor(cv2.resize(image, (TILE_W, TILE_H),
                                                      interpolation=cv2.INTER_CUBIC),
                                           cv2.COLOR_RGB2BGR) for image in images], axis=1)
        tiles.append(label_row(row, f"{frame_label} {band_label}"))
    path = out_dir / f"zoom_{tag}.jpg"
    cv2.imwrite(str(path), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def mean(rows, key):
    return float(np.mean([row[key] for row in rows])) if rows else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-run", type=Path, required=True)
    parser.add_argument("--clean-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    frozen = json.loads((args.frozen_run / "run_summary.json").read_text(encoding="utf-8"))
    clean = json.loads((args.clean_run / "run_summary.json").read_text(encoding="utf-8"))
    frozen_pairs = {row["pair_id"]: row for row in frozen["pairs"]}
    clean_pairs = {row["pair_id"]: row for row in clean["pairs"]}
    if set(frozen_pairs) != set(clean_pairs):
        raise ValueError("pair mismatch between the frozen and clean runs")
    for pair_id, row in frozen_pairs.items():
        if row["strength"] != clean_pairs[pair_id]["strength"]:
            raise ValueError(f"{pair_id}: strength differs between runs")

    import lpips
    loss_fn = lpips.LPIPS(net="alex").to(device).eval()
    from transformers import CLIPModel, CLIPProcessor
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-large-patch14", local_files_only=True).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-large-patch14", local_files_only=True)

    rows = []
    for pair_id, meta in frozen_pairs.items():
        frozen_dir = args.frozen_run / pair_id
        clean_dir = args.clean_run / pair_id
        gt = load_frames(frozen_dir / "gt_rgb")
        coarse = load_frames(frozen_dir / "coarse_rgb")
        frozen_frames = load_frames(frozen_dir / "pred_rgb")
        clean_frames = load_frames(clean_dir / "pred_rgb")
        masks = [cv2.imread(str(frozen_dir / "masks" / f"{i:05d}.png"),
                            cv2.IMREAD_GRAYSCALE) > 127 for i in range(len(gt))]
        if not (len(gt) == len(coarse) == len(frozen_frames) == len(clean_frames)):
            raise AssertionError(f"{pair_id}: frame counts differ")
        methods = {"coarse": coarse, "frozen": frozen_frames, "clean": clean_frames}
        metrics = {name: {"fg_psnr": [], "fg_ssim": [], "fg_lpips": [],
                          "sharp_ratio": [], "bg_frac_dev_gt12": [],
                          "bg_mean_abs_dev": []} for name in methods}
        clip_inputs = {}
        for name, frames in methods.items():
            fg_pred = [composite(frame, mask) for frame, mask in zip(frames, masks)]
            fg_gt = [composite(frame, mask) for frame, mask in zip(gt, masks)]
            clip_inputs[name] = fg_pred
            for index, (frame, mask) in enumerate(zip(frames, masks)):
                metrics[name]["fg_psnr"].append(
                    psnr(frame, gt[index], mask.astype(np.uint8) * 255))
                metrics[name]["fg_ssim"].append(float(structural_similarity(
                    fg_pred[index], fg_gt[index], channel_axis=2, data_range=255)))
                metrics[name]["sharp_ratio"].append(
                    sharpness(frame, mask) / max(sharpness(gt[index], mask), 1e-6))
                deviation = np.abs(frame.astype(np.int16) - GRAY).max(axis=2)
                if (~mask).any():
                    metrics[name]["bg_mean_abs_dev"].append(
                        float(deviation[~mask].mean()))
                    metrics[name]["bg_frac_dev_gt12"].append(
                        float((deviation[~mask] > 12).mean()))
            metrics[name]["fg_lpips"] = lpips_batch(loss_fn, fg_pred, fg_gt, device)
        clip_inputs["gt"] = [composite(frame, mask) for frame, mask in zip(gt, masks)]
        embeddings = {name: clip_embed(clip_model, clip_processor, images, device)
                      for name, images in clip_inputs.items()}
        gt_embed = embeddings["gt"].to(device)
        for name in methods:
            cosine = F.cosine_similarity(embeddings[name].to(device), gt_embed, dim=-1)
            metrics[name]["clip_i"] = [float(v) for v in cosine.cpu()]

        row = {"pair_id": pair_id, "view_type": meta["view_type"],
               "sequence": meta.get("sequence"), "view": meta.get("view"),
               "strength": meta["strength"], "frames": len(gt)}
        for name, values in metrics.items():
            for key, series in values.items():
                row[f"{name}_{key}"] = float(np.mean(series))
        rows.append(row)
        print(f"{pair_id} coarse={row['coarse_fg_psnr']:.2f} "
              f"frozen={row['frozen_fg_psnr']:.2f} clean={row['clean_fg_psnr']:.2f}",
              flush=True)

        tag = pair_id.split("_cam")[0].removeprefix("v4_").replace("_test", "") + \
            "_" + (meta.get("view") or "cam")
        cells = []
        for frame_index in (0, 10, 20):
            cells.append((f"f{frame_index:03d}", [coarse[frame_index],
                                                  frozen_frames[frame_index],
                                                  clean_frames[frame_index],
                                                  gt[frame_index]]))
        zoom_rows = []
        for frame_index in (0, 10):
            mask = masks[frame_index]
            for band in ("face", "lower"):
                images = [band_crop(frame, mask, band) for frame in
                          (coarse[frame_index], frozen_frames[frame_index],
                           clean_frames[frame_index], gt[frame_index])]
                zoom_rows.append((f"f{frame_index:03d}", band, images))
            for side in ("left", "right"):
                images = [edge_crop(frame, mask, side) for frame in
                          (coarse[frame_index], frozen_frames[frame_index],
                           clean_frames[frame_index], gt[frame_index])]
                zoom_rows.append((f"f{frame_index:03d}", f"edge-{side}", images))
        row["panel"] = str(build_panel(cells, tag, args.out_dir))
        row["zoom"] = str(build_zoom(zoom_rows, tag, args.out_dir))

    keys = [f"{name}_{metric}" for name in METHODS for metric in
            ("fg_psnr", "fg_ssim", "fg_lpips", "clip_i", "sharp_ratio",
             "bg_frac_dev_gt12", "bg_mean_abs_dev")]
    by_view = {}
    for view in ("same_view", "cross_view"):
        selected = [row for row in rows if row["view_type"] == view]
        if not selected:
            continue
        by_view[view] = {key: mean(selected, key) for key in keys}
        by_view[view]["n"] = len(selected)
    overall = {key: mean(rows, key) for key in keys}
    summary = {
        "frozen_run": str(args.frozen_run), "clean_run": str(args.clean_run),
        "frozen_checkpoint_sha256": frozen["checkpoint_sha256"],
        "clean_checkpoint_sha256": clean["checkpoint_sha256"],
        "cache_manifest": frozen["cache_manifest"],
        "cache_manifest_sha256": frozen["cache_manifest_sha256"],
        "contract": {"strength_same": frozen["strength_same"],
                     "strength_cross": frozen["strength_cross"],
                     "steps": frozen["steps"],
                     "guidance_scale": frozen["guidance_scale"],
                     "seed_base": frozen["seed_base"],
                     "y_rgb_mode": frozen["y_rgb_mode"],
                     "zero_conv_inputs": frozen["zero_conv_inputs"]},
        "pairs": rows, "by_view": by_view, "overall": overall,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2),
                                               encoding="utf-8")

    header = ("| pair | view | s | " + " | ".join(
        f"{LABELS[name].split(' (')[0]} {metric}" for name in METHODS for metric in
        ("FG-PSNR", "FG-SSIM", "FG-LPIPS", "CLIP-I", "sharp", "bg>12"))
             + " |")
    lines = [header, "|---|---|---:|" + "---:|" * (len(METHODS) * 6)]
    for row in rows:
        cells = []
        for name in METHODS:
            cells += [f"{row[f'{name}_fg_psnr']:.2f}",
                      f"{row[f'{name}_fg_ssim']:.4f}",
                      f"{row[f'{name}_fg_lpips']:.4f}",
                      f"{row[f'{name}_clip_i']:.4f}",
                      f"{row[f'{name}_sharp_ratio']:.3f}",
                      f"{row[f'{name}_bg_frac_dev_gt12']:.4f}"]
        lines.append(f"| {row['pair_id']} | {row['view_type']} | {row['strength']} | "
                     + " | ".join(cells) + " |")
    for view, stats in by_view.items():
        cells = []
        for name in METHODS:
            cells += [f"{stats[f'{name}_fg_psnr']:.2f}",
                      f"{stats[f'{name}_fg_ssim']:.4f}",
                      f"{stats[f'{name}_fg_lpips']:.4f}",
                      f"{stats[f'{name}_clip_i']:.4f}",
                      f"{stats[f'{name}_sharp_ratio']:.3f}",
                      f"{stats[f'{name}_bg_frac_dev_gt12']:.4f}"]
        lines.append(f"| **{view} mean (n={stats['n']})** | {view} | - | "
                     + " | ".join(cells) + " |")
    cells = []
    for name in METHODS:
        cells += [f"{overall[f'{name}_fg_psnr']:.2f}",
                  f"{overall[f'{name}_fg_ssim']:.4f}",
                  f"{overall[f'{name}_fg_lpips']:.4f}",
                  f"{overall[f'{name}_clip_i']:.4f}",
                  f"{overall[f'{name}_sharp_ratio']:.3f}",
                  f"{overall[f'{name}_bg_frac_dev_gt12']:.4f}"]
    lines.append("| **overall mean** | all | - | " + " | ".join(cells) + " |")
    (args.out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
