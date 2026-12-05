"""Summarize held-out test frames: FG-PSNR / FG-SSIM / FG-LPIPS / CLIP-I /
Laplacian sharpness ratio, four-column panels and face/garment zooms.

Reads pred/GT/coarse PNGs produced by v4_heldout_eval.py for the V4 and v2
runs, so no model is loaded here. CLIP is the local openai/clip-vit-large-patch14
snapshot; no network access is used.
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

TILE_W, TILE_H = 416, 240
GRAY = 128


def load_frames(directory):
    paths = sorted(Path(directory).glob("*.png"))
    return [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB) for path in paths]


def composite(image, mask):
    return np.where(mask[..., None], image, np.uint8(GRAY))


def sharpness(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    selected = laplacian[mask] if mask.dtype == bool else laplacian[mask > 127]
    return float(np.var(selected))


def clip_embed(model, processor, images, device, batch=16):
    vectors = []
    for start in range(0, len(images), batch):
        inputs = processor(images=images[start:start + batch], return_tensors="pt")
        with torch.no_grad():
            output = model.get_image_features(pixel_values=inputs["pixel_values"].to(device))
        vectors.append(F.normalize(output, dim=-1))
    return torch.cat(vectors, dim=0)


def lpips_batch(loss_fn, images, gt_images, device):
    def tensor(image):
        return torch.from_numpy(image.astype(np.float32) / 127.5 - 1.0
                                ).permute(2, 0, 1)[None].to(device)
    values = []
    with torch.no_grad():
        for image, gt in zip(images, gt_images):
            values.append(float(loss_fn(tensor(image), tensor(gt)).item()))
    return values


def build_panel(cells, tag, out_dir):
    labels = ["Coarse 4DGS", "v2 (s1.0/0.8)", "V4 (s1.0/0.7)", "GT"]
    header = np.zeros((34, TILE_W * len(labels), 3), np.uint8)
    for column, text in enumerate(labels):
        cv2.putText(header, text, (column * TILE_W + 10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    rows = []
    for frame_label, tiles in cells:
        row = np.concatenate([cv2.cvtColor(cv2.resize(tile, (TILE_W, TILE_H),
                                                      interpolation=cv2.INTER_AREA),
                                           cv2.COLOR_RGB2BGR) for tile in tiles], axis=1)
        cv2.putText(row, frame_label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2)
        rows.append(row)
    path = out_dir / f"panel_{tag}.jpg"
    cv2.imwrite(str(path), np.vstack([header] + rows), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def zoom_crops(image, mask, band):
    ys, xs = np.where(mask)
    if not len(xs):
        return image
    pad = 24
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, image.shape[1])
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    height = y1 - y0
    if band == "upper":
        y0, y1 = y0, y0 + int(height * 0.5)
    else:
        y0, y1 = y0 + int(height * 0.4), y1
    return image[max(y0 - pad // 2, 0):y1 + pad // 2, x0:x1]


def build_zoom(rows, tag, out_dir):
    headers = ["Coarse 4DGS", "v2", "V4", "GT"]
    tiles = []
    for frame_label, band_label, images in rows:
        row = np.concatenate([cv2.cvtColor(cv2.resize(image, (TILE_W, TILE_H),
                                                      interpolation=cv2.INTER_CUBIC),
                                           cv2.COLOR_RGB2BGR) for image in images], axis=1)
        cv2.putText(row, f"{frame_label} {band_label}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(row)
    header = np.zeros((34, TILE_W * 4, 3), np.uint8)
    for column, text in enumerate(headers):
        cv2.putText(header, text, (column * TILE_W + 10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    path = out_dir / f"zoom_{tag}.jpg"
    cv2.imwrite(str(path), np.vstack([header] + tiles), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def mean(rows, key):
    return float(np.mean([row[key] for row in rows])) if rows else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-run", type=Path, required=True)
    parser.add_argument("--v2-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    v4 = json.loads((args.v4_run / "run_summary.json").read_text(encoding="utf-8"))
    v2 = json.loads((args.v2_run / "run_summary.json").read_text(encoding="utf-8"))
    v4_pairs = {row["pair_id"]: row for row in v4["pairs"]}
    v2_pairs = {row["pair_id"]: row for row in v2["pairs"]}
    if set(v4_pairs) != set(v2_pairs):
        raise ValueError("pair mismatch between runs")

    import lpips
    loss_fn = lpips.LPIPS(net="alex").to(device).eval()
    from transformers import CLIPModel, CLIPProcessor
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-large-patch14", local_files_only=True).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-large-patch14", local_files_only=True)

    rows = []
    for pair_id, meta in v4_pairs.items():
        v4_dir = args.v4_run / pair_id
        v2_dir = args.v2_run / pair_id
        gt = load_frames(v4_dir / "gt_rgb")
        coarse = load_frames(v4_dir / "coarse_rgb")
        v4_frames = load_frames(v4_dir / "pred_rgb")
        v2_frames = load_frames(v2_dir / "pred_rgb")
        masks = [cv2.imread(str(v4_dir / "masks" / f"{i:05d}.png"),
                            cv2.IMREAD_GRAYSCALE) > 127 for i in range(len(gt))]
        if not (len(gt) == len(coarse) == len(v4_frames) == len(v2_frames)):
            raise AssertionError(f"{pair_id}: frame counts differ")
        methods = {"coarse": coarse, "v2": v2_frames, "v4": v4_frames}
        metrics = {name: {"fg_psnr": [], "fg_ssim": [], "fg_lpips": [], "sharp_ratio": []}
                   for name in methods}
        clip_inputs = {}
        for name, frames in methods.items():
            fg_pred = [composite(frame, mask) for frame, mask in zip(frames, masks)]
            fg_gt = [composite(frame, mask) for frame, mask in zip(gt, masks)]
            clip_inputs[name] = fg_pred
            for index, (frame, mask) in enumerate(zip(frames, masks)):
                metrics[name]["fg_psnr"].append(psnr(frame, gt[index], mask.astype(np.uint8) * 255))
                metrics[name]["fg_ssim"].append(float(structural_similarity(
                    fg_pred[index], fg_gt[index], channel_axis=2, data_range=255)))
                gt_sharp = sharpness(gt[index], mask)
                metrics[name]["sharp_ratio"].append(
                    sharpness(frame, mask) / max(gt_sharp, 1e-6))
            metrics[name]["fg_lpips"] = lpips_batch(loss_fn, fg_pred, fg_gt, device)
        clip_inputs["gt"] = [composite(frame, mask) for frame, mask in zip(gt, masks)]
        embeddings = {name: clip_embed(clip_model, clip_processor, images, device)
                      for name, images in clip_inputs.items()}
        gt_embed = embeddings["gt"].to(device)
        for name in methods:
            cosine = F.cosine_similarity(embeddings[name].to(device), gt_embed, dim=-1)
            metrics[name]["clip_i"] = [float(v) for v in cosine.cpu()]

        row = {"pair_id": pair_id, "view_type": meta["view_type"],
               "sequence": meta.get("sequence"),
               "v4_strength": meta["strength"], "v2_strength": v2_pairs[pair_id]["strength"],
               "frames": len(gt)}
        for name, values in metrics.items():
            for key, series in values.items():
                row[f"{name}_{key}"] = float(np.mean(series))
        rows.append(row)
        print(f"{pair_id} v4_fg={row['v4_fg_psnr']:.2f} v2_fg={row['v2_fg_psnr']:.2f} "
              f"coarse_fg={row['coarse_fg_psnr']:.2f}", flush=True)

        tag = pair_id.split("_cam")[0].removeprefix("v4_").replace("_test", "") + \
            "_" + meta.get("view", "cam")
        cells = []
        zoom_rows = []
        for frame_index in (0, 10, 20):
            cells.append((f"f{frame_index:03d}",
                          [coarse[frame_index], v2_frames[frame_index],
                           v4_frames[frame_index], gt[frame_index]]))
        for frame_index in (0, 10):
            mask = masks[frame_index]
            for band in ("upper", "lower"):
                images = [zoom_crops(frame, mask, band)
                          for frame in (coarse[frame_index], v2_frames[frame_index],
                                        v4_frames[frame_index], gt[frame_index])]
                zoom_rows.append((f"f{frame_index:03d}", band, images))
        row["panel"] = str(build_panel(cells, tag, args.out_dir))
        row["zoom"] = str(build_zoom(zoom_rows, tag, args.out_dir))

    by_view = {}
    for view in ("same_view", "cross_view"):
        selected = [row for row in rows if row["view_type"] == view]
        if not selected:
            continue
        by_view[view] = {key: mean(selected, key) for key in selected[0]
                         if key.endswith(("_fg_psnr", "_fg_ssim", "_fg_lpips",
                                          "_clip_i", "_sharp_ratio"))}
        by_view[view]["n"] = len(selected)
    overall = {key: mean(rows, key) for key in rows[0]
               if key.endswith(("_fg_psnr", "_fg_ssim", "_fg_lpips",
                                "_clip_i", "_sharp_ratio"))}
    summary = {"v4_run": str(args.v4_run), "v2_run": str(args.v2_run),
               "v4_checkpoint": v4["checkpoint_sha256"],
               "v2_checkpoint": v2["checkpoint_sha256"],
               "pairs": rows, "by_view": by_view, "overall": overall}
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["| pair | view | coarse FG-PSNR | v2 FG-PSNR | V4 FG-PSNR | coarse FG-SSIM | v2 FG-SSIM | V4 FG-SSIM | v2 FG-LPIPS | V4 FG-LPIPS | v2 CLIP-I | V4 CLIP-I | v2 sharp/GT | V4 sharp/GT |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['pair_id']} | {row['view_type']} | {row['coarse_fg_psnr']:.2f} | "
            f"{row['v2_fg_psnr']:.2f} | {row['v4_fg_psnr']:.2f} | "
            f"{row['coarse_fg_ssim']:.4f} | {row['v2_fg_ssim']:.4f} | {row['v4_fg_ssim']:.4f} | "
            f"{row['v2_fg_lpips']:.4f} | {row['v4_fg_lpips']:.4f} | "
            f"{row['v2_clip_i']:.4f} | {row['v4_clip_i']:.4f} | "
            f"{row['v2_sharp_ratio']:.3f} | {row['v4_sharp_ratio']:.3f} |")
    for view, stats in by_view.items():
        lines.append(
            f"| **{view} mean (n={stats['n']})** | {view} | "
            f"{stats['coarse_fg_psnr']:.2f} | {stats['v2_fg_psnr']:.2f} | "
            f"{stats['v4_fg_psnr']:.2f} | {stats['coarse_fg_ssim']:.4f} | "
            f"{stats['v2_fg_ssim']:.4f} | {stats['v4_fg_ssim']:.4f} | "
            f"{stats['v2_fg_lpips']:.4f} | {stats['v4_fg_lpips']:.4f} | "
            f"{stats['v2_clip_i']:.4f} | {stats['v4_clip_i']:.4f} | "
            f"{stats['v2_sharp_ratio']:.3f} | {stats['v4_sharp_ratio']:.3f} |")
    lines.append(f"| **overall mean** | all | {overall['coarse_fg_psnr']:.2f} | "
                 f"{overall['v2_fg_psnr']:.2f} | {overall['v4_fg_psnr']:.2f} | "
                 f"{overall['coarse_fg_ssim']:.4f} | {overall['v2_fg_ssim']:.4f} | "
                 f"{overall['v4_fg_ssim']:.4f} | {overall['v2_fg_lpips']:.4f} | "
                 f"{overall['v4_fg_lpips']:.4f} | {overall['v2_clip_i']:.4f} | "
                 f"{overall['v4_clip_i']:.4f} | {overall['v2_sharp_ratio']:.3f} | "
                 f"{overall['v4_sharp_ratio']:.3f} |")
    (args.out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
