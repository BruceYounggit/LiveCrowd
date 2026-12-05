import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.infer import psnr
from liverefiner.model import LiveRefinerWan, load_transformer_class

CHECKPOINT = Path("/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control")
CONFIG = WORK / "configs/wan22_fun5b_control.yaml"


def decode_video(vae, latent, device):
    with torch.no_grad():
        decoded = vae.decode(latent.float()).sample.float().clamp(-1, 1)
    frames = []
    for frame in range(decoded.shape[2]):
        rgb = ((decoded[0, :, frame].permute(1, 2, 0) + 1.0) * 0.5).cpu()
        frames.append((rgb.clamp(0, 1).numpy() * 255).round().astype(np.uint8))
    del decoded
    torch.cuda.empty_cache()
    return frames


def fg_masks_from_gt(gt_frames):
    return [(np.abs(frame.astype(np.int16) - 128).max(axis=2) > 10) for frame in gt_frames]


def label_row(row, text):
    cv2.putText(row, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return row


def save_panels(out_dir, coarse, pred, gt, masks, prefix):
    indices = [0, len(pred) // 2, len(pred) - 1]
    rows = []
    for index in indices:
        tiles = [coarse[index], pred[index], gt[index]]
        tiles = [cv2.resize(tile, (416, 240), interpolation=cv2.INTER_AREA) for tile in tiles]
        row = np.concatenate([cv2.cvtColor(t, cv2.COLOR_RGB2BGR) for t in tiles], axis=1)
        rows.append(label_row(row, f"f{index:03d} | Coarse | LiveRefiner | GT"))
    cv2.imwrite(str(out_dir / f"{prefix}_panel.jpg"), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    zoom_rows = []
    for index in indices:
        mask = masks[index]
        ys, xs = np.where(mask)
        if not len(xs):
            continue
        pad = 48
        x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, mask.shape[1])
        y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, mask.shape[0])
        tiles = [coarse[index][y0:y1, x0:x1], pred[index][y0:y1, x0:x1], gt[index][y0:y1, x0:x1]]
        tiles = [cv2.resize(t, (416, 240), interpolation=cv2.INTER_CUBIC) for t in tiles]
        row = np.concatenate([cv2.cvtColor(t, cv2.COLOR_RGB2BGR) for t in tiles], axis=1)
        zoom_rows.append(label_row(row, f"f{index:03d} zoom | Coarse | LiveRefiner | GT"))
    if zoom_rows:
        cv2.imwrite(str(out_dir / f"{prefix}_zoom_panel.jpg"), np.vstack(zoom_rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--strength-same", type=float, default=1.0)
    parser.add_argument("--strength-cross", type=float, default=1.0)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--y-rgb-mode", default="coarse_anchored",
                        choices=("coarse_anchored", "asymmetric", "v3_lowpass"))
    parser.add_argument("--zero-conv-inputs", default="normal_inst",
                        choices=("normal_inst", "coarse_normal_inst"))
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.cache_manifest.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if args.max_pairs:
        records = records[:args.max_pairs]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    load_transformer_class()
    model = LiveRefinerWan(device=args.device, y_rgb_mode=args.y_rgb_mode,
                           zero_conv_inputs=args.zero_conv_inputs)
    payload = model.load_checkpoint(args.checkpoint)
    model.eval()
    latents = []
    for index, record in enumerate(records):
        cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
        tensors = {key: cache[key][None].to(device) for key in (
            "z_coarse", "z_depth", "z_normal", "z_inst", "z_ref_i0",
            "y_inpaint", "prompt_embeds", "negative_prompt_embeds")}
        prompt_lengths = cache["prompt_lengths"].to(device)
        negative_prompt_lengths = cache["negative_prompt_lengths"].to(device)
        strength = args.strength_same if record["view_type"] == "same_view" else args.strength_cross
        generator = torch.Generator(device=device).manual_seed(20261130 + index)
        with torch.no_grad():
            latent = model.infer(
                tensors["z_coarse"], tensors["z_depth"], tensors["z_normal"],
                tensors["z_inst"], tensors["z_ref_i0"], tensors["y_inpaint"],
                tensors["prompt_embeds"], view_type=record["view_type"],
                prompt_lengths=prompt_lengths, steps=args.steps,
                generator=generator, strength=strength,
                negative_prompt_embeds=tensors["negative_prompt_embeds"],
                negative_prompt_lengths=negative_prompt_lengths,
                guidance_scale=args.guidance_scale)
        latents.append((record, strength, latent[0].to(torch.bfloat16).cpu(),
                        cache["z_gt"].unsqueeze(0).to(torch.bfloat16),
                        cache["z_coarse"].unsqueeze(0).to(torch.bfloat16)))
        del cache, tensors
        print("infer", index + 1, "/", len(records), record["pair_id"], flush=True)
    del model
    torch.cuda.empty_cache()

    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    reports = []
    for index, (record, strength, pred_latent, gt_latent, coarse_latent) in enumerate(latents):
        pair_dir = args.output_dir / record["pair_id"]
        pair_dir.mkdir(parents=True, exist_ok=True)
        pred = decode_video(vae, pred_latent[None].to(device), device)
        gt = decode_video(vae, gt_latent.to(device), device)
        coarse = decode_video(vae, coarse_latent.to(device), device)
        masks = fg_masks_from_gt(gt)
        pred_psnrs, coarse_psnrs, pred_fg, coarse_fg, bg_dev, bg_bad = [], [], [], [], [], []
        for frame in range(len(pred)):
            mask = masks[frame]
            pred_psnrs.append(psnr(pred[frame], gt[frame]))
            coarse_psnrs.append(psnr(coarse[frame], gt[frame]))
            pred_fg.append(psnr(pred[frame], gt[frame], mask.astype(np.uint8) * 255))
            coarse_fg.append(psnr(coarse[frame], gt[frame], mask.astype(np.uint8) * 255))
            deviation = np.abs(pred[frame].astype(np.int16) - 128).max(axis=2)
            if (~mask).any():
                bg_dev.append(float(deviation[~mask].mean()))
                bg_bad.append(float((deviation[~mask] > 12).mean()))
        for frame in (0, 10, 20):
            cv2.imwrite(str(pair_dir / f"pred_{frame:05d}.png"),
                        cv2.cvtColor(pred[frame], cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(pair_dir / f"gt_{frame:05d}.png"),
                        cv2.cvtColor(gt[frame], cv2.COLOR_RGB2BGR))
        save_panels(pair_dir, coarse, pred, gt, masks, record["pair_id"].split("_cam")[-1].split("_")[0])
        torch.save(pred_latent, pair_dir / "pred_latent.pt")
        report = {
            "pair_id": record["pair_id"], "view_type": record["view_type"],
            "split": record.get("split"), "dataset": record.get("dataset"),
            "checkpoint_step": payload["step"], "steps": args.steps,
            "guidance_scale": args.guidance_scale, "strength": strength,
            "y_rgb_mode": args.y_rgb_mode, "zero_conv_inputs": args.zero_conv_inputs,
            "pred_psnr": float(np.mean(pred_psnrs)),
            "coarse_psnr": float(np.mean(coarse_psnrs)),
            "pred_fg_psnr": float(np.mean(pred_fg)),
            "coarse_fg_psnr": float(np.mean(coarse_fg)),
            "fg_ratio": float(np.mean([m.mean() for m in masks])),
            "pred_bg_mean_abs_dev_from_128": float(np.mean(bg_dev)),
            "pred_bg_frac_dev_gt12": float(np.mean(bg_bad)),
            "panel": str(pair_dir / f"{record['pair_id'].split('_cam')[-1].split('_')[0]}_panel.jpg"),
        }
        (pair_dir / "gate_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)
        print("decoded", index + 1, "/", len(latents), record["pair_id"], flush=True)
    (args.output_dir / "gate_summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
