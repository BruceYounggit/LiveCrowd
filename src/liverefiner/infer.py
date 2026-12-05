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
from liverefiner.model import LiveRefinerWan, load_transformer_class

CHECKPOINT = Path("/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control")
CONFIG = WORK / "configs/wan22_fun5b_control.yaml"


def numeric_pngs(directory):
    return sorted(path for path in Path(directory).glob("*.png") if path.stem.isdigit())


def load_panel_image(directory, index, size=(416, 240)):
    paths = numeric_pngs(directory)
    image = cv2.imread(str(paths[index]))
    if image is None:
        raise FileNotFoundError(paths[index])
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def psnr(pred, target, mask=None):
    error = pred.astype(np.float64) - target.astype(np.float64)
    if mask is not None:
        error = error[mask > 127]
    mse = float(np.mean(error * error))
    return 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-12))


def save_panel(output_dir, coarse_dir, gt_dir, pred_frames):
    indices = [0, len(pred_frames) // 2, len(pred_frames) - 1]
    rows = []
    for index in indices:
        tiles = [
            load_panel_image(coarse_dir, index),
            cv2.cvtColor(pred_frames[index], cv2.COLOR_RGB2BGR),
            load_panel_image(gt_dir, index),
        ]
        tiles = [cv2.resize(tile, (416, 240), interpolation=cv2.INTER_AREA) for tile in tiles]
        row = np.concatenate(tiles, axis=1)
        cv2.putText(row, f"f{index:03d} | Patched/Coarse | LiveRefiner | GT",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        rows.append(row)
    cv2.imwrite(str(output_dir / "panel_coarse_pred_gt.jpg"), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 95])


def save_zoom_panel(output_dir, coarse_dir, gt_dir, pred_frames, fg_mask_dir):
    indices = [0, len(pred_frames) // 2, len(pred_frames) - 1]
    rows = []
    for index in indices:
        mask_path = Path(fg_mask_dir) / f"{index:05d}_union.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)
        ys, xs = np.where(mask > 127)
        if not len(xs):
            raise ValueError(f"empty foreground mask: {mask_path}")
        pad = 48
        x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, mask.shape[1])
        y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, mask.shape[0])
        coarse_path = numeric_pngs(coarse_dir)[index]
        gt_path = numeric_pngs(gt_dir)[index]
        tiles = [
            cv2.imread(str(coarse_path)),
            cv2.cvtColor(pred_frames[index], cv2.COLOR_RGB2BGR),
            cv2.imread(str(gt_path)),
        ]
        tiles = [tile[y0:y1, x0:x1] for tile in tiles]
        tiles = [cv2.resize(tile, (416, 240), interpolation=cv2.INTER_CUBIC) for tile in tiles]
        row = np.concatenate(tiles, axis=1)
        cv2.putText(row, f"f{index:03d} zoom | Patched/Coarse | LiveRefiner | GT",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        rows.append(row)
    cv2.imwrite(str(output_dir / "panel_zoom_coarse_pred_gt.jpg"), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--y-rgb-mode", default="coarse_anchored",
                        choices=("coarse_anchored", "asymmetric", "v3_lowpass"))
    parser.add_argument("--zero-conv-inputs", default="normal_inst",
                        choices=("normal_inst", "coarse_normal_inst"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if args.max_pairs:
        records = records[:args.max_pairs]
    if not records:
        raise ValueError("empty inference manifest")
    load_transformer_class()
    device = torch.device(args.device)
    model = LiveRefinerWan(device=args.device, y_rgb_mode=args.y_rgb_mode,
                           zero_conv_inputs=args.zero_conv_inputs)
    payload = model.load_checkpoint(args.checkpoint)
    model.eval()
    latent_records = []
    for index, record in enumerate(records):
        frame_count = len(numeric_pngs(record["coarse_rgb_dir"]))
        mask_count = len(list(Path(record["fg_mask_dir"]).glob("*_union.png")))
        if mask_count != frame_count:
            raise ValueError(
                f"{record['pair_id']} has {mask_count} union masks for {frame_count} frames")
        cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
        tensors = {key: cache[key][None].to(device) for key in (
            "z_coarse", "z_depth", "z_normal", "z_inst", "z_ref_i0",
            "y_inpaint", "prompt_embeds", "negative_prompt_embeds")}
        prompt_lengths = cache.get("prompt_lengths")
        negative_prompt_lengths = cache.get("negative_prompt_lengths")
        if prompt_lengths is not None:
            prompt_lengths = prompt_lengths.to(device)
        if negative_prompt_lengths is not None:
            negative_prompt_lengths = negative_prompt_lengths.to(device)
        generator = torch.Generator(device=device).manual_seed(20261130 + index)
        with torch.no_grad():
            latent = model.infer(
                tensors["z_coarse"], tensors["z_depth"], tensors["z_normal"],
                tensors["z_inst"], tensors["z_ref_i0"], tensors["y_inpaint"],
                tensors["prompt_embeds"], view_type=record["view_type"],
                prompt_lengths=prompt_lengths, steps=args.steps,
                generator=generator, strength=args.strength,
                negative_prompt_embeds=tensors["negative_prompt_embeds"],
                negative_prompt_lengths=negative_prompt_lengths,
                guidance_scale=args.guidance_scale)
        latent_records.append((record, latent[0].to(torch.bfloat16).cpu()))
        print(index + 1, "/", len(records), record["pair_id"], flush=True)
    del model, tensors, cache
    torch.cuda.empty_cache()

    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, (record, latent_cpu) in enumerate(latent_records):
        latent = latent_cpu[None].to(device)
        with torch.no_grad():
            decoded = vae.decode(latent.float()).sample.float().clamp(-1, 1)
        decoded = decoded.cpu()
        torch.cuda.empty_cache()
        pair_dir = args.output_dir / record["pair_id"]
        pred_dir = pair_dir / "pred_rgb"
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_frames = []
        for frame in range(decoded.shape[2]):
            rgb = ((decoded[0, :, frame].permute(1, 2, 0) + 1.0) * 0.5)
            rgb = (rgb.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
            pred_frames.append(rgb)
            cv2.imwrite(str(pred_dir / f"{frame:05d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        torch.save(latent_cpu, pair_dir / "pred_latent.pt")
        pred_values, coarse_values, gt_values = [], [], []
        pred_psnrs, coarse_psnrs, pred_fg_psnrs, coarse_fg_psnrs = [], [], [], []
        for frame, pred in enumerate(pred_frames):
            coarse = cv2.cvtColor(cv2.imread(str(numeric_pngs(record["coarse_rgb_dir"])[frame])), cv2.COLOR_BGR2RGB)
            gt = cv2.cvtColor(cv2.imread(str(numeric_pngs(record["gt_rgb_dir"])[frame])), cv2.COLOR_BGR2RGB)
            mask = cv2.imread(str(Path(record["fg_mask_dir"]) / f"{frame:05d}_union.png"), cv2.IMREAD_GRAYSCALE)
            pred_values.append(float(pred.mean()))
            coarse_values.append(float(coarse.mean()))
            gt_values.append(float(gt.mean()))
            pred_psnrs.append(psnr(pred, gt))
            coarse_psnrs.append(psnr(coarse, gt))
            pred_fg_psnrs.append(psnr(pred, gt, mask))
            coarse_fg_psnrs.append(psnr(coarse, gt, mask))
        save_panel(pair_dir, record["coarse_rgb_dir"], record["gt_rgb_dir"], pred_frames)
        save_zoom_panel(pair_dir, record["coarse_rgb_dir"], record["gt_rgb_dir"],
                        pred_frames, record["fg_mask_dir"])
        report = {
            "pair_id": record["pair_id"], "view_type": record["view_type"],
            "ref_file_path": record["ref_file_path"], "start_file_path": record.get("start_file_path"),
            "strength": args.strength, "steps": args.steps, "guidance_scale": args.guidance_scale,
            "y_rgb_mode": args.y_rgb_mode,
            "zero_conv_inputs": args.zero_conv_inputs,
            "checkpoint_step": payload["step"],
            "pred_mean_rgb": float(np.mean(pred_values)),
            "coarse_mean_rgb": float(np.mean(coarse_values)),
            "gt_mean_rgb": float(np.mean(gt_values)),
            "pred_psnr": float(np.mean(pred_psnrs)),
            "coarse_psnr": float(np.mean(coarse_psnrs)),
            "pred_fg_psnr": float(np.mean(pred_fg_psnrs)),
            "coarse_fg_psnr": float(np.mean(coarse_fg_psnrs)),
            "panel": str(pair_dir / "panel_coarse_pred_gt.jpg"),
            "zoom_panel": str(pair_dir / "panel_zoom_coarse_pred_gt.jpg"),
            "pred_latent": str(pair_dir / "pred_latent.pt"),
        }
        (pair_dir / "inference_metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)
        print("decoded", index + 1, "/", len(latent_records), record["pair_id"], flush=True)
    (args.output_dir / "inference_summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
