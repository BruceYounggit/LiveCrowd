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
from liverefiner.v4_val_gate import decode_video, fg_masks_from_gt, save_panels

CHECKPOINT = Path("/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control")
CONFIG = WORK / "configs/wan22_fun5b_control.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strengths", default="0.5,0.6,0.7,0.8,1.0")
    parser.add_argument("--view-type", default="cross_view")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--y-rgb-mode", default="coarse_anchored",
                        choices=("coarse_anchored", "asymmetric", "v3_lowpass"))
    parser.add_argument("--zero-conv-inputs", default="normal_inst",
                        choices=("normal_inst", "coarse_normal_inst"))
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    strengths = [float(s) for s in args.strengths.split(",") if s.strip()]
    records = [json.loads(line) for line in args.cache_manifest.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    records = [r for r in records if r["view_type"] == args.view_type]
    if args.max_pairs:
        records = records[:args.max_pairs]
    if not records:
        raise ValueError("no records for the requested view type")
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
        y = None
        for strength in strengths:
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
            y = latent[0].to(torch.bfloat16).cpu()
            latents.append({
                "record": record, "strength": strength,
                "pred": y.unsqueeze(0),
                "gt": cache["z_gt"].unsqueeze(0).to(torch.bfloat16),
                "coarse": cache["z_coarse"].unsqueeze(0).to(torch.bfloat16),
            })
            print(f"infer {index + 1}/{len(records)} s={strength:.2f}", flush=True)
        del cache, tensors
    del model
    torch.cuda.empty_cache()

    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    decoded_cache = {}
    reports = []
    for item in latents:
        record, strength = item["record"], item["strength"]
        pair_id = record["pair_id"]
        if pair_id not in decoded_cache:
            gt = decode_video(vae, item["gt"].to(device), device)
            coarse = decode_video(vae, item["coarse"].to(device), device)
            decoded_cache[pair_id] = (gt, coarse, fg_masks_from_gt(gt))
        gt, coarse, masks = decoded_cache[pair_id]
        pred = decode_video(vae, item["pred"].to(device), device)
        tag = f"{pair_id.split('_cam')[-1].split('_')[0]}_s{strength:.2f}"
        pair_dir = args.output_dir / pair_id / f"s{strength:.2f}"
        pair_dir.mkdir(parents=True, exist_ok=True)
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
        save_panels(pair_dir, coarse, pred, gt, masks, tag)
        report = {
            "pair_id": pair_id, "view_type": record["view_type"],
            "strength": strength, "checkpoint_step": payload["step"],
            "steps": args.steps, "guidance_scale": args.guidance_scale,
            "y_rgb_mode": args.y_rgb_mode, "zero_conv_inputs": args.zero_conv_inputs,
            "pred_psnr": float(np.mean(pred_psnrs)),
            "coarse_psnr": float(np.mean(coarse_psnrs)),
            "pred_fg_psnr": float(np.mean(pred_fg)),
            "coarse_fg_psnr": float(np.mean(coarse_fg)),
            "pred_bg_mean_abs_dev_from_128": float(np.mean(bg_dev)),
            "pred_bg_frac_dev_gt12": float(np.mean(bg_bad)),
            "panel": str(pair_dir / f"{tag}_panel.jpg"),
        }
        (pair_dir / "gate_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)
        print("decoded", pair_id, f"s={strength:.2f}", flush=True)
    (args.output_dir / "sweep_summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for strength in strengths:
        rows = [r for r in reports if r["strength"] == strength]
        print(f"s={strength:.2f} mean_fg={np.mean([r['pred_fg_psnr'] for r in rows]):.2f} "
              f"mean_full={np.mean([r['pred_psnr'] for r in rows]):.2f} "
              f"mean_coarse_fg={np.mean([r['coarse_fg_psnr'] for r in rows]):.2f}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
