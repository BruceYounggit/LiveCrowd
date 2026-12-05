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
PAIR_ROOT = WORK / "outputs/liverefiner/test_eval/pairs"
CACHE_MANIFEST = WORK / "outputs/liverefiner/latent_cache_test/cache_manifest.jsonl"
CASES = (("hugging", "pairs_test_hugging.jsonl"), ("legoassemble", "pairs_test_legoassemble.jsonl"))
STRENGTHS = (0.65, 0.75, 0.85)
FRAMES = (0, 10, 20)


def numeric_pngs(directory):
    return sorted(path for path in Path(directory).glob("*.png") if path.stem.isdigit())


def psnr(pred, target, mask=None):
    error = pred.astype(np.float64) - target.astype(np.float64)
    if mask is not None:
        error = error[mask]
    return float(10.0 * np.log10(255.0 ** 2 / max(float(np.mean(error * error)), 1e-12)))


class LegacyZeroConv(torch.nn.Module):
    """Frozen step1000 probe: 144->48 ZeroConv over (z_coarse, z_normal, z_inst)."""

    def __init__(self, weight, bias):
        super().__init__()
        self.conv = torch.nn.Conv3d(144, 48, kernel_size=3, padding=1)
        with torch.no_grad():
            self.conv.weight.copy_(weight)
            self.conv.bias.copy_(bias)
        self.conv.weight.requires_grad_(False)
        self.conv.bias.requires_grad_(False)

    def forward(self, z_coarse, z_normal, z_inst):
        return self.conv(torch.cat((z_coarse, z_normal, z_inst), dim=1))


def load_camB_records():
    caches = {}
    for line in CACHE_MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            caches[record["pair_id"]] = record["cache_path"]
    records = []
    for sequence, name in CASES:
        wanted = f"test_{sequence}_camB"
        for line in (PAIR_ROOT / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record["pair_id"] != wanted:
                continue
            record["cache_path"] = caches[record["pair_id"]]
            if record["view_type"] != "cross_view" or record["start_file_path"] is not None:
                raise AssertionError(f"{wanted} is not an unanchored cross-view pair")
            records.append(record)
    if len(records) != len(CASES):
        raise ValueError(f"expected {len(CASES)} CamB records, got {len(records)}")
    return records


def audit_masks(records):
    audit = []
    for record in records:
        cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
        y = cache["y_inpaint"].float()
        audit.append({
            "pair_id": record["pair_id"],
            "y_mask_frame_means": [float(y[48:52, i].mean()) for i in range(y.shape[1])],
            "y_mask_absmax": float(y[48:52].abs().max()),
            "y_masked_video_absmax": float(y[52:].abs().max()),
        })
    return audit


@torch.no_grad()
def sdedit(model, cache, strength, steps, guidance_scale, seed, device):
    z_coarse = cache["z_coarse"][None].to(device)
    z_depth = cache["z_depth"][None].to(device)
    z_normal = cache["z_normal"][None].to(device)
    z_inst = cache["z_inst"][None].to(device)
    z_ref_i0 = cache["z_ref_i0"][None].to(device)
    y_inpaint = cache["y_inpaint"][None].to(device)
    prompt_embeds = cache["prompt_embeds"][None].to(device)
    negative_prompt_embeds = cache["negative_prompt_embeds"][None].to(device)
    prompt_lengths = cache.get("prompt_lengths")
    negative_prompt_lengths = cache.get("negative_prompt_lengths")
    if prompt_lengths is not None:
        prompt_lengths = prompt_lengths.to(device)
    if negative_prompt_lengths is not None:
        negative_prompt_lengths = negative_prompt_lengths.to(device)

    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
    scheduler.set_timesteps(steps, device=device)
    timesteps = scheduler.timesteps
    sigmas = timesteps.float() / 1000.0
    start = int(torch.nonzero(sigmas <= strength + 1e-6)[0]) if bool((sigmas <= strength + 1e-6).any()) else len(timesteps) - 1
    sigma_start = float(sigmas[start])
    timesteps = timesteps[start:]

    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(z_coarse.shape, device=device, dtype=torch.bfloat16, generator=generator)
    sample = ((1.0 - sigma_start) * z_coarse.float() + sigma_start * noise.float()).to(z_coarse.dtype)
    resident = model.legacy_zero_conv(z_coarse, z_normal, z_inst)
    y = torch.cat((z_depth + resident, y_inpaint[:, 48:]), dim=1)
    model.transformer.eval()
    for timestep in timesteps:
        model_timestep = timestep.expand(sample.shape[0])
        with torch.autocast(device_type=sample.device.type, dtype=torch.bfloat16):
            pred = model.predict_velocity(sample, y, prompt_embeds, z_ref_i0, model_timestep,
                                          prompt_lengths=prompt_lengths)
            pred_uncond = model.predict_velocity(sample, y, negative_prompt_embeds, z_ref_i0,
                                                 model_timestep,
                                                 prompt_lengths=negative_prompt_lengths)
            pred = pred_uncond + guidance_scale * (pred - pred_uncond)
        sample = scheduler.step(pred, timestep, sample).prev_sample
        del pred, pred_uncond
    return sample[0].to(torch.bfloat16).cpu(), sigma_start, len(timesteps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path,
                        default=WORK / "outputs/liverefiner/phase2/checkpoint_step1000.pt")
    parser.add_argument("--output-dir", type=Path,
                        default=WORK / "outputs/liverefiner/phase3/probe_sdedit_camB")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_camB_records()
    audit = audit_masks(records)
    print(json.dumps({"mask_audit": audit}, indent=2), flush=True)

    load_transformer_class()
    device = torch.device(args.device)
    model = LiveRefinerWan(device=args.device)
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    trainable = dict(raw["trainable"])
    zero_weight = trainable.pop("zero_conv.conv.weight")
    zero_bias = trainable.pop("zero_conv.conv.bias")
    missing, unexpected = model.load_state_dict(trainable, strict=False)
    missing = [name for name in missing if "lora" in name]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.legacy_zero_conv = LegacyZeroConv(zero_weight, zero_bias).to(
        device=device, dtype=torch.bfloat16)
    payload = {"step": int(raw["step"])}
    model.eval()
    latent_runs = []
    for index, record in enumerate(records):
        cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
        for strength in STRENGTHS:
            latent, sigma_start, used_steps = sdedit(
                model, cache, strength, args.steps, args.guidance_scale,
                seed=20261130 + index, device=device)
            latent_runs.append((record, strength, sigma_start, used_steps, latent))
            torch.cuda.empty_cache()
            print(f"denoised {record['pair_id']} s={strength} sigma0={sigma_start:.3f} "
                  f"steps={used_steps}", flush=True)
        del cache
    del model
    torch.cuda.empty_cache()

    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)

    reports = []
    tiles = {}
    for record, strength, sigma_start, used_steps, latent_cpu in latent_runs:
        with torch.no_grad():
            decoded = vae.decode(latent_cpu[None].to(device).float()).sample.float().clamp(-1, 1)
        decoded = decoded.cpu()
        torch.save(latent_cpu, args.output_dir / f"{record['pair_id']}_s{strength:.2f}.pt")
        pred_frames = []
        for frame in range(decoded.shape[2]):
            rgb = ((decoded[0, :, frame].permute(1, 2, 0) + 1.0) * 0.5)
            pred_frames.append((rgb.clamp(0, 1).numpy() * 255).round().astype(np.uint8))
        torch.cuda.empty_cache()
        pred_psnrs, coarse_psnrs, pred_fg_psnrs, coarse_fg_psnrs = [], [], [], []
        for frame, pred in enumerate(pred_frames):
            coarse = cv2.cvtColor(cv2.imread(str(numeric_pngs(record["coarse_rgb_dir"])[frame])),
                                  cv2.COLOR_BGR2RGB)
            gt = cv2.cvtColor(cv2.imread(str(numeric_pngs(record["gt_rgb_dir"])[frame])),
                              cv2.COLOR_BGR2RGB)
            mask = cv2.imread(str(Path(record["fg_mask_dir"]) / f"{frame:05d}_union.png"),
                              cv2.IMREAD_GRAYSCALE) > 127
            pred_psnrs.append(psnr(pred, gt))
            coarse_psnrs.append(psnr(coarse, gt))
            pred_fg_psnrs.append(psnr(pred, gt, mask))
            coarse_fg_psnrs.append(psnr(coarse, gt, mask))
        report = {
            "pair_id": record["pair_id"], "strength": strength, "sigma_start": sigma_start,
            "denoise_steps": used_steps, "steps": args.steps,
            "guidance_scale": args.guidance_scale, "checkpoint_step": payload["step"],
            "pred_psnr": float(np.mean(pred_psnrs)),
            "coarse_psnr": float(np.mean(coarse_psnrs)),
            "pred_fg_psnr": float(np.mean(pred_fg_psnrs)),
            "coarse_fg_psnr": float(np.mean(coarse_fg_psnrs)),
        }
        reports.append(report)
        tiles[(record["pair_id"], strength)] = pred_frames
        print(json.dumps(report), flush=True)
    del vae
    torch.cuda.empty_cache()

    tile_h, tile_w = 185, 320
    rows = []
    for record in records:
        coarse_dir, gt_dir = record["coarse_rgb_dir"], record["gt_rgb_dir"]
        for frame in FRAMES:
            cells = []
            for label, image in [("coarse", cv2.cvtColor(cv2.imread(str(numeric_pngs(coarse_dir)[frame])),
                                                          cv2.COLOR_BGR2RGB)),
                                 ("GT", cv2.cvtColor(cv2.imread(str(numeric_pngs(gt_dir)[frame])),
                                                     cv2.COLOR_BGR2RGB))]:
                cells.append((label, image))
            for strength in STRENGTHS:
                cells.append((f"s={strength:.2f}", tiles[(record["pair_id"], strength)][frame]))
            strip = []
            for label, image in cells:
                tile = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 2)
                strip.append(tile)
            row = np.concatenate(strip, axis=1)
            cv2.putText(row, f"{record['pair_id']} f{frame:03d}", (8, tile_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            rows.append(row)
    overview = np.vstack(rows)
    cv2.imwrite(str(args.output_dir / "overview_sdedit_sweep.jpg"), cv2.cvtColor(overview, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    summary = {"checkpoint": str(args.checkpoint), "checkpoint_step": payload["step"],
               "mask_audit": audit, "reports": reports}
    (args.output_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {args.output_dir / 'overview_sdedit_sweep.jpg'}", flush=True)


if __name__ == "__main__":
    main()
