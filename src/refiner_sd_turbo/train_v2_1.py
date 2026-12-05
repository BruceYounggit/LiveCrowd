import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from refiner_sd_turbo.model import SDTurboRefiner
from refiner_sd_turbo.train import THumanPairDataset
from refiner_sd_turbo.train_v2 import PatchDiscriminator, darken, edge_loss, save_checkpoint, validate_thuman, validate_hugging


def sample_weights(dataset):
    values = []
    for gt_path in dataset.gt_paths:
        mask_path = gt_path.with_name(gt_path.name.replace("_gt_rgb.jpg", "_mask.png"))
        image = cv2.imread(str(gt_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
        values.append(float(image[mask].mean()) if mask.any() else 128.0)
    values = np.asarray(values, dtype=np.float32)
    weights = np.where(values < 70, 4.0, np.where(values < 100, 2.0, 1.0)).astype(np.float32)
    return weights, values


def gan_factor(step, start, full_end, stop):
    if step < start or step >= stop:
        return 0.0
    if step <= full_end:
        return 1.0
    return max(0.0, (stop - step) / (stop - full_end))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(WORK / "outputs/thuman21_refiner/pilot"))
    parser.add_argument("--output-dir", default=str(WORK / "outputs/thuman21_refiner/checkpoints_v2_1"))
    parser.add_argument("--init", default=str(WORK / "outputs/thuman21_refiner/checkpoints_v2/best.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--d-lr", type=float, default=5e-5)
    parser.add_argument("--gan-weight", type=float, default=0.05)
    parser.add_argument("--gan-start", type=int, default=300)
    parser.add_argument("--gan-full-end", type=int, default=1500)
    parser.add_argument("--gan-stop", type=int, default=2000)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    train_dataset = THumanPairDataset(args.data_root, "train")
    val_dataset = THumanPairDataset(args.data_root, "val")
    weights, brightness = sample_weights(train_dataset)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(train_dataset), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler,
                              num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    weight_summary = {"mean": float(brightness.mean()), "dark_lt70_fraction": float((brightness < 70).mean()),
                      "mid_70_100_fraction": float(((brightness >= 70) & (brightness < 100)).mean()),
                      "sampler_weight_mean": float(weights.mean())}
    (output_dir / "sampler.json").write_text(json.dumps(weight_summary, indent=2), encoding="utf-8")

    device = torch.device(args.device)
    model = SDTurboRefiner().to(device)
    payload = torch.load(args.init, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["generator"], strict=False)
    discriminator = PatchDiscriminator().to(device)
    if "discriminator" in payload:
        discriminator.load_state_dict(payload["discriminator"])
    g_params = [p for p in model.parameters() if p.requires_grad]
    d_params = [p for p in discriminator.parameters() if p.requires_grad]
    optimizer_g = torch.optim.AdamW(g_params, lr=args.lr, betas=(0.9, 0.99))
    optimizer_d = torch.optim.AdamW(d_params, lr=args.d_lr, betas=(0.5, 0.9))

    import lpips
    lpips_model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    lpips_model.requires_grad_(False)

    best_score = -float("inf")
    log_path = output_dir / "train_log.jsonl"
    train_iter = iter(train_loader)
    for step in range(1, args.steps + 1):
        model.train()
        discriminator.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        gt = batch["gt"].to(device)
        coarse = darken(batch["coarse"].to(device))
        normal = batch["normal"].to(device)
        mask = batch["mask"].to(device)
        optimizer_g.zero_grad(set_to_none=True)
        generator = torch.Generator(device=device).manual_seed(args.seed + step)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(coarse, normal, gt_rgb=gt, generator=generator, scl_rho=0.15)
        pred = pred.float()
        gt_float = gt.float()
        l1 = ((pred - gt_float).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        perceptual = lpips_model(pred * 2 - 1, gt_float * 2 - 1).mean()
        high_frequency = edge_loss(pred, gt_float, mask)
        recon_loss = 0.2 * l1 + 1.0 * perceptual + 0.5 * high_frequency
        factor = gan_factor(step, args.gan_start, args.gan_full_end, args.gan_stop)
        gan_loss = torch.zeros((), device=device)
        if factor > 0:
            optimizer_d.zero_grad(set_to_none=True)
            real_logits = discriminator(gt_float, gt_float)
            fake_logits_d = discriminator(pred.detach(), gt_float)
            d_loss = F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits_d).mean()
            d_loss.backward()
            optimizer_d.step()
            gan_loss = -discriminator(pred, gt_float).mean()
        loss = recon_loss + args.gan_weight * factor * gan_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(g_params, 1.0)
        optimizer_g.step()
        record = {"step": step, "loss": float(loss.detach()), "l1": float(l1.detach()),
                  "lpips": float(perceptual.detach()), "edge": float(high_frequency.detach()),
                  "gan": float(gan_loss.detach()), "gan_factor": factor}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0 or step == 1:
            print(json.dumps(record), flush=True)

        if step % args.val_every == 0 or step == args.steps:
            val_metrics = validate_thuman(model, val_loader, lpips_model, device)
            hugging_metrics = validate_hugging(model, device, step, output_dir)
            sharpness_ratios = [v["sharpness_ratio"] for v in hugging_metrics.values()]
            bright = float(np.mean([v["brightness"] for v in hugging_metrics.values()]))
            score = float(np.mean(np.log(np.clip(sharpness_ratios, 1e-6, None))) - 0.2 * val_metrics["lpips"] - 0.02 * abs(bright - 47.0))
            metadata = {"val": val_metrics, "hugging": hugging_metrics, "score": score,
                        "sampler": weight_summary, "args": vars(args)}
            checkpoint = output_dir / f"checkpoint_step{step}.pt"
            save_checkpoint(checkpoint, model, discriminator, optimizer_g, optimizer_d, step, metadata)
            if score > best_score:
                best_score = score
                shutil.copy2(checkpoint, output_dir / "best.pt")
            summary = {"step": step, "val": val_metrics, "hugging": hugging_metrics,
                       "score": score, "best_score": best_score}
            (output_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
