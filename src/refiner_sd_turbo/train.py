import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchmetrics.functional import structural_similarity_index_measure as ssim

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from refiner_sd_turbo.model import SDTurboRefiner


def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf" if bold else "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_image(path, mode="RGB"):
    image = Image.open(path).convert(mode)
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    if mode == "RGB":
        return torch.from_numpy(array).permute(2, 0, 1)
    return torch.from_numpy(array)[None]


class THumanPairDataset(Dataset):
    def __init__(self, root, split):
        self.root = Path(root) / split
        self.gt_paths = sorted(self.root.glob("subject_*/view_*_gt_rgb.jpg"))

    def __len__(self):
        return len(self.gt_paths)

    def __getitem__(self, index):
        gt_path = self.gt_paths[index]
        stem = gt_path.name.replace("_gt_rgb.jpg", "")
        subject = gt_path.parent.name
        coarse_path = gt_path.with_name(f"{stem}_coarse_rgb.jpg")
        normal_path = gt_path.with_name(f"{stem}_smplx_normal.png")
        mask_path = gt_path.with_name(f"{stem}_mask.png")
        return {
            "gt": load_image(gt_path),
            "coarse": load_image(coarse_path),
            "normal": load_image(normal_path),
            "mask": load_image(mask_path, "L"),
            "subject": subject,
            "view": stem,
        }


def psnr(pred, target):
    mse = torch.mean((pred - target) ** 2)
    return -10.0 * torch.log10(mse.clamp_min(1e-8))


def make_val_panel(model, val_root, output_path, device, seed, split="val"):
    subjects = sorted(p for p in (Path(val_root) / split).glob("subject_*") if p.is_dir())
    images = []
    labels = []
    for subject in subjects:
        gt_path = subject / "view_00_gt_rgb.jpg"
        stem = "view_00"
        images.append((load_image(gt_path), load_image(gt_path.with_name(f"{stem}_coarse_rgb.jpg")),
                       load_image(gt_path.with_name(f"{stem}_smplx_normal.png"))))
        labels.append(subject.name.replace("subject_", ""))
    gt = torch.stack([item[0] for item in images]).to(device)
    coarse = torch.stack([item[1] for item in images]).to(device)
    normal = torch.stack([item[2] for item in images]).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.inference_mode():
        pred = model.infer(coarse, normal, generator=generator)
    tile = 256
    label_h = 28
    canvas = Image.new("RGB", (3 * tile + 20, len(subjects) * (tile + label_h + 6) + 6), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    title_font = font(18, bold=True)
    label_font = font(15)
    for col, title in enumerate(["Coarse 3DGS", "SD-Turbo Refined", "Scan GT"]):
        draw.text((6 + col * tile, 2), title, font=title_font, fill=(255, 255, 255))
    for row, subject in enumerate(labels):
        y = 28 + row * (tile + label_h + 6)
        for col, tensor in enumerate([coarse[row], pred[row], gt[row]]):
            array = (tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            panel = Image.fromarray(array).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(panel, (6 + col * tile, y))
        value = psnr(pred[row], gt[row]).item()
        draw.text((8, y + tile + 2), f"subject {subject} | PSNR {value:.2f}", font=label_font, fill=(255, 255, 255))
    canvas.save(output_path, quality=95)


def validate(model, loader, lpips_model, device, seed):
    model.eval()
    totals = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "count": 0}
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.inference_mode():
        for batch in loader:
            gt = batch["gt"].to(device)
            coarse = batch["coarse"].to(device)
            normal = batch["normal"].to(device)
            pred = model.infer(coarse, normal, generator=generator).float()
            gt = gt.float()
            batch_psnr = psnr(pred, gt)
            batch_ssim = ssim(pred, gt, data_range=1.0)
            batch_lpips = lpips_model(pred * 2.0 - 1.0, gt * 2.0 - 1.0).mean()
            count = gt.shape[0]
            totals["psnr"] += float(batch_psnr) * count
            totals["ssim"] += float(batch_ssim) * count
            totals["lpips"] += float(batch_lpips) * count
            totals["count"] += count
    return {key: totals[key] / totals["count"] for key in ["psnr", "ssim", "lpips"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(WORK / "outputs/thuman21_refiner/pilot"))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--output-dir", default=str(WORK / "outputs/thuman21_refiner/checkpoints"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--timestep", type=int, default=200)
    parser.add_argument("--scl-rho", type=float, default=0.2)
    parser.add_argument("--lpips-weight", type=float, default=0.75)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--resume", default="")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    train_dataset = THumanPairDataset(args.data_root, args.train_split)
    val_dataset = THumanPairDataset(args.data_root, args.val_split)
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError(f"empty dataset: train={len(train_dataset)} val={len(val_dataset)}")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, persistent_workers=True)

    device = torch.device(args.device)
    model = SDTurboRefiner(rank=args.rank, lora_alpha=args.lora_alpha, timestep=args.timestep).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    warmup = 500
    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    start_step = 0
    if args.resume:
        payload = model.load_checkpoint(args.resume, optimizer=optimizer, scheduler=scheduler)
        start_step = int(payload["step"])
        print(f"resumed from {args.resume} at step {start_step}", flush=True)

    import lpips
    lpips_model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    lpips_model.requires_grad_(False)

    best_lpips = float("inf")
    val_metrics_path = output_dir / "val_metrics.json"
    if val_metrics_path.exists():
        best_lpips = float(json.loads(val_metrics_path.read_text())["best_lpips"])
    history = []
    log_path = output_dir / "train_log.jsonl"
    train_iter = iter(train_loader)
    for step in range(start_step + 1, args.steps + 1):
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        gt = batch["gt"].to(device)
        coarse = batch["coarse"].to(device)
        normal = batch["normal"].to(device)
        mask = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        generator = torch.Generator(device=device).manual_seed(args.seed + step)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pred = model(coarse, normal, gt_rgb=gt, generator=generator, scl_rho=args.scl_rho)
        pred = pred.float()
        gt_float = gt.float()
        foreground_l1 = ((pred - gt_float).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        perceptual = lpips_model(pred * 2.0 - 1.0, gt_float * 2.0 - 1.0).mean()
        loss = foreground_l1 + args.lpips_weight * perceptual
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        record = {"step": step, "loss": float(loss.detach()), "foreground_l1": float(foreground_l1.detach()),
                  "lpips": float(perceptual.detach()), "lr": scheduler.get_last_lr()[0]}
        history.append(record)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0 or step == 1:
            print(json.dumps(record), flush=True)

        if step % args.val_every == 0 or step == args.steps:
            metrics = validate(model, val_loader, lpips_model, device, args.seed + step)
            panel_path = output_dir / f"val_panel_step{step}.jpg"
            make_val_panel(model, args.data_root, panel_path, device, args.seed + step, split=args.val_split)
            checkpoint_path = output_dir / f"checkpoint_step{step}.pt"
            model.save_checkpoint(checkpoint_path, step, optimizer=optimizer, scheduler=scheduler,
                                  metadata={"val": metrics, "args": vars(args)})
            if metrics["lpips"] < best_lpips:
                best_lpips = metrics["lpips"]
                shutil.copy2(checkpoint_path, output_dir / "best.pt")
            summary = {"step": step, "val": metrics, "best_lpips": best_lpips,
                       "panel": str(panel_path), "checkpoint": str(checkpoint_path)}
            (output_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary), flush=True)

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
