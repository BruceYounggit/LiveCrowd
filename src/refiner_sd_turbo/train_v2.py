import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader
from torchmetrics.functional import structural_similarity_index_measure as ssim

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"
sys.path.insert(0, str(WORK / "src"))
from refiner_sd_turbo.model import SDTurboRefiner
from refiner_sd_turbo.train import THumanPairDataset, psnr


def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf" if bold else "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0


def lapvar(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F)[mask].var())


class PatchDiscriminator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(6, 64, 4, 2, 1), torch.nn.LeakyReLU(0.2, inplace=True),
            torch.nn.Conv2d(64, 128, 4, 2, 1), torch.nn.InstanceNorm2d(128), torch.nn.LeakyReLU(0.2, inplace=True),
            torch.nn.Conv2d(128, 256, 4, 2, 1), torch.nn.InstanceNorm2d(256), torch.nn.LeakyReLU(0.2, inplace=True),
            torch.nn.Conv2d(256, 1, 4, 1, 1),
        )

    def forward(self, pred, target):
        return self.net(torch.cat([pred, target], dim=1))


def edge_loss(pred, target, mask):
    sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=pred.device).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)
    laplacian = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=pred.device).view(1, 1, 3, 3)
    total = 0.0
    for scale in range(3):
        if scale:
            pred = F.avg_pool2d(pred, 2)
            target = F.avg_pool2d(target, 2)
            mask = F.avg_pool2d(mask, 2)
        p_gray = pred.mean(1, keepdim=True)
        t_gray = target.mean(1, keepdim=True)
        p_sx = F.conv2d(p_gray, sobel_x, padding=1)
        p_sy = F.conv2d(p_gray, sobel_y, padding=1)
        t_sx = F.conv2d(t_gray, sobel_x, padding=1)
        t_sy = F.conv2d(t_gray, sobel_y, padding=1)
        p_lap = F.conv2d(p_gray, laplacian, padding=1)
        t_lap = F.conv2d(t_gray, laplacian, padding=1)
        sobel = (torch.abs(p_sx - t_sx) + torch.abs(p_sy - t_sy)) * mask
        lap = torch.abs(p_lap - t_lap) * mask
        total = total + 0.5 * (sobel.sum() + lap.sum()) / mask.sum().clamp_min(1.0)
    return total / 3.0


def darken(coarse):
    if random.random() >= 0.5:
        return coarse
    brightness = random.uniform(0.55, 1.0)
    contrast = random.uniform(0.85, 1.0)
    return ((coarse - 0.5) * contrast + 0.5).clamp(0, 1) * brightness


def save_checkpoint(path, model, discriminator, optimizer_g, optimizer_d, step, metadata):
    payload = {
        "step": int(step),
        "generator": model.trainable_state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, path)


def validate_thuman(model, loader, lpips_model, device):
    model.eval()
    totals = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "sharpness_coarse": 0.0, "sharpness_pred": 0.0, "count": 0}
    with torch.inference_mode():
        for batch in loader:
            gt = batch["gt"].to(device)
            coarse = batch["coarse"].to(device)
            normal = batch["normal"].to(device)
            pred = model.infer(coarse, normal).float()
            gt = gt.float()
            count = gt.shape[0]
            totals["psnr"] += float(psnr(pred, gt)) * count
            totals["ssim"] += float(ssim(pred, gt, data_range=1.0)) * count
            totals["lpips"] += float(lpips_model(pred * 2 - 1, gt * 2 - 1).mean()) * count
            for i in range(count):
                mask = batch["mask"][i, 0].cpu().numpy() > 0
                c = (coarse[i].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                p = (pred[i].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                totals["sharpness_coarse"] += lapvar(c, mask)
                totals["sharpness_pred"] += lapvar(p, mask)
            totals["count"] += count
    return {key: totals[key] / totals["count"] for key in totals if key != "count"}


def hugging_panel(output_path, records):
    tile = 256
    label_h = 30
    width = 3 * tile + 20
    height = 40 + len(records) * (tile + label_h + 8) + 8
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), "01_hugging | Coarse vs Refiner v2 | head+torso zoom", font=font(18, bold=True), fill=(255, 255, 255))
    for row, record in enumerate(records):
        y = 40 + row * (tile + label_h + 8)
        for col, image in enumerate([record["coarse"], record["pred"]]):
            panel = Image.fromarray(image).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(panel, (10 + col * tile, y))
        p = Image.fromarray(record["zoom"]).resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(p, (10 + 2 * tile, y))
        draw.text((12, y + tile + 4), f"{record['person']} {record['angle']:.1f} deg | {record['coarse_lap']:.1f} -> {record['pred_lap']:.1f}", font=font(14), fill=(255, 255, 255))
    canvas.save(output_path, quality=95)


def validate_hugging(model, device, step, output_dir):
    model.eval()
    pseudo_root = output_dir / f"pseudo_step{step}"
    pseudo_root.mkdir(parents=True, exist_ok=True)
    records = []
    summary = {}
    for person in ["person_0", "person_1"]:
        coarse_images, normal_images, masks = [], [], []
        for view in range(16):
            coarse_images.append(load_rgb(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/coarse_rgb.jpg"))
            normal_images.append(load_rgb(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/smplx_normal.png"))
            masks.append(load_mask(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/mask.png"))
        preds = []
        with torch.inference_mode():
            for start in range(0, 16, 4):
                coarse = torch.from_numpy(np.stack(coarse_images[start:start + 4]).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
                normal = torch.from_numpy(np.stack(normal_images[start:start + 4]).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
                preds.extend([x for x in model.infer(coarse, normal).float().cpu().numpy()])
        person_laps, person_brightness = [], []
        person_dir = pseudo_root / person
        person_dir.mkdir(parents=True, exist_ok=True)
        for view, (coarse, pred, mask) in enumerate(zip(coarse_images, preds, masks)):
            pred_u8 = (np.clip(pred, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
            cv2.imwrite(str(person_dir / f"view_{view:02d}.png"), cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR))
            c_lap = lapvar(coarse, mask)
            p_lap = lapvar(pred_u8, mask)
            brightness = float(pred_u8[mask].mean())
            person_laps.append(p_lap / c_lap)
            person_brightness.append(brightness)
            if view in [0, 4, 8, 12]:
                ys, xs = np.where(mask)
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                cx = (x0 + x1) // 2
                zoom = pred_u8[y0:min(y1, y0 + int((y1 - y0) * 0.62)), max(0, cx - int((x1 - x0) * 0.38)):min(pred_u8.shape[1], cx + int((x1 - x0) * 0.38))]
                records.append({"person": person, "angle": view * 22.5, "coarse": coarse, "pred": pred_u8,
                                "zoom": zoom, "coarse_lap": c_lap, "pred_lap": p_lap})
        summary[person] = {"sharpness_ratio": float(np.mean(person_laps)), "brightness": float(np.mean(person_brightness))}
    hugging_panel(output_dir / f"hugging_panel_step{step}.jpg", records)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(WORK / "outputs/thuman21_refiner/pilot"))
    parser.add_argument("--output-dir", default=str(WORK / "outputs/thuman21_refiner/checkpoints_v2"))
    parser.add_argument("--init", default=str(WORK / "outputs/thuman21_refiner/checkpoints/best.pt"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--d-lr", type=float, default=1e-4)
    parser.add_argument("--l1-weight", type=float, default=0.2)
    parser.add_argument("--lpips-weight", type=float, default=1.0)
    parser.add_argument("--edge-weight", type=float, default=0.5)
    parser.add_argument("--gan-weight", type=float, default=0.05)
    parser.add_argument("--gan-warmup", type=int, default=300)
    parser.add_argument("--scl-rho", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261130)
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
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, persistent_workers=True)
    device = torch.device(args.device)
    model = SDTurboRefiner().to(device)
    model.load_checkpoint(args.init)
    discriminator = PatchDiscriminator().to(device)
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
            pred = model(coarse, normal, gt_rgb=gt, generator=generator, scl_rho=args.scl_rho)
        pred = pred.float()
        gt_float = gt.float()
        l1 = ((pred - gt_float).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        perceptual = lpips_model(pred * 2 - 1, gt_float * 2 - 1).mean()
        high_frequency = edge_loss(pred, gt_float, mask)
        recon_loss = args.l1_weight * l1 + args.lpips_weight * perceptual + args.edge_weight * high_frequency
        gan_loss = torch.zeros((), device=device)
        if step > args.gan_warmup:
            optimizer_d.zero_grad(set_to_none=True)
            real_logits = discriminator(gt_float, gt_float)
            fake_logits_d = discriminator(pred.detach(), gt_float)
            d_loss = F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits_d).mean()
            d_loss.backward()
            optimizer_d.step()
            fake_logits_g = discriminator(pred, gt_float)
            gan_loss = -fake_logits_g.mean()
        loss = recon_loss + args.gan_weight * gan_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(g_params, 1.0)
        optimizer_g.step()
        record = {"step": step, "loss": float(loss.detach()), "l1": float(l1.detach()),
                  "lpips": float(perceptual.detach()), "edge": float(high_frequency.detach()),
                  "gan": float(gan_loss.detach())}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0 or step == 1:
            print(json.dumps(record), flush=True)

        if step % args.val_every == 0 or step == args.steps:
            val_metrics = validate_thuman(model, val_loader, lpips_model, device)
            hugging_metrics = validate_hugging(model, device, step, output_dir)
            sharpness_ratios = [v["sharpness_ratio"] for v in hugging_metrics.values()]
            brightness = float(np.mean([v["brightness"] for v in hugging_metrics.values()]))
            score = float(np.mean(np.log(np.clip(sharpness_ratios, 1e-6, None))) - 0.2 * val_metrics["lpips"] - 0.02 * abs(brightness - 47.0))
            metadata = {"val": val_metrics, "hugging": hugging_metrics, "score": score, "args": vars(args)}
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
