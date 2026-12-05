#!/usr/bin/env python3
"""Unified Full-Frame Public Benchmark Evaluator (832x480 standard space).

Evaluates any method's predicted full-frame videos (camA, camB, camC, camD, and optional orbit)
against a frozen public benchmark clip package using strictly identical GT and eval_masks.

Reported Metrics:
  - Pixel / Structural: FG-PSNR (up), FG-SSIM (up), Full-PSNR / Full-SSIM (camA)
  - Perceptual / Detail: FG-LPIPS (down), Crop-LPIPS (down), Sharpness Ratio (pred/GT)
  - Identity / Semantic: DINO-I vs GT & I0 (up), CLIP-I vs GT & I0 (up)
  - Temporal Stability:  E_warp optical-flow warping error in [0,255] (down), Max Seam Jump Ratio (down)
  - Free-View Orbit:     Orbit DINO-I / CLIP-I vs I0 (up), Adjacent-View DINO Smoothness (up)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

WORK = Path("/mnt/d/yunfei/LiveCrowd")
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))

GRAY = 128
DINOV2_REPO = Path("/root/.cache/torch/hub/facebookresearch_dinov2_main")
DINOV2_CKPT = Path("/root/.cache/torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth")


def load_rgb_frames(directory: Path) -> List[np.ndarray]:
    paths = sorted([p for p in Path(directory).glob("*.png") if not p.name.startswith("alpha_")])
    if not paths:
        paths = sorted(Path(directory).glob("*.jpg"))
    frames = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return frames


def load_eval_masks(directory: Path, expected_len: int) -> List[np.ndarray]:
    masks = []
    for idx in range(expected_len):
        cand = Path(directory) / f"{idx:05d}.png"
        if not cand.exists():
            cand = Path(directory) / f"{idx:05d}_union.png"
        m = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(cand)
        masks.append(m > 127)
    return masks


def masked_psnr(pred: np.ndarray, gt: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    diff2 = (pred.astype(np.float32) - gt.astype(np.float32)) ** 2
    if mask is not None:
        if not np.any(mask):
            return float("nan")
        mse = float(diff2[mask].mean())
    else:
        mse = float(diff2.mean())
    if mse < 1e-10:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def composite_gray(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask[..., None], rgb, np.uint8(GRAY))


def crop_fg_square(rgb: np.ndarray, mask: np.ndarray, out_size: int = 224, pad: int = 16) -> np.ndarray:
    comp = composite_gray(rgb, mask)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return cv2.resize(comp, (out_size, out_size), interpolation=cv2.INTER_AREA)
    h, w = rgb.shape[:2]
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, w)
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, h)
    crop = comp[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    side = max(ch, cw, 32)
    canvas = np.full((side, side, 3), GRAY, dtype=np.uint8)
    oy, ox = (side - ch) // 2, (side - cw) // 2
    canvas[oy:oy + ch, ox:ox + cw] = crop
    interp = cv2.INTER_AREA if side >= out_size else cv2.INTER_LINEAR
    return cv2.resize(canvas, (out_size, out_size), interpolation=interp)


def laplacian_var(rgb: np.ndarray, mask: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    vals = lap[mask]
    return float(np.var(vals)) if vals.size > 0 else 0.0


def compute_optical_flow_warp_error(
    pred_frames: List[np.ndarray],
    gt_frames: List[np.ndarray],
    masks: List[np.ndarray],
) -> float:
    """Mean pixel L1 warping error in [0, 255] guided by GT backward optical flow."""
    if len(pred_frames) < 2:
        return 0.0
    errors = []
    h, w = gt_frames[0].shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for t in range(len(pred_frames) - 1):
        g0 = cv2.cvtColor(gt_frames[t], cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(gt_frames[t + 1], cv2.COLOR_RGB2GRAY)
        # Backward flow from t+1 to t so we sample pred[t] at (x + flow_bw) to match pred[t+1]
        flow_bw = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow_fw = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        map_x = grid_x + flow_bw[..., 0]
        map_y = grid_y + flow_bw[..., 1]
        fw_at_src = cv2.remap(flow_fw, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.linalg.norm(flow_bw + fw_at_src, axis=2)
        in_bounds = (map_x >= 0) & (map_x < w - 1) & (map_y >= 0) & (map_y < h - 1)
        warped_m0 = cv2.remap(masks[t].astype(np.float32), map_x, map_y, interpolation=cv2.INTER_NEAREST) > 0.5
        valid = masks[t + 1] & warped_m0 & in_bounds & (fb_err < 2.5)
        if int(valid.sum()) < 64:
            valid = masks[t + 1] & warped_m0 & in_bounds
        if not np.any(valid):
            continue
        warped_pred0 = cv2.remap(pred_frames[t].astype(np.float32), map_x, map_y,
                                 interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        err = np.abs(pred_frames[t + 1].astype(np.float32) - warped_pred0).mean(axis=2)
        errors.append(float(err[valid].mean()))
    return float(np.mean(errors)) if errors else 0.0


def compute_max_seam_ratio(pred_frames: List[np.ndarray], masks: List[np.ndarray], seams: Tuple[int, ...] = (20, 40, 60)) -> float:
    n = len(pred_frames)
    if n < 22:
        return 1.0
    step_diffs = []
    for t in range(1, n):
        u = masks[t] | masks[t - 1]
        diff = np.abs(pred_frames[t].astype(np.float32) - pred_frames[t - 1].astype(np.float32)).mean(axis=2)
        step_diffs.append(float(diff[u].mean()) if np.any(u) else float(diff.mean()))
    ratios = []
    for s in seams:
        if 1 < s < len(step_diffs):
            neighbor = 0.5 * (step_diffs[s - 2] + step_diffs[s])
            ratios.append(step_diffs[s - 1] / max(neighbor, 1e-4))
    return float(max(ratios)) if ratios else 1.0


class MetricModels:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        import lpips
        from transformers import CLIPModel, CLIPProcessor

        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to(self.device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)

        self.dino_model = torch.hub.load(str(DINOV2_REPO), "dinov2_vitl14_reg", source="local", pretrained=False)
        sd = torch.load(str(DINOV2_CKPT), map_location="cpu")
        self.dino_model.load_state_dict(sd, strict=True)
        self.dino_model = self.dino_model.to(self.device).eval()
        self.dino_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.dino_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def lpips_list(self, imgs_a: List[np.ndarray], imgs_b: List[np.ndarray], batch: int = 16) -> List[float]:
        vals: List[float] = []
        for i in range(0, len(imgs_a), batch):
            ta = torch.stack([torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1) for x in imgs_a[i:i + batch]]).to(self.device)
            tb = torch.stack([torch.from_numpy(x.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1) for x in imgs_b[i:i + batch]]).to(self.device)
            out = self.lpips_fn(ta, tb).reshape(-1)
            vals.extend([float(v) for v in out.cpu()])
        return vals

    @torch.no_grad()
    def clip_embed(self, crops_rgb: List[np.ndarray], batch: int = 32) -> torch.Tensor:
        vecs = []
        for i in range(0, len(crops_rgb), batch):
            inp = self.clip_proc(images=crops_rgb[i:i + batch], return_tensors="pt")
            feat = self.clip_model.get_image_features(pixel_values=inp["pixel_values"].to(self.device))
            vecs.append(F.normalize(feat, dim=-1))
        return torch.cat(vecs, dim=0)

    @torch.no_grad()
    def dino_embed(self, crops_224_rgb: List[np.ndarray], batch: int = 32) -> torch.Tensor:
        vecs = []
        for i in range(0, len(crops_224_rgb), batch):
            arr = np.stack(crops_224_rgb[i:i + batch]).astype(np.float32) / 255.0
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
            t = (t - self.dino_mean) / self.dino_std
            feat = self.dino_model(t)
            vecs.append(F.normalize(feat, dim=-1))
        return torch.cat(vecs, dim=0)


def evaluate_view_sequence(
    models: MetricModels,
    pred_frames: List[np.ndarray],
    gt_frames: List[np.ndarray],
    eval_masks: List[np.ndarray],
    ref_i0_crop_224: np.ndarray,
    compute_full_frame: bool = False,
) -> Dict:
    target_h, target_w = gt_frames[0].shape[:2]
    preds = [
        cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_LINEAR) if f.shape[:2] != (target_h, target_w) else f
        for f in pred_frames
    ]
    n = min(len(preds), len(gt_frames), len(eval_masks))
    preds, gts, masks = preds[:n], gt_frames[:n], eval_masks[:n]

    fg_psnrs, fg_ssims, full_psnrs, full_ssims, sharp_ratios = [], [], [], [], []
    fg_preds, fg_gts = [], []
    crops_pred, crops_gt = [], []

    for p, g, m in zip(preds, gts, masks):
        fg_p = composite_gray(p, m)
        fg_g = composite_gray(g, m)
        fg_preds.append(fg_p)
        fg_gts.append(fg_g)
        fg_psnrs.append(masked_psnr(p, g, m))
        fg_ssims.append(float(structural_similarity(fg_p, fg_g, channel_axis=2, data_range=255)))
        sharp_ratios.append(laplacian_var(p, m) / max(laplacian_var(g, m), 1e-6))
        crops_pred.append(crop_fg_square(p, m, out_size=224))
        crops_gt.append(crop_fg_square(g, m, out_size=224))
        if compute_full_frame:
            full_psnrs.append(masked_psnr(p, g, None))
            full_ssims.append(float(structural_similarity(p, g, channel_axis=2, data_range=255)))

    fg_lpips = models.lpips_list(fg_preds, fg_gts)
    crop_lpips = models.lpips_list(crops_pred, crops_gt)

    ref_clip = models.clip_embed([ref_i0_crop_224])
    pred_clip = models.clip_embed(crops_pred)
    gt_clip = models.clip_embed(crops_gt)
    clip_i_gt = F.cosine_similarity(pred_clip, gt_clip, dim=-1).cpu().tolist()
    clip_i_ref = F.cosine_similarity(pred_clip, ref_clip.expand_as(pred_clip), dim=-1).cpu().tolist()

    ref_dino = models.dino_embed([ref_i0_crop_224])
    pred_dino = models.dino_embed(crops_pred)
    gt_dino = models.dino_embed(crops_gt)
    dino_i_gt = F.cosine_similarity(pred_dino, gt_dino, dim=-1).cpu().tolist()
    dino_i_ref = F.cosine_similarity(pred_dino, ref_dino.expand_as(pred_dino), dim=-1).cpu().tolist()

    e_warp = compute_optical_flow_warp_error(preds, gts, masks)
    seam_ratio = compute_max_seam_ratio(preds, masks)

    mid = n // 2
    result = {
        "frames": n,
        "fg_psnr": float(np.nanmean(fg_psnrs)),
        "fg_ssim": float(np.mean(fg_ssims)),
        "fg_lpips": float(np.mean(fg_lpips)),
        "crop_lpips": float(np.mean(crop_lpips)),
        "dino_i": float(np.mean(dino_i_gt)),
        "dino_i_ref": float(np.mean(dino_i_ref)),
        "clip_i": float(np.mean(clip_i_gt)),
        "clip_i_ref": float(np.mean(clip_i_ref)),
        "sharpness_ratio": float(np.mean(sharp_ratios)),
        "e_warp_px": e_warp,
        "max_seam_ratio": seam_ratio,
        "slot_fg_psnr": {
            "init": float(fg_psnrs[0]),
            "mid": float(fg_psnrs[mid]),
            "end": float(fg_psnrs[-1]),
            "second_half_mean": float(np.nanmean(fg_psnrs[mid:])),
        },
        "per_frame_fg_psnr": [round(float(x), 4) for x in fg_psnrs],
    }
    if compute_full_frame:
        result["full_psnr"] = float(np.mean(full_psnrs))
        result["full_ssim"] = float(np.mean(full_ssims))
    return result


def evaluate_orbit_sequence(
    models: MetricModels,
    orbit_frames: List[np.ndarray],
    orbit_masks: Optional[List[np.ndarray]],
    ref_i0_crop_224: np.ndarray,
) -> Dict:
    if not orbit_frames:
        return {}
    if orbit_masks is None:
        # Infer foreground as non-neutral-gray pixels if explicit alpha not provided
        orbit_masks = [(np.abs(f.astype(np.int16) - GRAY).max(axis=2) > 8) for f in orbit_frames]
    crops = [crop_fg_square(f, m, out_size=224) for f, m in zip(orbit_frames, orbit_masks)]
    ref_dino = models.dino_embed([ref_i0_crop_224])
    orb_dino = models.dino_embed(crops)
    ref_clip = models.clip_embed([ref_i0_crop_224])
    orb_clip = models.clip_embed(crops)

    dino_ref = F.cosine_similarity(orb_dino, ref_dino.expand_as(orb_dino), dim=-1).cpu().tolist()
    clip_ref = F.cosine_similarity(orb_clip, ref_clip.expand_as(orb_clip), dim=-1).cpu().tolist()
    adj_dino = (
        F.cosine_similarity(orb_dino[:-1], orb_dino[1:], dim=-1).cpu().tolist()
        if len(crops) > 1 else [1.0]
    )
    return {
        "frames": len(orbit_frames),
        "orbit_dino_i": float(np.mean(dino_ref)),
        "orbit_clip_i": float(np.mean(clip_ref)),
        "orbit_adj_dino_smoothness": float(np.mean(adj_dino)),
    }


def evaluate_scene_predictions(
    models: MetricModels,
    benchmark_clip: Path,
    pred_views: Dict[str, Path],
    orbit_dir: Optional[Path] = None,
    orbit_mask_dir: Optional[Path] = None,
) -> Dict:
    benchmark_clip = Path(benchmark_clip).resolve()
    ref_path = benchmark_clip / "ref_camA_f0.png"
    if not ref_path.exists():
        ref_path = benchmark_clip / "gt/camA/00000.png"
    ref_rgb = cv2.cvtColor(cv2.imread(str(ref_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask0_dir = benchmark_clip / "eval_masks/camA"
    m0 = load_eval_masks(mask0_dir, 1)[0]
    ref_crop_224 = crop_fg_square(ref_rgb, m0, out_size=224)

    per_view = {}
    for view_tag, pred_dir in sorted(pred_views.items()):
        if not Path(pred_dir).exists():
            continue
        gt_dir = benchmark_clip / "gt" / view_tag
        mask_dir = benchmark_clip / "eval_masks" / view_tag
        if not gt_dir.exists() or not mask_dir.exists():
            continue
        preds = load_rgb_frames(pred_dir)
        gts = load_rgb_frames(gt_dir)
        masks = load_eval_masks(mask_dir, min(len(preds), len(gts)))
        per_view[view_tag] = evaluate_view_sequence(
            models=models,
            pred_frames=preds,
            gt_frames=gts,
            eval_masks=masks,
            ref_i0_crop_224=ref_crop_224,
            compute_full_frame=(view_tag == "camA"),
        )

    same_metrics = per_view.get("camA")
    cross_list = [v for k, v in per_view.items() if k != "camA"]
    cross_summary = {}
    if cross_list:
        for key in ("fg_psnr", "fg_ssim", "fg_lpips", "crop_lpips", "dino_i", "dino_i_ref",
                    "clip_i", "clip_i_ref", "sharpness_ratio", "e_warp_px", "max_seam_ratio"):
            cross_summary[key] = float(np.mean([item[key] for item in cross_list]))

    orbit_summary = {}
    if orbit_dir is not None and Path(orbit_dir).exists():
        orb_frames = load_rgb_frames(orbit_dir)
        orb_masks = None
        if orbit_mask_dir is not None and Path(orbit_mask_dir).exists():
            alpha_paths = sorted(Path(orbit_mask_dir).glob("alpha_*.png"))
            if len(alpha_paths) >= len(orb_frames):
                orb_masks = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 32 for p in alpha_paths[:len(orb_frames)]]
        orbit_summary = evaluate_orbit_sequence(models, orb_frames, orb_masks, ref_crop_224)

    return {
        "benchmark_clip": str(benchmark_clip),
        "same_view": same_metrics,
        "cross_view_mean": cross_summary,
        "orbit": orbit_summary,
        "views": per_view,
    }


def format_markdown_report(title: str, methods_results: Dict[str, Dict]) -> str:
    lines = [
        f"# {title}",
        "",
        "| Method | Same FG-PSNR↑ | Same FG-SSIM↑ | Same FG-LPIPS↓ | Same DINO-I↑ | Same E_warp↓ | Cross FG-PSNR↑ | Cross FG-SSIM↑ | Cross FG-LPIPS↓ | Cross DINO-I↑ | Cross CLIP-I↑ | Orbit DINO-I↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, res in methods_results.items():
        s = res.get("same_view") or {}
        c = res.get("cross_view_mean") or {}
        o = res.get("orbit") or {}
        fmt = lambda d, k, p=4: f"{d[k]:.{p}f}" if k in d and d[k] is not None else "—"
        lines.append(
            f"| {m_name} | {fmt(s, 'fg_psnr', 2)} | {fmt(s, 'fg_ssim', 4)} | {fmt(s, 'fg_lpips', 4)} "
            f"| {fmt(s, 'dino_i', 4)} | {fmt(s, 'e_warp_px', 2)} | {fmt(c, 'fg_psnr', 2)} "
            f"| {fmt(c, 'fg_ssim', 4)} | {fmt(c, 'fg_lpips', 4)} | {fmt(c, 'dino_i', 4)} "
            f"| {fmt(c, 'clip_i', 4)} | {fmt(o, 'orbit_dino_i', 4)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Unified public benchmark evaluator.")
    ap.add_argument("--benchmark-clip", type=Path, required=True)
    ap.add_argument("--method", action="append", required=True,
                    help="name=path_to_pred_root (pred_root has camA, camB, ... subdirs; or camA/coarse)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--title", default="Unified Benchmark Evaluation")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    started = time.time()
    models = MetricModels(device=args.device)
    all_results = {}
    for spec in args.method:
        name, root_str = spec.split("=", 1)
        root = Path(root_str).resolve()
        pred_views = {}
        for tag in ("camA", "camB", "camC", "camD"):
            for sub in (root / tag / "pred_rgb", root / tag / "rgb", root / tag / "coarse", root / tag):
                if sub.exists() and sub.is_dir() and (list(sub.glob("*.png")) or list(sub.glob("*.jpg"))):
                    pred_views[tag] = sub
                    break
        orbit_dir, orbit_mask_dir = None, None
        for o_cand in (root / "orbit/pred_rgb", root / "orbit/rgb", root / "orbit/coarse", root / "orbit", root / "camC_orbit/rgb"):
            if o_cand.exists() and o_cand.is_dir() and list(o_cand.glob("*.png")):
                orbit_dir = o_cand
                orbit_mask_dir = o_cand
                break
        all_results[name] = evaluate_scene_predictions(
            models=models,
            benchmark_clip=args.benchmark_clip,
            pred_views=pred_views,
            orbit_dir=orbit_dir,
            orbit_mask_dir=orbit_mask_dir,
        )

    payload = {
        "title": args.title,
        "benchmark_clip": str(args.benchmark_clip.resolve()),
        "elapsed_sec": round(time.time() - started, 2),
        "methods": all_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.out_md.write_text(format_markdown_report(args.title, all_results), encoding="utf-8")
    print(args.out_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
