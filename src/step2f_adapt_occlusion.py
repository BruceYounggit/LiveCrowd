#!/usr/bin/env python3
"""Visibility-masked appearance adaptation for isolated LHM++ reconstructions."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from scipy.spatial import cKDTree

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from step2e_evaluate_occlusion import AB, OUT, align_person, load_ply, metrics, render
from step3_lbs import build_model
from pipeline_utils import discover_persons


def logit(x, eps=1e-4):
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x)).astype(np.float32)


def save_adapted(path, xyz, quat, scale, opacity, color, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, xyz=xyz, quat=quat, scale=scale, opacity=opacity,
                        color=color, info=json.dumps(info))
    json.dump(info, open(path.with_suffix(".json"), "w"), indent=1)


def adapt(person, variant, shape, steps, color_lr, opacity_lr, seed,
          delta_limit, graph_weight, prior_weight, holdout_every, perceptual_weight):
    torch.manual_seed(seed)
    np.random.seed(seed)
    run_dir = AB / "runs" / f"{variant}_{shape}" / person
    dst = AB / "adapted" / f"{variant}_{shape}" / f"{person}.npz"
    if dst.exists():
        print("exists", dst)
        return

    cams = json.load(open(OUT / "gt/cameras.json"))["cams"]
    cam = cams["camA"]
    w2c = np.asarray(cam["w2c"], np.float32)
    K = np.asarray(cam["K_out"], np.float32)
    width, height = cam["out_size"]
    model = build_model("cuda")
    xyz_cam, quat, scale, opacity, color = load_ply(run_dir / "posed.ply")
    xyz, keep, alignment = align_person(model, person, xyz_cam, cam)
    xyz = xyz[keep]
    quat, scale, opacity, color = quat[keep], scale[keep], opacity[keep], color[keep]
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)

    gt = cv2.imread(str(OUT / "gt/camA/00000.png"))[:, :, ::-1].astype(np.float32) / 255.0
    bg = cv2.imread(str(OUT / "assets_3dgs/bg_camA.png"))[:, :, ::-1].astype(np.float32) / 255.0
    visible = cv2.imread(str(OUT / f"masks/{person}.png"), cv2.IMREAD_GRAYSCALE) > 0
    geom = np.load(OUT / "masks/geom.npz")
    solo = np.isfinite(geom[f"z_{person}"])
    rgb_mask = cv2.erode(visible.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    yy, xx = np.indices(visible.shape)
    holdout = rgb_mask & (holdout_every > 0) & (((xx + yy) % holdout_every) == 0)
    rgb_mask &= ~holdout
    ys, xs = np.where(solo)
    x0, x1 = max(0, xs.min() - 24), min(width, xs.max() + 25)
    y0, y1 = max(0, ys.min() - 24), min(height, ys.max() + 25)
    region = np.zeros_like(solo)
    region[y0:y1, x0:x1] = True

    tensors = [torch.from_numpy(x).cuda() for x in (xyz, quat, scale)]
    graph_dist, graph_idx = cKDTree(xyz).query(xyz, k=9)
    edge_a = torch.from_numpy(np.repeat(np.arange(len(xyz)), 8)).cuda()
    edge_b = torch.from_numpy(graph_idx[:, 1:].reshape(-1)).cuda()
    edge_w = torch.from_numpy(np.exp(-((graph_dist[:, 1:] / 0.03) ** 2)).reshape(-1)).cuda()
    edge_w /= edge_w.sum() + 1e-12
    base_opacity = torch.from_numpy(opacity).cuda()
    base_color = torch.from_numpy(color).cuda()
    base_opacity_logit = torch.from_numpy(logit(opacity)).cuda()
    base_color_logit = torch.from_numpy(logit(color)).cuda()
    color_delta_raw = torch.nn.Parameter(torch.zeros_like(base_color))
    opacity_delta_raw = torch.nn.Parameter(torch.zeros_like(base_opacity))
    optimizer = torch.optim.Adam([
        {"params": [color_delta_raw], "lr": color_lr},
        {"params": [opacity_delta_raw], "lr": opacity_lr},
    ])
    viewmat = torch.from_numpy(w2c)[None].cuda()
    K_t = torch.from_numpy(K)[None].cuda()
    target = torch.from_numpy(gt).cuda()
    background = torch.from_numpy(bg).cuda()
    rgb_mask_t = torch.from_numpy(rgb_mask).cuda()
    visible_t = torch.from_numpy(visible).cuda()
    solo_t = torch.from_numpy(solo).cuda()
    region_t = torch.from_numpy(region).cuda()
    lp_target = target.clone()
    lp_target[~rgb_mask_t] = 0.5
    lp_slice = (slice(y0, y1), slice(x0, x1))
    lp_target = lp_target[lp_slice]

    import lpips
    perceptual = lpips.LPIPS(net="alex").cuda().eval()
    for parameter in perceptual.parameters():
        parameter.requires_grad_(False)

    def forward():
        color_delta = delta_limit * torch.tanh(color_delta_raw / delta_limit)
        opacity_delta = delta_limit * torch.tanh(opacity_delta_raw / delta_limit)
        colors = torch.sigmoid(base_color_logit + color_delta)
        opacities = torch.sigmoid(base_opacity_logit + opacity_delta)
        rgb, alpha, _ = rasterization(
            tensors[0], tensors[1], tensors[2], opacities, colors,
            viewmat, K_t, width, height, near_plane=0.05, far_plane=30.0,
            sh_degree=None, render_mode="RGB")
        rgb = rgb[0].clamp(0, 1) + background * (1 - alpha[0])
        alpha = alpha[0, ..., 0]
        return rgb, alpha, colors, opacities, color_delta, opacity_delta

    history = []
    snapshot_steps = {step for step in (50, 100, 150, 200, 300, 500) if 0 < step <= steps}
    for step in range(steps + 1):
        rgb, alpha, colors, opacities, color_delta, opacity_delta = forward()
        if step % 50 == 0 or step == steps:
            pred = rgb.detach().cpu().numpy()
            alpha_np = alpha.detach().cpu().numpy()
            row = metrics(pred, gt * 255.0, visible, alpha_np, perceptual)
            if holdout.any():
                row["holdout_psnr"] = metrics(pred, gt * 255.0, holdout, alpha_np, perceptual)["psnr"]
            row.update(step=step, loss=None)
            history.append(row)
            print(person, variant, shape, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        if step in snapshot_steps:
            snapshot = AB / "adapted_steps" / f"{variant}_{shape}" / f"{person}_s{step:03d}.npz"
            save_adapted(snapshot, xyz, quat, scale, opacities.detach().cpu().numpy(),
                         colors.detach().cpu().numpy(), dict(step=step))
        if step == steps:
            break

        optimizer.zero_grad(set_to_none=True)
        rgb_loss = torch.abs(rgb - target)[rgb_mask_t].mean()
        pred_dx = torch.abs(rgb[:, 1:] - rgb[:, :-1])
        gt_dx = torch.abs(target[:, 1:] - target[:, :-1])
        pred_dy = torch.abs(rgb[1:] - rgb[:-1])
        gt_dy = torch.abs(target[1:] - target[:-1])
        dx_mask = rgb_mask[:, 1:] & rgb_mask[:, :-1]
        dy_mask = rgb_mask[1:] & rgb_mask[:-1]
        gradient_loss = 0.5 * (torch.abs(pred_dx - gt_dx)[dx_mask].mean() +
                               torch.abs(pred_dy - gt_dy)[dy_mask].mean())
        alpha_l1 = torch.abs(alpha - solo_t.float())[region_t].mean()
        alpha_bce = F.binary_cross_entropy(alpha.clamp(1e-5, 1 - 1e-5)[region_t],
                                           solo_t.float()[region_t])
        color_reg = color_delta.square().mean()
        opacity_reg = opacity_delta.square().mean()
        color_graph = (((color_delta[edge_a] - color_delta[edge_b]).square().mean(1)) * edge_w).sum()
        opacity_graph = (((opacity_delta[edge_a] - opacity_delta[edge_b]).square()) * edge_w).sum()
        lp_pred = rgb[lp_slice].clone()
        lp_pred[~rgb_mask_t[lp_slice]] = 0.5
        perceptual_loss = perceptual((lp_pred.permute(2, 0, 1)[None] * 2 - 1),
                                     (lp_target.permute(2, 0, 1)[None] * 2 - 1)).mean()
        loss = (rgb_loss + 0.2 * gradient_loss + 0.1 * alpha_l1 + 0.05 * alpha_bce +
                perceptual_weight * perceptual_loss + graph_weight * (color_graph + 0.5 * opacity_graph) +
                prior_weight * (color_reg + 0.5 * opacity_reg))
        loss.backward()
        optimizer.step()

    rgb, alpha, colors, opacities, _, _ = forward()
    info = dict(person=person, variant=variant, shape=shape, steps=steps,
                color_lr=color_lr, opacity_lr=opacity_lr, seed=seed,
                delta_limit=delta_limit, graph_weight=graph_weight,
                prior_weight=prior_weight, holdout_every=holdout_every,
                perceptual_weight=perceptual_weight,
                alignment=alignment, visible_pixels=int(visible.sum()),
                history=history, train_view="camA")
    save_adapted(dst, xyz, quat, scale, opacities.detach().cpu().numpy(),
                 colors.detach().cpu().numpy(), info)
    final = metrics(rgb.detach().cpu().numpy(), gt * 255.0, visible,
                    alpha.detach().cpu().numpy(), perceptual)
    print("saved", dst, final, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="all")
    parser.add_argument("--variant", default="visible_dcr", choices=("visible_dcr", "visible_square", "baseline"))
    parser.add_argument("--shape", default="given", choices=("pred", "given"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--color-lr", type=float, default=0.03)
    parser.add_argument("--opacity-lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--delta-limit", type=float, default=1.0)
    parser.add_argument("--graph-weight", type=float, default=5.0)
    parser.add_argument("--prior-weight", type=float, default=0.05)
    parser.add_argument("--holdout-every", type=int, default=5)
    parser.add_argument("--perceptual-weight", type=float, default=0.05)
    parser.add_argument("--use-multiview-refiner", action="store_true")
    parser.add_argument("--multiview-input-root", default=str(OUT / "multiview_refiner_inputs"))
    parser.add_argument("--multiview-pseudo-root", default=str(OUT / "multiview_refiner_pseudo_gt"))
    parser.add_argument("--multiview-output-dir", default=str(AB / "adapted_multiview"))
    parser.add_argument("--color-prior-weight", type=float, default=None)
    parser.add_argument("--train-scale", action="store_true")
    parser.add_argument("--scale-lr", type=float, default=0.001)
    parser.add_argument("--scale-delta-limit", type=float, default=0.05)
    parser.add_argument("--plate-weight", type=float, default=0.0)
    parser.add_argument("--cam-loss-weight", type=float, default=2.0)
    parser.add_argument("--alpha-supervision", choices=("smplx", "sam2"), default="smplx")
    parser.add_argument("--scale-delta-min", type=float, default=None)
    parser.add_argument("--scale-delta-max", type=float, default=None)
    parser.add_argument("--train-delta-xyz", action="store_true")
    parser.add_argument("--delta-xyz-limit", type=float, default=0.025)
    parser.add_argument("--delta-xyz-init-radial", type=float, default=0.0)
    parser.add_argument("--pseudo-alpha-supervision", choices=("smplx", "background"), default="smplx")
    parser.add_argument("--cam-alpha-weight", type=float, default=1.0)
    parser.add_argument("--global-scale", action="store_true")
    parser.add_argument("--global-scale-lr", type=float, default=None)
    parser.add_argument("--global-scale-init", type=float, default=0.0)
    parser.add_argument("--auto-clothing-prior", action="store_true")
    parser.add_argument("--clothing-area-ratio-threshold", type=float, default=1.15)
    parser.add_argument("--clothing-global-scale-init", type=float, default=0.5)
    parser.add_argument("--clothing-delta-xyz", type=float, default=0.025)
    parser.add_argument("--other-dilation", type=int, default=0,
                        help="ellipse kernel size for dilating other-person masks "
                             "in step2f visible supervision")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    available_persons = discover_persons()
    if args.person != "all" and args.person not in available_persons:
        parser.error(f"unknown person: {args.person}")
    persons = available_persons if args.person == "all" else (args.person,)
    for person in persons:
        if args.use_multiview_refiner:
            from step2f_multiview_distill import adapt_multiview
            if args.force:
                (Path(args.multiview_output_dir) / f"{person}.npz").unlink(missing_ok=True)
            adapt_multiview(person, args.steps, args.color_lr, args.opacity_lr, args.seed,
                            args.delta_limit, args.graph_weight, args.prior_weight,
                            args.holdout_every, args.perceptual_weight,
                            Path(args.multiview_input_root), Path(args.multiview_pseudo_root),
                            output_dir=Path(args.multiview_output_dir),
                            color_prior_weight=args.color_prior_weight,
                            train_scale=args.train_scale, scale_lr=args.scale_lr,
                            scale_delta_limit=args.scale_delta_limit, plate_weight=args.plate_weight,
                            cam_loss_weight=args.cam_loss_weight, alpha_supervision=args.alpha_supervision,
                            scale_delta_min=args.scale_delta_min, scale_delta_max=args.scale_delta_max,
                            train_delta_xyz=args.train_delta_xyz, delta_xyz_limit=args.delta_xyz_limit,
                            pseudo_alpha_supervision=args.pseudo_alpha_supervision,
                            cam_alpha_weight=args.cam_alpha_weight, global_scale=args.global_scale,
                            global_scale_lr=args.global_scale_lr, global_scale_init=args.global_scale_init,
                            delta_xyz_init_radial=args.delta_xyz_init_radial,
                            auto_clothing_prior=args.auto_clothing_prior,
                            clothing_area_ratio_threshold=args.clothing_area_ratio_threshold,
                            clothing_global_scale_init=args.clothing_global_scale_init,
                            clothing_delta_xyz=args.clothing_delta_xyz,
                            other_dilation=args.other_dilation)
        else:
            if args.force:
                (AB / "adapted" / f"{args.variant}_{args.shape}" / f"{person}.npz").unlink(missing_ok=True)
            adapt(person, args.variant, args.shape, args.steps, args.color_lr,
                  args.opacity_lr, args.seed, args.delta_limit, args.graph_weight,
                  args.prior_weight, args.holdout_every, args.perceptual_weight)


if __name__ == "__main__":
    main()
