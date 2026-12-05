#!/usr/bin/env python3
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
from step2e_evaluate_occlusion import AB, OUT, align_person, load_ply, metrics, rotate_quaternions
from step2f_adapt_occlusion import logit, save_adapted
from step3_lbs import build_model
from pipeline_utils import discover_persons, load_sam2_rgb_masks, union_mask


def load_view(input_meta, pseudo_root, person, device, pseudo_alpha_supervision="smplx"):
    target_path = pseudo_root / person / input_meta["view_name"] / "pseudo_gt_rgb.jpg"
    mask_path = Path(input_meta["mask"])
    target = cv2.imread(str(target_path))[:, :, ::-1].astype(np.float32) / 255.0
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
    alpha_region = F.max_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None],
                                49, stride=1, padding=24)[0, 0].bool()
    alpha_target = mask
    if pseudo_alpha_supervision == "background":
        alpha_path = Path(input_meta["alpha"])
        soft_alpha = cv2.imread(str(alpha_path), cv2.IMREAD_GRAYSCALE) > 127
        foreground = torch.from_numpy(soft_alpha.astype(np.float32))[None, None]
        forbidden = F.max_pool2d(foreground, 65, stride=1, padding=32)[0, 0].bool()
        alpha_region = ~forbidden
        alpha_target = np.zeros_like(mask)
        mask = cv2.dilate(soft_alpha.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    w2c = torch.from_numpy(np.asarray(input_meta["w2c"], np.float32))[None].to(device)
    K = torch.from_numpy(np.asarray(input_meta["K"], np.float32))[None].to(device)
    return {"w2c": w2c, "K": K, "width": int(input_meta["size"][0]),
            "height": int(input_meta["size"][1]), "target": torch.from_numpy(target).to(device),
            "mask": torch.from_numpy(mask).to(device), "alpha_region": alpha_region.to(device),
            "alpha_target": torch.from_numpy(alpha_target).to(device),
            "background": torch.full((int(input_meta["size"][1]), int(input_meta["size"][0]), 3), 0.5, device=device),
            "name": input_meta["view_name"]}


def resolve_auto_clothing_prior(area_ratio, threshold, global_scale_init=0.5, delta_xyz=0.025):
    enabled = area_ratio > threshold
    return {
        "global_scale": enabled,
        "global_scale_init": global_scale_init if enabled else 0.0,
        "train_delta_xyz": enabled,
        "delta_xyz_init_radial": delta_xyz if enabled else 0.0,
    }


def adapt_multiview(person, steps, color_lr, opacity_lr, seed, delta_limit, graph_weight,
                    prior_weight, holdout_every, perceptual_weight, input_root, pseudo_root,
                    output_dir=None, color_prior_weight=None, train_scale=False,
                    scale_lr=0.001, scale_delta_limit=0.05, plate_weight=0.0,
                    cam_loss_weight=2.0, alpha_supervision="smplx",
                    scale_delta_min=None, scale_delta_max=None, train_delta_xyz=False,
                    delta_xyz_limit=0.025, pseudo_alpha_supervision="smplx",
                    cam_alpha_weight=1.0, global_scale=False, global_scale_lr=None,
                    global_scale_init=0.0, delta_xyz_init_radial=0.0,
                    auto_clothing_prior=False, clothing_area_ratio_threshold=1.15,
                    clothing_global_scale_init=0.5, clothing_delta_xyz=0.025,
                    other_dilation=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    run_dir = AB / "runs/visible_dcr_given" / person
    adapted_root = Path(output_dir) if output_dir else AB / "adapted_multiview"
    dst = adapted_root / f"{person}.npz"
    if dst.exists():
        print("exists", dst)
        return
    cams = json.loads((OUT / "gt/cameras.json").read_text())["cams"]
    cam = cams["camA"]
    w2c = np.asarray(cam["w2c"], np.float32)
    K = np.asarray(cam["K_out"], np.float32)
    width, height = cam["out_size"]
    model = build_model("cuda")
    xyz_cam, quat, scale, opacity, color = load_ply(run_dir / "posed.ply")
    xyz, keep, alignment = align_person(model, person, xyz_cam, cam)
    xyz = xyz[keep]
    quat, scale, opacity, color = quat[keep], scale[keep], opacity[keep], color[keep]
    quat = rotate_quaternions(quat, alignment["rotation"])
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)

    gt = cv2.imread(str(OUT / "gt/camA/00000.png"))[:, :, ::-1].astype(np.float32) / 255.0
    bg_path = OUT / "assets_3dgs/bg_camA.png"
    if not bg_path.exists():
        bg_path = OUT / "runs/run_bg_strict/camA_i0_inpaint.png"
    bg = cv2.imread(str(bg_path))[:, :, ::-1].astype(np.float32) / 255.0
    visible = cv2.imread(str(OUT / f"masks/{person}.png"), cv2.IMREAD_GRAYSCALE) > 0
    geom = np.load(OUT / "masks/geom.npz")
    solo = np.isfinite(geom[f"z_{person}"])
    other_union = np.zeros_like(solo)
    if alpha_supervision == "sam2":
        sam2 = load_sam2_rgb_masks(OUT, "camA", 0, discover_persons(OUT), required=True)
        names = list(sam2)
        collapsed = False
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                inter = int((sam2[names[i]] & sam2[names[j]]).sum())
                smaller = min(int(sam2[names[i]].sum()), int(sam2[names[j]].sum()))
                if smaller and inter / smaller > 0.85:
                    collapsed = True
        if collapsed:
            raw_dir = OUT / "masks/raw"
            if not all((raw_dir / f"{name}.png").exists() for name in names):
                raise RuntimeError(f"collapsed SAM2 masks for {person} without masks/raw fallback")
            for name in names:
                sam2[name] = cv2.imread(str(raw_dir / f"{name}.png"), cv2.IMREAD_GRAYSCALE) > 0
            print(f"collapsed SAM2 masks -> owner-resolved masks/raw for {person}", flush=True)
        visible = sam2[person].copy()
        other_union = union_mask([mask for name, mask in sam2.items() if name != person])
        if other_dilation > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (other_dilation, other_dilation))
            other_union = cv2.dilate(other_union.astype(np.uint8), kernel) > 0
        visible &= ~other_union
        alpha_target = sam2[person]
        valid_alpha = ~other_union
        if not visible.any():
            raise RuntimeError(f"empty camA visible mask for {person} after other_dilation={other_dilation}")
    else:
        alpha_target = solo
        valid_alpha = np.ones_like(solo)
    auto_prior_ratio = None
    if auto_clothing_prior:
        if alpha_supervision != "sam2":
            raise ValueError("auto_clothing_prior requires alpha_supervision='sam2'")
        auto_prior_ratio = float(alpha_target.sum() / max(solo.sum(), 1))
        auto_prior = resolve_auto_clothing_prior(
            auto_prior_ratio, clothing_area_ratio_threshold,
            clothing_global_scale_init, clothing_delta_xyz)
        global_scale = auto_prior["global_scale"]
        global_scale_init = auto_prior["global_scale_init"]
        global_scale_lr = 0.0 if global_scale else global_scale_lr
        train_delta_xyz = auto_prior["train_delta_xyz"]
        delta_xyz_init_radial = auto_prior["delta_xyz_init_radial"]
        delta_xyz_limit = clothing_delta_xyz if train_delta_xyz else delta_xyz_limit
    rgb_mask = cv2.erode(visible.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    yy, xx = np.indices(visible.shape)
    holdout = (rgb_mask & (((xx + yy) % holdout_every) == 0)) if holdout_every > 0 else np.zeros_like(rgb_mask)
    rgb_mask &= ~holdout
    ys, xs = np.where(alpha_target | solo)
    x0, x1 = max(0, xs.min() - 24), min(width, xs.max() + 25)
    y0, y1 = max(0, ys.min() - 24), min(height, ys.max() + 25)
    region = np.zeros_like(solo)
    region[y0:y1, x0:x1] = True
    region &= valid_alpha

    tensors = [torch.from_numpy(x).cuda() for x in (xyz, quat)]
    base_scale = torch.from_numpy(scale).cuda()
    scale_delta_raw = torch.nn.Parameter(torch.zeros_like(base_scale)) if train_scale else None
    global_scale_raw = torch.nn.Parameter(torch.tensor(global_scale_init, device="cuda")) if global_scale else None
    xyz_delta_raw = torch.nn.Parameter(torch.zeros_like(tensors[0])) if train_delta_xyz else None
    graph_dist, graph_idx = cKDTree(xyz).query(xyz, k=9)
    edge_a = torch.from_numpy(np.repeat(np.arange(len(xyz)), 8)).cuda()
    edge_b = torch.from_numpy(graph_idx[:, 1:].reshape(-1)).cuda()
    neighbor_count = torch.zeros((len(xyz), 1), device="cuda").index_add_(
        0, edge_b, torch.ones_like(edge_b[:, None], dtype=tensors[0].dtype)).clamp_min(1)
    if xyz_delta_raw is not None and delta_xyz_init_radial > 0:
        with torch.no_grad():
            direction = torch.zeros_like(tensors[0])
            direction[:, :2] = tensors[0][:, :2] - tensors[0][:, :2].mean(0)
            direction = F.normalize(direction, dim=1)
            xyz_delta_raw.copy_(direction * (delta_xyz_limit * 20))
    edge_w = torch.from_numpy(np.exp(-((graph_dist[:, 1:] / 0.03) ** 2)).reshape(-1)).cuda()
    edge_w /= edge_w.numel()
    base_opacity = torch.from_numpy(opacity).cuda()
    base_color = torch.from_numpy(color).cuda()
    base_opacity_logit = torch.from_numpy(logit(opacity)).cuda()
    base_color_logit = torch.from_numpy(logit(color)).cuda()
    color_delta_raw = torch.nn.Parameter(torch.zeros_like(base_color))
    opacity_delta_raw = torch.nn.Parameter(torch.zeros_like(base_opacity))
    optimizer_params = [
        {"params": [color_delta_raw], "lr": color_lr},
        {"params": [opacity_delta_raw], "lr": opacity_lr},
    ]
    if train_scale:
        optimizer_params.append({"params": [scale_delta_raw], "lr": scale_lr})
    if global_scale_raw is not None:
        optimizer_params.append({"params": [global_scale_raw], "lr": global_scale_lr if global_scale_lr is not None else scale_lr})
    if train_delta_xyz:
        optimizer_params.append({"params": [xyz_delta_raw], "lr": scale_lr})
    optimizer = torch.optim.Adam(optimizer_params)
    target = torch.from_numpy(gt).cuda()
    background = torch.from_numpy(bg).cuda()
    rgb_mask_t = torch.from_numpy(rgb_mask).cuda()
    visible_t = torch.from_numpy(visible).cuda()
    alpha_target_t = torch.from_numpy(alpha_target).cuda()
    region_t = torch.from_numpy(region).cuda()

    metadata = json.loads((input_root / person / "metadata.json").read_text())
    view_meta = []
    for view in metadata["views"]:
        item = dict(view)
        item["view_name"] = f"view_{view['view']:02d}"
        view_meta.append(item)
    views = [load_view(item, pseudo_root, person, "cuda", pseudo_alpha_supervision) for item in view_meta]

    import lpips
    perceptual = lpips.LPIPS(net="alex").cuda().eval()
    perceptual.requires_grad_(False)

    def forward(view):
        color_delta = delta_limit * torch.tanh(color_delta_raw / delta_limit)
        opacity_delta = delta_limit * torch.tanh(opacity_delta_raw / delta_limit)
        colors = torch.sigmoid(base_color_logit + color_delta)
        opacities = torch.sigmoid(base_opacity_logit + opacity_delta)
        if scale_delta_raw is None:
            scales = base_scale
        elif scale_delta_min is not None and scale_delta_max is not None:
            def bounded(raw):
                return torch.where(raw < 0,
                                   scale_delta_min * torch.tanh(raw / abs(scale_delta_min)),
                                   scale_delta_max * torch.tanh(raw / scale_delta_max))
            scale_delta = bounded(scale_delta_raw)
            if global_scale_raw is not None:
                scale_delta = torch.clamp(scale_delta + bounded(global_scale_raw),
                                          scale_delta_min, scale_delta_max)
            scales = base_scale * torch.exp(scale_delta)
        else:
            scales = base_scale * torch.exp(
                scale_delta_limit * torch.tanh(scale_delta_raw / scale_delta_limit))
        if xyz_delta_raw is None:
            xyz = tensors[0]
        else:
            neighbor = torch.zeros_like(xyz_delta_raw).index_add_(0, edge_b, xyz_delta_raw[edge_a])
            smooth = 0.5 * xyz_delta_raw + 0.5 * neighbor / neighbor_count
            xyz = tensors[0] + delta_xyz_limit * F.normalize(smooth, dim=1) * torch.tanh(smooth.norm(dim=1) / delta_xyz_limit)[:, None]
        rgb, alpha, _ = rasterization(
            xyz, tensors[1], scales, opacities, colors,
            view["w2c"], view["K"], view["width"], view["height"],
            near_plane=0.05, far_plane=30.0, sh_degree=None, render_mode="RGB")
        rgb = rgb[0].clamp(0, 1) + view["background"] * (1 - alpha[0])
        alpha = alpha[0, ..., 0]
        return rgb, alpha, colors, opacities, color_delta, opacity_delta, scales, xyz

    cam_view = {"w2c": torch.from_numpy(w2c)[None].cuda(), "K": torch.from_numpy(K)[None].cuda(),
                "width": width, "height": height, "target": target, "mask": visible_t,
                "background": background, "name": "camA", "alpha_target": alpha_target_t,
                "alpha_region": region_t}

    def image_loss(rgb, alpha, view, mask, alpha_weight=1.0):
        target_view = view["target"]
        rgb_l1 = torch.abs(rgb - target_view)[mask].mean()
        pred_dx = torch.abs(rgb[:, 1:] - rgb[:, :-1])
        gt_dx = torch.abs(target_view[:, 1:] - target_view[:, :-1])
        pred_dy = torch.abs(rgb[1:] - rgb[:-1])
        gt_dy = torch.abs(target_view[1:] - target_view[:-1])
        dx_mask = mask[:, 1:] & mask[:, :-1]
        dy_mask = mask[1:] & mask[:-1]
        gradient = 0.5 * (torch.abs(pred_dx - gt_dx)[dx_mask].mean() +
                          torch.abs(pred_dy - gt_dy)[dy_mask].mean())
        alpha_target = view.get("alpha_target", mask)
        alpha_region = view.get("alpha_region", mask)
        alpha_l1 = torch.abs(alpha - alpha_target.float())[alpha_region].mean()
        alpha_bce = F.binary_cross_entropy(alpha.clamp(1e-5, 1 - 1e-5)[alpha_region],
                                           alpha_target.float()[alpha_region])
        ys, xs = torch.where(mask)
        if len(xs) == 0:
            return rgb_l1 + 0.2 * gradient + alpha_weight * (0.1 * alpha_l1 + 0.05 * alpha_bce)
        sx0, sx1 = max(0, int(xs.min()) - 24), min(rgb.shape[1], int(xs.max()) + 25)
        sy0, sy1 = max(0, int(ys.min()) - 24), min(rgb.shape[0], int(ys.max()) + 25)
        crop = (slice(sy0, sy1), slice(sx0, sx1))
        lp_pred = rgb[crop].clone()
        lp_target = target_view[crop].clone()
        crop_mask = mask[crop]
        lp_pred[~crop_mask] = 0.5
        lp_target[~crop_mask] = 0.5
        lp_loss = perceptual(lp_pred.permute(2, 0, 1)[None] * 2 - 1,
                             lp_target.permute(2, 0, 1)[None] * 2 - 1).mean()
        return rgb_l1 + 0.2 * gradient + alpha_weight * (0.1 * alpha_l1 + 0.05 * alpha_bce) + perceptual_weight * lp_loss

    history = []
    snapshot_steps = {step for step in (50, 100, 150, 200, 300, 500) if 0 < step <= steps}
    for step in range(steps + 1):
        rgb_cam, alpha_cam, colors, opacities, color_delta, opacity_delta, scales, xyz = forward(cam_view)
        pseudo = views[step % len(views)]
        rgb_pseudo, alpha_pseudo, _, _, _, _, _, _ = forward(pseudo)
        if step % 50 == 0 or step == steps:
            row = metrics(rgb_cam.detach().cpu().numpy(), gt * 255.0, visible,
                          alpha_cam.detach().cpu().numpy(), perceptual)
            row.update(step=step, pseudo_view=pseudo["name"])
            history.append(row)
            print(person, row, flush=True)
        if step in snapshot_steps:
            snapshot = adapted_root.parent / f"{adapted_root.name}_steps" / f"{person}_s{step:03d}.npz"
            save_adapted(snapshot, xyz.detach().cpu().numpy(), quat, scales.detach().cpu().numpy(),
                         opacities.detach().cpu().numpy(), colors.detach().cpu().numpy(), dict(step=step))
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        cam_loss = image_loss(rgb_cam, alpha_cam, cam_view, rgb_mask_t, cam_alpha_weight)
        pseudo_loss = image_loss(rgb_pseudo, alpha_pseudo, pseudo, pseudo["mask"])
        color_reg = color_delta.square().mean()
        opacity_reg = opacity_delta.square().mean()
        color_graph = (((color_delta[edge_a] - color_delta[edge_b]).square().mean(1)) * edge_w).sum()
        opacity_graph = (((opacity_delta[edge_a] - opacity_delta[edge_b]).square()) * edge_w).sum()
        color_prior = prior_weight if color_prior_weight is None else color_prior_weight
        scale_reg = scale_delta_raw.square().mean() if scale_delta_raw is not None else torch.zeros((), device="cuda")
        if global_scale_raw is not None:
            scale_reg = scale_reg + global_scale_raw.square()
        anisotropy = scales.amax(dim=1) / (scales.amin(dim=1) + 1e-4)
        plate_reg = F.relu(anisotropy - 2.0).square().mean()
        loss = (cam_loss_weight * cam_loss + pseudo_loss + graph_weight * (color_graph + 0.5 * opacity_graph) +
                color_prior * color_reg + prior_weight * 0.5 * opacity_reg + 0.01 * scale_reg +
                plate_weight * plate_reg)
        loss.backward()
        optimizer.step()

    global_scale_delta = 0.0
    if global_scale_raw is not None:
        raw = global_scale_raw.detach()
        global_scale_delta = float(torch.where(
            raw < 0, scale_delta_min * torch.tanh(raw / abs(scale_delta_min)),
            scale_delta_max * torch.tanh(raw / scale_delta_max)).cpu())
    info = dict(person=person, steps=steps, color_lr=color_lr, opacity_lr=opacity_lr, seed=seed,
                delta_limit=delta_limit, graph_weight=graph_weight, prior_weight=prior_weight,
                color_prior_weight=prior_weight if color_prior_weight is None else color_prior_weight,
                train_scale=train_scale, scale_delta_limit=scale_delta_limit if train_scale else 0.0,
                scale_delta_min=scale_delta_min, scale_delta_max=scale_delta_max,
                train_delta_xyz=train_delta_xyz, delta_xyz_limit=delta_xyz_limit if train_delta_xyz else 0.0,
                delta_xyz_init_radial=delta_xyz_init_radial,
                alpha_supervision=alpha_supervision, pseudo_alpha_supervision=pseudo_alpha_supervision,
                cam_alpha_weight=cam_alpha_weight, global_scale=global_scale,
                global_scale_delta=global_scale_delta, global_scale_lr=(global_scale_lr if global_scale_lr is not None else scale_lr) if global_scale else 0.0,
                global_scale_init=global_scale_init,
                auto_clothing_prior=auto_clothing_prior, auto_prior_area_ratio=auto_prior_ratio,
                clothing_area_ratio_threshold=clothing_area_ratio_threshold,
                plate_weight=plate_weight, cam_loss_weight=cam_loss_weight,
                holdout_every=holdout_every, perceptual_weight=perceptual_weight,
                alignment=alignment, visible_pixels=int(visible.sum()), history=history,
                train_view="camA+16_multiview_pseudo_gt", multiview_views=len(views),
                pseudo_gt_root=str(pseudo_root), geometry_and_scale_frozen=not train_scale)
    save_adapted(dst, xyz.detach().cpu().numpy(), quat, scales.detach().cpu().numpy(),
                 opacities.detach().cpu().numpy(), colors.detach().cpu().numpy(), info)
    print("saved", dst, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="all")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--color-lr", type=float, default=0.03)
    parser.add_argument("--opacity-lr", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--delta-limit", type=float, default=1.0)
    parser.add_argument("--graph-weight", type=float, default=5.0)
    parser.add_argument("--prior-weight", type=float, default=0.05)
    parser.add_argument("--holdout-every", type=int, default=5)
    parser.add_argument("--perceptual-weight", type=float, default=0.05)
    parser.add_argument("--input-root", default=str(OUT / "multiview_refiner_inputs"))
    parser.add_argument("--pseudo-root", default=str(OUT / "multiview_refiner_pseudo_gt"))
    parser.add_argument("--output-dir", default=str(AB / "adapted_multiview"))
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
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.person != "all" and args.person not in discover_persons():
        parser.error(f"unknown person: {args.person}")
    persons = discover_persons() if args.person == "all" else (args.person,)
    output_dir = Path(args.output_dir)
    for person in persons:
        if args.force:
            (output_dir / f"{person}.npz").unlink(missing_ok=True)
        adapt_multiview(person, args.steps, args.color_lr, args.opacity_lr, args.seed,
                        args.delta_limit, args.graph_weight, args.prior_weight,
                        args.holdout_every, args.perceptual_weight, Path(args.input_root), Path(args.pseudo_root),
                        output_dir=output_dir, color_prior_weight=args.color_prior_weight,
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
                        clothing_delta_xyz=args.clothing_delta_xyz)


if __name__ == "__main__":
    main()
