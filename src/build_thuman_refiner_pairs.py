#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORK = Path("/mnt/d/yunfei/LiveCrowd")
DCR = Path("/mnt/d/yunfei/dygsa/DCR")
OUT = WORK / "outputs/thuman21_refiner"
SMPLX_ROOT = Path("/mnt/d/Datasets/THuman2.1_smplx")
sys.path.insert(0, str(DCR / "src"))
sys.path.insert(0, str(WORK / "src"))
from assets import t21_render as render


def save_rgb(path, tensor, quality=95):
    array = (tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(array).save(path, quality=quality)


def save_gray(path, tensor):
    array = (tensor.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def normal_from_depth(depth, mask, K):
    depth = depth.detach().cpu().numpy() if torch.is_tensor(depth) else np.asarray(depth)
    mask = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    fx, fy, cx, cy = K
    z = depth.astype(np.float32)
    valid = mask.astype(np.float32)
    z_safe = np.where(valid > 0, z, 1e-6)
    x = (np.arange(z.shape[1], dtype=np.float32)[None] - cx) * z_safe / fx
    y = (np.arange(z.shape[0], dtype=np.float32)[:, None] - cy) * z_safe / fy
    points = np.stack([x, y, z_safe], axis=-1)
    dx = np.zeros_like(points)
    dy = np.zeros_like(points)
    dx[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dy[1:-1] = points[2:] - points[:-2]
    normals = np.cross(dx, dy)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    normals = np.clip(normals * 0.5 + 0.5, 0, 1)
    normals[valid == 0] = 0
    return torch.from_numpy(normals).permute(2, 0, 1).float()


def load_official_subject(subject):
    import pickle
    import trimesh

    manifest = json.loads((SMPLX_ROOT / "metadata/thuman_manifest.json").read_text(encoding="utf-8"))
    entry = manifest["subjects"][subject]
    param_path = SMPLX_ROOT / "extract" / entry["param_pkl"]
    mesh_path = SMPLX_ROOT / "extract" / entry["smplx_obj"]
    with param_path.open("rb") as handle:
        params = {key: np.asarray(value) for key, value in pickle.load(handle).items()}
    mesh = trimesh.load(mesh_path, process=False)
    return params, {"verts": np.asarray(mesh.vertices), "faces": np.asarray(mesh.faces)}, entry


def crop_reference(rgb, mask, K, out_w=560, out_h=336, margin=0.10):
    if mask.ndim == 2:
        mask = mask[None]
    ys, xs = np.where(mask[0].cpu().numpy() > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    w, h = x1 - x0, y1 - y0
    mx, my = int(round(w * margin)), int(round(h * margin))
    x0, x1 = max(0, x0 - mx), min(rgb.shape[2], x1 + mx)
    y0, y1 = max(0, y0 - my), min(rgb.shape[1], y1 + my)
    cw, ch = x1 - x0, y1 - y0
    if ch / cw < 5 / 3:
        canvas_h, canvas_w = max(ch, int(round(cw * 5 / 3))), cw
    else:
        canvas_w, canvas_h = max(cw, int(round(ch * 3 / 5))), ch
    left, top = (canvas_w - cw) // 2, (canvas_h - ch) // 2
    rgb_crop = torch.full((3, canvas_h, canvas_w), 0.5)
    mask_crop = torch.zeros((1, canvas_h, canvas_w))
    rgb_crop[:, top:top + ch, left:left + cw] = rgb[:, y0:y1, x0:x1]
    mask_crop[:, top:top + ch, left:left + cw] = mask[:, y0:y1, x0:x1]
    rgb_crop = torch.nn.functional.interpolate(rgb_crop[None], size=(out_h, out_w), mode="bilinear", align_corners=False)[0]
    mask_crop = torch.nn.functional.interpolate(mask_crop[None], size=(out_h, out_w), mode="nearest")[0]
    sx, sy = out_w / canvas_w, out_h / canvas_h
    intrinsic = np.eye(4, dtype=np.float32)
    intrinsic[0, 0] = K[0] * sx
    intrinsic[1, 1] = K[1] * sy
    intrinsic[0, 2] = (K[2] - x0 + left) * sx
    intrinsic[1, 2] = (K[3] - y0 + top) * sy
    return rgb_crop, mask_crop, intrinsic


def make_lhmpp_batch(rgb0, mask0, K, c2ws, params, scale, device):
    rgb_crop, mask_crop, source_intr = crop_reference(rgb0, mask0, K)
    appearance = torch.cat([rgb_crop * mask_crop, mask_crop], dim=0)
    transl = torch.as_tensor(params["transl"], dtype=torch.float32, device=device).reshape(1, 3)
    pose = {
        "betas": torch.as_tensor(params["betas"], dtype=torch.float32, device=device).reshape(1, 10),
        "root_pose": torch.as_tensor(params["global_orient"], dtype=torch.float32, device=device).reshape(1, 1, 3),
        "body_pose": torch.as_tensor(params["body_pose"], dtype=torch.float32, device=device).reshape(1, 1, 21, 3),
        "jaw_pose": torch.zeros(1, 1, 3, device=device),
        "leye_pose": torch.zeros(1, 1, 3, device=device),
        "reye_pose": torch.zeros(1, 1, 3, device=device),
        "lhand_pose": torch.as_tensor(params["left_hand_pose"], dtype=torch.float32, device=device).reshape(1, 1, 15, 3),
        "rhand_pose": torch.as_tensor(params["right_hand_pose"], dtype=torch.float32, device=device).reshape(1, 1, 15, 3),
        "expr": torch.zeros(1, 1, 100, device=device),
        "trans": transl.reshape(1, 1, 3),
    }
    c2w_t = torch.as_tensor(np.stack(c2ws), dtype=torch.float32, device=device)[None]
    fx, fy, cx, cy = K
    intrinsic = torch.eye(4, device=device)[None, None].repeat(1, len(c2ws), 1, 1)
    intrinsic[..., 0, 0] = fx
    intrinsic[..., 1, 1] = fy
    intrinsic[..., 0, 2] = cx
    intrinsic[..., 1, 2] = cy
    return {
        "clean_image": rgb_crop[None, None].to(device),
        "occluded_image": rgb_crop[None, None].to(device),
        "occlusion_mask": torch.zeros(1, 1, 1, rgb_crop.shape[1], rgb_crop.shape[2], device=device),
        "appearance_map": appearance[None, None].to(device),
        "person_mask": mask_crop[None, None].to(device),
        "source_c2ws": c2w_t[:, 0:1],
        "source_intrs": torch.as_tensor(source_intr, device=device)[None, None],
        "recon": pose,
        "decoded_1v": pose,
        "c2ws": c2w_t,
        "intrs": intrinsic,
        "bg": torch.full((1, len(c2ws), 3), 0.5, device=device),
        "render_h": rgb0.shape[1],
        "render_w": rgb0.shape[2],
    }


def infer_and_render(model, batch, chunk_size=4):
    import train_lorm_student_lhmpp as lorm

    image = batch["clean_image"]
    with torch.no_grad():
        outputs = model.infer_single_view.__wrapped__(
            model, image, None, None, batch["c2ws"], batch["intrs"], batch["bg"],
            batch["recon"], ref_imgs_bool=torch.ones(1, 1, dtype=torch.bool, device=image.device))
        gs_attrs, query_points, transform, latent = outputs[:4]
        smplx = dict(batch["decoded_1v"])
        smplx["transform_mat_neutral_pose"] = transform
        smplx = lorm.geometry.broadcast_smplx_to_views(smplx, batch["c2ws"].shape[1])
        renders, alphas = [], []
        for start in range(0, batch["c2ws"].shape[1], chunk_size):
            stop = min(start + chunk_size, batch["c2ws"].shape[1])
            for view in range(start, stop):
                single = model.renderer.get_single_view_smpl_data(smplx, view)
                result = model.renderer.forward_animate_gs(
                    gs_attrs, query_points, single,
                    batch["c2ws"][:, view:view + 1], batch["intrs"][:, view:view + 1],
                    batch["render_h"], batch["render_w"], batch["bg"][:, view:view + 1],
                    patch_size=1, features=latent)
                rgb = result["comp_rgb"].permute(0, 1, 3, 4, 2)
                neural_mask = result["comp_mask"].permute(0, 1, 3, 4, 2)
                renders.append(rgb[0, 0].permute(2, 0, 1).cpu())
                alphas.append(neural_mask[0, 0, :, :, 0].cpu())
    return torch.stack(renders), torch.stack(alphas)


def apply_visible_blocks(rgb, mask, ratio, seed):
    rng = random.Random(seed)
    target = int(round(ratio * int(mask.sum())))
    if target <= 0:
        return rgb.clone(), torch.zeros_like(mask), 0.0
    ys, xs = torch.where(mask > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    blocked = torch.zeros_like(mask)
    remaining = target
    attempts = 0
    while remaining > 0 and attempts < 500:
        attempts += 1
        bw = rng.randint(max(8, (x1 - x0) // 8), max(9, (x1 - x0) // 2))
        bh = rng.randint(max(8, (y1 - y0) // 8), max(9, (y1 - y0) // 2))
        bx = rng.randint(x0, max(x0, x1 - bw))
        by = rng.randint(y0, max(y0, y1 - bh))
        candidate = torch.zeros_like(mask)
        candidate[by:min(y1, by + bh), bx:min(x1, bx + bw)] = 1
        candidate = candidate * mask
        gain = int(((blocked == 0) & (candidate > 0)).sum())
        if gain <= 0:
            continue
        if gain > remaining:
            flat = ((blocked == 0) & (candidate > 0)).nonzero()
            choose = torch.randperm(len(flat), generator=torch.Generator().manual_seed(seed + attempts))[:remaining]
            for yy, xx in flat[choose]:
                blocked[yy, xx] = 1
            remaining = 0
        else:
            blocked = torch.maximum(blocked, candidate)
            remaining -= gain
    occluded = rgb.clone()
    occluded[:, blocked > 0] = 1.0
    return occluded, blocked, float(blocked.sum() / mask.sum().clamp_min(1))


def render_subject(subject, split, output_root, device, occlude=False, seed=0):
    start_time = time.time()
    scan = render.load_t21(subject)
    params, official_mesh, entry = load_official_subject(subject)
    scale = float(np.asarray(params["scale"]).ravel()[0])
    normalized_scan = dict(scan)
    normalized_scan["verts"] = scan["verts"].astype(np.float32) / scale
    official_vertices = official_mesh["verts"].astype(np.float32) / scale
    extent = float(np.ptp(normalized_scan["verts"], axis=0).max())
    center = (normalized_scan["verts"].min(0) + normalized_scan["verts"].max(0)) / 2
    size = 512
    radius = 2.6 * extent
    focal = render.framing_focal(size, radius, extent, 0.80)
    K = render.intrinsics(size, size, focal)
    angles = [i * 22.5 for i in range(16)]
    c2ws = [render.orbit_c2w(angle, 0, radius, target=center) for angle in angles]

    scan_rgbs, scan_masks, smplx_normals, smplx_masks = [], [], [], []
    smplx_mesh = {"verts": official_vertices, "faces": official_mesh["faces"],
                  "uv": np.zeros((len(official_vertices), 2), dtype=np.float32),
                  "tex": torch.zeros(3, 1, 1), "vcolor": torch.full((len(official_vertices), 3), 0.7)}
    for c2w in c2ws:
        rgb, _, mask = render.render_mesh(normalized_scan, c2w, K, size, size, background=0.5, device=device)
        _, depth, smplx_mask = render.render_mesh(smplx_mesh, c2w, K, size, size, background=0.5, device=device)
        if not torch.isfinite(rgb).all() or not torch.isfinite(depth).all():
            raise RuntimeError(f"non-finite render for subject {subject}")
        scan_rgbs.append(rgb)
        scan_masks.append(mask.float())
        smplx_normals.append(normal_from_depth(depth, smplx_mask, K))
        smplx_masks.append(smplx_mask.float())

    source_rgb = scan_rgbs[0]
    occlusion_ratio = 0.0
    if occlude:
        ratio = random.Random(seed).uniform(0.20, 0.45)
        source_rgb, _, occlusion_ratio = apply_visible_blocks(source_rgb, scan_masks[0], ratio, seed)

    import train_lorm_student_lhmpp as lorm
    model = lorm.build_lhmpp_model(torch.device(device), train_points=160000)
    model._livecrowd_injected = {}
    batch = make_lhmpp_batch(source_rgb, scan_masks[0], K, c2ws, params, scale, device)
    coarse_rgbs, alphas = infer_and_render(model, batch, chunk_size=4)
    if not torch.isfinite(coarse_rgbs).all() or not torch.isfinite(alphas).all():
        raise RuntimeError(f"non-finite LHM++ render for subject {subject}")

    subject_dir = output_root / split / f"subject_{subject}"
    subject_dir.mkdir(parents=True, exist_ok=True)
    scan_smplx_iou = []
    for view in range(16):
        scan_mask = scan_masks[view] > 0.5
        smplx_mask = smplx_masks[view] > 0.5
        scan_smplx_iou.append(float((scan_mask & smplx_mask).sum() / (scan_mask | smplx_mask).sum().clamp_min(1)))
        stem = f"view_{view:02d}"
        save_rgb(subject_dir / f"{stem}_gt_rgb.jpg", scan_rgbs[view])
        save_rgb(subject_dir / f"{stem}_smplx_normal.png", smplx_normals[view])
        save_rgb(subject_dir / f"{stem}_coarse_rgb.jpg", coarse_rgbs[view])
        save_gray(subject_dir / f"{stem}_alpha.png", alphas[view])
        save_gray(subject_dir / f"{stem}_mask.png", scan_masks[view])
    save_rgb(subject_dir / "source_rgb.jpg", source_rgb)
    record = {
        "subject": subject, "split": split, "views": 16, "resolution": [size, size],
        "angles_deg": angles, "scale": scale, "radius": radius, "focal": focal,
        "center": center.tolist(), "occlusion_ratio": occlusion_ratio,
        "scan_smplx_iou_mean": float(np.mean(scan_smplx_iou)),
        "scan_smplx_iou_min": float(np.min(scan_smplx_iou)),
        "elapsed_sec": time.time() - start_time,
        "files": len(list(subject_dir.glob("*"))),
    }
    (subject_dir / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return record


def make_split(path):
    rng = random.Random(20261129)
    pool = [f"{i:04d}" for i in range(1, 526)]
    val = ["0000"] + sorted(rng.sample(pool, 9))
    remaining = [sid for sid in pool if sid not in val]
    train = sorted(rng.sample(remaining, 150))
    payload = {"seed": 20261129, "train": train, "val": val,
               "occluded_train": sorted(rng.sample(train, round(0.30 * len(train)))),
               "train_count": len(train), "val_count": len(val)}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-split", action="store_true")
    parser.add_argument("--split", choices=["train", "val", "smoke"], default="smoke")
    parser.add_argument("--subjects", default="")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--occlude-train-fraction", type=float, default=0.30)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    split_path = OUT / "split_manifest.json"
    if args.make_split:
        make_split(split_path)
        return
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if args.subjects:
        subjects = [sid.strip() for sid in args.subjects.split(",") if sid.strip()]
    else:
        subjects = split[args.split]
        subjects = [sid for index, sid in enumerate(subjects) if index % args.shard_count == args.shard_index]
    output_root = Path(args.output_root) if args.output_root else OUT / ("smoke" if args.split == "smoke" else "pilot")
    output_root.mkdir(parents=True, exist_ok=True)
    occluded_train = set(split.get("occluded_train", []))
    records = []
    for index, subject in enumerate(subjects):
        occlude = args.split == "train" and subject in occluded_train
        print(f"[{index + 1}/{len(subjects)}] subject={subject} split={args.split} occlude={occlude}", flush=True)
        record = render_subject(subject, args.split, output_root, args.device, occlude=occlude,
                                seed=20261129 + int(subject))
        records.append(record)
        print(json.dumps(record), flush=True)
    manifest_path = output_root / f"manifest_{args.split}_shard{args.shard_index}.json"
    manifest_path.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
