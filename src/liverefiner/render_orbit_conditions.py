#!/usr/bin/env python3
"""Rasterize a 48-azimuth orbit (one time frame) with four modalities.

Reads frozen Gaussian assets read-only; never writes into the asset directories.
Mirrors render_dynamic_conditions.py math so latents match the camA/camB caches.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))


def look_at(camera, target):
    forward = target - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    w2c = np.eye(4)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = -rotation @ camera
    return w2c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--asset-set", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--orbit-frame", type=int, default=0)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--radius", type=float, default=2.8)
    parser.add_argument("--camera-height", type=float, default=1.25)
    parser.add_argument("--target-z-offset", type=float, default=0.85)
    args = parser.parse_args()
    os.environ["LIVECROWD_OUT"] = str(args.scene_root)
    import smplx
    from gsplat import rasterization
    from pipeline_utils import discover_persons, write_instance
    from raster_utils import trace
    from step3_lbs import bone_transforms, deform_relative
    from step3_render import load_person_gaussians

    device = "cuda"
    root = args.scene_root
    persons = discover_persons(root)
    zp = {person: np.load(root / f"smplx/{person}.npz") for person in persons}
    gaussians = {person: load_person_gaussians(
        person, zp[person]["betas"][0], asset_set=args.asset_set) for person in persons}
    ground_z = float(gaussians[persons[0]]["ground_z"])
    center = np.mean([zp[person]["transl"][args.orbit_frame] for person in persons], axis=0)
    target = center.copy()
    target[2] = ground_z + args.target_z_offset
    K = np.array([[600.0, 0.0, args.width / 2.0],
                  [0.0, 600.0, args.height / 2.0],
                  [0.0, 0.0, 1.0]], np.float32)
    model = smplx.create(
        str(WORK / "data/body_models"), model_type="smplx", gender="neutral",
        use_pca=False, flat_hand_mean=True).to(device)
    faces = model.faces.astype(np.int64)
    bg = np.full((args.height, args.width, 3), 128, np.uint8)
    out = args.out_dir
    for modality in ("coarse", "normal", "depth", "instance"):
        (out / modality).mkdir(parents=True, exist_ok=True)
    started = time.time()
    for index in range(args.frames):
        azimuth = -180.0 + 360.0 * index / args.frames
        angle = np.deg2rad(azimuth)
        camera = target + args.radius * np.array([np.cos(angle), np.sin(angle), 0.0])
        camera[2] = ground_z + args.camera_height
        w2c = look_at(camera, target).astype(np.float32)
        means, quats, scales, opacities, colors, vertices = [], [], [], [], [], []
        for person in persons:
            z, g = zp[person], gaussians[person]
            transforms = bone_transforms(
                model, z["betas"][args.orbit_frame], z["global_orient"][args.orbit_frame],
                z["body_pose"][args.orbit_frame], z["left_hand_pose"][args.orbit_frame],
                z["right_hand_pose"][args.orbit_frame])
            xyz, rotation = deform_relative(
                g["p0"], g["quat0"], transforms, g["A0"], g["idx"], g["w"],
                g["trans0"], z["transl"][args.orbit_frame])
            means.append(xyz)
            quats.append(rotation)
            scales.append(g["scales"])
            opacities.append(g["opac"])
            colors.append(g["colors"])
            tensor = lambda value: torch.tensor(np.asarray(value, np.float32)[None], device=device)
            posed = model(
                betas=tensor(z["betas"][args.orbit_frame]),
                global_orient=tensor(z["global_orient"][args.orbit_frame]).unsqueeze(1),
                body_pose=tensor(z["body_pose"][args.orbit_frame]).unsqueeze(1),
                transl=tensor(z["transl"][args.orbit_frame]),
                left_hand_pose=tensor(z["left_hand_pose"][args.orbit_frame]),
                right_hand_pose=tensor(z["right_hand_pose"][args.orbit_frame]))
            vertices.append(posed.vertices[0].detach().cpu().numpy())
        M = torch.tensor(np.concatenate(means), dtype=torch.float32, device=device)
        Q = torch.tensor(np.concatenate(quats), dtype=torch.float32, device=device)
        Q = Q / Q.norm(dim=1, keepdim=True)
        S = torch.tensor(np.concatenate(scales), dtype=torch.float32, device=device)
        O = torch.tensor(np.concatenate(opacities), dtype=torch.float32, device=device)
        C = torch.tensor(np.concatenate(colors), dtype=torch.float32, device=device)
        view = torch.tensor(w2c[None], dtype=torch.float32, device=device)
        intrinsics = torch.tensor(K[None], dtype=torch.float32, device=device)
        rgb, alpha, _ = rasterization(
            M, Q, S, O, C, view, intrinsics, args.width, args.height,
            near_plane=0.05, far_plane=30.0, sh_degree=None, render_mode="RGB")
        rgb = rgb[0].clamp(0, 1).cpu().numpy()
        alpha = alpha[0].detach().cpu().numpy()
        if alpha.ndim == 2:
            alpha = alpha[..., None]
        composite = rgb * alpha + bg.astype(np.float32) / 255.0 * (1 - alpha)
        cv2.imwrite(str(out / "coarse" / f"{index:05d}.png"),
                    (np.clip(composite, 0, 1)[..., ::-1] * 255).astype(np.uint8))
        cv2.imwrite(str(out / "coarse" / f"alpha_{index:05d}.png"),
                    (alpha[..., 0] * 255).astype(np.uint8))
        instance, depth, normal = trace(
            vertices, faces, w2c.astype(np.float64), K.astype(np.float64),
            args.height, args.width)
        cv2.imwrite(str(out / "normal" / f"{index:05d}.png"), (normal * 255).astype(np.uint8))
        visible_depth = np.where(np.isfinite(depth), depth, 0)
        normalized = np.clip((visible_depth - 0.5) / 4.0, 0, 1)
        cv2.imwrite(str(out / "depth" / f"{index:05d}.png"),
                    ((1 - normalized) * 255).astype(np.uint8))
        write_instance(out / "instance" / f"{index:05d}.png", instance)
        if index % 8 == 0 or index == args.frames - 1:
            print("orbit frame", index, flush=True)
    summary = {
        "frames": args.frames, "orbit_frame": args.orbit_frame,
        "asset_set_snapshot_sha": None, "asset_set": args.asset_set,
        "resolution": [args.width, args.height], "radius": args.radius,
        "camera_height_above_ground": args.camera_height,
        "azimuth_range_deg": [-180.0, -180.0 + 360.0 * (args.frames - 1) / args.frames],
        "background": "neutral_gray_128", "ground_z": ground_z,
        "center": [float(value) for value in center],
        "elapsed_sec": time.time() - started,
    }
    (out / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
