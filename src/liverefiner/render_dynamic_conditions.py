import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import smplx
import yaml
from gsplat import rasterization

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--render-root", type=Path, default=None)
    parser.add_argument("--cameras", default="")
    parser.add_argument("--frames", default="all")
    parser.add_argument("--asset-set", default="final_multiview_v2_patched")
    args = parser.parse_args()
    os.environ["LIVECROWD_OUT"] = str(args.out_root)
    from pipeline_utils import discover_persons, write_instance
    from raster_utils import trace
    from step3_lbs import bone_transforms, deform_relative
    from step3_render import load_person_gaussians

    out = args.out_root
    render_root = args.render_root or out / "liverefiner_conditions"
    cams = json.loads((out / "gt/cameras.json").read_text())["cams"]
    tags = args.cameras.split(",") if args.cameras else list(cams)
    persons = discover_persons(out)
    config = yaml.safe_load((out / "pipeline_config.yaml").read_text())
    nframes = int(config["window"]["T"])
    frames = list(range(nframes)) if args.frames == "all" else [int(v) for v in args.frames.split(",")]
    device = "cuda"
    model = smplx.create(
        str(WORK / "data/body_models"), model_type="smplx", gender="neutral",
        use_pca=False, flat_hand_mean=True).to(device)
    faces = model.faces.astype(np.int64)
    zp = {person: np.load(out / f"smplx/{person}.npz") for person in persons}
    gaussians = {person: load_person_gaussians(
        person, zp[person]["betas"][0], asset_set=args.asset_set) for person in persons}
    source_bg = None
    if "camA" in tags:
        source_bg_path = Path(config["background"]["camA_path"])
        source_bg = cv2.imread(str(source_bg_path))
        if source_bg is None:
            raise FileNotFoundError(source_bg_path)
        source_bg = cv2.cvtColor(source_bg, cv2.COLOR_BGR2RGB)
    started = time.time()
    summary = {}
    for tag in tags:
        camera = cams[tag]
        K = np.asarray(camera["K_out"], np.float32)
        w2c = np.asarray(camera["w2c"], np.float32)
        height, width = camera["out_size"][1], camera["out_size"][0]
        if tag == "camA":
            bg = source_bg
            if bg.shape[:2] != (height, width):
                bg = cv2.resize(bg, (width, height), interpolation=cv2.INTER_AREA)
        else:
            bg = np.full((height, width, 3), 128, np.uint8)
        destination = render_root / tag
        for modality in ("coarse", "normal", "depth", "instance"):
            (destination / modality).mkdir(parents=True, exist_ok=True)
        for frame in frames:
            means, quats, scales, opacities, colors, vertices = [], [], [], [], [], []
            for person in persons:
                z, g = zp[person], gaussians[person]
                transforms = bone_transforms(
                    model, z["betas"][frame], z["global_orient"][frame],
                    z["body_pose"][frame], z["left_hand_pose"][frame],
                    z["right_hand_pose"][frame])
                xyz, rotation = deform_relative(
                    g["p0"], g["quat0"], transforms, g["A0"], g["idx"], g["w"],
                    g["trans0"], z["transl"][frame])
                means.append(xyz)
                quats.append(rotation)
                scales.append(g["scales"])
                opacities.append(g["opac"])
                colors.append(g["colors"])
                tensor = lambda value: torch.tensor(np.asarray(value, np.float32)[None], device=device)
                posed = model(
                    betas=tensor(z["betas"][frame]),
                    global_orient=tensor(z["global_orient"][frame]).unsqueeze(1),
                    body_pose=tensor(z["body_pose"][frame]).unsqueeze(1),
                    transl=tensor(z["transl"][frame]),
                    left_hand_pose=tensor(z["left_hand_pose"][frame]),
                    right_hand_pose=tensor(z["right_hand_pose"][frame]))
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
                M, Q, S, O, C, view, intrinsics, width, height,
                near_plane=0.05, far_plane=30.0, sh_degree=None, render_mode="RGB")
            rgb = rgb[0].clamp(0, 1).cpu().numpy()
            alpha = alpha[0].detach().cpu().numpy()
            if alpha.ndim == 2:
                alpha = alpha[..., None]
            composite = rgb * alpha + bg.astype(np.float32) / 255.0 * (1 - alpha)
            cv2.imwrite(str(destination / "coarse" / f"{frame:05d}.png"),
                        (np.clip(composite, 0, 1)[..., ::-1] * 255).astype(np.uint8))
            cv2.imwrite(str(destination / "coarse" / f"alpha_{frame:05d}.png"),
                        (alpha[..., 0] * 255).astype(np.uint8))
            instance, depth, normal = trace(
                vertices, faces, w2c.astype(np.float64), K.astype(np.float64), height, width)
            cv2.imwrite(str(destination / "normal" / f"{frame:05d}.png"),
                        (normal * 255).astype(np.uint8))
            visible_depth = np.where(np.isfinite(depth), depth, 0)
            normalized = np.clip((visible_depth - 0.5) / 4.0, 0, 1)
            cv2.imwrite(str(destination / "depth" / f"{frame:05d}.png"),
                        ((1 - normalized) * 255).astype(np.uint8))
            write_instance(destination / "instance" / f"{frame:05d}.png", instance)
            if frame % 5 == 0 or frame == frames[-1]:
                print(tag, "frame", frame, flush=True)
        summary[tag] = {
            "frames": len(frames), "resolution": [width, height],
            "background": "source_i0_inpaint" if tag == "camA" else "neutral_gray_128",
            "asset_set": args.asset_set,
        }
    summary["elapsed_sec"] = time.time() - started
    (render_root / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
