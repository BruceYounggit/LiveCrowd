import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from build_thuman_refiner_pairs import (
    infer_and_render,
    load_official_subject,
    make_lhmpp_batch,
    normal_from_depth,
    save_gray,
    save_rgb,
)
from assets import t21_render as render


def color_perturb(rgb, seed):
    rng = np.random.default_rng(seed)
    exposure = float(rng.uniform(0.85, 1.15))
    temperature = float(rng.uniform(-0.05, 0.05))
    gains = torch.tensor([1.0 + temperature, 1.0, 1.0 - temperature],
                         dtype=rgb.dtype, device=rgb.device)[:, None, None]
    return (rgb * exposure * gains).clamp(0, 1)


def save_panel(pair_dir):
    indices = [0, 10, 20]
    tiles = []
    for index in indices:
        images = []
        for name in ("coarse_rgb", "depth", "normal", "gt_rgb"):
            path = pair_dir / name / f"{index:05d}.png"
            image = Image.open(path).convert("RGB").resize((416, 240), Image.Resampling.LANCZOS)
            images.append(np.asarray(image))
        row = np.concatenate(images, axis=1)
        cv2_put_text = __import__("cv2")
        cv2_put_text.putText(row, f"THuman orbit f{index:02d} | coarse | depth | normal | GT",
                             (8, 22), cv2_put_text.FONT_HERSHEY_SIMPLEX, 0.55,
                             (255, 255, 255), 2)
        tiles.append(row)
    Image.fromarray(np.vstack(tiles)).save(pair_dir / "panel_orbit.jpg", quality=94)


def build_subject(subject, output_root, device):
    started = time.time()
    scan = render.load_t21(subject)
    params, official_mesh, entry = load_official_subject(subject)
    scale = float(np.asarray(params["scale"]).ravel()[0])
    normalized_scan = dict(scan)
    normalized_scan["verts"] = scan["verts"].astype(np.float32) / scale
    official_vertices = official_mesh["verts"].astype(np.float32) / scale
    extent = float(np.ptp(normalized_scan["verts"], axis=0).max())
    center = (normalized_scan["verts"].min(0) + normalized_scan["verts"].max(0)) / 2
    width, height = 832, 480
    radius = 2.6 * extent
    focal = render.framing_focal(height, radius, extent, 0.80)
    K = render.intrinsics(height, width, focal)
    angles = np.linspace(0.0, 360.0, 21, endpoint=False)
    c2ws = [render.orbit_c2w(float(angle), 0, radius, target=center) for angle in angles]
    smplx_mesh = {
        "verts": official_vertices, "faces": official_mesh["faces"],
        "uv": np.zeros((len(official_vertices), 2), dtype=np.float32),
        "tex": torch.zeros(3, 1, 1),
        "vcolor": torch.full((len(official_vertices), 3), 0.7),
    }
    scan_rgbs, scan_masks, depths, normals = [], [], [], []
    for c2w in c2ws:
        rgb, _, mask = render.render_mesh(
            normalized_scan, c2w, K, height, width, background=0.5, device=device)
        _, depth, smplx_mask = render.render_mesh(
            smplx_mesh, c2w, K, height, width, background=0.5, device=device)
        if not torch.isfinite(rgb).all() or not torch.isfinite(depth).all():
            raise RuntimeError(f"non-finite THuman render: {subject}")
        scan_rgbs.append(rgb)
        scan_masks.append(mask.float())
        depths.append(depth)
        normals.append(normal_from_depth(depth, smplx_mask, K))
    import train_lorm_student_lhmpp as lorm
    model = lorm.build_lhmpp_model(torch.device(device), train_points=160000)
    model._livecrowd_injected = {}
    batch = make_lhmpp_batch(scan_rgbs[0], scan_masks[0], K, c2ws, params, scale, device)
    coarse_rgbs, alphas = infer_and_render(model, batch, chunk_size=4)
    if not torch.isfinite(coarse_rgbs).all() or not torch.isfinite(alphas).all():
        raise RuntimeError(f"non-finite LHM++ render: {subject}")
    pair_id = f"thuman21_{subject}_orbit"
    pair_dir = output_root / pair_id
    for name in ("coarse_rgb", "gt_rgb", "depth", "normal", "instance", "fg_mask"):
        (pair_dir / name).mkdir(parents=True, exist_ok=True)
    for index in range(21):
        coarse = color_perturb(coarse_rgbs[index], 20261130 + int(subject) * 31 + index)
        save_rgb(pair_dir / "coarse_rgb" / f"{index:05d}.png", coarse)
        save_rgb(pair_dir / "gt_rgb" / f"{index:05d}.png", scan_rgbs[index])
        depth = depths[index].detach().cpu().numpy()
        mask = scan_masks[index].detach().cpu().numpy() > 0.5
        visible = np.where(mask, depth, 0)
        normalized = np.clip((visible - 0.5) / 4.0, 0, 1)
        depth_image = ((1 - normalized) * 255).astype(np.uint8)
        Image.fromarray(depth_image).save(pair_dir / "depth" / f"{index:05d}.png")
        save_rgb(pair_dir / "normal" / f"{index:05d}.png", normals[index])
        instance = torch.zeros_like(scan_rgbs[index])
        instance[:, mask] = 1.0
        save_rgb(pair_dir / "instance" / f"{index:05d}.png", instance)
        Image.fromarray((mask * 255).astype(np.uint8)).save(
            pair_dir / "fg_mask" / f"{index:05d}_union.png")
    save_rgb(pair_dir / "source_rgb.png", scan_rgbs[0])
    save_panel(pair_dir)
    record = {
        "pair_id": pair_id, "split": "train", "dataset": "THuman2.1",
        "sequence": subject, "view": "orbit_0_360", "view_type": "cross_view",
        "ref_file_path": str(pair_dir / "source_rgb.png"), "start_file_path": None,
        "target_gt_path": str(pair_dir / "gt_rgb"),
        "gt_rgb_dir": str(pair_dir / "gt_rgb"),
        "coarse_rgb_dir": str(pair_dir / "coarse_rgb"),
        "depth_dir": str(pair_dir / "depth"),
        "normal_dir": str(pair_dir / "normal"),
        "instance_dir": str(pair_dir / "instance"),
        "fg_mask_dir": str(pair_dir / "fg_mask"),
        "resolution": [width, height],
        "angles_deg": angles.tolist(), "focal": focal,
        "coarse_source": "LHM++_3DGS", "coarse_perturbation": "exposure_0.85_1.15_temperature_pm_0.05",
        "elapsed_sec": time.time() - started,
    }
    (pair_dir / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    del model
    torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=WORK / "outputs/liverefiner/thuman_orbits")
    parser.add_argument("--subjects", default="")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    split = json.loads((WORK / "outputs/thuman21_refiner/split_manifest.json").read_text())
    held_out = set(split["val"])
    if args.subjects:
        subjects = [value.strip() for value in args.subjects.split(",") if value.strip()]
    else:
        subjects = [subject for subject in split["train"] if subject not in held_out][:args.count]
    if any(subject in held_out for subject in subjects):
        raise ValueError("THuman validation subject leaked into orbit training")
    if any(int(subject) > 525 for subject in subjects):
        raise ValueError("THuman subject outside Y-up pool 0000-0525")
    args.output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for index, subject in enumerate(subjects):
        print(f"[{index + 1}/{len(subjects)}] THuman {subject}", flush=True)
        record = build_subject(subject, args.output_root, args.device)
        records.append(record)
        print(json.dumps(record), flush=True)
        manifest = args.output_root / "pairs_thuman_orbits.jsonl"
        manifest.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
    print(json.dumps({"subjects": len(records), "manifest": str(args.output_root / "pairs_thuman_orbits.jsonl")}))


if __name__ == "__main__":
    main()
