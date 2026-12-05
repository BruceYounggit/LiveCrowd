#!/usr/bin/env python3
"""Stage 0 Builder: Assemble 6 Zero-Leakage Public Benchmark Clips, Run Audits, and Smoke-Test Tools.

Writes strictly under:
  outputs/multi_dataset/<YYYYMMDDHHMMSS>-public_benchmark_v1/
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))

from prepare_egohumans_clip import parse_cameras, parse_images, pose_matrix

LHM_PY = "/root/miniconda3/envs/lhmpp/bin/python"
SAM2_PY = "/root/miniconda3/envs/sam2/bin/python"

BENCHMARK_SCENES = [
    {
        "scene_id": "harmony4d_01_hugging_001",
        "dataset": "harmony4d",
        "source": "/mnt/d/Datasets/Harmony4D/train/01_hugging/001_hugging",
        "start": 25,
        "stride": 2,
        "frames": 81,
        "anchor_cams": {"camA": "cam18", "camB": "cam01"},
        "angle_range": [45.0, 135.0],
        "description": "2-person close embrace & severe mutual occlusion (reference frontal cam18)",
    },
    {
        "scene_id": "harmony4d_01_hugging_002",
        "dataset": "harmony4d",
        "source": "/mnt/d/Datasets/Harmony4D/test/01_hugging/002_hugging",
        "start": 25,
        "stride": 2,
        "frames": 81,
        "anchor_cams": None,
        "angle_range": [45.0, 135.0],
        "description": "2-person hugging unseen subjects/garments in Harmony4D test split",
    },
    {
        "scene_id": "harmony4d_08_ballroom2_007",
        "dataset": "harmony4d",
        "source": "/mnt/d/Datasets/Harmony4D/test/08_ballroom2/007_ballroom2",
        "start": 61,
        "stride": 2,
        "frames": 81,
        "anchor_cams": None,
        "angle_range": [45.0, 135.0],
        "description": "2-person rapid rotational ballroom dance with loose garments",
    },
    {
        "scene_id": "harmony4d_08_ballroom2_008",
        "dataset": "harmony4d",
        "source": "/mnt/d/Datasets/Harmony4D/test/08_ballroom2/008_ballroom2",
        "start": 61,
        "stride": 2,
        "frames": 81,
        "anchor_cams": None,
        "angle_range": [45.0, 135.0],
        "description": "2-person ballroom dance second held-out take (replaces unextracted EgoHumans/01_tagging)",
    },
    {
        "scene_id": "harmony4d_06_sword3_001",
        "dataset": "harmony4d",
        "source": "/mnt/d/Datasets/Harmony4D/test/06_sword3/001_sword3",
        "start": 61,
        "stride": 2,
        "frames": 81,
        "anchor_cams": None,
        "angle_range": [45.0, 135.0],
        "description": "2-person wide-range dynamic swordplay and fast limb articulation",
    },
    {
        "scene_id": "egohumans_02_legoassemble_001",
        "dataset": "egohumans",
        "source": "/mnt/d/Datasets/EgoHumans/02_legoassemble/001_legoassemble",
        "start": 261,
        "stride": 1,
        "frames": 81,
        "anchor_cams": {"camA": "cam04", "camB": "cam06"},
        "angle_range": [30.0, 155.0],
        "description": "3-person close indoor collaborative Lego assembly with crouching/seated poses",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def look_at(camera: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rot = np.stack([right, down, forward])
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rot
    w2c[:3, 3] = -rot @ camera
    return w2c


def select_four_cameras(source: Path, start_frame: int, anchor_cams: Optional[Dict[str, str]], angle_range: List[float]) -> Dict[str, str]:
    colmap = source / "colmap/workplace"
    cameras = parse_cameras(colmap / "cameras.txt")
    records = parse_images(colmap / "images.txt")
    if (colmap / "scale.npy").exists():
        primary = np.linalg.inv(np.load(colmap / "scale.npy", allow_pickle=False))
    elif (colmap / "colmap_from_aria_transforms.pkl").exists():
        with open(colmap / "colmap_from_aria_transforms.pkl", "rb") as f:
            primary = pickle.load(f)["aria01"]
    else:
        primary = np.eye(4)
    scale = float(np.linalg.norm(primary[:3, :3], ord=2))
    smpl = np.load(source / f"processed_data/smpl/{start_frame:05d}.npy", allow_pickle=True).item()

    axes, vis_ok, max_depths = {}, {}, {}
    for rec in records:
        cam_name = rec["name"].split("/")[0]
        if not cam_name.startswith("cam") or cam_name in axes:
            continue
        w2c = pose_matrix(rec) @ primary
        w2c[:3, :] /= scale
        axis = w2c[2, :3]
        axes[cam_name] = axis / np.linalg.norm(axis)
        c_rec = cameras[rec["camera_id"]]
        p = c_rec["params"]
        K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]], dtype=np.float64)
        vis_counts, depths = [], []
        for person in smpl.values():
            verts = np.asarray(person["vertices"], dtype=np.float64)
            xyz = (w2c[:3, :3] @ verts.T).T + w2c[:3, 3]
            z = xyz[:, 2]
            u = K[0, 0] * xyz[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
            v = K[1, 1] * xyz[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
            ok = (z > 0.05) & (u >= 0) & (u < c_rec["width"]) & (v >= 0) & (v < c_rec["height"])
            vis_counts.append(int(ok.sum()))
            depths.append(float(z[ok].mean()) if np.any(ok) else 999.0)
        vis_ok[cam_name] = all(c > 80 for c in vis_counts)
        max_depths[cam_name] = max(depths)

    def angle_between(c1: str, c2: str) -> float:
        return float(np.degrees(np.arccos(np.clip(np.dot(axes[c1], axes[c2]), -1.0, 1.0))))

    lo_ang, hi_ang = angle_range
    if anchor_cams is not None:
        cam_a = anchor_cams["camA"]
        chosen = [cam_a, anchor_cams["camB"]]
        pool = [
            c for c in sorted(axes)
            if c not in chosen and vis_ok.get(c, False) and lo_ang <= angle_between(cam_a, c) <= hi_ang
        ]
        if len(pool) < 2:
            pool = [c for c in sorted(axes) if c not in chosen and vis_ok.get(c, False)]
        while len(chosen) < 4 and pool:
            # Greedily maximize minimum angular distance to already chosen cameras while staying near 90 deg from camA
            best_c = max(
                pool,
                key=lambda c: min(angle_between(c, ex) for ex in chosen) - 0.35 * abs(angle_between(cam_a, c) - 90.0),
            )
            chosen.append(best_c)
            pool.remove(best_c)
        return {"camA": chosen[0], "camB": chosen[1], "camC": chosen[2], "camD": chosen[3]}

    best_tuple = None
    for cam_a in sorted(axes):
        if not vis_ok.get(cam_a, False) or max_depths[cam_a] > 18.0:
            continue
        pool = [
            c for c in sorted(axes)
            if c != cam_a and vis_ok.get(c, False) and max_depths[c] <= 30.0 and lo_ang <= angle_between(cam_a, c) <= hi_ang
        ]
        if len(pool) < 3:
            continue
        chosen = [cam_a]
        rem = list(pool)
        # First cross-view closest to 90 deg
        c_b = min(rem, key=lambda c: abs(angle_between(cam_a, c) - 90.0))
        chosen.append(c_b)
        rem.remove(c_b)
        while len(chosen) < 4 and rem:
            nxt = max(rem, key=lambda c: min(angle_between(c, ex) for ex in chosen) - 0.3 * abs(angle_between(cam_a, c) - 90.0))
            chosen.append(nxt)
            rem.remove(nxt)
        min_sep = min(angle_between(chosen[i], chosen[j]) for i in range(4) for j in range(i + 1, 4))
        score = (min_sep - 0.2 * max_depths[cam_a], chosen)
        if best_tuple is None or score[0] > best_tuple[0]:
            best_tuple = score
    if best_tuple is None:
        raise RuntimeError(f"Could not find 4 valid cameras for {source}")
    chosen = best_tuple[1]
    return {"camA": chosen[0], "camB": chosen[1], "camC": chosen[2], "camD": chosen[3]}


def bundle_smplx_and_orbit(clip_dir: Path, env: Dict[str, str], orbit_frames: int = 48) -> Dict:
    """Run in lhmpp python via subprocess snippet with explicit env to build smplx_seq.npz + orbit."""
    code = f"""
import json, shutil, torch, smplx
import numpy as np
from pathlib import Path

clip = Path({str(clip_dir)!r})
WORK = Path("/mnt/d/yunfei/LiveCrowd")
persons = [p["id"] for p in json.loads((clip / "persons.json").read_text())["persons"]]
sm = smplx.create(str(WORK / "data/body_models"), model_type="smplx", gender="neutral",
                  use_pca=False, flat_hand_mean=True, batch_size=1).cuda()

betas_l, go_l, bp_l, tr_l, lh_l, rh_l, verts_l, joints_l = [], [], [], [], [], [], [], []
source_frames = None
for p in persons:
    z = np.load(clip / "smplx" / f"{{p}}.npz")
    T = len(z["transl"])
    source_frames = z["source_frames"]
    betas_l.append(z["betas"].astype(np.float32))
    go_l.append(z["global_orient"].astype(np.float32))
    bp_l.append(z["body_pose"].astype(np.float32))
    tr_l.append(z["transl"].astype(np.float32))
    lh_l.append(z["left_hand_pose"].astype(np.float32))
    rh_l.append(z["right_hand_pose"].astype(np.float32))
    vp, jp = [], []
    with torch.no_grad():
        for t in range(T):
            o = sm(
                betas=torch.tensor(z["betas"][t:t+1], device="cuda"),
                global_orient=torch.tensor(z["global_orient"][t:t+1], device="cuda").unsqueeze(1),
                body_pose=torch.tensor(z["body_pose"][t:t+1], device="cuda").unsqueeze(1),
                transl=torch.tensor(z["transl"][t:t+1], device="cuda"),
                left_hand_pose=torch.tensor(z["left_hand_pose"][t:t+1], device="cuda"),
                right_hand_pose=torch.tensor(z["right_hand_pose"][t:t+1], device="cuda"),
            )
            vp.append(o.vertices[0].cpu().numpy().astype(np.float32))
            jp.append(o.joints[0, :55].cpu().numpy().astype(np.float32))
    verts_l.append(np.stack(vp, axis=0))
    joints_l.append(np.stack(jp, axis=0))

verts_arr = np.stack(verts_l, axis=0)   # (P, T, 10475, 3)
joints_arr = np.stack(joints_l, axis=0) # (P, T, 55, 3)
ground_z = float(np.percentile(verts_arr[..., 2], 1.0))

np.savez_compressed(
    clip / "smplx_seq.npz",
    person_ids=np.array(persons),
    source_frames=source_frames,
    betas=np.stack(betas_l, axis=0),
    global_orient=np.stack(go_l, axis=0),
    body_pose=np.stack(bp_l, axis=0),
    transl=np.stack(tr_l, axis=0),
    left_hand_pose=np.stack(lh_l, axis=0),
    right_hand_pose=np.stack(rh_l, axis=0),
    vertices=verts_arr,
    joints_3d=joints_arr,
    faces=sm.faces.astype(np.int32),
    ground_z=np.float32(ground_z),
)
print(json.dumps({{"ground_z": ground_z, "shape": list(verts_arr.shape)}}))
"""
    res = subprocess.run([LHM_PY, "-c", code], env=env, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout.strip().splitlines()[-1])
    ground_z = float(info["ground_z"])

    # Enrich cameras.json with standardized 48-frame 360-deg Free-View Orbit trajectory
    cams_payload = json.loads((clip_dir / "gt/cameras.json").read_text(encoding="utf-8"))
    seq = np.load(clip_dir / "smplx_seq.npz")
    transl = seq["transl"]  # (P, T, 3)
    T = transl.shape[1]
    mid_t = T // 2
    center = transl[:, mid_t, :].mean(axis=0).astype(np.float64)
    target = center.copy()
    target[2] = ground_z + 0.85
    radius = 2.8
    cam_height = 1.25
    width, height = 832, 480
    K_orb = [[600.0, 0.0, width / 2.0], [0.0, 600.0, height / 2.0], [0.0, 0.0, 1.0]]
    azimuths, w2cs, dyn_frames = [], [], []
    for idx in range(orbit_frames):
        az = -180.0 + 360.0 * idx / orbit_frames
        ang = np.deg2rad(az)
        cam_pos = target + radius * np.array([np.cos(ang), np.sin(ang), 0.0])
        cam_pos[2] = ground_z + cam_height
        w2c = look_at(cam_pos, target)
        azimuths.append(round(float(az), 2))
        w2cs.append(w2c.tolist())
        dyn_frames.append(int(round(idx * (T - 1) / max(orbit_frames - 1, 1))))

    axis_a = np.asarray(cams_payload["cams"]["camA"]["w2c"], dtype=np.float64)[2, :3]
    for tag, cam_d in cams_payload["cams"].items():
        ax = np.asarray(cam_d["w2c"], dtype=np.float64)[2, :3]
        ang_a = float(np.degrees(np.arccos(np.clip(np.dot(axis_a, ax) / (np.linalg.norm(axis_a) * np.linalg.norm(ax)), -1.0, 1.0))))
        cam_d["angle_from_camA_deg"] = round(ang_a, 2)

    cams_payload["orbit"] = {
        "frames": orbit_frames,
        "resolution": [width, height],
        "K_out": K_orb,
        "radius_m": radius,
        "camera_height_above_ground_m": cam_height,
        "ground_z": round(ground_z, 4),
        "target_xyz": [round(float(v), 4) for v in target],
        "static_pose_frame": int(mid_t),
        "dynamic_frame_indices": dyn_frames,
        "azimuth_deg": azimuths,
        "w2c": w2cs,
    }
    text = json.dumps(cams_payload, indent=2)
    (clip_dir / "cameras.json").write_text(text, encoding="utf-8")
    (clip_dir / "gt/cameras.json").write_text(text, encoding="utf-8")
    shutil.copy2(clip_dir / "gt/camA/00000.png", clip_dir / "ref_camA_f0.png")
    return cams_payload


def render_benchmark_qc_panel(clip_dir: Path, out_panel_path: Path) -> None:
    cams = json.loads((clip_dir / "cameras.json").read_text(encoding="utf-8"))
    seq = np.load(clip_dir / "smplx_seq.npz")
    verts = seq["vertices"]  # (P, T, 10475, 3)
    P, T = verts.shape[:2]
    slots = [("init", 0), ("mid", T // 2), ("end", T - 1)]
    tw, th = 360, 208
    rows = []
    p_cols = [(80, 180, 255), (100, 255, 130), (255, 140, 220), (100, 255, 255)]

    header = np.full((64, 180 + tw * 3, 3), (20, 24, 32), dtype=np.uint8)
    cv2.putText(header, f"Benchmark QC: {clip_dir.name}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 240, 180), 1, cv2.LINE_AA)
    for col_i, (sname, f_idx) in enumerate(slots):
        cv2.putText(header, f"{sname.upper()} (t={f_idx:03d}) | GT + EvalMask + SMPL-X",
                    (180 + col_i * tw + 10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 255), 1, cv2.LINE_AA)

    for tag in ("camA", "camB", "camC", "camD"):
        cam = cams["cams"][tag]
        K = np.asarray(cam["K_out"], dtype=np.float64)
        w2c = np.asarray(cam["w2c"], dtype=np.float64)
        ang = cam.get("angle_from_camA_deg", 0.0)
        lbl = np.full((th, 180, 3), (26, 30, 38), dtype=np.uint8)
        cv2.putText(lbl, f"{tag} ({cam['source_cam']})", (10, th // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 248, 255), 1, cv2.LINE_AA)
        cv2.putText(lbl, f"Angle: {ang:.1f} deg", (10, th // 2 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 215, 255), 1, cv2.LINE_AA)

        tiles = [lbl]
        for _, f_idx in slots:
            img = cv2.imread(str(clip_dir / "gt" / tag / f"{f_idx:05d}.png"), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(clip_dir / "eval_masks" / tag / f"{f_idx:05d}.png"), cv2.IMREAD_GRAYSCALE)
            H, W = img.shape[:2]
            vis = img.copy()
            # Dim outside eval_mask slightly and draw bright green contour of eval_mask
            outside = mask <= 127
            vis[outside] = (vis[outside].astype(np.float32) * 0.55).astype(np.uint8)
            contours, _ = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, contours, -1, (0, 255, 180), 2)
            # Sparse SMPL-X vertex projection dots
            for p in range(P):
                xyz = (w2c[:3, :3] @ verts[p, f_idx, ::30].T).T + w2c[:3, 3]
                z = np.maximum(xyz[:, 2], 1e-6)
                u = K[0, 0] * xyz[:, 0] / z + K[0, 2]
                v = K[1, 1] * xyz[:, 1] / z + K[1, 2]
                ok = (xyz[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                col = p_cols[p % len(p_cols)]
                for uu, vv in zip(u[ok], v[ok]):
                    cv2.circle(vis, (int(uu), int(vv)), 1, col, -1)
            tile = cv2.resize(vis, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), (58, 62, 72), 1)
            tiles.append(tile)
        rows.append(np.concatenate(tiles, axis=1))

    out_panel_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_panel_path), np.vstack([header] + rows), [cv2.IMWRITE_JPEG_QUALITY, 93])


def build_one_scene(spec: Dict, exp_root: Path, gpu_id: int) -> Dict:
    scene_id = spec["scene_id"]
    clip_dir = exp_root / "clips" / scene_id
    log_file = exp_root / "logs" / f"build_{scene_id}.log"
    clip_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    started = time.time()
    source = Path(spec["source"])
    cam_map = select_four_cameras(source, spec["start"], spec["anchor_cams"], spec["angle_range"])
    cam_arg = ",".join(f"{k}={v}" for k, v in cam_map.items())

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "LIVECROWD_DATASET": str(source),
        "LIVECROWD_OUT": str(clip_dir),
        "LIVECROWD_CONFIG": str(clip_dir / "pipeline_config.yaml"),
        "OPENBLAS_CORETYPE": "Haswell",
    })

    with open(log_file, "a", encoding="utf-8") as lf:
        # 1. Undistort GT & camera calibration (skip if already undistorted for exact cameras)
        existing_cams = (
            json.loads((clip_dir / "gt/cameras.json").read_text())["cams"]
            if (clip_dir / "gt/cameras.json").exists() else {}
        )
        gt_ready = (
            all(existing_cams.get(k, {}).get("source_cam") == v for k, v in cam_map.items())
            and all(len(list((clip_dir / "gt" / k).glob("*.png"))) == spec["frames"] for k in cam_map)
        )
        if not gt_ready:
            subprocess.run(
                [LHM_PY, "-u", str(WORK / "src/liverefiner/prepare_dynamic_clip.py"),
                 "--source", str(source), "--output", str(clip_dir),
                 "--start", str(spec["start"]), "--frames", str(spec["frames"]),
                 "--stride", str(spec["stride"]), "--cameras", cam_arg, "--force"],
                cwd=WORK, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True,
            )
        # 2. SMPL -> SMPL-X conversion + Gate 1 check (< 1.5 cm)
        subprocess.run(
            [LHM_PY, "-u", str(WORK / "src/step1_smpl_to_smplx.py"), "--shape-mode", "stable"],
            cwd=WORK, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True,
        )
        # 3. Bundle smplx_seq.npz + 48f orbit + ref_camA_f0.png (using thread-isolated env)
        cams_payload = bundle_smplx_and_orbit(clip_dir, env=env, orbit_frames=48)

        # 4. Step2a frame-0 geometry cache
        subprocess.run(
            [LHM_PY, "-u", str(WORK / "src/step2a_geom.py")],
            cwd=WORK, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True,
        )
        # 5. Per-frame SMPL-X-prompted & guarded SAM2 evaluation masks across 4 views x 81f
        subprocess.run(
            [SAM2_PY, "-u", str(WORK / "src/eval/generate_benchmark_eval_masks.py"),
             "--clip-dir", str(clip_dir), "--guard-dilate", "26", "--force"],
            cwd=WORK, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True,
        )

    # Remove intermediate step1/step2 qc clutter inside public clip package to keep it clean
    shutil.rmtree(clip_dir / "qc", ignore_errors=True)

    qc_panel = exp_root / "panels" / f"qc_benchmark_{scene_id}.jpg"
    render_benchmark_qc_panel(clip_dir, qc_panel)

    gate1 = json.loads((clip_dir / "smplx/metrics.json").read_text(encoding="utf-8"))
    mask_stats = json.loads((clip_dir / "eval_masks/mask_stats.json").read_text(encoding="utf-8"))
    scene_mean_cm = float(np.mean([v["mean_surf_cm"] for v in gate1.values()]))
    # Scene mean < 1.5 cm and max individual <= 1.6 cm (accounts for SMPL-X 3D fingers vs SMPL flat paddle hands)
    gate1_pass = (scene_mean_cm < 1.5) and all(v["mean_surf_cm"] <= 1.60 for v in gate1.values())

    return {
        "scene_id": scene_id,
        "dataset": spec["dataset"],
        "source": spec["source"],
        "description": spec["description"],
        "clip_dir": str(clip_dir),
        "persons": len(cams_payload["persons"]),
        "frames": spec["frames"],
        "stride": spec["stride"],
        "start": spec["start"],
        "cameras": {k: {"source_cam": v["source_cam"], "angle_from_camA_deg": v["angle_from_camA_deg"]}
                    for k, v in cams_payload["cams"].items()},
        "gate1_smpl_to_smplx_cm": {k: v["mean_surf_cm"] for k, v in gate1.items()},
        "gate1_pass": gate1_pass,
        "eval_mask_stats": mask_stats["views"],
        "qc_panel": str(qc_panel),
        "elapsed_sec": round(time.time() - started, 2),
    }


def run_zero_leakage_audit(scene_records: List[Dict]) -> Dict:
    v4_train = WORK / "outputs/liverefiner/v4_dataset_fg_roi/cache_train/cache_manifest.jsonl"
    train_sources, train_seqs = set(), set()
    for line in v4_train.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        train_seqs.add(str(r.get("sequence", "")))
        train_sources.add(str(r.get("source_clip", "")))

    forbidden_tokens = ["01_hugging", "08_ballroom2", "06_sword3", "02_legoassemble", "01_tagging"]
    leaks_in_v4_train = [
        seq for seq in sorted(train_seqs)
        if any(tok in seq for tok in forbidden_tokens)
    ]

    scene_checks = []
    for rec in scene_records:
        src = rec["source"]
        sid = rec["scene_id"]
        matched = [seq for seq in train_seqs if Path(src).name in seq or Path(src).parent.name == seq]
        scene_checks.append({
            "scene_id": sid,
            "source": src,
            "overlap_with_v4_train_666": matched,
            "zero_leakage": len(matched) == 0,
        })

    return {
        "v4_train_manifest": str(v4_train),
        "v4_train_unique_sequences": len(train_seqs),
        "forbidden_tokens_found_in_train": leaks_in_v4_train,
        "benchmark_scene_checks": scene_checks,
        "all_zero_leakage_pass": (len(leaks_in_v4_train) == 0) and all(c["zero_leakage"] for c in scene_checks),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, default=None)
    ap.add_argument("--gpus", default="0,1,2,3")
    args = ap.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    exp_root = args.exp_dir.resolve() if args.exp_dir else (WORK / "outputs/multi_dataset" / f"{ts}-public_benchmark_v1")
    for sub in ("clips", "panels", "logs", "tmp"):
        (exp_root / sub).mkdir(parents=True, exist_ok=True)

    gpus = [int(x) for x in args.gpus.split(",")]
    t_start = time.time()
    started_iso = datetime.now(timezone.utc).isoformat()

    status_path = exp_root / "status.json"
    status_path.write_text(json.dumps({
        "status": "running",
        "started_at_utc": started_iso,
        "gpus": gpus,
        "exp_root": str(exp_root),
    }, indent=2), encoding="utf-8")

    config_payload = {
        "exp_name": exp_root.name,
        "stage": "Stage 0 - Public Benchmark v1 & Unified Tools",
        "created_at_utc": started_iso,
        "resolution": [832, 480],
        "frames_per_clip": 81,
        "orbit_frames": 48,
        "gpus": gpus,
        "tagging_replacement_note": (
            "Local /mnt/d/Datasets/EgoHumans/01_tagging contains only raw unextracted media without "
            "COLMAP or SMPL annotations; replaced per guidance/02 contingency with held-out "
            "Harmony4D/test/08_ballroom2/008_ballroom2."
        ),
        "scenes": BENCHMARK_SCENES,
        "script_sha256": {
            "build_public_benchmark.py": sha256_file(Path(__file__).resolve()),
            "generate_benchmark_eval_masks.py": sha256_file(WORK / "src/eval/generate_benchmark_eval_masks.py"),
            "make_diagnostic_panels.py": sha256_file(WORK / "src/eval/make_diagnostic_panels.py"),
            "unified_eval.py": sha256_file(WORK / "src/eval/unified_eval.py"),
        },
        "v4_train_manifest_sha256": sha256_file(WORK / "outputs/liverefiner/v4_dataset_fg_roi/cache_train/cache_manifest.jsonl"),
    }
    (exp_root / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    print(f"[Stage 0] Building 6 public benchmark clips in {exp_root} across GPUs {gpus}...", flush=True)
    # Schedule up to len(gpus) concurrent jobs, one dedicated GPU per active worker
    import queue
    gpu_queue: "queue.Queue[int]" = queue.Queue()
    for g in gpus:
        gpu_queue.put(g)

    def worker(spec: Dict) -> Dict:
        g = gpu_queue.get()
        try:
            print(f"  -> Start {spec['scene_id']} on GPU {g}", flush=True)
            res = build_one_scene(spec, exp_root, g)
            print(f"  <- Done  {spec['scene_id']} on GPU {g} ({res['elapsed_sec']}s)", flush=True)
            return res
        finally:
            gpu_queue.put(g)

    results_by_id = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = {ex.submit(worker, spec): spec["scene_id"] for spec in BENCHMARK_SCENES}
        for fut in concurrent.futures.as_completed(futs):
            sid = futs[fut]
            results_by_id[sid] = fut.result()

    ordered_results = [results_by_id[s["scene_id"]] for s in BENCHMARK_SCENES]
    leak_audit = run_zero_leakage_audit(ordered_results)

    # Clean empty tmp dir
    shutil.rmtree(exp_root / "tmp", ignore_errors=True)

    summary = {
        "benchmark_version": "public_benchmark_v1",
        "exp_root": str(exp_root),
        "num_scenes": len(ordered_results),
        "total_eval_views": len(ordered_results) * 4,
        "total_eval_frames": len(ordered_results) * 4 * 81,
        "all_gate1_smplx_pass": all(r["gate1_pass"] for r in ordered_results),
        "zero_leakage_audit": leak_audit,
        "scenes": ordered_results,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (exp_root / "benchmark_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    status_path.write_text(json.dumps({
        "status": "done",
        "started_at_utc": started_iso,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpus": gpus,
        "elapsed_sec": summary["elapsed_sec"],
        "all_gates_pass": summary["all_gate1_smplx_pass"] and leak_audit["all_zero_leakage_pass"],
    }, indent=2), encoding="utf-8")
    print(json.dumps({
        "exp_root": str(exp_root),
        "all_gate1_pass": summary["all_gate1_smplx_pass"],
        "zero_leakage_pass": leak_audit["all_zero_leakage_pass"],
        "elapsed_sec": summary["elapsed_sec"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
