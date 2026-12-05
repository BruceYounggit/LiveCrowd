#!/usr/bin/env python3
"""Cam A sequence-visible appearance adaptation with frozen geometry and opacity."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization
from scipy.spatial import cKDTree

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from step3_lbs import bone_transforms, build_model, deform_relative
from pipeline_utils import discover_persons, get_out_root, load_instance_masks

OUT = get_out_root()
RUNS = OUT / "runs"
PERSONS = discover_persons(OUT)
FFMPEG = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_frames(value):
    frames = []
    for part in value.split(","):
        if "-" in part:
            start, end = map(int, part.split("-", 1))
            frames.extend(range(start, end + 1))
        else:
            frames.append(int(part))
    return sorted(set(frames))


def save_curves(path, loss_history, metric_history):
    width, height, pad = 1000, 360, 50
    image = np.full((height, width, 3), 245, np.uint8)
    cv2.putText(image, "Training loss and Cam A PSNR delta", (pad, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    if loss_history:
        values = np.asarray([row["loss"] for row in loss_history], np.float32)
        points = np.stack([np.linspace(pad, width - pad, len(values)),
                           height - pad - values / max(float(values.max()), 1e-6) * (height - 2 * pad)], 1)
        cv2.polylines(image, [np.rint(points).astype(np.int32)], False, (180, 80, 40), 2, cv2.LINE_AA)
    cam_a = [row for row in metric_history if row["view"] == "camA"]
    if cam_a:
        by_step = {}
        for row in cam_a:
            by_step.setdefault(row["step"], []).append(row["adapted_psnr"] - row["baseline_psnr"])
        steps = np.asarray(sorted(by_step), np.float32)
        values = np.asarray([float(np.mean(by_step[int(step)])) for step in steps], np.float32)
        upper = max(float(values.max()), 1.0)
        points = np.stack([pad + steps / max(float(steps.max()), 1.0) * (width - 2 * pad),
                           height - pad - values / upper * (height - 2 * pad)], 1)
        cv2.polylines(image, [np.rint(points).astype(np.int32)], False, (50, 130, 50), 2, cv2.LINE_AA)
        cv2.putText(image, f"final Cam A delta: {values[-1]:.3f} dB", (pad, height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 90, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), image)


def union_masks(masks, persons=PERSONS):
    union = np.zeros_like(masks[persons[0]], dtype=bool)
    for person in persons:
        union |= masks[person]
    return union


def expanded_bbox(mask, pad=24):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    return (max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1),
            max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1))


def uint8_rgb(image):
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def psnr(pred, target, mask):
    if not mask.any():
        return float("nan")
    mse = float(np.mean((pred[mask] - target[mask]) ** 2))
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-12)))


def save_panel(path, frame_indices, images):
    tile_w, tile_h, label_h, pad = 416, 240, 26, 4
    rows = ("GT", "Baseline B0", "Adapted")
    canvas = np.full((len(rows) * (tile_h + label_h + pad) + pad,
                      len(frame_indices) * (tile_w + pad) + pad, 3), 25, np.uint8)
    for column, frame in enumerate(frame_indices):
        x = pad + column * (tile_w + pad)
        for row_index, row in enumerate(rows):
            y = pad + row_index * (tile_h + label_h + pad)
            cv2.rectangle(canvas, (x, y), (x + tile_w, y + label_h), (45, 45, 45), -1)
            cv2.putText(canvas, f"{row} | frame {frame:03d}", (x + 6, y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
            tile = images[frame][row_index]
            tile = cv2.resize(tile[:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            canvas[y + label_h:y + label_h + tile_h, x:x + tile_w] = tile
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])


def write_video(path, frames, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    command = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="run_r1_pilot")
    parser.add_argument("--frames", default="0,20,40,60", help="evaluation frames")
    parser.add_argument("--train-frames", default="", help="training frames; defaults to evaluation frames")
    parser.add_argument("--panel-name", default="panel_r1_pilot.jpg")
    parser.add_argument("--video-prefix", default="pilot")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--person", default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--color-lr", type=float, default=0.01)
    parser.add_argument("--delta-limit", type=float, default=0.15)
    parser.add_argument("--graph-weight", type=float, default=2.0)
    parser.add_argument("--prior-weight", type=float, default=0.05)
    parser.add_argument("--perceptual-weight", type=float, default=0.03)
    parser.add_argument("--gradient-weight", type=float, default=0.2)
    parser.add_argument("--temporal-weight", type=float, default=0.02)
    parser.add_argument("--holdout-every", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.person != "all" and args.person not in PERSONS:
        parser.error(f"unknown person: {args.person}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    eval_frame_indices = parse_frames(args.frames)
    train_frame_indices = parse_frames(args.train_frames) if args.train_frames else eval_frame_indices
    frame_indices = sorted(set(eval_frame_indices) | set(train_frame_indices))
    persons = PERSONS if args.person == "all" else (args.person,)
    run_dir = RUNS / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.exists() and not args.force:
        status = json.load(open(status_path))
        if status.get("status") == "completed":
            print("already completed", run_dir)
            return

    config = dict(args=vars(args), frame_indices=eval_frame_indices, train_frames=train_frame_indices,
                  persons=list(persons), train_view="camA", eval_views=["camA", "camB"], geometry_frozen=True,
                  opacity_frozen=True, background="oracle_bg_plate",
                  baseline_assets={p: str(OUT / f"occlusion_ab/final/{p}_rel.npz") for p in PERSONS})
    json.dump(config, open(run_dir / "config.json", "w"), indent=1)
    json.dump({"step": args.run_name, "status": "running",
               "started_at": datetime.now(timezone.utc).isoformat(), "gate_passed": False},
              open(status_path, "w"), indent=1)

    try:
        cams = json.load(open(OUT / "gt/cameras.json"))["cams"]
        cam = cams["camA"]
        w2c = np.asarray(cam["w2c"], np.float32)
        K = np.asarray(cam["K_out"], np.float32)
        width, height = map(int, cam["out_size"])
        gt = {(view, frame): cv2.cvtColor(cv2.imread(str(OUT / f"gt/{view}/{frame:05d}.png")),
                                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
              for view in ("camA", "camB") for frame in frame_indices}
        backgrounds = {view: cv2.cvtColor(cv2.imread(str(OUT / f"assets_3dgs/bg_{view}.png")),
                                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                       for view in ("camA", "camB")}
        visible, train_masks, holdout_masks = {}, {}, {}
        for frame in frame_indices:
            instance_path = OUT / f"coarse_renders/camA/instance/{frame:05d}.png"
            masks = load_instance_masks(instance_path, PERSONS)
            visible[frame] = masks
            yy, xx = np.indices(next(iter(masks.values())).shape)
            checkerboard = args.holdout_every > 0 and ((xx + yy) % args.holdout_every == 0)
            for person in PERSONS:
                eroded = cv2.erode(masks[person].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                holdout_masks[(frame, person)] = eroded & checkerboard
                train_masks[(frame, person)] = eroded & ~checkerboard

        poses = {person: np.load(OUT / f"smplx/{person}.npz") for person in PERSONS}
        asset_data = {person: np.load(OUT / f"occlusion_ab/final/{person}_rel.npz") for person in PERSONS}
        model = build_model("cuda")
        geometries = {}
        for frame in frame_indices:
            means, quats = [], []
            for person in PERSONS:
                z, asset = poses[person], asset_data[person]
                transforms = bone_transforms(model, z["betas"][frame], z["global_orient"][frame],
                                             z["body_pose"][frame], z["left_hand_pose"][frame],
                                             z["right_hand_pose"][frame])
                xyz, quat = deform_relative(asset["p0"], asset["quat0"], transforms, asset["A0"],
                                            asset["idx"], asset["w"], asset["trans0"], z["transl"][frame])
                means.append(xyz.astype(np.float32))
                quats.append(quat.astype(np.float32))
            geometries[frame] = (torch.from_numpy(np.concatenate(means)).cuda(),
                                 torch.from_numpy(np.concatenate(quats)).cuda())

        sizes = [len(asset_data[person]["p0"]) for person in PERSONS]
        scales = torch.from_numpy(np.concatenate([asset_data[p]["scale"] for p in PERSONS]).astype(np.float32)).cuda()
        opacities = torch.from_numpy(np.concatenate([asset_data[p]["opacity"] for p in PERSONS]).astype(np.float32)).cuda()
        base_colors = [torch.from_numpy(asset_data[p]["color"].astype(np.float32)).cuda() for p in PERSONS]
        color_deltas = {person: torch.nn.Parameter(torch.zeros_like(base_colors[i]))
                        for i, person in enumerate(PERSONS) if person in persons}
        trainable = list(color_deltas.values())
        optimizer = torch.optim.Adam(trainable, lr=args.color_lr)

        edge_data = {}
        for i, person in enumerate(PERSONS):
            if person not in persons:
                continue
            points = asset_data[person]["p0"]
            distances, indices = cKDTree(points).query(points, k=9)
            edge_a = torch.from_numpy(np.repeat(np.arange(len(points)), 8)).cuda()
            edge_b = torch.from_numpy(indices[:, 1:].reshape(-1)).cuda()
            edge_w = torch.from_numpy(np.exp(-((distances[:, 1:] / 0.03) ** 2)).reshape(-1).astype(np.float32)).cuda()
            edge_w /= edge_w.sum() + 1e-12
            edge_data[person] = (edge_a, edge_b, edge_w)

        view_tensors = {}
        for view in ("camA", "camB"):
            c = cams[view]
            view_tensors[view] = (torch.from_numpy(np.asarray(c["w2c"], np.float32))[None].cuda(),
                                  torch.from_numpy(np.asarray(c["K_out"], np.float32))[None].cuda())
        background_t = {view: torch.from_numpy(backgrounds[view]).cuda() for view in ("camA", "camB")}
        target_t = {key: torch.from_numpy(value).cuda() for key, value in gt.items()}
        train_mask_t = {key: torch.from_numpy(value).cuda() for key, value in train_masks.items()}
        import lpips
        perceptual = lpips.LPIPS(net="alex").cuda().eval()
        for parameter in perceptual.parameters():
            parameter.requires_grad_(False)

        def current_colors():
            colors = []
            for i, person in enumerate(PERSONS):
                if person in color_deltas:
                    delta = args.delta_limit * torch.tanh(color_deltas[person] / args.delta_limit)
                    colors.append((base_colors[i] + delta).clamp(0, 1))
                else:
                    colors.append(base_colors[i])
            return colors

        def forward(frame, view):
            means, quats = geometries[frame]
            colors = torch.cat(current_colors())
            viewmat, K_t = view_tensors[view]
            rgb, alpha, _ = rasterization(
                means, quats / quats.norm(dim=1, keepdim=True), scales, opacities, colors,
                viewmat, K_t, width, height, near_plane=0.05, far_plane=30.0,
                sh_degree=None, render_mode="RGB")
            rgb = rgb[0].clamp(0, 1) + background_t[view] * (1 - alpha[0])
            return rgb, alpha[0, ..., 0]

        baseline_images = {}
        with torch.no_grad():
            for view in ("camA", "camB"):
                for frame in eval_frame_indices:
                    base_rgb, _ = forward(frame, view)
                    baseline_images[(view, frame)] = uint8_rgb(base_rgb.cpu().numpy())

        @torch.no_grad()
        def evaluate(step):
            rows, images = [], {}
            for view in ("camA", "camB"):
                video_frames = []
                for frame in eval_frame_indices:
                    rgb, alpha = forward(frame, view)
                    pred = uint8_rgb(rgb.cpu().numpy())
                    target = uint8_rgb(gt[(view, frame)])
                    base = baseline_images[(view, frame)]
                    union = union_masks(visible[frame])
                    row = dict(step=step, view=view, frame=frame,
                               baseline_psnr=psnr(base, target, union), adapted_psnr=psnr(pred, target, union))
                    for person in PERSONS:
                        mask = visible[frame][person]
                        row[f"baseline_psnr_{person}"] = psnr(base, target, mask)
                        row[f"adapted_psnr_{person}"] = psnr(pred, target, mask)
                        if view == "camA":
                            holdout = holdout_masks[(frame, person)]
                            row[f"baseline_holdout_psnr_{person}"] = psnr(base, target, holdout)
                            row[f"adapted_holdout_psnr_{person}"] = psnr(pred, target, holdout)
                    rows.append(row)
                    images[(view, frame)] = [target, base, pred]
                    video_frames.append(np.concatenate([target[:, :, ::-1], base[:, :, ::-1], pred[:, :, ::-1]], axis=1))
                write_video(run_dir / f"{args.video_prefix}_{view}_step{step:03d}.mp4", video_frames, 4)
            return rows, images

        history = []
        loss_history = []
        snapshot_steps = {step for step in (50, 100, 150, 200, 300, 500) if 0 < step <= args.steps}
        log_interval = max(1, args.steps // 6)
        for step in range(args.steps + 1):
            if step % 50 == 0 or step == args.steps:
                rows, images = evaluate(step)
                history.extend(rows)
                json.dump(history, open(run_dir / "metrics_frames.json", "w"), indent=1)
                selected = [row for row in rows if row["view"] == "camA"]
                delta = float(np.mean([row["adapted_psnr"] - row["baseline_psnr"] for row in selected]))
                print("eval", step, "Cam A mean PSNR delta", round(delta, 4), flush=True)
            if step == args.steps:
                break

            frame = int(np.random.choice(train_frame_indices))
            rgb, _ = forward(frame, "camA")
            target = target_t[("camA", frame)]
            loss = torch.zeros((), device="cuda")
            for person in PERSONS:
                if person not in persons:
                    continue
                mask = train_mask_t[(frame, person)]
                if not mask.any():
                    continue
                loss = loss + torch.abs(rgb - target)[mask].mean()
                pred_dx = torch.abs(rgb[:, 1:] - rgb[:, :-1])
                gt_dx = torch.abs(target[:, 1:] - target[:, :-1])
                pred_dy = torch.abs(rgb[1:] - rgb[:-1])
                gt_dy = torch.abs(target[1:] - target[:-1])
                dx_mask = mask[:, 1:] & mask[:, :-1]
                dy_mask = mask[1:] & mask[:-1]
                gradient = 0.5 * (torch.abs(pred_dx - gt_dx)[dx_mask].mean() +
                                  torch.abs(pred_dy - gt_dy)[dy_mask].mean())
                loss = loss + args.gradient_weight * gradient
                edge_a, edge_b, edge_w = edge_data[person]
                delta = color_deltas[person]
                graph = (((delta[edge_a] - delta[edge_b]).square().mean(1)) * edge_w).sum()
                loss = loss + args.graph_weight * graph + args.prior_weight * delta.square().mean()

            union = union_masks(visible[frame])
            bbox = expanded_bbox(union)
            if bbox is not None:
                x0, x1, y0, y1 = bbox
                pred_crop = rgb[y0:y1, x0:x1].permute(2, 0, 1)[None]
                target_crop = target[y0:y1, x0:x1].permute(2, 0, 1)[None]
                loss = loss + args.perceptual_weight * perceptual(pred_crop * 2 - 1, target_crop * 2 - 1).mean()

            adjacent = [other for other in frame_indices if abs(other - frame) == 1]
            if adjacent and args.temporal_weight > 0:
                other = adjacent[0]
                other_rgb, _ = forward(other, "camA")
                temporal_mask = torch.from_numpy(union_masks(visible[frame]) |
                                                  union_masks(visible[other])).cuda()
                loss = loss + args.temporal_weight * torch.abs(rgb - other_rgb)[temporal_mask].mean()

            loss = loss / len(persons)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_history.append(dict(step=step, loss=float(loss.detach())))
            if step % log_interval == 0:
                print("step", step, "loss", round(float(loss.detach()), 6), flush=True)
            if step % 50 == 0:
                json.dump(loss_history, open(run_dir / "loss_history.json", "w"), indent=1)
                save_curves(run_dir / "training_curves.png", loss_history, history)
            if step in snapshot_steps:
                colors = current_colors()
                for i, person in enumerate(PERSONS):
                    if person not in persons:
                        continue
                    payload = {key: asset_data[person][key] for key in asset_data[person].files}
                    payload["color"] = colors[i].detach().cpu().numpy()
                    payload["info"] = json.dumps(dict(experiment=args.run_name, step=step,
                                                       train_view="camA", geometry_frozen=True,
                                                       opacity_frozen=True, delta_limit=args.delta_limit))
                    np.savez_compressed(run_dir / "checkpoints" / f"{person}_s{step:03d}.npz", **payload)

        rows, images = evaluate(args.steps)
        panel_count = min(8, len(eval_frame_indices))
        panel_indices = [eval_frame_indices[round(index * (len(eval_frame_indices) - 1) / max(panel_count - 1, 1))]
                         for index in range(panel_count)]
        cam_a_images = {frame: images[("camA", frame)] for frame in panel_indices}
        save_panel(run_dir / args.panel_name, panel_indices, cam_a_images)
        json.dump(loss_history, open(run_dir / "loss_history.json", "w"), indent=1)
        save_curves(run_dir / "training_curves.png", loss_history, history)
        final_colors = current_colors()
        for i, person in enumerate(PERSONS):
            if person not in persons:
                continue
            payload = {key: asset_data[person][key] for key in asset_data[person].files}
            payload["color"] = final_colors[i].detach().cpu().numpy()
            payload["info"] = json.dumps(dict(experiment=args.run_name, steps=args.steps,
                                               train_view="camA", geometry_frozen=True,
                                               opacity_frozen=True, delta_limit=args.delta_limit))
            np.savez_compressed(run_dir / "checkpoints" / f"{person}_final.npz", **payload)

        cam_a_final = [row for row in rows if row["view"] == "camA"]
        summary = {
            "experiment": args.run_name,
            "frames": eval_frame_indices,
            "train_frames": train_frame_indices,
            "camA_mean_psnr_delta": float(np.mean([r["adapted_psnr"] - r["baseline_psnr"] for r in cam_a_final])),
            "camA_mean_holdout_psnr_delta": float(np.nanmean([
                r[f"adapted_holdout_psnr_{p}"] - r[f"baseline_holdout_psnr_{p}"]
                for r in cam_a_final for p in persons])),
            "camB_mean_psnr_delta": float(np.mean([r["adapted_psnr"] - r["baseline_psnr"]
                                                   for r in rows if r["view"] == "camB"])),
            "final_step": args.steps,
            "geometry_frozen": True,
            "opacity_frozen": True,
        }
        json.dump(summary, open(run_dir / "metrics_summary.json", "w"), indent=1)
        json.dump({"step": args.run_name, "status": "completed", "gate_passed": None,
                   "completed_at": datetime.now(timezone.utc).isoformat(),
                   "summary": summary,
                   "artifacts": [args.panel_name, "training_curves.png", "metrics_frames.json", "metrics_summary.json",
                                 "%s_camA_step%03d.mp4" % (args.video_prefix, args.steps),
                                 "%s_camB_step%03d.mp4" % (args.video_prefix, args.steps)]},
                  open(status_path, "w"), indent=1)
        print("saved", run_dir, summary, flush=True)
    except Exception:
        traceback.print_exc()
        (run_dir / "logs/traceback.txt").write_text(traceback.format_exc())
        failure = np.full((240, 832, 3), 32, np.uint8)
        cv2.putText(failure, "R1 pilot failed; see logs/traceback.txt", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(run_dir / "panel_failed.jpg"), failure)
        json.dump({"step": args.run_name, "status": "failed", "gate_passed": False,
                   "failed_at": datetime.now(timezone.utc).isoformat(),
                   "artifacts": ["panel_failed.jpg", "logs/traceback.txt"]}, open(status_path, "w"), indent=1)
        raise


if __name__ == "__main__":
    main()
