#!/usr/bin/env python3
"""Render free-view Gaussian avatars on a ground plane without frame dumps."""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from gsplat import rasterization

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from step2e_evaluate_occlusion import AB, OUT, SH_C0
from step3_lbs import bone_transforms, build_model, deform_relative
from pipeline_utils import discover_persons, get_out_root, load_sam2_rgb_masks, palette_bgr, union_mask
from raster_utils import trace

PERSONS = tuple(discover_persons(get_out_root()))
FFMPEG = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_assets(asset_set):
    assets = {}
    if asset_set.startswith("final"):
        directory = AB / asset_set
        ground_z = float(json.load(open(directory / "summary.json"))["ground_z"])
        for person in PERSONS:
            data = np.load(directory / f"{person}_rel.npz")
            assets[person] = {key: data[key] for key in
                              ("p0", "quat0", "scale", "opacity", "color", "idx", "w", "A0", "trans0")}
    else:
        ground_z = float(json.load(open(AB / "final/summary.json"))["ground_z"])
        for person in PERSONS:
            data = np.load(OUT / f"assets_3dgs/{person}_rel.npz")
            assets[person] = dict(
                p0=data["p0"], quat0=data["quat0"], scale=data["scale"],
                opacity=sigmoid(data["opacity"]), color=0.5 + SH_C0 * data["sh"],
                idx=data["idx"], w=data["w"], A0=data["A0"], trans0=data["trans0"])
    return assets, ground_z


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


def project(points, w2c, K, width, height):
    camera_points = points @ w2c[:3, :3].T + w2c[:3, 3]
    valid = camera_points[:, 2] > 0.02
    uv = np.full((len(points), 2), -1.0)
    uv[valid, 0] = K[0, 0] * camera_points[valid, 0] / camera_points[valid, 2] + K[0, 2]
    uv[valid, 1] = K[1, 1] * camera_points[valid, 1] / camera_points[valid, 2] + K[1, 2]
    return uv, valid


def clip_polygon_near(camera_points, near=0.05):
    clipped = []
    for start, end in zip(camera_points, np.roll(camera_points, -1, axis=0)):
        start_inside, end_inside = start[2] >= near, end[2] >= near
        if start_inside:
            clipped.append(start)
        if start_inside != end_inside:
            ratio = (near - start[2]) / (end[2] - start[2])
            clipped.append(start + ratio * (end - start))
    return np.asarray(clipped)


def ground_image(w2c, K, width, height, ground_z, center, roots):
    image = np.full((height, width, 3), np.array([0.075, 0.082, 0.095], np.float32))
    extent = 4.0
    x0, y0 = center[0] - extent, center[1] - extent
    corners = np.array([[x0, y0, ground_z], [x0 + 2 * extent, y0, ground_z],
                        [x0 + 2 * extent, y0 + 2 * extent, ground_z],
                        [x0, y0 + 2 * extent, ground_z]], np.float64)
    camera_corners = corners @ w2c[:3, :3].T + w2c[:3, 3]
    clipped = clip_polygon_near(camera_corners)
    if len(clipped) >= 3:
        clipped_uv = K[0, 0] * clipped[:, 0] / clipped[:, 2] + K[0, 2]
        clipped_v = K[1, 1] * clipped[:, 1] / clipped[:, 2] + K[1, 2]
        polygon = np.rint(np.stack([clipped_uv, clipped_v], 1)).astype(np.int32)
        cv2.fillConvexPoly(image, polygon, (0.82, 0.84, 0.87), lineType=cv2.LINE_AA)
        for index in range(-16, 17):
            coordinate = index * 0.25
            major = index % 4 == 0
            color = (0.48, 0.51, 0.56) if major else (0.66, 0.69, 0.73)
            lines = [
                np.array([[center[0] + coordinate, y0, ground_z],
                          [center[0] + coordinate, y0 + 2 * extent, ground_z]]),
                np.array([[x0, center[1] + coordinate, ground_z],
                          [x0 + 2 * extent, center[1] + coordinate, ground_z]]),
            ]
            for line in lines:
                camera_line = line @ w2c[:3, :3].T + w2c[:3, 3]
                segment = clip_polygon_near(camera_line)
                if len(segment) != 2:
                    continue
                line_uv = np.stack([K[0, 0] * segment[:, 0] / segment[:, 2] + K[0, 2],
                                    K[1, 1] * segment[:, 1] / segment[:, 2] + K[1, 2]], 1)
                p0 = tuple(np.rint(line_uv[0]).astype(int))
                p1 = tuple(np.rint(line_uv[1]).astype(int))
                clipped_line = cv2.clipLine((0, 0, width, height), p0, p1)
                if clipped_line:
                    cv2.line(image, clipped_line[-2], clipped_line[-1], color, 1, cv2.LINE_AA)
    shadows = np.zeros_like(image)
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for root in roots:
        circle = np.stack([root[0] + 0.24 * np.cos(angles),
                           root[1] + 0.18 * np.sin(angles),
                           np.full_like(angles, ground_z + 0.002)], 1)
        circle_uv, circle_valid = project(circle, w2c, K, width, height)
        if circle_valid.all():
            polygon = np.rint(circle_uv).astype(np.int32)
            layer = np.zeros_like(image)
            cv2.fillConvexPoly(layer, polygon, (0.12, 0.13, 0.15), lineType=cv2.LINE_AA)
            shadows = np.maximum(shadows, layer)
    shadows = cv2.GaussianBlur(shadows, (0, 0), 7.0)
    return np.clip(image - 0.22 * shadows, 0, 1)


def write_video(path, frames, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    command = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {path}")


def write_panel(path, tiles, labels, columns=None):
    tile_w, tile_h, label_h = 416, 240, 28
    columns = columns or len(tiles)
    rows = math.ceil(len(tiles) / columns)
    panel = np.full((rows * (tile_h + label_h), columns * tile_w, 3), 255, np.uint8)
    for index, (tile, label) in enumerate(zip(tiles, labels)):
        row, column = divmod(index, columns)
        x, y = column * tile_w, row * (tile_h + label_h)
        tile = cv2.resize(tile[:, :, ::-1], (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        if tile.dtype != np.uint8:
            tile = np.clip(tile * 255.0, 0, 255).astype(np.uint8)
        panel[y + label_h:y + label_h + tile_h, x:x + tile_w] = tile
        cv2.putText(panel, label, (x + 6, y + 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (0, 0, 0), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), panel, [cv2.IMWRITE_JPEG_QUALITY, 92])


def mesh_geometry(model, poses, faces, frame, w2c, K, width, height):
    verts = []
    for person in PERSONS:
        z = poses[person]
        T = lambda a: torch.tensor(np.asarray(a, np.float32)[None], device="cuda")
        output = model(betas=T(z["betas"][frame]), global_orient=T(z["global_orient"][frame]).unsqueeze(1),
                       body_pose=T(z["body_pose"][frame]).unsqueeze(1), transl=T(z["transl"][frame]),
                       left_hand_pose=T(z["left_hand_pose"][frame]),
                       right_hand_pose=T(z["right_hand_pose"][frame]))
        verts.append(output.vertices[0].detach().cpu().numpy())
    inst, depth, normal = trace(verts, faces, w2c.astype(np.float64), K.astype(np.float64), height, width)
    depth_image = np.zeros((height, width), np.uint8)
    valid = np.isfinite(depth)
    depth_image[valid] = ((1 - np.clip((depth[valid] - 0.5) / 4.0, 0, 1)) * 255).astype(np.uint8)
    return inst, depth_image, (normal[..., ::-1] * 255).astype(np.uint8)


def smplx_overlay(gt, inst):
    image = gt.copy() if gt is not None else np.full((*inst.shape, 3), 32, np.uint8)
    for index, color in enumerate(palette_bgr(12)):
        mask = inst == index
        image[mask] = (0.45 * image[mask] + 0.55 * np.asarray(color)).astype(np.uint8)
    return image


def instance_map(image):
    inst = np.full(image.shape[:2], -1, np.int16)
    for index, color in enumerate(palette_bgr(12)):
        inst[np.all(image == np.asarray(color, np.uint8), axis=2)] = index
    return inst


def no_gt_image(height, width):
    image = np.full((height, width, 3), 32, np.uint8)
    cv2.putText(image, "No GT (free view)", (width // 2 - 145, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (190, 190, 190), 2, cv2.LINE_AA)
    return image


def compose_three_view_frame(rows):
    tile_w, tile_h, label_h, pad = 416, 240, 24, 4
    title_h, column_h = 36, 30
    width = 5 * tile_w + 6 * pad
    height = title_h + column_h + 3 * (label_h + tile_h + pad) + pad
    canvas = np.full((height, width, 3), 25, np.uint8)
    cv2.putText(canvas, "Three-view reconstruction | GT / Render / SMPL-X / Depth / Normal",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    headers = ("GT RGB", "Render RGB", "SMPL-X (GT overlay)", "Depth", "Normal")
    for column, header in enumerate(headers):
        x = pad + column * (tile_w + pad)
        cv2.putText(canvas, header, (x + 8, title_h + 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (120, 220, 255), 1, cv2.LINE_AA)
    for row_index, (label, tiles) in enumerate(rows):
        y = title_h + column_h + row_index * (label_h + tile_h + pad)
        cv2.rectangle(canvas, (pad, y), (pad + width - 2 * pad, y + label_h), (45, 45, 45), -1)
        cv2.putText(canvas, label, (pad + 8, y + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, cv2.LINE_AA)
        for column, tile in enumerate(tiles):
            x = pad + column * (tile_w + pad)
            tile = cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            canvas[y + label_h:y + label_h + tile_h, x:x + tile_w] = tile
    return canvas


def write_summary_video(path, frames, fps, width, height):
    command = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
               "-pix_fmt", "yuv420p", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
            process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-set", choices=("final", "final_multiview", "final_multiview_v2", "final_multiview_v2_frozen", "final_multiview_v2_scale", "final_multiview_v2_patched", "production"), default="final")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--coarse-root", default=None)
    parser.add_argument("--frames", default="all")
    parser.add_argument("--orbit-frame", type=int, default=0)
    parser.add_argument("--orbit-frames", type=int, default=48)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--radius", type=float, default=2.8)
    parser.add_argument("--azimuth-deg", type=float, default=-45.0)
    parser.add_argument("--camera-height", type=float, default=1.25)
    parser.add_argument("--background-mode", choices=("strict", "oracle_debug"), default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(os.environ.get("LIVECROWD_CONFIG", str(WORK / "configs/harmony4d_01_hugging.yaml"))))
    args.background_mode = args.background_mode or cfg.get("background", {}).get("mode", "strict")

    cams = json.load(open(OUT / "gt/cameras.json"))["cams"]
    poses = {person: np.load(OUT / f"smplx/{person}.npz") for person in PERSONS}
    assets, ground_z = load_assets(args.asset_set)
    model = build_model("cuda")
    center = np.mean([poses[person]["transl"][0] for person in PERSONS], axis=0)
    target = center.copy()
    target[2] = ground_z + 0.85
    K_custom = np.array([[600.0, 0.0, args.width / 2],
                         [0.0, 600.0, args.height / 2],
                         [0.0, 0.0, 1.0]], np.float32)

    def camera_at(azimuth):
        angle = np.deg2rad(azimuth)
        camera = target + args.radius * np.array([np.cos(angle), np.sin(angle), 0.0])
        camera[2] = ground_z + args.camera_height
        return camera, look_at(camera, target)

    camera_c, w2c_c = camera_at(args.azimuth_deg)
    output_name = "strict" if args.background_mode == "strict" else args.asset_set
    if args.output_dir:
        output = Path(args.output_dir)
    elif args.asset_set == "final_multiview":
        output = OUT / "visualization/final_multiview"
    else:
        output = OUT / "visualization" / output_name
    output.mkdir(parents=True, exist_ok=True)
    coarse_root = Path(args.coarse_root) if args.coarse_root else (
        OUT / "coarse_renders_backdistilled" if args.asset_set == "final_multiview" else OUT / "coarse_renders")
    backgrounds = {}
    if args.background_mode == "strict":
        bg_a = cv2.imread(str(WORK / cfg["background"]["camA_path"]))
        if bg_a is None:
            raise FileNotFoundError(cfg["background"]["camA_path"])
        backgrounds["camA"] = bg_a[:, :, ::-1].astype(np.float32) / 255.0
        color = np.asarray(cfg["background"]["camB_color"], np.float32) / 255.0
        backgrounds["camB"] = np.broadcast_to(color, (args.height, args.width, 3)).copy()
    else:
        for view in ("camA", "camB"):
            backgrounds[view] = cv2.imread(str(OUT / f"assets_3dgs/bg_{view}.png"))[:, :, ::-1].astype(np.float32) / 255.0

    def gt_for_panel(view, frame, inst):
        gt = cv2.imread(str(OUT / f"gt/{view}/{frame:05d}.png"))
        if args.background_mode == "strict" and view == "camB":
            masks = load_sam2_rgb_masks(OUT, view, frame, PERSONS)
            foreground = (union_mask(masks.values()) if masks is not None else inst >= 0).astype(np.float32)
            alpha = cv2.GaussianBlur(foreground, (0, 0), 1.2)[..., None]
            neutral = np.asarray(cfg["background"]["camB_color"], np.float32)
            gt = np.clip(gt.astype(np.float32) * alpha + neutral * (1 - alpha), 0, 255).astype(np.uint8)
        return gt

    def render_frame(frame, w2c, K, background=None):
        means, quats, scales, opacities, colors = [], [], [], [], []
        roots = []
        for person in PERSONS:
            z, asset = poses[person], assets[person]
            transforms = bone_transforms(model, z["betas"][frame], z["global_orient"][frame],
                                         z["body_pose"][frame], z["left_hand_pose"][frame],
                                         z["right_hand_pose"][frame])
            xyz, quat = deform_relative(asset["p0"], asset["quat0"], transforms, asset["A0"],
                                        asset["idx"], asset["w"], asset["trans0"], z["transl"][frame])
            means.append(xyz)
            quats.append(quat)
            scales.append(asset["scale"])
            opacities.append(asset["opacity"])
            colors.append(asset["color"])
            roots.append(z["transl"][frame])
        tensors = [torch.from_numpy(np.concatenate(values).astype(np.float32)).cuda()
                   for values in (means, quats, scales, opacities, colors)]
        viewmat = torch.from_numpy(w2c.astype(np.float32))[None].cuda()
        K_t = torch.from_numpy(K.astype(np.float32))[None].cuda()
        with torch.no_grad():
            rgb, alpha, _ = rasterization(
                tensors[0], tensors[1] / tensors[1].norm(dim=1, keepdim=True),
                tensors[2], tensors[3], tensors[4], viewmat, K_t,
                args.width, args.height, near_plane=0.05, far_plane=30.0,
                sh_degree=None, render_mode="RGB")
        rgb = rgb[0].clamp(0, 1).cpu().numpy()
        alpha = alpha[0, ..., 0].cpu().numpy()
        ground = ground_image(w2c, K, args.width, args.height, ground_z, center[:2], roots) \
            if background is None else background
        return np.clip(rgb + ground * (1 - alpha[..., None]), 0, 1)

    frame_indices = list(range(len(poses[PERSONS[0]]["transl"]))) if args.frames == "all" else [
        int(value) for value in args.frames.split(",")]
    camc_frames, camc_panel = [], []
    panel_indices = {frame_indices[round(index * (len(frame_indices) - 1) / 4)] for index in range(5)}
    for frame in frame_indices:
        image = render_frame(frame, w2c_c, K_custom)
        camc_frames.append(image)
        if frame in panel_indices:
            camc_panel.append(image)
    camc_video = output / "camC_custom.mp4"
    write_video(camc_video, camc_frames, args.fps)
    write_panel(output / "panel_camC.jpg", camc_panel,
                [f"Cam C frame {frame:03d}" for frame in sorted(panel_indices)])

    orbit_frames, orbit_panel = [], []
    orbit_panel_indices = {round(index * (args.orbit_frames - 1) / 7) for index in range(8)}
    for index in range(args.orbit_frames):
        azimuth = -180.0 + 360.0 * index / args.orbit_frames
        _, w2c = camera_at(azimuth)
        image = render_frame(args.orbit_frame, w2c, K_custom)
        orbit_frames.append(image)
        if index in orbit_panel_indices:
            orbit_panel.append(image)
    orbit_video = output / "camC_orbit.mp4"
    write_video(orbit_video, orbit_frames, args.fps)
    write_panel(output / "panel_orbit.jpg", orbit_panel,
                [f"Orbit {index:02d}" for index in sorted(orbit_panel_indices)], columns=4)

    comparison, labels = [], []
    for view in ("camA", "camB"):
        inst = instance_map(cv2.imread(str(coarse_root / view / "instance/00000.png")))
        comparison.append(gt_for_panel(view, 0, inst)[:, :, ::-1])
        labels.append(f"GT {view} ({args.background_mode})")
        cam = cams[view]
        comparison.append(render_frame(0, np.asarray(cam["w2c"], np.float32),
                                       np.asarray(cam["K_out"], np.float32), backgrounds[view]))
        labels.append(f"Render {view}")
    comparison.append(render_frame(0, w2c_c, K_custom))
    labels.append("Render Cam C")
    write_panel(output / "panel_views.jpg", comparison, labels)

    camc_by_frame = dict(zip(frame_indices, camc_frames))

    def summary_frame(frame):
        rows = []
        for view in ("camA", "camB"):
            cam = cams[view]
            inst = instance_map(cv2.imread(str(coarse_root / view / f"instance/{frame:05d}.png")))
            gt = gt_for_panel(view, frame, inst)
            render_rgb = render_frame(frame, np.asarray(cam["w2c"], np.float32),
                                      np.asarray(cam["K_out"], np.float32), backgrounds[view])
            render_bgr = (render_rgb[:, :, ::-1] * 255).astype(np.uint8)
            depth = cv2.imread(str(coarse_root / view / f"depth/{frame:05d}.png"), cv2.IMREAD_GRAYSCALE)
            normal = cv2.imread(str(coarse_root / view / f"normal/{frame:05d}.png"))
            if args.background_mode == "strict":
                label = "camA | I0-only BG" if view == "camA" else "camB | neutral FG only"
            else:
                label = f"{view} | oracle BG debug"
            rows.append((label, [gt, render_bgr, smplx_overlay(gt, inst),
                                 cv2.cvtColor(depth, cv2.COLOR_GRAY2BGR), normal]))
        inst, depth, normal = mesh_geometry(model, poses, model.faces, frame, w2c_c, K_custom,
                                            args.width, args.height)
        camc_bgr = (camc_by_frame[frame][..., ::-1] * 255).astype(np.uint8)
        rows.append(("Cam C (free view)", [no_gt_image(args.height, args.width), camc_bgr,
                                           smplx_overlay(None, inst),
                                           cv2.cvtColor(depth, cv2.COLOR_GRAY2BGR), normal]))
        return compose_three_view_frame(rows)

    summary_panel = output / "panel_three_views.png"
    summary_video = output / "three_views.mp4"
    first_summary = summary_frame(frame_indices[0])
    cv2.imwrite(str(summary_panel), first_summary)
    write_summary_video(summary_video, (summary_frame(frame) for frame in frame_indices), args.fps,
                        first_summary.shape[1], first_summary.shape[0])
    json.dump(dict(asset_set=args.asset_set, background_mode=args.background_mode,
                   background_config=cfg.get("background", {}), ground_z=ground_z, center=center.tolist(),
                   target=target.tolist(), radius=args.radius,
                   azimuth_deg=args.azimuth_deg, camera_height=ground_z + args.camera_height,
                   camC=dict(K=K_custom.tolist(), w2c=w2c_c.tolist(), camera=camera_c.tolist()),
                   orbit_frames=args.orbit_frames, orbit_frame=args.orbit_frame,
                   outputs=[str(camc_video), str(orbit_video), str(summary_video)],
                   first_frame_panel=str(summary_panel)),
              open(output / "cameras.json", "w"), indent=1)
    print("saved", camc_video, orbit_video, summary_video, summary_panel, flush=True)


if __name__ == "__main__":
    main()
