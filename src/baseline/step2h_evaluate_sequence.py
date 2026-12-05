#!/usr/bin/env python3
"""Evaluate existing and grounded occlusion assets over the full pose sequence."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import lpips
import torch

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from step2e_evaluate_occlusion import AB, OUT, SH_C0, metrics, render
from step3_lbs import bone_transforms, build_model, deform_relative

PERSONS = ("person_0", "person_1")
VIEWS = ("camA", "camB")


def load_assets():
    assets = {"existing": {}, "grounded": {}}
    for person in PERSONS:
        data = np.load(OUT / f"assets_3dgs/{person}_rel.npz")
        assets["existing"][person] = dict(
            p0=data["p0"], quat0=data["quat0"], scale=data["scale"],
            opacity=1 / (1 + np.exp(-data["opacity"])),
            color=0.5 + SH_C0 * data["sh"], idx=data["idx"], w=data["w"],
            A0=data["A0"], trans0=data["trans0"])
        data = np.load(AB / f"final/{person}_rel.npz")
        assets["grounded"][person] = {key: data[key] for key in
                                      ("p0", "quat0", "scale", "opacity", "color", "idx", "w", "A0", "trans0")}
    return assets


def person_mask(instance, index):
    b, g, r = instance[..., 0].astype(int), instance[..., 1].astype(int), instance[..., 2].astype(int)
    return (r > 128) & (g < 128) if index == 0 else (g > 128) & (r < 128)


def write_panel(path, tiles, labels):
    tile_w, tile_h, label_h, columns = 416, 240, 28, 3
    rows = (len(tiles) + columns - 1) // columns
    panel = np.full((rows * (tile_h + label_h), columns * tile_w, 3), 255, np.uint8)
    for index, (tile, label) in enumerate(zip(tiles, labels)):
        row, column = divmod(index, columns)
        x, y = column * tile_w, row * (tile_h + label_h)
        tile = cv2.resize(tile, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        panel[y + label_h:y + label_h + tile_h, x:x + tile_w] = tile
        cv2.putText(panel, label, (x + 6, y + 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), panel, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    cams = json.load(open(OUT / "gt/cameras.json"))["cams"]
    poses = {person: np.load(OUT / f"smplx/{person}.npz") for person in PERSONS}
    assets = load_assets()
    model = build_model("cuda")
    perceptual = lpips.LPIPS(net="alex").cuda().eval()
    eval_dir = AB / "sequence_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rows, frames = [], []
    panel_frames = (0, 20, 40, 60, 80)
    previous = {(method, person, view): None for method in assets for person in PERSONS for view in VIEWS}

    for frame in range(len(poses["person_0"]["transl"])):
        for person in PERSONS:
            z, index = poses[person], int(person[-1])
            transforms = bone_transforms(model, z["betas"][frame], z["global_orient"][frame],
                                         z["body_pose"][frame], z["left_hand_pose"][frame],
                                         z["right_hand_pose"][frame])
            for method, people in assets.items():
                asset = people[person]
                xyz, quat = deform_relative(asset["p0"], asset["quat0"], transforms, asset["A0"],
                                            asset["idx"], asset["w"], asset["trans0"], z["transl"][frame])
                xyz, quat = xyz.astype(np.float32), quat.astype(np.float32)
                for view in VIEWS:
                    cam = cams[view]
                    gt_bgr = cv2.imread(str(OUT / f"gt/{view}/{frame:05d}.png"))
                    gt = gt_bgr[:, :, ::-1]
                    bg = cv2.imread(str(OUT / f"assets_3dgs/bg_{view}.png"))[:, :, ::-1]
                    instance = cv2.imread(str(OUT / f"coarse_renders/{view}/instance/{frame:05d}.png"))
                    mask = person_mask(instance, index)
                    pred, alpha = render(xyz, quat, asset["scale"], asset["opacity"], asset["color"],
                                         np.asarray(cam["w2c"], np.float32), np.asarray(cam["K_out"], np.float32),
                                         cam["out_size"], bg)
                    result = metrics(pred, gt, mask, alpha, perceptual)
                    key = (method, person, view)
                    if previous[key] is not None:
                        previous_pred, previous_mask = previous[key]
                        temporal_mask = mask | previous_mask
                        result["temporal_l1"] = float(np.abs(pred[temporal_mask] - previous_pred[temporal_mask]).mean())
                    else:
                        result["temporal_l1"] = float("nan")
                    previous[key] = (pred, mask)
                    row = dict(frame=frame, person=person, view=view, method=method, **result)
                    rows.append(row)
                    frames.append(row)
                    if frame in panel_frames:
                        tile_dir = eval_dir / f"{person}_{view}"
                        tile_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(tile_dir / f"f{frame:03d}_{method}.png"),
                                    (pred[:, :, ::-1] * 255).astype(np.uint8))
        if frame % 20 == 0:
            print("frame", frame, flush=True)

    summary = []
    for method in assets:
        for person in PERSONS:
            for view in VIEWS:
                selected = [row for row in frames if row["person"] == person and row["view"] == view and row["method"] == method]
                result = dict(method=method, person=person, view=view, n_frames=len(selected))
                for metric in ("psnr", "ssim", "lpips", "alpha_coverage", "silhouette_iou", "mae", "temporal_l1"):
                    values = np.asarray([row[metric] for row in selected], np.float64)
                    result[f"{metric}_mean"] = float(np.nanmean(values))
                    result[f"{metric}_p10"] = float(np.nanpercentile(values, 10))
                summary.append(result)
                print(json.dumps(result), flush=True)

    for person in PERSONS:
        for view in VIEWS:
            tiles, labels = [], []
            for frame in panel_frames:
                tiles.append(cv2.imread(str(OUT / f"gt/{view}/{frame:05d}.png")))
                labels.append(f"GT f{frame:03d}")
                for method in assets:
                    tiles.append(cv2.imread(str(eval_dir / f"{person}_{view}" / f"f{frame:03d}_{method}.png")))
                    labels.append(f"{method} f{frame:03d}")
            write_panel(eval_dir / f"panel_{person}_{view}.jpg", tiles, labels)

    json.dump(frames, open(eval_dir / "frames.json", "w"), indent=1)
    json.dump(summary, open(eval_dir / "summary.json", "w"), indent=1)
    print("saved", eval_dir, flush=True)


if __name__ == "__main__":
    main()
