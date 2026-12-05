#!/usr/bin/env python3
"""Step0-b: 沿时间轴抽帧生成 contact sheet（用于定位"靠近→拥抱"窗口）。

  python src/step0_timesweep.py --cam cam01 --frames 1,26,51,...,301 --tile 480
"""
import argparse
import os
import pickle

import cv2
import numpy as np

from step0_cameras import DATASET, PERSONS, project_fisheye, read_cameras_txt, read_images_txt, quat_to_rot

COLORS = [(255, 128, 0), (0, 200, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="cam01")
    ap.add_argument("--step", type=int, default=25)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=301)
    ap.add_argument("--tile", type=int, default=480)
    ap.add_argument("--out", default="/mnt/d/yunfei/LiveCrowd/outputs/01_hugging_clip0/qc")
    args = ap.parse_args()

    colmap_dir = os.path.join(DATASET, "colmap/workplace")
    cams = read_cameras_txt(os.path.join(colmap_dir, "cameras.txt"))
    imgs = read_images_txt(os.path.join(colmap_dir, "images.txt"))
    with open(os.path.join(colmap_dir, "colmap_from_aria_transforms.pkl"), "rb") as f:
        primary = pickle.load(f)["aria01"]

    w2c, camid = None, None
    for im in imgs:
        if im["name"].startswith(args.cam + "/"):
            qw, qx, qy, qz = im["qvec"]
            m = np.eye(4)
            m[:3, :3] = quat_to_rot(qw, qx, qy, qz)
            m[:3, 3] = im["tvec"]
            w2c, camid = np.dot(m, primary), im["camera_id"]
            break
    assert w2c is not None, f"{args.cam} not in images.txt"
    cam = cams[camid]
    W, H = cam["width"], cam["height"]

    frames = list(range(args.start, args.end + 1, args.step))
    tiles = []
    for t in frames:
        smpl = np.load(os.path.join(DATASET, "processed_data/smpl", f"{t:05d}.npy"), allow_pickle=True).item()
        img = cv2.imread(os.path.join(DATASET, "exo", args.cam, "images", f"{t:05d}.jpg"))
        if img is None:
            continue
        ov = img.copy()
        for p, col in zip(PERSONS, COLORS):
            v = np.asarray(smpl[p]["vertices"], dtype=np.float64)
            uv, z = project_fisheye(v, w2c, cam["params"])
            ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            for u, vv in uv[ok][::25]:
                cv2.circle(ov, (int(u), int(vv)), 9, col, -1)
        vis = cv2.addWeighted(img, 0.6, ov, 0.4, 0)
        hh = int(args.tile * H / W)
        small = cv2.resize(vis, (args.tile, hh))
        cv2.putText(small, f"t={t}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(small)

    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0].shape[:2]
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, im in enumerate(tiles):
        r0, c0 = (i // cols) * th, (i % cols) * tw
        sheet[r0 : r0 + th, c0 : c0 + tw] = im
    p = os.path.join(args.out, f"timesweep_{args.cam}.jpg")
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", p, sheet.shape)


if __name__ == "__main__":
    main()
