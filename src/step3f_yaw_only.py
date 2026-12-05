#!/usr/bin/env python3
"""Step3-f: **只调偏航角**（单变量），用 GT 掩码 IoU 作为判据。

上一轮 `step3e_fit.py` 同时优化 平移/yaw/尺度 三个变量会振荡，这版只扫 yaw：
  - 绕竖直轴（y）穿过人体质心旋转
  - 粗扫 ±30° / 2.5°，再在最优附近细扫 ±2.5° / 0.5°
  - 只保留 IoU 有提升的结果（否则不动）

  python src/step3f_yaw_only.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step3_lbs import bone_transforms, build_model, deform, mat2quat_batch, quat_mul
from pipeline_utils import discover_persons, get_out_root

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


def rot_y(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])


def iou_for(rest, rot, A, transl, K, w2c, H, W, mask):
    xyz, _ = deform(rest, rot, A, IDX, WT, transl)
    xc = (w2c[:3, :3] @ xyz.T).T + w2c[:3, 3]
    uv = np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2],
                   K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1)
    ok = (xc[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    canvas = np.zeros((H, W), np.uint8)
    p = uv[ok].astype(np.int32)
    canvas[p[:, 1], p[:, 0]] = 1
    canvas = cv2.dilate(canvas, np.ones((9, 9), np.uint8)) > 0
    return float((canvas & mask).sum() / max((canvas | mask).sum(), 1))


def main():
    global IDX, WT
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    c = cams["cams"]["camA"]
    K = np.array(c["K_out"], np.float64)
    w2c = np.array(c["w2c"], np.float64)
    H, W = c["out_size"][1], c["out_size"][0]
    model = build_model("cuda")
    info = {}

    for p in PERSONS:
        sk = np.load(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"))
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        mask = cv2.imread(os.path.join(OUT, "masks", f"{p}.png"), 0) > 127
        IDX, WT = sk["idx"], sk["w"]
        A = bone_transforms(model, z["betas"][0], z["global_orient"][0], z["body_pose"][0],
                            z["left_hand_pose"][0], z["right_hand_pose"][0])
        rest0, rot0 = sk["rest_xyz"], sk["rest_rot"]
        cen = rest0.mean(0)
        base = iou_for(rest0, rot0, A, z["transl"][0], K, w2c, H, W, mask)

        def try_yaw(deg):
            R = rot_y(deg)
            rest = (rest0 - cen) @ R.T + cen
            qy = mat2quat_batch(R[None])[0]
            rot = quat_mul(np.repeat(qy[None], len(rot0), 0), rot0)
            rot = rot / np.linalg.norm(rot, axis=1, keepdims=True)
            return iou_for(rest, rot, A, z["transl"][0], K, w2c, H, W, mask), rest, rot

        best = (base, 0.0, None, None)
        # 全周扫描：T-pose 近似左右对称，ICP 可能落到"背朝前"的 180° 歧义解，必须全周查
        for deg in np.arange(-180, 180.01, 10.0):
            v, r, q = try_yaw(deg)
            if v > best[0]:
                best = (v, float(deg), r, q)
        if best[2] is not None:
            for deg in np.arange(best[1] - 10, best[1] + 10.01, 1.0):
                v, r, q = try_yaw(deg)
                if v > best[0]:
                    best = (v, float(deg), r, q)

        print(f"{p}: IoU {base:.3f} -> {best[0]:.3f} (yaw {best[1]:+.1f}°)")
        if best[2] is not None and best[0] > base + 1e-3:
            np.savez(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"),
                     T_gs2rest=sk["T_gs2rest"], gs_scale=sk["gs_scale"], idx=sk["idx"], w=sk["w"],
                     rest_xyz=best[2].astype(np.float32), rest_rot=best[3].astype(np.float32))
            applied = best[1]
        else:
            applied = 0.0
        info[p] = dict(iou_before=base, iou_after=best[0], yaw=applied)

    json.dump(info, open(os.path.join(OUT, "assets_3dgs/yaw_fit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
