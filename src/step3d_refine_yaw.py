#!/usr/bin/env python3
"""Step3-c: 用**图像空间**（与 GT 掩码的 IoU）精修高斯的偏航角，绕竖直轴。

几何 ICP 在"双臂张开的 T-pose"上条件很差（容易落到不同的对称极小值）。
这里换个判据：把第 0 帧的高斯投到 camA 上，和 Step2 的逐人掩码比 IoU，扫 yaw。

  python src/step3d_refine_yaw.py
"""
import json
import os

import cv2
import numpy as np
import torch
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step3_lbs import build_model, bone_transforms, deform, load_gs
from pipeline_utils import discover_persons, get_out_root

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


def rot_y(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])


def main():
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    c = cams["cams"]["camA"]
    K = np.array(c["K_out"])
    w2c = np.array(c["w2c"])
    H, W = c["out_size"][1], c["out_size"][0]
    model = build_model("cuda")
    info = {}
    for k, p in enumerate(PERSONS):
        sk = np.load(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"))
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        m = cv2.imread(os.path.join(OUT, "masks", f"{p}.png"), 0) > 127
        A = bone_transforms(model, z["betas"][0], z["global_orient"][0], z["body_pose"][0],
                            z["left_hand_pose"][0], z["right_hand_pose"][0])
        rest = sk["rest_xyz"].copy()
        rot = sk["rest_rot"].copy()
        cen = rest.mean(0)
        best = (-1, 0.0, None)
        for dy in range(-60, 61, 5):
            R = rot_y(dy)
            rest2 = (rest - cen) @ R.T + cen
            xyz, _ = deform(rest2, rot, A, sk["idx"], sk["w"], z["transl"][0])
            xc = (w2c[:3, :3] @ xyz.T).T + w2c[:3, 3]
            uv = np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2],
                           K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1)
            ok = (xc[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            canvas = np.zeros((H, W), np.uint8)
            for u, v in uv[ok]:
                canvas[int(v), int(u)] = 1
            canvas = cv2.dilate(canvas, np.ones((7, 7), np.uint8)) > 0
            iou = float((canvas & m).sum() / max((canvas | m).sum(), 1))
            if iou > best[0]:
                best = (iou, float(dy), rest2)
        print(f"{p}: best yaw {best[1]:+.0f} deg, IoU={best[0]:.3f}")
        # 把修正写回 skin.npz
        np.savez(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"),
                 T_gs2rest=sk["T_gs2rest"], gs_scale=sk["gs_scale"], idx=sk["idx"], w=sk["w"],
                 rest_xyz=best[2], rest_rot=rot)
        info[p] = dict(yaw_deg=best[1], iou=best[0])
    json.dump(info, open(os.path.join(OUT, "assets_3dgs/yaw.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
