#!/usr/bin/env python3
"""Step3-d: 用**图像空间**把每个高斯角色拟合到 GT 掩码上（平移 + 偏航 + 缩放 的坐标下降）。

几何 ICP 在"双臂张开的 T-pose"上有对称歧义；而真正要保证的是"投到 camA 上和 GT 掩码重合"。
所以这里直接在 2D 上优化：投影质心对齐 → yaw 扫描 → 尺度扫描，迭代 3 轮。

  python src/step3e_fit.py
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


def project(rest, rot, A, transl, K, w2c, H, W):
    xyz, _ = deform(rest, rot, A, SK_INDEX, SK_W, transl)
    xc = (w2c[:3, :3] @ xyz.T).T + w2c[:3, 3]
    uv = np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2],
                   K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1)
    ok = (xc[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    return uv, ok, xc[:, 2]


def iou_of(uv, ok, mask, H, W):
    canvas = np.zeros((H, W), np.uint8)
    pts = uv[ok].astype(np.int32)
    canvas[pts[:, 1], pts[:, 0]] = 1
    canvas = cv2.dilate(canvas, np.ones((7, 7), np.uint8)) > 0
    return float((canvas & mask).sum() / max((canvas | mask).sum(), 1))


def main():
    global SK_INDEX, SK_W
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    c = cams["cams"]["camA"]
    K = np.array(c["K_out"], np.float64)
    w2c = np.array(c["w2c"], np.float64)
    H, W = c["out_size"][1], c["out_size"][0]
    R_wc = w2c[:3, :3].T  # cam→world 旋转
    model = build_model("cuda")
    info = {}
    for p in PERSONS:
        sk = np.load(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"))
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        mask = cv2.imread(os.path.join(OUT, "masks", f"{p}.png"), 0) > 127
        SK_INDEX, SK_W = sk["idx"], sk["w"]
        A = bone_transforms(model, z["betas"][0], z["global_orient"][0], z["body_pose"][0],
                            z["left_hand_pose"][0], z["right_hand_pose"][0])
        rest, rot = sk["rest_xyz"].copy(), sk["rest_rot"].copy()
        cen = rest.mean(0)

        ys, xs = np.where(mask)
        mu, mv = xs.mean(), ys.mean()

        best_iou = 0.0
        for it in range(3):
            # 1) 平移：把投影质心对到掩码质心
            uv, ok, dz = project(rest, rot, A, z["transl"][0], K, w2c, H, W)
            du, dv = mu - uv[ok].mean(0)[0], mv - uv[ok].mean(0)[1]
            zmed = float(np.median(dz[ok]))
            d_cam = np.array([du * zmed / K[0, 0], dv * zmed / K[1, 1], 0.0])
            rest = rest + R_wc @ d_cam

            # 2) yaw 扫描
            best = (0.0, 0.0, rest)
            for dy in range(-45, 46, 5):
                R = rot_y(dy)
                r2 = (rest - cen) @ R.T + cen
                uv2, ok2, _ = project(r2, rot, A, z["transl"][0], K, w2c, H, W)
                v = iou_of(uv2, ok2, mask, H, W)
                if v > best[0]:
                    best = (v, dy, r2)
            iou_y, dyaw, rest = best
            qy = mat2quat_batch(rot_y(dyaw)[None])[0]
            rot = quat_mul(np.repeat(qy[None], len(rot), 0), rot)
            rot /= np.linalg.norm(rot, axis=1, keepdims=True)

            # 3) 尺度扫描
            best_s = (iou_y, 1.0, rest)
            for s in [0.92, 0.95, 0.98, 1.0, 1.02, 1.05, 1.08]:
                r2 = (rest - cen) * s + cen
                uv2, ok2, _ = project(r2, rot, A, z["transl"][0], K, w2c, H, W)
                v = iou_of(uv2, ok2, mask, H, W)
                if v > best_s[0]:
                    best_s = (v, s, r2)
            best_iou, s_used, rest = best_s
            print(f"  {p} iter{it}: yaw {dyaw:+.0f}  scale {s_used:.2f}  IoU {best_iou:.3f}  shift({du:+.0f},{dv:+.0f})px")
            cen = rest.mean(0)

        np.savez(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"),
                 T_gs2rest=sk["T_gs2rest"], gs_scale=sk["gs_scale"], idx=sk["idx"], w=sk["w"],
                 rest_xyz=rest.astype(np.float32), rest_rot=rot.astype(np.float32))
        info[p] = dict(iou=best_iou)
    json.dump(info, open(os.path.join(OUT, "assets_3dgs/fit.json"), "w"), indent=1)


def _q2m(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _m2q(m):
    tr = np.trace(m)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    i = int(np.argmax(np.diag(m)))
    if i == 0:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    if i == 1:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        return np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    return np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])


if __name__ == "__main__":
    main()
