#!/usr/bin/env python3
"""Step3-a: oracle 背景板（改进版）。

之前直接用时间中位数 → 自动曝光/白平衡随帧漂移，中位数会偏蓝、发灰。
现在：逐帧按"未遮挡区域的平均颜色"归一化到第 0 帧，再取中位数；剩下的空洞用 Telea 补。

输出: assets_3dgs/bg_camA.png, bg_camB.png, bg_meta.json（含 inpaint 比例）
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import yaml
import smplx

from raster_utils import trace

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
PERSONS = ["person_0", "person_1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(OUT, "assets_3dgs"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
    n = cfg["window"]["T"]
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    dev = "cuda"
    model = smplx.create(os.path.join(WORK, "data/body_models"), model_type="smplx", gender="neutral",
                         use_pca=False, flat_hand_mean=True).to(dev)
    faces = model.faces.astype(np.int64)
    T = lambda a: torch.tensor(np.asarray(a, np.float32)[None], device=dev)
    zp = {p: np.load(os.path.join(OUT, "smplx", f"{p}.npz")) for p in PERSONS}

    out = {}
    for tag in ["camA", "camB"]:
        c = cams["cams"][tag]
        K = np.array(c["K_out"])
        w2c = np.array(c["w2c"])
        H, W = c["out_size"][1], c["out_size"][0]
        acc, union, ref_mean = [], np.zeros((H, W), np.uint8), None
        for i in range(n):
            img = cv2.imread(os.path.join(OUT, "gt", tag, f"{i:05d}.png")).astype(np.float32)
            verts = []
            for p in PERSONS:
                z = zp[p]
                o = model(betas=T(z["betas"][i]), global_orient=T(z["global_orient"][i]).unsqueeze(1),
                          body_pose=T(z["body_pose"][i]).unsqueeze(1), transl=T(z["transl"][i]),
                          left_hand_pose=T(z["left_hand_pose"][i]), right_hand_pose=T(z["right_hand_pose"][i]))
                verts.append(o.vertices[0].detach().cpu().numpy())
            inst, _, _ = trace(verts, faces, w2c, K, H, W)
            m = cv2.dilate((inst >= 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            union |= m.astype(np.uint8)
            # 逐帧颜色归一化到第 0 帧（去掉自动曝光漂移）
            mean_now = img[~m].reshape(-1, 3).mean(0)
            if i == 0:
                ref_mean = mean_now
            img = img * (ref_mean / np.maximum(mean_now, 1e-3))[None, None, :]
            img[m] = np.nan
            acc.append(img)
            if i % 20 == 0:
                print(f"  {tag} frame {i}")
        stack = np.stack(acc, 0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(stack, 0)
        hole = np.isnan(med).any(2)
        bg = np.clip(np.nan_to_num(med, nan=0.0), 0, 255).astype(np.uint8)
        if hole.any():
            bg = cv2.inpaint(bg, (hole.astype(np.uint8) * 255), 11, cv2.INPAINT_TELEA)
        cv2.imwrite(os.path.join(args.out, f"bg_{tag}.png"), bg)
        out[tag] = dict(hole_frac=float(hole.mean()), size=[W, H])
        print(f"{tag}: bg saved (nanmed, color-normalised), hole frac {out[tag]['hole_frac']:.4f}")
    json.dump(out, open(os.path.join(args.out, "bg_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
