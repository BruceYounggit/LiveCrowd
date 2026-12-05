#!/usr/bin/env python3
"""把我们的 SMPL-X 序列（世界系 = aria01，z 向上）转成 LHM++ 需要的 JSON。

LHM++ 的 `_load_pose_minimal` 把 c2w 设为单位矩阵 → 它期望 SMPL-X 参数**就在相机坐标系**。
所以这里对第 0 帧做刚体变换：R_new = R_w2c · R_go，t_new = R_w2c·transl + t_w2c。

  python src/build_pose_json.py --index 0 --out outputs/01_hugging_clip0/pose_json
"""
import argparse
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot

WORK = "/mnt/d/yunfei/LiveCrowd"
from pipeline_utils import discover_persons, get_out_root
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


def to_json_frame(z, idx, w2c, focal, princpt, size_wh):
    R, t = w2c[:3, :3], w2c[:3, 3]
    go = np.asarray(z["global_orient"][idx], np.float64)
    R_go = Rot.from_rotvec(go).as_matrix()
    R_new = R @ R_go
    return dict(
        betas=np.asarray(z["betas"][idx], np.float64).tolist(),
        root_pose=Rot.from_matrix(R_new).as_rotvec().tolist(),
        body_pose=np.asarray(z["body_pose"][idx], np.float64).reshape(21, 3).tolist(),
        jaw_pose=np.asarray(z["jaw_pose"][idx], np.float64).tolist(),
        leye_pose=np.asarray(z["leye_pose"][idx], np.float64).tolist(),
        reye_pose=np.asarray(z["reye_pose"][idx], np.float64).tolist(),
        lhand_pose=np.asarray(z["left_hand_pose"][idx], np.float64).reshape(15, 3).tolist(),
        rhand_pose=np.asarray(z["right_hand_pose"][idx], np.float64).reshape(15, 3).tolist(),
        trans=(R @ np.asarray(z["transl"][idx], np.float64) + t).tolist(),
        expr=[0.0] * 100,
        focal=[float(focal[0]), float(focal[1])],
        princpt=[float(princpt[0]), float(princpt[1])],
        img_size_wh=[float(size_wh[0]), float(size_wh[1])],
        pad_ratio=0.2,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--cam", default="camA")
    ap.add_argument("--out", default=os.path.join(OUT, "pose_json"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    c = cams["cams"][args.cam]
    w2c = np.array(c["w2c"], np.float64)
    masks = json.load(open(os.path.join(OUT, "masks/masks.json")))

    for p in PERSONS:
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        m = masks[p]
        d = to_json_frame(z, args.index, w2c, m["focal"], m["princpt"], m["img_size_wh"])
        # LHM++ 的默认输出目录解析依赖 `.../smplx_params/xxxxx.json` 结构
        sub = os.path.join(args.out, p, "smplx_params")
        os.makedirs(sub, exist_ok=True)
        fn = os.path.join(sub, f"{args.index:05d}.json")
        json.dump(d, open(fn, "w"), indent=1)
        print("wrote", fn, "| trans(cam)=", np.round(d["trans"], 2), "| betas[:3]=", np.round(d["betas"][:3], 2))


if __name__ == "__main__":
    main()
