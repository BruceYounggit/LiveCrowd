#!/usr/bin/env python3
"""Step0-d: 按配置导出 GT 切片（去畸变 + 裁剪 + 针孔化），并写相机 json。

产出:
  outputs/01_hugging_clip0/gt/camA/00000.png … (832x480, 去畸变)
  outputs/01_hugging_clip0/gt/camB/...
  outputs/01_hugging_clip0/gt/cameras.json   # K(3x3) / w2c(4x4, world=aria01 系) / 鱼眼原始参数 / 裁剪框
  outputs/01_hugging_clip0/qc/step0_frames/camA/*.jpg  # 带 SMPL 叠加的校验帧
"""
import json
import os
import pickle

import cv2
import numpy as np
import yaml

from step0_cameras import DATASET, PERSONS, quat_to_rot, read_cameras_txt, read_images_txt

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")


def load_cam(name, colmap_dir, primary):
    cams = read_cameras_txt(os.path.join(colmap_dir, "cameras.txt"))
    imgs = read_images_txt(os.path.join(colmap_dir, "images.txt"))
    for im in imgs:
        if not im["name"].startswith(name + "/"):
            continue
        qw, qx, qy, qz = im["qvec"]
        m = np.eye(4)
        m[:3, :3] = quat_to_rot(qw, qx, qy, qz)
        m[:3, 3] = im["tvec"]
        w2c = np.dot(m, primary)
        # ⚠ colmap_from_aria 含尺度（≈1.84），会让相机系 z 与相机中心整体放大 1.84 倍。
        # 投影对整体尺度不变，但米制深度会错 → 这里归一化成刚体变换。
        s = float(np.linalg.norm(w2c[:3, :3], axis=0).mean())
        w2c[:3, :] = w2c[:3, :] / s
        return cams[im["camera_id"]], w2c
    raise KeyError(name)


def fisheye_project(pts, w2c, params):
    fx, fy, cx, cy, k1, k2, k3, k4 = params[:8]
    xyz = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    a, b = x / z, y / z
    r = np.maximum(np.sqrt(a * a + b * b), 1e-9)
    th = np.arctan(r)
    thd = th * (1 + k1 * th**2 + k2 * th**4 + k3 * th**6 + k4 * th**8)
    s = thd / r
    return np.stack([fx * s * a + cx, fy * s * b + cy], 1), z


def main():
    cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
    win = cfg["window"]
    frames = list(range(win["t0"], win["t0"] + win["T"] * win["stride"], win["stride"]))
    W_out, H_out = cfg["out_res"]
    margin = cfg.get("crop_margin", 0.08)
    print("frames:", frames[0], "->", frames[-1], "n=", len(frames))

    colmap_dir = os.path.join(DATASET, "colmap/workplace")
    with open(os.path.join(colmap_dir, "colmap_from_aria_transforms.pkl"), "rb") as f:
        primary = pickle.load(f)["aria01"]

    cam_meta = {}
    for tag, name in [("camA", cfg["cams"]["A"]), ("camB", cfg["cams"]["B"])]:
        cam, w2c = load_cam(name, colmap_dir, primary)
        W, H = cam["width"], cam["height"]
        fx, fy, cx, cy = cam["params"][:4]
        D = np.asarray(cam["params"][4:8], np.float64).reshape(4, 1)
        K_fish = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)

        # 窗口内两人顶点的并集 bbox（鱼眼像素坐标）
        us, vs = [], []
        for t in frames:
            s = np.load(os.path.join(DATASET, "processed_data/smpl", f"{t:05d}.npy"), allow_pickle=True).item()
            for p in PERSONS:
                uv, z = fisheye_project(np.asarray(s[p]["vertices"], np.float64), w2c, cam["params"])
                ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                us.append(uv[ok, 0])
                vs.append(uv[ok, 1])
        u0, u1 = float(np.min(np.concatenate(us))), float(np.max(np.concatenate(us)))
        v0, v1 = float(np.min(np.concatenate(vs))), float(np.max(np.concatenate(vs)))
        bw, bh = u1 - u0, v1 - v0
        # 以 832:480 的宽高比扩张，加点边距
        cw = max(bw * (1 + margin), bh * (1 + margin) * W_out / H_out)
        ch = cw * H_out / W_out
        ucx, vcy = (u0 + u1) / 2, (v0 + v1) / 2
        crop_x = int(round(ucx - cw / 2))
        crop_y = int(round(vcy - ch / 2))
        crop_w, crop_h = int(round(cw)), int(round(ch))
        # 夹到图内
        crop_x = max(0, min(crop_x, W - crop_w))
        crop_y = max(0, min(crop_y, H - crop_h))
        print(f"{name}: bbox=({u0:.0f},{v0:.0f})-({u1:.0f},{v1:.0f}) crop=({crop_x},{crop_y},{crop_w},{crop_h})")

        # 输出分辨率缩放比：裁剪框 -> 832x480
        sx, sy = W_out / crop_w, H_out / crop_h
        # 针孔（rectified）相机：主点在裁剪坐标系内，再整体缩放
        K_out = np.array([[fx * sx, 0, (cx - crop_x) * sx], [0, fy * sy, (cy - crop_y) * sy], [0, 0, 1]], np.float64)
        # 直接以 K_out 为 P 生成一次 remap 表（裁剪+缩放一次到位）
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(K_fish, D, np.eye(3), K_out, (W_out, H_out), cv2.CV_32FC1)

        d_out = os.path.join(OUT, "gt", tag)
        os.makedirs(d_out, exist_ok=True)
        d_qc = os.path.join(OUT, "qc/step0_frames", tag)
        os.makedirs(d_qc, exist_ok=True)

        for i, t in enumerate(frames):
            src = cv2.imread(os.path.join(DATASET, "exo", name, "images", f"{t:05d}.jpg"))
            if src is None:
                raise FileNotFoundError(t)
            rec = cv2.remap(src, map1.astype(np.float32), map2.astype(np.float32), cv2.INTER_LINEAR)
            cv2.imwrite(os.path.join(d_out, f"{i:05d}.png"), rec)

            # QC: 用 K_out 的针孔投影叠加（验证去畸变+裁剪后仍对齐）
            s = np.load(os.path.join(DATASET, "processed_data/smpl", f"{t:05d}.npy"), allow_pickle=True).item()
            q = rec.copy()
            for p, col in zip(PERSONS, [(255, 128, 0), (0, 220, 0)]):
                pts = np.asarray(s[p]["vertices"], np.float64)
                xyz = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
                z = np.maximum(xyz[:, 2], 1e-6)
                u = K_out[0, 0] * xyz[:, 0] / z + K_out[0, 2]
                v = K_out[1, 1] * xyz[:, 1] / z + K_out[1, 2]
                ok = (xyz[:, 2] > 0.05) & (u >= 0) & (u < W_out) & (v >= 0) & (v < H_out)
                for uu, vv in np.stack([u, v], 1)[ok][::20]:
                    cv2.circle(q, (int(uu), int(vv)), 2, col, -1)
            cv2.imwrite(os.path.join(d_qc, f"{i:05d}.jpg"), q, [cv2.IMWRITE_JPEG_QUALITY, 90])

        cam_meta[tag] = dict(
            source_cam=name,
            frame_index=list(range(len(frames))),
            source_frame=frames,
            K_out=K_out.tolist(),
            w2c=w2c.tolist(),
            K_fisheye=K_fish.tolist(),
            dist=np.asarray(cam["params"][4:8]).tolist(),
            fish_size=[W, H],
            crop=[crop_x, crop_y, crop_w, crop_h],
            out_size=[W_out, H_out],
        )
        print(f"  wrote {len(frames)} frames -> {d_out}")

    json.dump(
        dict(scene=cfg["scene"], window=cfg["window"], cams=cam_meta, world_frame="aria01 (COLMAP-aligned metric)"),
        open(os.path.join(OUT, "gt", "cameras.json"), "w"),
        indent=1,
    )
    print("wrote cameras.json")


if __name__ == "__main__":
    main()
