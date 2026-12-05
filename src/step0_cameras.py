#!/usr/bin/env python3
"""Step0-a: Harmony4D 相机/世界系探测。

只做三件事（不修改任何数据）：
  1. 解析 colmap/workplace/{cameras.txt,images.txt} 得到 22 台 exo 鱼眼相机内参 + 静态外参；
  2. 把 processed_data/smpl/<t>.npy 里的双人 SMPL 顶点投影到每台相机（与 harmony4d 官方
     ExoCamera.vec_project 完全一致的 OPENCV_FISHEYE 模型 + aria01→colmap 变换）；
  3. 输出可视化叠加图 + 数值表（可见顶点数 / bbox / 深度 / 相机方位角），用于选 Cam A/B。

用法:
  python src/step0_cameras.py --frame 1
  python src/step0_cameras.py --frames 1,40,80 --sheet
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np

DATASET = "/mnt/d/Datasets/Harmony4D/train/01_hugging/001_hugging"
WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")

PERSONS = ["aria01", "aria02"]  # 数据里两位被试用其佩戴的 Aria 命名


# ----------------------------------------------------------------------------- io
def read_cameras_txt(path):
    """COLMAP text model -> {camera_id: dict(model,width,height,params)}"""
    cams = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tok = line.split()
            cid = int(tok[0])
            cams[cid] = dict(
                model=tok[1],
                width=int(tok[2]),
                height=int(tok[3]),
                params=np.array([float(x) for x in tok[4:]], dtype=np.float64),
            )
    return cams


def quat_to_rot(qw, qx, qy, qz):
    """COLMAP quaternion (w,x,y,z) -> 3x3 rotation."""
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )


def read_images_txt(path):
    """COLMAP text model -> list of dict(image_id,camera_id,qvec,tvec,name)"""
    out = []
    with open(path) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if len(tok) < 10:
            continue
        img_id = int(tok[0])
        qvec = [float(x) for x in tok[1:5]]
        tvec = np.array([float(x) for x in tok[5:8]])
        cam_id = int(tok[8])
        name = tok[9]
        out.append(dict(image_id=img_id, camera_id=cam_id, qvec=qvec, tvec=tvec, name=name))
        i += 1  # 跳过紧随其后的 POINTS2D 行
    return out


# ------------------------------------------------------------------ projection
def project_fisheye(points_3d, w2c, params):
    """与 harmony4d lib/datasets/exo_camera.py::vec_image_from_cam 数学一致。"""
    fx, fy, cx, cy, k1, k2, k3, k4 = params[:8]
    xyz = (w2c[:3, :3] @ points_3d.T).T + w2c[:3, 3]
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    a, b = x / z, y / z
    r = np.sqrt(a * a + b * b)
    r = np.where(r < 1e-9, 1e-9, r)
    theta = np.arctan(r)
    theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
    s = theta_d / r
    u = fx * (s * a) + cx
    v = fy * (s * b) + cy
    return np.stack([u, v], axis=1), z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=1)
    ap.add_argument("--frames", type=str, default="", help="逗号分隔的多帧，用于多帧校验")
    ap.add_argument("--sheet", action="store_true", help="额外导出 22 视角拼图")
    ap.add_argument("--out", default=os.path.join(OUT, "qc"))
    args = ap.parse_args()

    colmap_dir = os.path.join(DATASET, "colmap/workplace")
    os.makedirs(args.out, exist_ok=True)

    cams = read_cameras_txt(os.path.join(colmap_dir, "cameras.txt"))
    imgs = read_images_txt(os.path.join(colmap_dir, "images.txt"))
    with open(os.path.join(colmap_dir, "colmap_from_aria_transforms.pkl"), "rb") as f:
        colmap_from_aria = pickle.load(f)
    primary = colmap_from_aria["aria01"]  # aria01 -> colmap（含尺度 1.84）

    # 每台 exo 相机：固定外参（用它在 images.txt 里出现过的任一条目，静态机位）
    exo_w2c, exo_camid, exo_ts = {}, {}, {}
    for im in imgs:
        name = im["name"]
        if "/" not in name:
            continue
        head = name.split("/")[0]
        if not head.startswith("cam"):
            continue
        qw, qx, qy, qz = im["qvec"]
        R = quat_to_rot(qw, qx, qy, qz)
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = im["tvec"]
        e = np.dot(w2c, primary)  # 等价于 raw_extrinsics @ coordinate_transform
        exo_w2c[head] = e
        exo_camid[head] = im["camera_id"]
        exo_ts[head] = sorted(exo_ts.get(head, []) + [int(name.split("/")[1].replace(".jpg", ""))])

    names = sorted(exo_w2c)
    print(f"exo cams: {len(names)} ({names[0]}..{names[-1]})")
    print(f"cameras in cameras.txt: {len(cams)}")
    print(f"static-extrinsic timestamps per cam: { {k: v for k, v in list(exo_ts.items())[:3]} }")

    frames = [args.frame] if not args.frames else [int(x) for x in args.frames.split(",")]

    rows = []
    sheet_tiles = []
    for t in frames:
        smpl = np.load(os.path.join(DATASET, "processed_data/smpl", f"{t:05d}.npy"), allow_pickle=True).item()
        verts = {p: np.asarray(smpl[p]["vertices"], dtype=np.float64) for p in PERSONS}
        j3d = {p: np.asarray(smpl[p]["joints"], dtype=np.float64) for p in PERSONS}
        # 人物对质心（用于算相机方位角）
        center = np.mean(np.concatenate([verts[p][::50] for p in PERSONS], axis=0), axis=0)

        for name in names:
            cid = exo_camid[name]
            cam = cams[cid]
            W, H = cam["width"], cam["height"]
            w2c = exo_w2c[name]
            ctr = np.linalg.inv(w2c)[:3, 3]
            d = ctr - center
            az = np.degrees(np.arctan2(d[1], d[0]))
            el = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))

            info = dict(frame=t, cam=name, res=[W, H], az=round(float(az), 1), el=round(float(el), 1), dist=round(float(np.linalg.norm(d)), 2))
            overlay = None
            for p in PERSONS:
                uv, z = project_fisheye(verts[p], w2c, cam["params"])
                valid = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                info[f"{p}_vis"] = int(valid.sum())
                info[f"{p}_ratio"] = round(float(valid.mean()), 3)
                if valid.sum() > 0:
                    sel = uv[valid]
                    uu, vv = sel[:, 0], sel[:, 1]
                    info[f"{p}_bbox"] = [int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())]
                    info[f"{p}_z"] = round(float(np.median(z[valid])), 2)
                else:
                    info[f"{p}_bbox"] = None
                    info[f"{p}_z"] = None
            rows.append(info)

            if len(frames) == 1:
                img = cv2.imread(os.path.join(DATASET, "exo", name, "images", f"{t:05d}.jpg"))
                if img is not None:
                    overlay = img.copy()
                    for p, color in zip(PERSONS, [(255, 128, 0), (0, 200, 0)]):
                        uv, z = project_fisheye(verts[p], w2c, cam["params"])
                        ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                        for u, v in uv[ok][::12]:
                            cv2.circle(overlay, (int(u), int(v)), 7, color, -1)
                        for u, v in project_fisheye(j3d[p], w2c, cam["params"])[0]:
                            cv2.circle(overlay, (int(u), int(v)), 14, (0, 0, 255), 3)
                    vis = cv2.addWeighted(img, 0.55, overlay, 0.45, 0)
                    small = cv2.resize(vis, (960, int(960 * H / W)))
                    cv2.imwrite(os.path.join(args.out, f"overlay_t{t:05d}_{name}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    sheet_tiles.append((name, small))

    # 数值表
    hdr = f"{'cam':6s} {'az':>7s} {'el':>6s} {'dist':>5s} " + " ".join(f"{p+'_vis':>8s} {p+'_z':>5s}" for p in PERSONS)
    print("\n" + hdr)
    for r in rows:
        print(
            f"{r['cam']:6s} {r['az']:7.1f} {r['el']:6.1f} {r['dist']:5.2f} "
            + " ".join(f"{r[f'{p}_vis']:8d} {str(r[f'{p}_z']):>5s}" for p in PERSONS)
        )

    tag = "_".join(str(t) for t in frames)
    with open(os.path.join(args.out, f"cam_table_t{tag}.json"), "w") as f:
        json.dump(rows, f, indent=1)

    # 22 视角拼图：优先按方位角排序
    if args.sheet and sheet_tiles:
        sheet_tiles.sort(key=lambda kv: [r["az"] for r in rows if r["cam"] == kv[0]][0])
        cols = 4
        rows_n = (len(sheet_tiles) + cols - 1) // cols
        th, tw = sheet_tiles[0][1].shape[:2]
        sheet = np.zeros((rows_n * th, cols * tw, 3), np.uint8)
        for i, (nm, im) in enumerate(sheet_tiles):
            r0, c0 = (i // cols) * th, (i % cols) * tw
            sheet[r0 : r0 + th, c0 : c0 + tw] = im
            cv2.putText(sheet, nm, (c0 + 12, r0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        p = os.path.join(args.out, f"contactsheet_exo_t{tag}.jpg")
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("sheet ->", p)


if __name__ == "__main__":
    main()
