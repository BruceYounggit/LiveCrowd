#!/usr/bin/env python3
"""Step0-c: 在给定帧窗口内为 22 台 exo 相机打分，并挑选 Cam A / Cam B。

判据（对着手册 Step0 的三条）：
  - 两人在图中均完整可见（顶点入图比例高）；
  - 两人投影面积都足够大（3DGS 单图初始化需要像素）；
  - 两人 2D 轮廓重叠少（t0 帧无极端自遮挡）；
  - Cam B 与 Cam A 的水平夹角落在 60°~120°。
"""
import argparse
import itertools
import json
import os
import pickle

import cv2
import numpy as np

from step0_cameras import DATASET, PERSONS, project_fisheye, quat_to_rot, read_cameras_txt, read_images_txt

OUT = "/mnt/d/yunfei/LiveCrowd/outputs/01_hugging_clip0/qc"


def load_cams():
    d = os.path.join(DATASET, "colmap/workplace")
    cams = read_cameras_txt(os.path.join(d, "cameras.txt"))
    imgs = read_images_txt(os.path.join(d, "images.txt"))
    with open(os.path.join(d, "colmap_from_aria_transforms.pkl"), "rb") as f:
        primary = pickle.load(f)["aria01"]
    res = {}
    for im in imgs:
        head = im["name"].split("/")[0]
        if not head.startswith("cam") or head in res:
            continue
        qw, qx, qy, qz = im["qvec"]
        m = np.eye(4)
        m[:3, :3] = quat_to_rot(qw, qx, qy, qz)
        m[:3, 3] = im["tvec"]
        res[head] = dict(w2c=np.dot(m, primary), cam=cams[im["camera_id"]])
    return res


def hull_area(uv):
    if len(uv) < 8:
        return 0.0
    h = cv2.convexHull(uv.astype(np.float32))
    return float(cv2.contourArea(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t0", type=int, default=25)
    ap.add_argument("--t1", type=int, default=185)
    ap.add_argument("--step", type=int, default=20)
    args = ap.parse_args()

    cams = load_cams()
    names = sorted(cams)
    frames = list(range(args.t0, args.t1 + 1, args.step))

    # 预加载 SMPL 顶点
    S = {t: np.load(os.path.join(DATASET, "processed_data/smpl", f"{t:05d}.npy"), allow_pickle=True).item() for t in frames}

    stats = {n: dict(ratio={p: [] for p in PERSONS}, area={p: [] for p in PERSONS}, ov=[]) for n in names}
    for t in frames:
        v = {p: np.asarray(S[t][p]["vertices"], np.float64) for p in PERSONS}
        center = np.mean(np.concatenate([v[p][::50] for p in PERSONS]), 0)
        for n in names:
            w2c, cam = cams[n]["w2c"], cams[n]["cam"]
            W, H = cam["width"], cam["height"]
            ctr = np.linalg.inv(w2c)[:3, 3]
            d = ctr - center
            stats[n].setdefault("az", float(np.degrees(np.arctan2(d[1], d[0]))))
            hulls = {}
            for p in PERSONS:
                uv, z = project_fisheye(v[p], w2c, cam["params"])
                ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                stats[n]["ratio"][p].append(float(ok.mean()))
                sel = uv[ok]
                stats[n]["area"][p].append(hull_area(sel))
                hulls[p] = sel
            # 2D 轮廓重叠率（相对较小面积）
            a0, a1 = hull_area(hulls[PERSONS[0]]), hull_area(hulls[PERSONS[1]])
            ov = 0.0
            if a0 > 0 and a1 > 0:
                h0 = cv2.convexHull(hulls[PERSONS[0]].astype(np.float32))
                h1 = cv2.convexHull(hulls[PERSONS[1]].astype(np.float32))
                inter, _ = cv2.intersectConvexConvex(h0, h1)
                ov = float(inter / min(a0, a1))
            stats[n]["ov"].append(ov)

    rows = []
    for n in names:
        s = stats[n]
        rows.append(
            dict(
                cam=n,
                az=round(s["az"], 1),
                ratio_p0=round(float(np.mean(s["ratio"][PERSONS[0]])), 3),
                ratio_p1=round(float(np.mean(s["ratio"][PERSONS[1]])), 3),
                area_p0=int(np.mean(s["area"][PERSONS[0]])),
                area_p1=int(np.mean(s["area"][PERSONS[1]])),
                overlap=round(float(np.mean(s["ov"])), 3),
            )
        )
    rows.sort(key=lambda r: min(r["area_p0"], r["area_p1"]), reverse=True)
    print(f"{'cam':6s} {'az':>7s} {'r0':>5s} {'r1':>5s} {'area0':>8s} {'area1':>8s} {'ovl':>5s}")
    for r in rows:
        print(f"{r['cam']:6s} {r['az']:7.1f} {r['ratio_p0']:5.2f} {r['ratio_p1']:5.2f} {r['area_p0']:8d} {r['area_p1']:8d} {r['overlap']:5.2f}")

    # 交叉视角配对
    def ang(a, b):
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)

    pairs = []
    for a, b in itertools.combinations(rows, 2):
        th = ang(a["az"], b["az"])
        if not (60 <= th <= 120):
            continue
        score = min(a["area_p0"], a["area_p1"], b["area_p0"], b["area_p1"]) * (1 - 0.5 * (a["overlap"] + b["overlap"]) / 2)
        pairs.append((score, a["cam"], b["cam"], round(th, 1), a["area_p0"], a["area_p1"], b["area_p0"], b["area_p1"]))
    pairs.sort(reverse=True)
    print("\n--- 夹角 60~120° 的候选配对（按两人最小面积×无重叠排序）---")
    for p in pairs[:12]:
        print(f"  A={p[1]} B={p[2]}  angle={p[3]:5.1f}  areas A=({p[4]},{p[5]}) B=({p[6]},{p[7]})")

    with open(os.path.join(OUT, "cam_stats.json"), "w") as f:
        json.dump(dict(window=[args.t0, args.t1, args.step], rows=rows, pairs=pairs[:20]), f, indent=1)
    print("\nwrote", os.path.join(OUT, "cam_stats.json"))


if __name__ == "__main__":
    main()
