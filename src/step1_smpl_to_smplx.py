#!/usr/bin/env python3
"""Step1: Harmony4D 的 SMPL(24 关节) → SMPL-X 参数转换 + Gate1 校验。

方案 B（本次实现）:
  global_orient / body_pose[:63] / transl 直接迁移（SMPL 关节 0..21 与 SMPL-X 关节 0..21 拓扑一致），
  hands 用 SMPL-X 默认（flat mean），只在若干采样帧上优化 SMPL-X 的 betas(10) + 全局平移补偿(3)，
  使 smplx2smpl 顶点对应 M·V_smplx 逼近原始 SMPL 顶点。

Gate1: 81 帧上 SMPL-X 顶点到 SMPL 表面的平均距离 < 1.5 cm。

用法:
  CUDA_VISIBLE_DEVICES=1 python src/step1_smpl_to_smplx.py
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import trimesh
import yaml

import smplx
import cv2

from pipeline_utils import discover_persons

WORK = "/mnt/d/yunfei/LiveCrowd"
DATASET = os.environ.get("LIVECROWD_DATASET", "/mnt/d/Datasets/Harmony4D/train/01_hugging/001_hugging")
OUT = os.environ.get("LIVECROWD_OUT", os.path.join(WORK, "outputs/01_hugging_clip0"))
CONFIG = os.environ.get("LIVECROWD_CONFIG", os.path.join(WORK, "configs/harmony4d_01_hugging.yaml"))
S2X = "/mnt/d/yunfei/dygsa/DCR/Comparsion_Methods/GUSH3R/src/models/body_models/smplx2smpl.pkl"
if os.path.exists(os.path.join(OUT, "persons.json")):
    manifest = json.load(open(os.path.join(OUT, "persons.json")))["persons"]
    PERSONS = [(item["id"], item["source_id"]) for item in manifest]
else:
    first_frame = sorted((Path(DATASET) / "processed_data/smpl").glob("*.npy"))[0]
    source_ids = sorted(np.load(first_frame, allow_pickle=True).item())
    person_ids = discover_persons(OUT)
    if len(person_ids) != len(source_ids):
        raise ValueError("person count does not match source SMPL annotations")
    PERSONS = list(zip(person_ids, source_ids))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape-mode", choices=("stable", "per_frame"), default="stable")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(CONFIG))
    win = cfg["window"]
    frames = list(range(win["t0"], win["t0"] + win["T"] * win["stride"], win["stride"]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "| frames:", frames[0], "->", frames[-1], len(frames))

    smpl = smplx.create(os.path.join(WORK, "data/body_models"), model_type="smpl", gender="neutral", batch_size=1).to(dev)
    smplx_m = smplx.create(
        os.path.join(WORK, "data/body_models"), model_type="smplx", gender="neutral",
        use_pca=False, flat_hand_mean=True, batch_size=1,
    ).to(dev)

    # smplx(10475) -> smpl(6890) 的线性对应
    with open(S2X, "rb") as f:
        d = pickle_load(f)
    coo = sp.coo_matrix(d["matrix"])
    M = torch.sparse_coo_tensor(
        np.stack([coo.row, coo.col]).astype(np.int64),
        coo.data.astype(np.float32),
        coo.shape,
        device=dev,
    ).coalesce()
    print("correspondence matrix:", tuple(coo.shape), "nnz=", coo.nnz, "nnz/row=", round(coo.nnz / coo.shape[0], 2))

    os.makedirs(os.path.join(OUT, "smplx"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "qc"), exist_ok=True)
    report, metrics = {}, {}

    for pname, aname in PERSONS:
        t_start = time.time()
        # ---- 读原始 SMPL ----
        P = {k: [] for k in ["go", "bp", "betas", "tr", "verts"]}
        for t in frames:
            s = np.load(os.path.join(DATASET, "processed_data/smpl", f"{t:05d}.npy"), allow_pickle=True).item()[aname]
            P["go"].append(np.asarray(s["global_orient"], np.float32))
            P["bp"].append(np.asarray(s["body_pose"], np.float32))
            P["betas"].append(np.asarray(s["betas"], np.float32))
            P["tr"].append(np.asarray(s["transl"], np.float32))
            P["verts"].append(np.asarray(s["vertices"], np.float32))
        go = torch.tensor(np.stack(P["go"]), device=dev)      # (T,3)
        bp = torch.tensor(np.stack(P["bp"]), device=dev)      # (T,69)
        tr = torch.tensor(np.stack(P["tr"]), device=dev)      # (T,3)
        vs = torch.tensor(np.stack(P["verts"]), device=dev)   # (T,6890,3)
        T = len(frames)

        # ---- 优化恒定 betas + 闭式逐帧质心对齐（消除大幅转身/翻滚时的骨盆旋转偏移）----
        source_betas = torch.tensor(np.stack(P["betas"]), device=dev)
        if args.shape_mode == "per_frame":
            betas = source_betas
        else:
            betas = torch.zeros(1, 10, device=dev, requires_grad=True)
            opt = torch.optim.Adam([betas], lr=0.025)
            sel = [0, T // 4, T // 2, 3 * T // 4, T - 1]
            for it in range(350):
                opt.zero_grad()
                loss = 0.0
                for i in sel:
                    out = smplx_m(
                        betas=betas,
                        global_orient=go[i : i + 1].unsqueeze(1),
                        body_pose=bp[i : i + 1, :63].unsqueeze(1),
                        transl=torch.zeros(1, 3, device=dev),
                        left_hand_pose=torch.zeros(1, 45, device=dev),
                        right_hand_pose=torch.zeros(1, 45, device=dev),
                    )
                    pred0 = M @ out.vertices[0]
                    dtr_i = (vs[i] - pred0).mean(dim=0, keepdim=True)
                    loss = loss + ((pred0 + dtr_i - vs[i]) ** 2).mean()
                loss = loss / len(sel) + 1e-4 * (betas**2).mean()
                loss.backward()
                opt.step()
            print(f"[{pname}] opt betas={np.round(betas[0].detach().cpu().numpy(),3)} loss={float(loss):.6f}")

        # ---- 全帧生成闭式对齐后的 SMPL-X 参数与网格 ----
        betas_seq = (betas.detach() if args.shape_mode == "per_frame"
                     else betas[0:1].detach().repeat(T, 1))
        transl_seq = []
        verts_sx = []
        with torch.no_grad():
            for i in range(T):
                o0 = smplx_m(
                    betas=betas_seq[i : i + 1],
                    global_orient=go[i : i + 1].unsqueeze(1),
                    body_pose=bp[i : i + 1, :63].unsqueeze(1),
                    transl=torch.zeros(1, 3, device=dev),
                    left_hand_pose=torch.zeros(1, 45, device=dev),
                    right_hand_pose=torch.zeros(1, 45, device=dev),
                )
                v0 = o0.vertices[0]
                t_exact = (vs[i] - (M @ v0)).mean(dim=0)
                transl_seq.append(t_exact.cpu().numpy())
                verts_sx.append((v0 + t_exact[None]).cpu().numpy())
        transl_arr = np.stack(transl_seq).astype(np.float32)
        verts_sx = np.stack(verts_sx)
        dtr_mean = (transl_arr - tr.cpu().numpy()).mean(axis=0)

        out_sx = dict(
            betas=betas_seq.cpu().numpy().astype(np.float32),
            global_orient=go.cpu().numpy(),
            body_pose=bp[:, :63].cpu().numpy(),
            transl=transl_arr,
            left_hand_pose=np.zeros((T, 45), np.float32),
            right_hand_pose=np.zeros((T, 45), np.float32),
            jaw_pose=np.zeros((T, 3), np.float32),
            leye_pose=np.zeros((T, 3), np.float32),
            reye_pose=np.zeros((T, 3), np.float32),
            expression=np.zeros((T, 10), np.float32),
        )
        np.savez(os.path.join(OUT, "smplx", f"{pname}.npz"), **out_sx, source_frames=np.array(frames))

        # ---- Gate1: 顶点-表面距离 ----

        faces_smpl = smpl.faces.astype(np.int64)
        d_all, d_vtx = [], []
        sub = np.arange(0, 10475, 12)  # 采样点，控制耗时
        surf_idx = list(range(0, T, 4))  # 表面距离每 4 帧算一次；顶点级距离每帧都算
        for i in range(T):
            if i in surf_idx:
                sm = trimesh.Trimesh(vs[i].cpu().numpy(), faces_smpl, process=False)
                pq = trimesh.proximity.ProximityQuery(sm)
                _, dist, _ = pq.on_surface(verts_sx[i][sub])
                d_all.append(float(dist.mean()))
            pred = (M @ torch.tensor(verts_sx[i], dtype=torch.float32, device=dev)).cpu().numpy()
            d_vtx.append(float(np.linalg.norm(pred - vs[i].cpu().numpy(), axis=1).mean()))
        d_all = np.array(d_all)
        metrics[pname] = dict(
            mean_surf_cm=float(d_all.mean() * 100),
            p95_surf_cm=float(np.percentile(d_all, 95) * 100),
            max_surf_cm=float(d_all.max() * 100),
            mean_corr_vert_cm=float(np.mean(d_vtx) * 100),
            betas=betas_seq[0].detach().cpu().numpy().tolist(),
            dtransl=dtr_mean.tolist(),
            sec=round(time.time() - t_start, 1),
        )
        print(f"[{pname}] Gate1 mean={metrics[pname]['mean_surf_cm']:.2f} cm  p95={metrics[pname]['p95_surf_cm']:.2f} cm  "
              f"max={metrics[pname]['max_surf_cm']:.2f} cm | corr-vert mean={metrics[pname]['mean_corr_vert_cm']:.2f} cm | {metrics[pname]['sec']}s")

        report[pname] = dict(
            smpl_vertices=verts_sx,
        )

    # ---- QC 叠加图（SMPL-X 顶点 vs SMPL 顶点，两视角各 3 帧）----
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    face_idx = smpl.faces.astype(np.int64)
    for tag in ["camA", "camB"]:
        c = cams["cams"][tag]
        K = np.array(c["K_out"])
        w2c = np.array(c["w2c"])
        qc_indices = sorted({0, min(20, T - 1), min(40, T - 1), min(60, T - 1), min(80, T - 1)})
        for idx in qc_indices:
            img = cv2.imread(os.path.join(OUT, "gt", tag, f"{idx:05d}.png"))
            H, W = img.shape[:2]
            for k, (pname, aname) in enumerate(PERSONS):
                vx = report[pname]["smpl_vertices"][idx]
                vs = np.load(os.path.join(DATASET, "processed_data/smpl", f"{c['source_frame'][idx]:05d}.npy"),
                             allow_pickle=True).item()[aname]["vertices"]
                for pts, col in [(vs, (0, 220, 0)), (vx, (0, 0, 255))]:
                    xyz = (w2c[:3, :3] @ np.asarray(pts, np.float64).T).T + w2c[:3, 3]
                    z = np.maximum(xyz[:, 2], 1e-6)
                    u = K[0, 0] * xyz[:, 0] / z + K[0, 2]
                    v = K[1, 1] * xyz[:, 1] / z + K[1, 2]
                    ok = (xyz[:, 2] > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                    for uu, vv in np.stack([u, v], 1)[ok][::25]:
                        cv2.circle(img, (int(uu), int(vv)), 1, col, -1)
            txt = f"{tag} i={idx}"
            for pname, _ in PERSONS:
                txt += f" | {pname}:{metrics[pname]['mean_surf_cm']:.2f}cm"
            cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
            cv2.imwrite(os.path.join(OUT, "qc", f"step1_smplx_vs_smpl_{tag}_{idx:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    json.dump(metrics, open(os.path.join(OUT, "smplx", "metrics.json"), "w"), indent=1)
    ok = all(m["mean_surf_cm"] < 1.5 for m in metrics.values())
    print("\n=== Gate1:", "PASS" if ok else "FAIL", "===")
    print(json.dumps(metrics, indent=1))


def pickle_load(f):
    import pickle

    return pickle.load(f)


if __name__ == "__main__":
    main()
