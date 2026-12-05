#!/usr/bin/env python3
"""Step3-b: 81 帧 × 2 视角的四模态条件渲染。

  粗渲染 RGB   : 两人高斯**合并成一次光栅化**（gsplat），再与 oracle 背景板 alpha 合成
  法线/深度/实例: SMPL-X 网格用 open3d 射线投射（与 Step2 同一套函数）

  python src/step3_render.py --frames 0          # 只渲第 0 帧（验证）
  python src/step3_render.py                     # 全部 81 帧
输出: coarse_renders/{camA,camB}/{coarse,frames ...}
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np
import torch
import yaml
import smplx
from gsplat import rasterization
from plyfile import PlyData

from raster_utils import trace
from step3_lbs import bone_transforms, deform, deform_relative, load_gs
from scipy.spatial import cKDTree

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
PERSONS = ["person_0", "person_1"]
SH_C0 = 0.28209479177387814
FFMPEG = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_person_gaussians(p, betas, max_dist=0.15, rel=True, asset_set="final"):
    """加载验证过的遮挡重建资产，或回退到旧 production 资产。"""
    if rel and asset_set == "final":
        path = os.path.join(OUT, "occlusion_ab/final", f"{p}_rel.npz")
        if os.path.exists(path):
            r = np.load(path)
            return dict(rel=True, p0=r["p0"].astype(np.float64), quat0=r["quat0"].astype(np.float64),
                        scales=r["scale"].astype(np.float64), opac=r["opacity"].astype(np.float64),
                        colors=r["color"].astype(np.float64), idx=r["idx"], w=r["w"].astype(np.float64),
                        A0=r["A0"].astype(np.float64), trans0=r["trans0"].astype(np.float64),
                        ground_z=float(r["ground_z"]), ground_offset=float(r["ground_offset"]))
    rel_path = os.path.join(OUT, "assets_3dgs", f"{p}_rel.npz")
    if rel and os.path.exists(rel_path):
        r = np.load(rel_path)
        return dict(rel=True, p0=r["p0"].astype(np.float64), quat0=r["quat0"].astype(np.float64),
                    scales=r["scale"].astype(np.float64), opac=sigmoid(r["opacity"].astype(np.float64)),
                    colors=0.5 + SH_C0 * r["sh"].astype(np.float64),
                    idx=r["idx"], w=r["w"].astype(np.float64),
                    A0=r["A0"].astype(np.float64), trans0=r["trans0"].astype(np.float64))
    ply = load_gs(os.path.join(OUT, "assets_3dgs", f"{p}_posed.ply"))
    sk = np.load(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"))
    return dict(rel=False, rest_xyz=sk["rest_xyz"], rest_rot=sk["rest_rot"],
                scales=np.exp(ply["scale"]) * float(sk["gs_scale"]),
                opac=sigmoid(ply["opacity"]), colors=0.5 + SH_C0 * ply["sh"],
                idx=sk["idx"], w=sk["w"])


def trim_by_mesh(g, verts, max_dist):
    key = "p0" if g.get("rel") else "rest_xyz"
    d, _ = cKDTree(verts).query(g[key])
    keep = d < max_dist
    for k in (["p0", "quat0", "scales", "opac", "colors", "idx", "w"] if g.get("rel")
              else ["rest_xyz", "rest_rot", "scales", "opac", "colors", "idx", "w"]):
        g[k] = g[k][keep]
    return int((~keep).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="all")
    ap.add_argument("--res", type=int, default=0, help="0 = 用配置里的 out_res")
    ap.add_argument("--max_dist", type=float, default=0.15)
    ap.add_argument("--no_trim", action="store_true")
    ap.add_argument("--noflip", action="store_true", help="相对-LBS 路径用：不翻转 gsplat 输出")
    ap.add_argument("--asset-set", choices=("final", "production"), default=None,
                    help="final=遮挡感知 grounded 资产；production=旧 inpaint 资产")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
    args.asset_set = args.asset_set or cfg["lhmpp"].get("occlusion_asset_set", "final")
    win = cfg["window"]
    n = win["T"]
    frames = list(range(n)) if args.frames == "all" else [int(x) for x in args.frames.split(",")]
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    dev = "cuda"
    model = smplx.create(os.path.join(WORK, "data/body_models"), model_type="smplx", gender="neutral",
                         use_pca=False, flat_hand_mean=True).to(dev)
    faces = model.faces.astype(np.int64)
    zp = {p: np.load(os.path.join(OUT, "smplx", f"{p}.npz")) for p in PERSONS}

    G = {}
    for p in PERSONS:
        g = load_person_gaussians(p, zp[p]["betas"][0], asset_set=args.asset_set)
        if args.asset_set == "final":
            print(f"{p}: validated grounded asset, kept {len(g['idx'])} gaussians (no trim)")
        elif not args.no_trim:
            from step3_lbs import canonical_mesh
            # 相对模式：用第 0 帧姿态网格做 floater 门控；否则用规范网格
            if g.get("rel"):
                import torch as _t
                T = lambda a: _t.tensor(np.asarray(a, np.float32)[None], device="cuda")
                o = model(betas=T(zp[p]["betas"][0]), global_orient=T(zp[p]["global_orient"][0]).unsqueeze(1),
                          body_pose=T(zp[p]["body_pose"][0]).unsqueeze(1), transl=T(zp[p]["transl"][0]),
                          left_hand_pose=T(zp[p]["left_hand_pose"][0]),
                          right_hand_pose=T(zp[p]["right_hand_pose"][0]))
                gsamp = o.vertices[0].detach().cpu().numpy()
            else:
                gsamp = canonical_mesh(model, zp[p]["betas"][0])
            removed = trim_by_mesh(g, gsamp, args.max_dist)
            print(f"{p}: trimmed {removed}, kept {len(g['idx'])}")
        else:
            print(f"{p}: kept {len(g['idx'])} gaussians (no trim)")
        G[p] = g

    flip_output = not args.noflip and not all(person.get("rel") for person in G.values())
    # 合并两人（保持各自 rest/权重，逐帧各自形变后拼接）
    for tag in ["camA", "camB"]:
        c = cams["cams"][tag]
        K = np.array(c["K_out"], np.float32)
        w2c = np.array(c["w2c"], np.float32)
        H, W = c["out_size"][1], c["out_size"][0]
        if args.res:
            s = args.res / W
            W2, H2 = int(W * s), int(H * s)
            K = K * np.array([[s, 1, s], [1, s, s], [1, 1, 1]], np.float32)
        else:
            W2, H2 = W, H
        bg = cv2.imread(os.path.join(OUT, "assets_3dgs", f"bg_{tag}.png"))
        if bg is None:
            bg = np.full((H2, W2, 3), 128, np.uint8)
        elif bg.shape[:2] != (H2, W2):
            bg = cv2.resize(bg, (W2, H2))
        d = os.path.join(OUT, "coarse_renders", tag)
        for sub in ["coarse", "normal", "depth", "instance"]:
            os.makedirs(os.path.join(d, sub), exist_ok=True)

        for i in frames:
            means, quats, scales, opacs, colors = [], [], [], [], []
            verts = []
            for p in PERSONS:
                z, g = zp[p], G[p]
                A = bone_transforms(model, z["betas"][i], z["global_orient"][i], z["body_pose"][i],
                                    z["left_hand_pose"][i], z["right_hand_pose"][i])
                if g.get("rel"):
                    xyz, rot = deform_relative(g["p0"], g["quat0"], A, g["A0"],
                                               g["idx"], g["w"], g["trans0"], z["transl"][i])
                else:
                    xyz, rot = deform(g["rest_xyz"], g["rest_rot"], A, g["idx"], g["w"], z["transl"][i])
                means.append(xyz); quats.append(rot); scales.append(g["scales"])
                opacs.append(g["opac"]); colors.append(g["colors"])
                # 几何网格
                T = lambda a: torch.tensor(np.asarray(a, np.float32)[None], device=dev)
                o = model(betas=T(z["betas"][i]), global_orient=T(z["global_orient"][i]).unsqueeze(1),
                          body_pose=T(z["body_pose"][i]).unsqueeze(1), transl=T(z["transl"][i]),
                          left_hand_pose=T(z["left_hand_pose"][i]), right_hand_pose=T(z["right_hand_pose"][i]))
                verts.append(o.vertices[0].detach().cpu().numpy())

            M = torch.tensor(np.concatenate(means), dtype=torch.float32, device=dev)
            Q = torch.tensor(np.concatenate(quats), dtype=torch.float32, device=dev)
            Q = Q / Q.norm(dim=1, keepdim=True)
            S = torch.tensor(np.concatenate(scales), dtype=torch.float32, device=dev)
            O = torch.tensor(np.concatenate(opacs), dtype=torch.float32, device=dev)
            C = torch.tensor(np.concatenate(colors), dtype=torch.float32, device=dev)

            vm = torch.tensor(w2c[None], dtype=torch.float32, device=dev)
            kk = torch.tensor(K[None], dtype=torch.float32, device=dev)
            rgb, alpha, _ = rasterization(M, Q, S, O, C, vm, kk, W2, H2,
                                          near_plane=0.05, far_plane=30.0, sh_degree=None,
                                          render_mode="RGB")
            # 旧 canonical-LBS 路径需要翻转；相对-LBS 与 OpenCV 相机已一致。
            rgb = rgb[0].clamp(0, 1).cpu().numpy()
            a = alpha[0].detach().cpu().numpy()
            if flip_output:
                rgb, a = rgb[::-1], a[::-1]
            a = a[..., None] if a.ndim == 2 else a
            comp = rgb * a + (bg.astype(np.float32) / 255.0) * (1 - a)
            cv2.imwrite(os.path.join(d, "coarse", f"{i:05d}.png"),
                        (np.clip(comp, 0, 1)[..., ::-1] * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(d, "coarse", f"alpha_{i:05d}.png"), (a[..., 0] * 255).astype(np.uint8))

            # 几何三路
            inst, zc, nrm = trace(verts, faces, w2c.astype(np.float64), K.astype(np.float64), H2, W2)
            cv2.imwrite(os.path.join(d, "normal", f"{i:05d}.png"), (nrm * 255).astype(np.uint8))
            zvis = np.where(np.isfinite(zc), zc, 0)
            depth_norm = np.clip((zvis - 0.5) / 4.0, 0, 1)  # 固定量程 0.5–4.5 m，跨帧一致
            cv2.imwrite(os.path.join(d, "depth", f"{i:05d}.png"), ((1 - depth_norm) * 255).astype(np.uint8))
            im = np.zeros((H2, W2, 3), np.uint8)
            im[inst == 0] = (0, 0, 255)   # person_0 红（BGR）
            im[inst == 1] = (0, 255, 0)   # person_1 绿
            cv2.imwrite(os.path.join(d, "instance", f"{i:05d}.png"), im)
            if i % 10 == 0:
                print(f"  {tag} frame {i} done")

        if args.frames == "all":
            for sub, fn in [("coarse", "coarse_rgb"), ("normal", "smpl_normal"), ("depth", "depth"),
                            ("instance", "instance_mask")]:
                subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "16",
                                "-i", os.path.join(d, sub, "%05d.png"),
                                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                                os.path.join(OUT, "coarse_renders", f"{fn}_{tag}.mp4")], check=False)
            print(f"{tag}: videos written")


if __name__ == "__main__":
    main()
