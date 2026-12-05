#!/usr/bin/env python3
"""Step3-g: **相对 LBS（从第 0 帧出发）** —— 绕开 LHM++ 规范空间的姿态歧义。

背景：LHM++ 导出的"canonical"高斯并不在我们的 SMPL-X 规范 T-pose 空间里
（实测其 bbox 宽 0.82 m vs 我们的 1.70 m，手臂是垂着的），所以按最近顶点传权重会
把手臂高斯全贴到躯干骨骼上（臂骨权重占比 0.000），LBS 永远抬不起手。

改法：把高斯直接对到**第 0 帧的姿态网格**（这是唯一确定、且与 GT 对齐的姿态），
权重取最近**姿态顶点**的 lbs_weights（顶点索引在 rest/posed 之间一一对应），
再用骨骼增量变换驱动：
    p_t = Σ_b w_b · [A_b(t) · A_b(0)⁻¹] · (p_0 − trans_0) + trans_t

  python src/step3g_relative_lbs.py
输出: assets_3dgs/person_{0,1}_rel.npz
"""
import json
import os
import sys

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step3_lbs import bone_transforms, build_model, load_gs

WORK = "/mnt/d/yunfei/LiveCrowd"
from pipeline_utils import discover_persons, get_out_root
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


def posed_verts(model, z, idx):
    T = lambda a: torch.tensor(np.asarray(a, np.float32)[None], device="cuda")
    o = model(betas=T(z["betas"][idx]),
              global_orient=T(z["global_orient"][idx]).unsqueeze(1),
              body_pose=T(z["body_pose"][idx]).unsqueeze(1),
              transl=T(z["transl"][idx]),
              left_hand_pose=T(z["left_hand_pose"][idx]),
              right_hand_pose=T(z["right_hand_pose"][idx]))
    return o.vertices[0].detach().cpu().numpy().astype(np.float64), np.asarray(model.faces)


def main():
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    c = cams["cams"]["camA"]
    w2c = np.array(c["w2c"], np.float64)
    R_w2c, t_w2c = w2c[:3, :3], w2c[:3, 3]
    model = build_model("cuda")
    info = {}

    for p in PERSONS:
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        vp, faces = posed_verts(model, z, 0)
        gs = load_gs(os.path.join(OUT, "assets_3dgs", f"{p}_posed.ply"))

        # 在世界系里把高斯 ICP 到第 0 帧姿态网格
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vp),
                                        o3d.utility.Vector3iVector(np.asarray(faces, np.int64)))
        mesh.compute_vertex_normals()
        tgt = mesh.sample_points_uniformly(number_of_points=30000)
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(gs["xyz"]))
        src.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))

        # 初值：先用相机外参转到世界系（差一个刚体），再做 ICP
        T0 = np.eye(4)
        T0[:3, :3] = R_w2c.T
        T0[:3, 3] = -R_w2c.T @ t_w2c
        cur = T0.copy()
        for thr in [0.3, 0.15, 0.08, 0.04]:
            reg = o3d.pipelines.registration.registration_icp(
                src, tgt, thr, cur,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
            cur = reg.transformation
        R = cur[:3, :3]
        p0 = (R @ gs["xyz"].T).T + cur[:3, 3]
        d = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p0))
                       .compute_point_cloud_distance(tgt))

        # 权重：最近姿态顶点（顶点 i 的 rest/posed 索引一致）
        tree = cKDTree(vp)
        vd, vi = tree.query(p0, k=4)
        inv = 1.0 / (vd + 1e-4)
        inv[vd > 0.05] *= 0.05
        vw = inv / inv.sum(1, keepdims=True)
        W = model.lbs_weights.detach().cpu().numpy()
        Wb = (W[vi] * vw[..., None]).sum(1)
        Wb /= Wb.sum(1, keepdims=True) + 1e-12
        top = np.argpartition(-Wb, 3, axis=1)[:, :4]
        wt = np.take_along_axis(Wb, top, axis=1)
        wt /= wt.sum(1, keepdims=True) + 1e-12

        A0 = bone_transforms(model, z["betas"][0], z["global_orient"][0], z["body_pose"][0],
                             z["left_hand_pose"][0], z["right_hand_pose"][0])
        np.savez(os.path.join(OUT, "assets_3dgs", f"{p}_rel.npz"),
                 p0=p0.astype(np.float32), idx=top.astype(np.int32), w=wt.astype(np.float64),
                 A0=A0.astype(np.float32), trans0=np.asarray(z["transl"][0], np.float32),
                 scale=np.exp(gs["scale"]).astype(np.float32),
                 opacity=gs["opacity"].astype(np.float32), sh=gs["sh"].astype(np.float32),
                 quat0=gs["rot"].astype(np.float32))

        arm_frac = float(np.isin(top.ravel(), [18, 19, 20, 21]).mean())
        info[p] = dict(median_to_posed_cm=float(np.median(d) * 100),
                       p90_cm=float(np.percentile(d, 90) * 100),
                       arm_weight_frac=arm_frac, n=int(len(p0)))
        print(f"{p}: posed-ICP median {np.median(d)*100:.2f} cm p90 {np.percentile(d,90)*100:.2f} cm | "
              f"臂骨权重占比 {arm_frac:.3f}")

    json.dump(info, open(os.path.join(OUT, "assets_3dgs/rel.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
