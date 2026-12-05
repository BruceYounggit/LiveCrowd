#!/usr/bin/env python3
"""Step2d/Step3-a: canonical 高斯 ↔ 我们的 SMPL-X 规范空间对齐 + LBS 驱动。

LHM++ 导出的 PLY 是**规范 T-pose**（拿 --pose_dir 走 posed 分支时，若 animate 失败会回退到
inference_gs，实际给的就是 cano 高斯），正好可以直接用标准 LBS 驱动。

流程：
  1. 用我们的 betas 建 SMPL-X 规范网格 v_shaped（零位姿）；
  2. ICP 把 GS 点云（LHM++ 相机系）刚体配到 v_shaped → T_gs2rest；
  3. 最近顶点法把 55 根骨骼的蒙皮权重传给每个高斯；
  4. 逐帧用 batch_rigid_transform 得到 A_b(t)，p_t = Σ w_b A_b p_rest + transl。

  python src/step3_lbs.py --align          # 只做对齐 + 权重
  python src/step3_lbs.py --check 0        # 形变到第 0 帧并投到两视角图上验证
"""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d
import torch
import yaml
import smplx
from plyfile import PlyData
from scipy.spatial import cKDTree
from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

WORK = "/mnt/d/yunfei/LiveCrowd"
from pipeline_utils import discover_persons, get_out_root, palette_bgr
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


# --------------------------------------------------------------------- smplx
def build_model(dev="cuda"):
    return smplx.create(os.path.join(WORK, "data/body_models"), model_type="smplx", gender="neutral",
                        use_pca=False, flat_hand_mean=True).to(dev)


def canonical_mesh(model, betas_np):
    """零位姿 + 给定 betas 的规范网格顶点（与 lbs 内部 v_shaped 一致）。"""
    betas = torch.tensor(betas_np[None], dtype=torch.float32, device=model.v_template.device)
    return (model.v_template + blend_shapes(betas, model.shapedirs))[0].detach().cpu().numpy()


def bone_transforms(model, betas_np, go, bp, lh, rh):
    """返回 A (55,4,4)：rest(canonical) → posed 的每骨刚性变换（不含 transl）。"""
    dev = model.v_template.device
    T = lambda a: torch.tensor(np.asarray(a, np.float32)[None], device=dev)
    betas = T(betas_np)
    v_shaped = model.v_template + blend_shapes(betas, model.shapedirs)
    J = vertices2joints(model.J_regressor, v_shaped)
    full_pose = torch.cat([
        T(go).reshape(1, 3),
        T(bp).reshape(1, 63),
        T(lh).reshape(1, 45),
        T(rh).reshape(1, 45),
        torch.zeros(1, 9, device=dev),
    ], dim=1)
    rot_mats = batch_rodrigues(full_pose.view(-1, 3)).view(1, -1, 3, 3)
    _Jt, A = batch_rigid_transform(rot_mats, J, model.parents, dtype=torch.float32)
    return A[0].detach().cpu().numpy()  # (55,4,4)


# ------------------------------------------------------------------------- gs
def load_gs(path):
    el = PlyData.read(path)["vertex"]
    n = len(el.data)
    g = {}
    g["xyz"] = np.stack([el["x"], el["y"], el["z"]], 1).astype(np.float64)
    if "nx" in [p.name for p in el.properties]:
        g["nrm"] = np.stack([el["nx"], el["ny"], el["nz"]], 1).astype(np.float64)
    g["opacity"] = np.asarray(el["opacity"], np.float64)
    g["scale"] = np.stack([el["scale_0"], el["scale_1"], el["scale_2"]], 1).astype(np.float64)
    g["rot"] = np.stack([el["rot_0"], el["rot_1"], el["rot_2"], el["rot_3"]], 1).astype(np.float64)
    dc = np.stack([el["f_dc_0"], el["f_dc_1"], el["f_dc_2"]], 1).astype(np.float64)
    g["sh"] = dc
    return g


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)


def mat2quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    # 退化情形
    idx = int(np.argmax(np.diag(R)))
    if idx == 0:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if idx == 1:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def assign_weights(rest_xyz, verts, lbs_w, k=4, radius=0.03):
    """4 近邻顶点 + 距离加权（比单最近顶点平滑，减少手臂/躯干串权重）。"""
    tree = cKDTree(verts)
    dist, idx = tree.query(rest_xyz, k=4)         # (N,4)
    inv = 1.0 / (dist + 1e-4)
    inv[dist > radius] *= 0.05                    # 远处顶点降权（保留兜底，不硬断）
    vw = inv / inv.sum(1, keepdims=True)          # (N,4) 顶点级混合系数
    Wv = lbs_w[idx]                               # (N,4,55)
    W = (Wv * vw[..., None]).sum(1)               # (N,55) 混合后的骨骼权重
    W /= W.sum(1, keepdims=True) + 1e-12
    kk = min(k, W.shape[1])
    top = np.argpartition(-W, kk - 1, axis=1)[:, :kk]
    wt = np.take_along_axis(W, top, axis=1)
    wt /= wt.sum(1, keepdims=True) + 1e-12
    return top.astype(np.int32), wt.astype(np.float64), dist[:, 0]


def mat2quat_batch(R):
    """(N,3,3) → (N,4) 四元数（w,x,y,z），按最大对角分支向量化。"""
    N = R.shape[0]
    q = np.zeros((N, 4), np.float64)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    diag = np.stack([R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], 1)
    branch = np.where(tr > 0, 3, np.argmax(diag, axis=1))  # 3 = w 分支

    m3 = branch == 3
    if m3.any():
        s = np.sqrt(np.maximum(tr[m3] + 1.0, 1e-12)) * 2
        q[m3, 0] = 0.25 * s
        q[m3, 1] = (R[m3, 2, 1] - R[m3, 1, 2]) / s
        q[m3, 2] = (R[m3, 0, 2] - R[m3, 2, 0]) / s
        q[m3, 3] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
    m0 = branch == 0
    if m0.any():
        s = np.sqrt(np.maximum(1.0 + R[m0, 0, 0] - R[m0, 1, 1] - R[m0, 2, 2], 1e-12)) * 2
        q[m0, 0] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
        q[m0, 1] = 0.25 * s
        q[m0, 2] = (R[m0, 0, 1] + R[m0, 1, 0]) / s
        q[m0, 3] = (R[m0, 0, 2] + R[m0, 2, 0]) / s
    m1 = branch == 1
    if m1.any():
        s = np.sqrt(np.maximum(1.0 + R[m1, 1, 1] - R[m1, 0, 0] - R[m1, 2, 2], 1e-12)) * 2
        q[m1, 0] = (R[m1, 0, 2] - R[m1, 2, 0]) / s
        q[m1, 1] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
        q[m1, 2] = 0.25 * s
        q[m1, 3] = (R[m1, 1, 2] + R[m1, 2, 1]) / s
    m2 = branch == 2
    if m2.any():
        s = np.sqrt(np.maximum(1.0 + R[m2, 2, 2] - R[m2, 0, 0] - R[m2, 1, 1], 1e-12)) * 2
        q[m2, 0] = (R[m2, 1, 0] - R[m2, 0, 1]) / s
        q[m2, 1] = (R[m2, 0, 2] + R[m2, 2, 0]) / s
        q[m2, 2] = (R[m2, 1, 2] + R[m2, 2, 1]) / s
        q[m2, 3] = 0.25 * s
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)


def deform(rest_xyz, rest_rot, bones, weights_idx, weights_val, transl):
    """LBS：p_t = Σ_b w_b A_b p_rest + transl；四元数按加权旋转矩阵左乘。"""
    N = rest_xyz.shape[0]
    p = np.concatenate([rest_xyz, np.ones((N, 1))], 1)              # (N,4)
    A = bones[weights_idx]                                          # (N,k,4,4)
    applied = np.einsum("nkij,nj->nki", A, p)                       # (N,k,4)
    p_t = np.einsum("nk,nki->ni", weights_val, applied)[:, :3] + transl[None]

    Rm = np.einsum("nk,nkij->nij", weights_val, bones[None, :, :3, :3][0][weights_idx])  # (N,3,3)
    q_add = mat2quat_batch(Rm)
    rot_t = quat_mul(q_add, rest_rot)
    rot_t /= np.linalg.norm(rot_t, axis=1, keepdims=True) + 1e-12
    return p_t, rot_t


# ------------------------------------------------------------------------ main
def do_align(model, dev):
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    K = np.array(cams["cams"]["camA"]["K_out"])
    w2c = np.array(cams["cams"]["camA"]["w2c"])
    info = {}
    for p in PERSONS:
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        V = canonical_mesh(model, z["betas"][0])
        F = model.faces.astype(np.int64)
        gs = load_gs(os.path.join(OUT, "assets_3dgs", f"{p}_posed.ply"))

        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
        mesh.compute_vertex_normals()
        src = mesh.sample_points_uniformly(number_of_points=20000)
        dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(gs["xyz"]))

        # LHM++ 的规范空间相对我们的 SMPL-X 有一个绕竖直轴(y)的偏航 → 先做 yaw 扫描，避免 ICP 掉进局部极小
        treeV = cKDTree(V)
        best = (1e9, 0.0)
        for deg in range(0, 0, 5):  # yaw 扫描实测不如纯 ICP 稳，这里关掉（置 0 单点）
            th = np.deg2rad(deg)
            Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
            pc = gs["xyz"] @ Ry.T
            pc = pc + (V.mean(0) - pc.mean(0))
            d, _ = treeV.query(pc[::20])
            if d.mean() < best[0]:
                best = (float(d.mean()), deg)
        print(f"    yaw search best deg={best[1]} mean_dist={best[0]*100:.2f}cm")
        th = np.deg2rad(0.0)
        Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
        T = np.eye(4)
        T[:3, :3] = Ry
        p0 = gs["xyz"] @ Ry.T
        T[:3, 3] = V.mean(0) - p0.mean(0)
        cur = T.copy()
        src_icp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(gs["xyz"]))
        src_icp.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
        src.estimate_normals()
        for r in [0.2, 0.1, 0.05, 0.03]:
            reg = o3d.pipelines.registration.registration_icp(
                src_icp, src, r, cur,
                o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
            cur = reg.transformation
            print(f"    icp thr={r} fitness={reg.fitness:.3f} rmse={reg.inlier_rmse*100:.2f}cm")
        R = cur[:3, :3]
        rest_xyz = (R @ gs["xyz"].T).T + cur[:3, 3]
        # 刚性 ICP 后再解一个最优均匀尺度（相似 ICP 会退化成坍缩，这里显式算）
        Vc = V - V.mean(0)
        Gc = rest_xyz - rest_xyz.mean(0)
        sc = 1.0  # RMS 比值在有密度差的两套点云上不可靠；刚性 ICP 已经够用，显式缩放先关掉
        rest_xyz = Gc * sc + V.mean(0)
        # 正确度量：把 GS 变到 rest 空间后，量它到规范网格采样点的距离
        d = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(rest_xyz))
                       .compute_point_cloud_distance(o3d.geometry.PointCloud(src)))
        idx, w, vdist = assign_weights(rest_xyz, V, model.lbs_weights.detach().cpu().numpy())
        np.savez(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"),
                 T_gs2rest=cur, gs_scale=sc, idx=idx, w=w, rest_xyz=rest_xyz,
                 rest_rot=quat_mul(np.repeat(mat2quat(R)[None], len(rest_xyz), 0), gs["rot"]))
        info[p] = dict(gs_scale=sc, median_gs2mesh_cm=float(np.median(d) * 100),
                       p90_gs2mesh_cm=float(np.percentile(d, 90) * 100),
                       median_vert_cm=float(np.median(vdist) * 100), n=int(len(rest_xyz)))
        print(f"{p}: GS→canonical median {np.median(d)*100:.2f} cm, p90 {np.percentile(d,90)*100:.2f} cm; "
              f"nearest-vertex median {np.median(vdist)*100:.2f} cm")
    json.dump(info, open(os.path.join(OUT, "assets_3dgs/skin.json"), "w"), indent=1)


def do_check(model, frame_idx, dev):
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    for tag in ["camA", "camB"]:
        c = cams["cams"][tag]
        K = np.array(c["K_out"])
        w2c = np.array(c["w2c"])
        img = cv2.imread(os.path.join(OUT, "gt", tag, f"{frame_idx:05d}.png"))
        H, W = img.shape[:2]
        for k, p in enumerate(PERSONS):
            z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
            sk = np.load(os.path.join(OUT, "assets_3dgs", f"{p}_skin.npz"))
            A = bone_transforms(model, z["betas"][frame_idx], z["global_orient"][frame_idx],
                                z["body_pose"][frame_idx], z["left_hand_pose"][frame_idx],
                                z["right_hand_pose"][frame_idx])
            xyz, _ = deform(sk["rest_xyz"], sk["rest_rot"], A, sk["idx"], sk["w"], z["transl"][frame_idx])
            xc = (w2c[:3, :3] @ xyz.T).T + w2c[:3, 3]
            uv = np.stack([K[0, 0] * xc[:, 0] / xc[:, 2] + K[0, 2], K[1, 1] * xc[:, 1] / xc[:, 2] + K[1, 2]], 1)
            ok = (xc[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            col = palette_bgr(len(PERSONS))[k]
            for u, v in uv[ok][::6]:
                cv2.circle(img, (int(u), int(v)), 1, col, -1)
            print(f"  {tag} {p}: in-image {ok.mean()*100:.1f}%")
        cv2.putText(img, f"LBS check i={frame_idx} {tag}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imwrite(os.path.join(OUT, "qc", f"step3_lbs_check_{tag}_{frame_idx:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--check", type=int, default=-1)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(dev)
    if args.align or args.check < 0:
        do_align(model, dev)
    if args.check >= 0:
        do_check(model, args.check, dev)


if __name__ == "__main__":
    main()


def deform_relative(p0, quat0, A_t, A0, idx, w, trans0, trans_t):
    """相对 LBS：p_t = Σ_b w_b [A_t·A0⁻¹] (p0 − trans0) + trans_t。
    适用于"高斯已经在第 0 帧姿态空间"的情形（绕过规范空间姿态歧义）。"""
    D = np.einsum("bij,bjk->bik", A_t, np.linalg.inv(A0))       # (55,4,4)
    q = p0 - trans0[None]
    qh = np.concatenate([q, np.ones((len(q), 1))], 1)
    Dk = D[idx]                                                 # (N,k,4,4)
    applied = np.einsum("nkij,nj->nki", Dk, qh)
    p = np.einsum("nk,nki->ni", w, applied)[:, :3] + trans_t[None]

    Rk = Dk[..., :3, :3]                                        # (N,k,3,3)
    Rm = np.einsum("nk,nkij->nij", w, Rk)
    q_add = mat2quat_batch(Rm)
    rot = quat_mul(q_add, quat0)
    rot /= np.linalg.norm(rot, axis=1, keepdims=True) + 1e-12
    return p, rot
