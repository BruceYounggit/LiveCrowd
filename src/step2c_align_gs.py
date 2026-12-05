#!/usr/bin/env python3
"""Step2-c: 把 LHM++ 导出的（相机系）高斯点云对到我们的世界系，并验证。

做法：LHM++ 的 posed PLY 与我们的 SMPL-X 第 0 帧是**同一个身体**，
所以用 point-to-plane ICP（无缩放）从 SMPL-X 表面点云拟合到高斯点云，
得到 T_gs2world；残差小说明只差一个刚体变换（即只是坐标系约定差异）。

  python src/step2c_align_gs.py
输出: assets_3dgs/person_{0,1}_world.ply（世界系）+ align.json + qc 图
"""
import json
import os

import numpy as np
import open3d as o3d
import torch
import yaml
import cv2
import smplx
from plyfile import PlyData, PlyElement

WORK = "/mnt/d/yunfei/LiveCrowd"
from pipeline_utils import discover_persons, get_out_root, palette_bgr
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


def load_ply_xyz(path):
    el = PlyData.read(path)["vertex"]
    return np.stack([el["x"], el["y"], el["z"]], 1).astype(np.float64)


def save_ply_with_transform(src, dst, T):
    """把 PLY 所有几何量变换到世界系：xyz 平移刚体；法线/四元数旋转；尺度不变。"""
    ply = PlyData.read(src)
    el = ply["vertex"]
    names = [p.name for p in el.properties]
    data = {n: np.array(el[n]) for n in names}
    xyz = np.stack([data["x"], data["y"], data["z"]], 1)
    xyz_w = (T[:3, :3] @ xyz.T).T + T[:3, 3]
    data["x"], data["y"], data["z"] = xyz_w[:, 0], xyz_w[:, 1], xyz_w[:, 2]
    # 法线
    if "nx" in data:
        n = np.stack([data["nx"], data["ny"], data["nz"]], 1)
        n = (T[:3, :3] @ n.T).T
        data["nx"], data["ny"], data["nz"] = n[:, 0], n[:, 1], n[:, 2]
    # 四元数 (w,x,y,z) ← 左乘旋转
    if "rot_0" in data:
        q = np.stack([data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"]], 1)
        Rq = np.array(T[:3, :3])
        # 旋转矩阵 -> 四元数
        w = np.sqrt(max(0.0, 1 + Rq[0, 0] + Rq[1, 1] + Rq[2, 2])) / 2
        if w > 1e-8:
            x = (Rq[2, 1] - Rq[1, 2]) / (4 * w)
            y = (Rq[0, 2] - Rq[2, 0]) / (4 * w)
            z = (Rq[1, 0] - Rq[0, 1]) / (4 * w)
        else:
            x, y, z = 1.0, 0.0, 0.0
        qr = np.array([w, x, y, z])
        # q_new = qr ⊗ q
        w1, x1, y1, z1 = qr
        w2, x2, y2, z2 = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        data["rot_0"] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        data["rot_1"] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        data["rot_2"] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        data["rot_3"] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    out = np.empty(len(el.data), dtype=[(n, "f4") for n in names])
    for n in names:
        out[n] = data[n]
    PlyData([PlyElement.describe(out, "vertex")], text=False).write(dst)
    return data


def main():
    cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    c = cams["cams"]["camA"]
    K = np.array(c["K_out"])
    w2c = np.array(c["w2c"])
    dev = "cuda"
    sm = smplx.create(os.path.join(WORK, "data/body_models"), model_type="smplx", gender="neutral",
                      use_pca=False, flat_hand_mean=True).to(dev)
    T = lambda a: torch.tensor(a, device=dev)

    info = {}
    for person_index, p in enumerate(PERSONS):
        z = np.load(os.path.join(OUT, "smplx", f"{p}.npz"))
        o = sm(betas=T(z["betas"][:1]), global_orient=T(z["global_orient"][:1]).unsqueeze(1),
               body_pose=T(z["body_pose"][:1]).unsqueeze(1), transl=T(z["transl"][:1]),
               left_hand_pose=T(z["left_hand_pose"][:1]), right_hand_pose=T(z["right_hand_pose"][:1]))
        v = o.vertices[0].detach().cpu().numpy().astype(np.float64)
        f = sm.faces.astype(np.int64)
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
        mesh.compute_vertex_normals()
        pcd_src = mesh.sample_points_uniformly(number_of_points=40000)

        pc = load_ply_xyz(os.path.join(OUT, "assets_3dgs", f"{p}_posed.ply"))
        pcd_dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pc))
        pcd_dst.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

        # ICP：SMPL-X（世界系）→ GS（相机系）。初值用质心对齐
        init = np.eye(4)
        init[:3, 3] = pc.mean(0) - v.mean(0)
        reg = o3d.pipelines.registration.registration_icp(
            pcd_src, pcd_dst, 0.30, init,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=120),
        )
        # reg.transformation 把 src(world) 映射到 dst(camera)： p_cam = T p_world
        T_w2cam = reg.transformation
        T_cam2w = np.linalg.inv(T_w2cam)
        # 残差：采样点对齐后的中位距离
        src_t = pcd_src.transform(T_w2cam)
        d = np.asarray(src_t.compute_point_cloud_distance(pcd_dst))
        info[p] = dict(fitness=float(reg.fitness), inlier_rmse=float(reg.inlier_rmse),
                       median_dist_cm=float(np.median(d) * 100), n_gs=int(len(pc)),
                       T_cam2world=T_cam2w.tolist())
        print(f"{p}: fitness={reg.fitness:.3f} rmse={reg.inlier_rmse*100:.2f}cm median={np.median(d)*100:.2f}cm")

        save_ply_with_transform(os.path.join(OUT, "assets_3dgs", f"{p}_posed.ply"),
                                os.path.join(OUT, "assets_3dgs", f"{p}_world.ply"), T_cam2w)

        # QC：把世界系高斯点投到 camA 图上
        img = cv2.imread(os.path.join(OUT, "gt/camA/00000.png"))
        xyz_c = (w2c[:3, :3] @ ((T_cam2w[:3, :3] @ pc.T).T + T_cam2w[:3, 3]).T).T + w2c[:3, 3]
        uv = np.stack([K[0, 0] * xyz_c[:, 0] / xyz_c[:, 2] + K[0, 2],
                       K[1, 1] * xyz_c[:, 1] / xyz_c[:, 2] + K[1, 2]], 1)
        ok = (xyz_c[:, 2] > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        for u, vv in uv[ok][::8]:
            cv2.circle(img, (int(u), int(vv)), 1, palette_bgr(len(PERSONS))[person_index], -1)
        cv2.putText(img, f"{p} aligned ({np.median(d)*100:.1f}cm)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imwrite(os.path.join(OUT, "qc", f"step2c_align_{p}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    json.dump(info, open(os.path.join(OUT, "assets_3dgs/align.json"), "w"), indent=1)
    print("wrote world PLYs + align.json")


if __name__ == "__main__":
    main()
