"""网格光栅化工具（Step2 实例拆分 / Step3 条件图共用）。

实现：open3d 的 Embree RaycastingScene —— 每像素一条射线，一次拿到
  命中最近网格的**几何 id（实例）**、**米制相机系 z**、**相机系三角面法线**。
比 pytorch3d MeshRasterizer 的 in_ndc=False 相机约定更可控（后者与真实 K 对不上）。
"""
import numpy as np
import open3d as o3d

Z_MIN, Z_MAX = 0.1, 20.0


def camera_rays(w2c, K, H, W):
    """返回
      origins (N,3) 相机中心（世界系）
      dirs_unit (N,3) 单位方向（给 open3d 用）
      camz_scale (N,) 单位方向对应的相机系 z（= 1/||d_world||），用于把 t_hit 换成相机系 z
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R, t = w2c[:3, :3], w2c[:3, 3]
    C = -R.T @ t
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(uu.ravel() - cx) / fx, (vv.ravel() - cy) / fy, np.ones(H * W)], 1)  # z=1
    d_world = d_cam @ R
    norm = np.linalg.norm(d_world, axis=1, keepdims=True)
    return np.repeat(C[None], H * W, 0), d_world / norm, (1.0 / norm[:, 0])


def build_scene(verts_list, faces):
    scene = o3d.t.geometry.RaycastingScene()
    ids = []
    for v in verts_list:
        ids.append(int(scene.add_triangles(o3d.core.Tensor(np.asarray(v, np.float32)),
                                           o3d.core.Tensor(np.asarray(faces, np.uint32)))))
    return scene, ids


def trace(verts_list, faces, w2c, K, H, W):
    """返回 inst(H,W int8, -1=背景) / zcam(H,W float32 米, inf=未命中) / nrm(H,W,3, [0,1])"""
    scene, ids = build_scene(verts_list, faces)
    o, n, scale = camera_rays(w2c, K, H, W)
    rays = np.concatenate([o, n], axis=1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = ans["t_hit"].numpy().astype(np.float64)
    gid = ans["geometry_ids"].numpy()
    nrm_geo = ans["primitive_normals"].numpy().astype(np.float64)

    inst = np.full((H, W), -1, np.int8)
    zcam = np.full((H, W), np.inf, np.float32)
    nrm = np.zeros((H, W, 3), np.float32)
    zc_all = t_hit * scale  # 相机系 z（米）

    for k, g in enumerate(ids):
        m = ((gid == g) & np.isfinite(t_hit) & (zc_all > Z_MIN) & (zc_all < Z_MAX)).reshape(H, W)
        if not m.any():
            continue
        ys, xs = np.where(m)
        zc = zc_all.ravel()[np.where(m.ravel())[0]]
        nn = nrm_geo[m.ravel()]
        nn = nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12)
        n_cam = nn @ w2c[:3, :3].T
        closer = zc < zcam[ys, xs]
        inst[ys[closer], xs[closer]] = k
        zcam[ys[closer], xs[closer]] = zc[closer]
        nrm[ys[closer], xs[closer]] = (np.clip(n_cam[closer], -1, 1) + 1) / 2
    return inst, zcam, nrm


def rasterize_instances(verts_list, faces, w2c, K, H, W, device=None):
    """兼容旧调用：返回 (depth, inst)"""
    inst, z, _ = trace(verts_list, faces, w2c, K, H, W)
    return z.astype(np.float64), inst


def rasterize_normals(verts_list, faces, w2c, K, H, W, device=None):
    """兼容旧调用：返回 (H,W,3) 相机系法线图"""
    inst, z, n = trace(verts_list, faces, w2c, K, H, W)
    return n.astype(np.float64)
