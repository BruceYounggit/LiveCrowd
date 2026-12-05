#!/usr/bin/env python3
"""Evaluate isolated LHM++ occlusion variants before pipeline integration."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import lpips
from gsplat import rasterization
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.metrics import structural_similarity

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from step3_lbs import build_model
from step3g_relative_lbs import posed_verts
from pipeline_utils import discover_persons, get_out_root, load_instance_masks

OUT = get_out_root()
AB = OUT / "occlusion_ab"
PERSONS = tuple(discover_persons(OUT))
SH_C0 = 0.28209479177387814


def load_ply(path):
    el = PlyData.read(str(path))["vertex"]
    xyz = np.stack([np.asarray(el[k]) for k in ("x", "y", "z")], 1)
    scale = np.exp(np.stack([np.asarray(el[f"scale_{i}"]) for i in range(3)], 1))
    opacity = 1 / (1 + np.exp(-np.asarray(el["opacity"], np.float32)))
    quat = np.stack([np.asarray(el[f"rot_{i}"]) for i in range(4)], 1)
    dc = np.stack([np.asarray(el[f"f_dc_{i}"]) for i in range(3)], 1)
    return xyz.astype(np.float32), quat.astype(np.float32), scale.astype(np.float32), opacity.astype(np.float32), (0.5 + SH_C0 * dc).astype(np.float32)


def rotate_quaternions(quat, rotation):
    quat = np.asarray(quat, np.float64)
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    source = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    rotated = Rotation.from_matrix(np.asarray(rotation, np.float64)) * source
    return rotated.as_quat()[:, [3, 0, 1, 2]].astype(np.float32)


def align_person(model, person, xyz_cam, cam_a):
    z = np.load(OUT / f"smplx/{person}.npz")
    verts, faces = posed_verts(model, z, 0)
    w2c = np.asarray(cam_a["w2c"], np.float64)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
    mesh.compute_vertex_normals()
    o3d.utility.random.seed(0)
    target = mesh.sample_points_uniformly(number_of_points=30000)
    source = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_cam.astype(np.float64)))
    source.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=30))
    transform = np.eye(4)
    transform[:3, :3] = w2c[:3, :3].T
    transform[:3, 3] = -w2c[:3, :3].T @ w2c[:3, 3]
    for threshold in (0.3, 0.15, 0.08, 0.04):
        result = o3d.pipelines.registration.registration_icp(
            source, target, threshold, transform,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
        transform = result.transformation
    p0 = xyz_cam.astype(np.float64) @ transform[:3, :3].T + transform[:3, 3]
    distances = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p0)).compute_point_cloud_distance(target))
    vd, _ = cKDTree(verts).query(p0, k=1)
    return p0.astype(np.float32), vd < 0.15, dict(
        icp_median_cm=float(np.median(distances) * 100), icp_p90_cm=float(np.percentile(distances, 90) * 100),
        rotation=transform[:3, :3].tolist(), translation=transform[:3, 3].tolist())


def render(xyz, quat, scale, opacity, color, w2c, K, size, bg):
    tensors = [torch.from_numpy(x).cuda() for x in (xyz, quat, scale, opacity, color)]
    w2c_t = torch.from_numpy(w2c.astype(np.float32))[None].cuda()
    K_t = torch.from_numpy(K.astype(np.float32))[None].cuda()
    W, H = int(size[0]), int(size[1])
    with torch.no_grad():
        rgb, alpha, _ = rasterization(tensors[0], tensors[1] / tensors[1].norm(dim=1, keepdim=True),
                                      tensors[2], tensors[3], tensors[4], w2c_t, K_t, W, H,
                                      near_plane=0.05, far_plane=30.0, sh_degree=None, render_mode="RGB")
    rgb = rgb[0].clamp(0, 1).cpu().numpy()
    alpha = alpha[0, ..., 0].cpu().numpy()
    comp = np.clip(rgb * alpha[..., None] + bg.astype(np.float32) / 255.0 * (1 - alpha[..., None]), 0, 1)
    return comp, alpha


def bbox_crop(img, mask, pad=12):
    ys, xs = np.where(mask)
    h, w = mask.shape
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    return img[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def metrics(pred, gt, mask, alpha, lpips_fn):
    pred = pred.astype(np.float32)
    gt = gt.astype(np.float32) / 255.0
    mse = float(np.mean((pred[mask] - gt[mask]) ** 2))
    psnr = float(10 * np.log10(1 / max(mse, 1e-10)))
    pc, mc = bbox_crop(pred, mask)
    gc, _ = bbox_crop(gt, mask)
    ssim = float(structural_similarity(pc, gc, channel_axis=2, data_range=1.0))
    a = torch.from_numpy(pc).permute(2, 0, 1)[None] * 2 - 1
    b = torch.from_numpy(gc).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad():
        lp = float(lpips_fn(a.cuda(), b.cuda()).item())
    sil = alpha > 0.5
    inter = np.sum(sil & mask)
    union = np.sum(sil | mask)
    return dict(psnr=psnr, ssim=ssim, lpips=lp,
                alpha_coverage=float(alpha[mask].mean()), silhouette_iou=float(inter / max(union, 1)),
                mae=float(np.abs(pred[mask] - gt[mask]).mean()))


def main():
    cams = json.load(open(OUT / "gt/cameras.json"))["cams"]
    geom = np.load(OUT / "masks/geom.npz")
    device = "cuda"
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    model = build_model("cuda")
    aligned_cache = {}
    methods = [("existing", None, None, False), ("baseline_pred", "baseline", "pred", False),
               ("visible_dcr_pred", "visible_dcr", "pred", False), ("visible_dcr_given", "visible_dcr", "given", False),
               ("visible_dcr_adapt_pred", "visible_dcr", "pred", True),
               ("visible_dcr_adapt_given", "visible_dcr", "given", True),
               ("visible_dcr_grounded", None, None, "final"),
               ("visible_dcr_adapt_s50", "visible_dcr", "given", "s050"),
               ("visible_dcr_adapt_s100", "visible_dcr", "given", "s100"),
               ("visible_dcr_adapt_s200", "visible_dcr", "given", "s200"),
               ("visible_square_pred", "visible_square", "pred", False), ("visible_square_given", "visible_square", "given", False)]
    rows, tiles = [], {}
    eval_dir = AB / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for person in PERSONS:
        src_mask = cv2.imread(str(OUT / f"masks/{person}.png"), cv2.IMREAD_GRAYSCALE) > 0
        cross_mask = load_instance_masks(OUT / "coarse_renders/camB/instance/00000.png", PERSONS)[person]
        for view in ("camA", "camB"):
            gt_bgr = cv2.imread(str(OUT / f"gt/{view}/00000.png"))
            gt = gt_bgr[:, :, ::-1]
            bg = cv2.imread(str(OUT / f"assets_3dgs/bg_{view}.png"))[:, :, ::-1]
            mask = src_mask if view == "camA" else cross_mask
            tiles[(person, view, "GT")] = gt_bgr
            for name, variant, shape, adapted in methods:
                if adapted:
                    if adapted == "final":
                        adapted_path = AB / "final" / f"{person}_rel.npz"
                    elif adapted is True:
                        adapted_path = AB / "adapted" / f"{variant}_{shape}" / f"{person}.npz"
                    else:
                        adapted_path = AB / "adapted_steps" / f"{variant}_{shape}" / f"{person}_{adapted}.npz"
                    if not adapted_path.exists():
                        continue
                    data = np.load(adapted_path)
                    if adapted == "final":
                        xyz, quat, scale = data["p0"], data["quat0"], data["scale"]
                        opacity, color = data["opacity"], data["color"]
                    else:
                        xyz, quat, scale = data["xyz"], data["quat"], data["scale"]
                        opacity, color = data["opacity"], data["color"]
                    keep = np.ones(len(xyz), dtype=bool)
                    icp_stats = json.loads(str(data["info"])).get("alignment", {})
                else:
                    if variant is None:
                        ply = OUT / f"assets_3dgs/{person}_posed.ply"
                    else:
                        ply = AB / f"runs/{variant}_{shape}/{person}/posed.ply"
                    if not ply.exists():
                        continue
                    xyz, quat, scale, opacity, color = load_ply(ply)
                    key = (person, name)
                    if key not in aligned_cache:
                        aligned_cache[key] = align_person(model, person, xyz, cams["camA"])
                    xyz, keep, icp_stats = aligned_cache[key]
                quat, scale, opacity, color = quat[keep], scale[keep], opacity[keep], color[keep]
                cam = cams[view]
                w2c, K, size = np.asarray(cam["w2c"], np.float32), np.asarray(cam["K_out"], np.float32), cam["out_size"]
                pred, alpha = render(xyz, quat, scale, opacity, color, w2c, K, size, bg)
                result = metrics(pred, gt, mask, alpha, lpips_fn)
                row = dict(person=person, view=view, method=name, **icp_stats, **result)
                rows.append(row)
                print(person, view, name, {k: round(v, 4) for k, v in result.items()}, flush=True)
                image = (pred[:, :, ::-1] * 255).astype(np.uint8)
                cv2.imwrite(str(eval_dir / f"{person}_{view}_{name}.png"), image)
                tiles[(person, view, name)] = image
    json.dump(rows, open(eval_dir / "metrics.json", "w"), indent=1)
    for person in PERSONS:
        for view in ("camA", "camB"):
            names = ["GT"] + [method[0] for method in methods if (person, view, method[0]) in tiles]
            tile_w, tile_h, label_h = 416, 240, 28
            panel = np.full((tile_h + label_h, tile_w * len(names), 3), 255, np.uint8)
            for col, name in enumerate(names):
                im = tiles[(person, view, name)]
                im = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                panel[label_h:, col * tile_w:(col + 1) * tile_w] = im
                cv2.putText(panel, name, (col * tile_w + 6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.imwrite(str(eval_dir / f"panel_{person}_{view}.jpg"), panel)


if __name__ == "__main__":
    main()
