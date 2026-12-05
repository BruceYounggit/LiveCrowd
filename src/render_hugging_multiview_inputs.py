#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from raster_utils import trace
from step2e_evaluate_occlusion import AB, OUT, PERSONS, align_person, load_ply, render, rotate_quaternions
from step3_lbs import build_model
from step3g_relative_lbs import posed_verts
from step3_visualize import look_at


def orbit_camera(center, extent, angle_deg, size=512):
    radius = 2.6 * extent
    angle = np.deg2rad(angle_deg)
    eye = center + radius * np.array([np.cos(angle), np.sin(angle), 0.08 * extent])
    w2c = look_at(eye, center)
    focal = 0.80 * size * radius / extent
    K = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], np.float32)
    return w2c, K, radius, eye


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="all")
    parser.add_argument("--output-dir", default=str(OUT / "multiview_refiner_inputs"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    persons = PERSONS if args.person == "all" else (args.person,)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    cams = json.loads((OUT / "gt/cameras.json").read_text())["cams"]
    cam_a = cams["camA"]
    model = build_model("cuda")
    summary = {}
    for person in persons:
        person_dir = output_root / person
        person_dir.mkdir(parents=True, exist_ok=True)
        xyz_cam, quat, scale, opacity, color = load_ply(AB / "runs/visible_dcr_given" / person / "posed.ply")
        xyz, keep, alignment = align_person(model, person, xyz_cam, cam_a)
        xyz = xyz[keep]
        quat, scale, opacity, color = quat[keep], scale[keep], opacity[keep], color[keep]
        quat = rotate_quaternions(quat, alignment["rotation"])
        quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        z = np.load(OUT / f"smplx/{person}.npz")
        verts, faces = posed_verts(model, z, 0)
        center = (verts.min(0) + verts.max(0)) / 2
        extent = float(np.ptp(verts, axis=0).max())
        np.savez_compressed(person_dir / "aligned_gaussians.npz", xyz=xyz, quat=quat, scale=scale,
                            opacity=opacity, color=color, alignment=json.dumps(alignment))
        views = []
        for index in range(16):
            view_dir = person_dir / f"view_{index:02d}"
            view_dir.mkdir(parents=True, exist_ok=True)
            angle = index * 22.5
            w2c, K, radius, eye = orbit_camera(center, extent, angle)
            coarse_path = view_dir / "coarse_rgb.jpg"
            normal_path = view_dir / "smplx_normal.png"
            alpha_path = view_dir / "alpha.png"
            mask_path = view_dir / "mask.png"
            if args.force or not all(p.exists() for p in [coarse_path, normal_path, alpha_path, mask_path]):
                coarse, alpha = render(xyz, quat, scale, opacity, color, w2c, K, (512, 512),
                                       np.full((512, 512, 3), 128, np.uint8))
                _, _, normal = trace([verts], faces, w2c, K, 512, 512)
                mask = normal.max(2) > 0
                cv2.imwrite(str(coarse_path), (coarse[..., ::-1] * 255).astype(np.uint8),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(normal_path), (normal[..., ::-1] * 255).astype(np.uint8))
                cv2.imwrite(str(alpha_path), (alpha * 255).astype(np.uint8))
                cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))
            views.append({"view": index, "angle_deg": angle, "w2c": w2c.tolist(), "K": K.tolist(),
                          "size": [512, 512], "radius": radius, "eye": eye.tolist(),
                          "coarse_rgb": str(coarse_path), "smplx_normal": str(normal_path),
                          "alpha": str(alpha_path), "mask": str(mask_path)})
        payload = {"person": person, "alignment": alignment, "center": center.tolist(),
                   "extent": extent, "views": views}
        (person_dir / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        summary[person] = {"views": len(views), "extent": extent, "alignment": alignment}
        print(person, summary[person], flush=True)
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
