#!/usr/bin/env python3
"""Measure frame-zero projected-body visibility in both EgoHumans views."""
import json
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch

from pipeline_utils import discover_persons, get_out_root, palette_bgr
from raster_utils import trace

WORK = Path("/mnt/d/yunfei/LiveCrowd")


def main():
    out = get_out_root()
    persons = discover_persons(out)
    cams = json.loads((out / "gt/cameras.json").read_text())["cams"]
    model = smplx.create(str(WORK / "data/body_models"), model_type="smplx", gender="neutral",
                         use_pca=False, flat_hand_mean=True, batch_size=1).cuda()
    faces = model.faces.astype(np.int64)
    vertices = {}
    for person in persons:
        z = np.load(out / f"smplx/{person}.npz")
        tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device="cuda")[None]
        output = model(
            betas=tensor(z["betas"][0]),
            global_orient=tensor(z["global_orient"][0]).unsqueeze(1),
            body_pose=tensor(z["body_pose"][0]).unsqueeze(1),
            transl=tensor(z["transl"][0]),
            left_hand_pose=tensor(z["left_hand_pose"][0]),
            right_hand_pose=tensor(z["right_hand_pose"][0]))
        vertices[person] = output.vertices[0].detach().cpu().numpy()

    results = {person: {} for person in persons}
    for view in ("camA", "camB"):
        camera = cams[view]
        K = np.asarray(camera["K_out"], np.float64)
        w2c = np.asarray(camera["w2c"], np.float64)
        height, width = int(camera["out_size"][1]), int(camera["out_size"][0])
        inst, _, _ = trace([vertices[person] for person in persons], faces, w2c, K, height, width)
        image = cv2.imread(str(out / f"gt/{view}/00000.png"))
        overlay = image.copy()
        for index, person in enumerate(persons):
            _, depth, _ = trace([vertices[person]], faces, w2c, K, height, width)
            projected = np.isfinite(depth)
            visible = inst == index
            occluded = projected & ~visible
            projected_area = int(projected.sum())
            visible_area = int(visible.sum())
            results[person][view] = {
                "projected_area": projected_area,
                "visible_area": visible_area,
                "occluded_area": int(occluded.sum()),
                "visible_fraction": float(visible_area / max(projected_area, 1)),
                "occlusion_ratio": float(occluded.sum() / max(projected_area, 1)),
            }
            color = palette_bgr(len(persons))[index]
            overlay[occluded] = (0.35 * overlay[occluded] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
            overlay[visible] = (0.35 * overlay[visible] + 0.65 * np.array(color)).astype(np.uint8)
            cv2.putText(overlay, f"{person} visible={visible_area / max(projected_area, 1):.3f}",
                        (8, 24 + index * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"qc/frame0_occlusion_{view}.jpg"), overlay,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

    for person in persons:
        projected = sum(results[person][view]["projected_area"] for view in ("camA", "camB"))
        visible = sum(results[person][view]["visible_area"] for view in ("camA", "camB"))
        results[person]["dual_view"] = {
            "projected_area": projected,
            "visible_area": visible,
            "visible_fraction": float(visible / max(projected, 1)),
            "occlusion_ratio": float((projected - visible) / max(projected, 1)),
        }
    most_occluded = max(persons, key=lambda person: results[person]["dual_view"]["occlusion_ratio"])
    payload = {
        "source_frame": 261,
        "views": ["camA", "camB"],
        "definition": "visible projected SMPL-X pixels / all projected SMPL-X pixels; dual view pools both images",
        "persons": results,
        "most_occluded_person": most_occluded,
    }
    (out / "qc/frame0_occlusion.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
