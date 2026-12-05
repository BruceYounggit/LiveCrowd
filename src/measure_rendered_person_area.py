#!/usr/bin/env python3
"""Measure isolated rendered person_1 alpha against cached RGB SAM2 masks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch
from gsplat import rasterization

from pipeline_utils import get_out_root
from step3_lbs import bone_transforms, deform_relative
from step3_render import load_person_gaussians

WORK = Path("/mnt/d/yunfei/LiveCrowd")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = get_out_root()
    cam = json.loads((out / "gt/cameras.json").read_text())["cams"]["camA"]
    z = np.load(out / "smplx/person_1.npz")
    model = smplx.create(WORK / "data/body_models", model_type="smplx", gender="neutral",
                         use_pca=False, flat_hand_mean=True).to("cuda")
    result = {}
    for name, asset_set in [("coarse_4dgs", "final"),
                            ("old_backdistilled_v2", "final_multiview_v2_frozen"),
                            ("patched_backdistilled_v2", "final_multiview_v2_patched")]:
        g = load_person_gaussians("person_1", z["betas"][0], asset_set=asset_set)
        result[name] = {}
        for frame in (0, 40, 80):
            transforms = bone_transforms(model, z["betas"][frame], z["global_orient"][frame],
                                         z["body_pose"][frame], z["left_hand_pose"][frame],
                                         z["right_hand_pose"][frame])
            xyz, quat = deform_relative(g["p0"], g["quat0"], transforms, g["A0"], g["idx"],
                                        g["w"], g["trans0"], z["transl"][frame])
            tensors = [torch.from_numpy(np.asarray(value, np.float32)).cuda()
                       for value in (xyz, quat, g["scales"], g["opac"], g["colors"])]
            w2c = torch.from_numpy(np.asarray(cam["w2c"], np.float32))[None].cuda()
            K = torch.from_numpy(np.asarray(cam["K_out"], np.float32))[None].cuda()
            with torch.no_grad():
                _, alpha, _ = rasterization(
                    tensors[0], tensors[1] / tensors[1].norm(dim=1, keepdim=True),
                    tensors[2], tensors[3], tensors[4], w2c, K,
                    int(cam["out_size"][0]), int(cam["out_size"][1]),
                    near_plane=0.05, far_plane=30.0, sh_degree=None, render_mode="RGB")
            pred = alpha[0, ..., 0].cpu().numpy() > 0.5
            sam = cv2.imread(str(out / f"qc/camA_p1_sam_masks/{frame:05d}.png"),
                             cv2.IMREAD_GRAYSCALE) > 0
            result[name][f"f{frame:03d}"] = dict(
                sam2_area=int(sam.sum()), rendered_area=int(pred.sum()),
                area_deviation=float(pred.sum() / sam.sum() - 1),
                iou=float((pred & sam).sum() / max((pred | sam).sum(), 1)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
