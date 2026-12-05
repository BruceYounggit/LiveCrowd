#!/usr/bin/env python3
"""Build grounded, relative-LBS assets from validated occlusion adaptations."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from step2e_evaluate_occlusion import AB, OUT
from step3_lbs import bone_transforms, build_model
from step3g_relative_lbs import posed_verts
from pipeline_utils import discover_persons, get_out_root

OUT = get_out_root()
PERSONS = discover_persons(OUT)


def ground_height(model, poses):
    envelopes = []
    for person in PERSONS:
        z = poses[person]
        for frame in range(len(z["transl"])):
            verts, _ = posed_verts(model, z, frame)
            envelopes.append(float(np.percentile(verts[:, 2], 0.5)))
    return float(np.percentile(envelopes, 25))


def bind_weights(xyz, verts, lbs_weights):
    distances, indices = cKDTree(verts).query(xyz, k=4)
    inverse = 1.0 / (distances + 1e-4)
    inverse[distances > 0.05] *= 0.05
    blend = inverse / inverse.sum(1, keepdims=True)
    weights = (lbs_weights[indices] * blend[..., None]).sum(1)
    weights /= weights.sum(1, keepdims=True) + 1e-12
    top = np.argpartition(-weights, 3, axis=1)[:, :4]
    values = np.take_along_axis(weights, top, axis=1)
    values /= values.sum(1, keepdims=True) + 1e-12
    return top.astype(np.int32), values.astype(np.float64), distances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapted-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    model = build_model("cuda")
    poses = {person: np.load(OUT / f"smplx/{person}.npz") for person in PERSONS}
    ground_z = ground_height(model, poses)
    adapted_dir = Path(args.adapted_dir) if args.adapted_dir else AB / "adapted/visible_dcr_given"
    if args.output_dir:
        dst_dir = Path(args.output_dir)
    elif adapted_dir.name == "adapted_multiview":
        dst_dir = AB / "final_multiview"
    else:
        dst_dir = AB / "final"
    dst_dir.mkdir(parents=True, exist_ok=True)
    lbs_weights = model.lbs_weights.detach().cpu().numpy()
    summary = dict(ground_z=ground_z, persons={})
    for person in PERSONS:
        z = poses[person]
        adapted = np.load(adapted_dir / f"{person}.npz")
        xyz = adapted["xyz"].astype(np.float64)
        verts, _ = posed_verts(model, z, 0)
        foot_vertices = verts[verts[:, 2] < ground_z + 0.16]
        if len(foot_vertices):
            foot_distance, _ = cKDTree(foot_vertices).query(xyz)
            foot_points = xyz[foot_distance < 0.12, 2]
        else:
            foot_points = np.empty(0)
        if len(foot_points):
            contact_z = float(np.percentile(foot_points, 2))
            ground_offset = float(np.clip(ground_z - contact_z, -0.03, 0.03))
            contact_source = "smplx_foot_neighborhood"
        else:
            contact_z = float(np.percentile(xyz[:, 2], 2))
            ground_offset = 0.0
            contact_source = "no_foot_contact_preserve_pose"
        xyz[:, 2] += ground_offset
        indices, weights, distances = bind_weights(xyz, verts, lbs_weights)
        a0 = bone_transforms(model, z["betas"][0], z["global_orient"][0],
                             z["body_pose"][0], z["left_hand_pose"][0],
                             z["right_hand_pose"][0])
        adaptation = json.loads(str(adapted["info"]))
        info = dict(person=person, source=f"{adapted_dir.name}:{adaptation.get('train_view', 'unknown')}:s{adaptation['steps']:03d}",
                    ground_z=ground_z, ground_offset=ground_offset,
                    contact_z=contact_z, contact_source=contact_source, n=int(len(xyz)),
                    median_vertex_cm=float(np.median(distances[:, 0]) * 100))
        output = dst_dir / f"{person}_rel.npz"
        np.savez_compressed(
            output, p0=xyz.astype(np.float32), quat0=adapted["quat"].astype(np.float32),
            scale=adapted["scale"].astype(np.float32),
            opacity=adapted["opacity"].astype(np.float32),
            color=adapted["color"].astype(np.float32), idx=indices, w=weights,
            A0=a0.astype(np.float32), trans0=np.asarray(z["transl"][0], np.float32),
            ground_z=np.float32(ground_z), ground_offset=np.float32(ground_offset),
            info=json.dumps(info))
        summary["persons"][person] = info
        print(person, info, flush=True)
    json.dump(summary, open(dst_dir / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
