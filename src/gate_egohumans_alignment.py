#!/usr/bin/env python3
"""Frame-0 dual-view SMPL-to-SMPL-X silhouette gate for EgoHumans."""
import argparse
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/mnt/d/Datasets/EgoHumans/02_legoassemble/001_legoassemble")
    parser.add_argument("--output", default=str(WORK / "outputs/ego_legoassemble_clip0"))
    parser.add_argument("--source-frame", type=int, default=261)
    parser.add_argument("--min-iou", type=float, default=0.85)
    args = parser.parse_args()
    source = Path(args.source)
    out = Path(args.output)
    persons = discover_persons(out)
    manifest = json.loads((out / "persons.json").read_text())["persons"]
    source_ids = {item["id"]: item["source_id"] for item in manifest}
    cams = json.loads((out / "gt/cameras.json").read_text())["cams"]
    smpl = smplx.create(str(WORK / "data/body_models"), model_type="smpl",
                        gender="neutral", batch_size=1).cuda()
    smplx_model = smplx.create(str(WORK / "data/body_models"), model_type="smplx",
                               gender="neutral", use_pca=False,
                               flat_hand_mean=True, batch_size=1).cuda()
    source_data = np.load(source / f"processed_data/smpl/{args.source_frame:05d}.npy",
                          allow_pickle=True).item()
    results = {person: {} for person in persons}
    for view in ("camA", "camB"):
        camera = cams[view]
        K = np.asarray(camera["K_out"], np.float64)
        w2c = np.asarray(camera["w2c"], np.float64)
        height, width = camera["out_size"][1], camera["out_size"][0]
        image = cv2.imread(str(out / f"gt/{view}/00000.png"))
        overlay = image.copy()
        for index, person in enumerate(persons):
            z = np.load(out / f"smplx/{person}.npz")
            tensor = lambda value: torch.tensor(np.asarray(value, np.float32)[None], device="cuda")
            output = smplx_model(
                betas=tensor(z["betas"][0]),
                global_orient=tensor(z["global_orient"][0]).unsqueeze(1),
                body_pose=tensor(z["body_pose"][0]).unsqueeze(1),
                transl=tensor(z["transl"][0]),
                left_hand_pose=tensor(z["left_hand_pose"][0]),
                right_hand_pose=tensor(z["right_hand_pose"][0]))
            verts_sx = output.vertices[0].detach().cpu().numpy()
            verts_smpl = np.asarray(source_data[source_ids[person]]["vertices"], np.float64)
            inst_smpl, _, _ = trace([verts_smpl], smpl.faces.astype(np.int64), w2c, K, height, width)
            inst_sx, _, _ = trace([verts_sx], smplx_model.faces.astype(np.int64), w2c, K, height, width)
            mask_smpl, mask_sx = inst_smpl >= 0, inst_sx >= 0
            intersection = int((mask_smpl & mask_sx).sum())
            union = int((mask_smpl | mask_sx).sum())
            iou = intersection / max(union, 1)
            results[person][view] = dict(iou=iou, intersection=intersection, union=union,
                                         smpl_area=int(mask_smpl.sum()), smplx_area=int(mask_sx.sum()))
            color = palette_bgr(len(persons))[index]
            overlay[mask_smpl] = (0.45 * overlay[mask_smpl] + 0.55 * np.asarray(color)).astype(np.uint8)
            contour_smpl, _ = cv2.findContours(mask_smpl.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour_sx, _ = cv2.findContours(mask_sx.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contour_smpl, -1, color, 2)
            cv2.drawContours(overlay, contour_sx, -1, (255, 255, 255), 1)
            cv2.putText(overlay, f"{person} IoU {iou:.3f}", (8, 24 + index * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"qc/alignment_gate_{view}.jpg"), overlay,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    all_ious = [results[person][view]["iou"] for person in persons for view in ("camA", "camB")]
    payload = dict(source_frame=args.source_frame, persons=persons, results=results,
                   mean_iou=float(np.mean(all_ious)), min_iou=float(np.min(all_ious)),
                   threshold=args.min_iou,
                   passed=bool(np.min(all_ious) >= args.min_iou))
    (out / "qc/alignment_gate.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
