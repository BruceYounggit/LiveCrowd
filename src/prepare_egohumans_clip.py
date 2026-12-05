#!/usr/bin/env python3
"""Prepare an EgoHumans exo clip for the pinhole LiveCrowd pipeline."""
import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

WORK = Path("/mnt/d/yunfei/LiveCrowd")
DEFAULT_SOURCE = Path("/mnt/d/Datasets/EgoHumans/02_legoassemble/001_legoassemble")
DEFAULT_OUT = WORK / "outputs/ego_legoassemble_clip0"


def parse_cameras(path):
    cameras = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id = int(parts[0])
        model = parts[1]
        width, height = int(parts[2]), int(parts[3])
        params = np.asarray(parts[4:], np.float64)
        cameras[camera_id] = dict(model=model, width=width, height=height, params=params)
    return cameras


def parse_images(path):
    records = []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    for index in range(0, len(lines), 2):
        parts = lines[index].split()
        records.append(dict(image_id=int(parts[0]), name=parts[9], camera_id=int(parts[8]),
                            q=np.asarray(parts[1:5], np.float64),
                            t=np.asarray(parts[5:8], np.float64)))
    return records


def pose_matrix(record):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(record["q"][[1, 2, 3, 0]]).as_matrix()
    matrix[:3, 3] = record["t"]
    return matrix


def nearest_record(records, camera_name, source_frame):
    candidates = [record for record in records if record["name"].startswith(camera_name + "/")]
    return min(candidates, key=lambda record: abs(int(Path(record["name"]).stem) - source_frame))


def map_box(box, K, D, K_out, width, height):
    x0, y0, x1, y1 = np.asarray(box[:4], np.float64)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1],
                        [(x0 + x1) / 2, y0], [x1, (y0 + y1) / 2],
                        [(x0 + x1) / 2, y1], [x0, (y0 + y1) / 2]], np.float64)
    mapped = cv2.fisheye.undistortPoints(corners[:, None, :], K, D, P=K_out).reshape(-1, 2)
    low = mapped.min(axis=0)
    high = mapped.max(axis=0)
    pad = 0.03 * (high - low)
    low = np.maximum(low - pad, 0)
    high = np.minimum(high + pad, [width - 1, height - 1])
    return np.concatenate([low, high]).astype(np.float32).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--start", type=int, default=261)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    source = Path(args.source)
    out = Path(args.output)
    for directory in ("gt/camA", "gt/camB", "masks", "smplx", "qc", "annotations"):
        (out / directory).mkdir(parents=True, exist_ok=True)

    colmap = source / "colmap/workplace"
    cameras = parse_cameras(colmap / "cameras.txt")
    records = parse_images(colmap / "images.txt")
    with open(colmap / "colmap_from_aria_transforms.pkl", "rb") as handle:
        from_aria = pickle.load(handle)
    scale = float(np.linalg.norm(from_aria["aria01"][:3, :3], ord=2))
    source_frames = list(range(args.start, args.start + args.frames))
    first_smpl = np.load(source / f"processed_data/smpl/{args.start:05d}.npy",
                         allow_pickle=True).item()
    source_ids = sorted(first_smpl)
    person_ids = [f"person_{index}" for index in range(len(source_ids))]
    (out / "persons.json").write_text(json.dumps({
        "persons": [{"id": person, "source_id": source_id}
                    for person, source_id in zip(person_ids, source_ids)]
    }, indent=2), encoding="utf-8")

    camera_specs = {"camA": ("cam04", 7), "camB": ("cam06", 9)}
    output_cameras = {}
    sam_boxes = {person: {} for person in person_ids}
    for output_name, (camera_name, camera_id) in camera_specs.items():
        camera = cameras[camera_id]
        if camera["model"] != "OPENCV_FISHEYE":
            raise ValueError(f"{camera_name} is {camera['model']}, expected OPENCV_FISHEYE")
        params = camera["params"]
        K = np.array([[params[0], 0, params[2]], [0, params[1], params[3]], [0, 0, 1]], np.float64)
        D = params[4:8].reshape(4, 1)
        sx, sy = args.width / camera["width"], args.height / camera["height"]
        K_out = K * np.array([[sx, 1, sx], [1, sy, sy], [1, 1, 1]], np.float64)
        record = nearest_record(records, camera_name, args.start + args.frames // 2)
        w2c = pose_matrix(record) @ from_aria["aria01"]
        w2c[:3, :] /= scale
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), K_out, (args.width, args.height), cv2.CV_32FC1)
        bbox_path = source / f"processed_data/bboxes/{camera_name}/rgb/{args.start:05d}.npy"
        bbox_records = np.load(bbox_path, allow_pickle=True)
        for item in bbox_records:
            source_id = str(item["human_name"])
            person = person_ids[source_ids.index(source_id)]
            sam_boxes[person][output_name] = map_box(item["bbox"], K, D, K_out,
                                                     args.width, args.height)
        for output_index, source_frame in enumerate(source_frames):
            image = cv2.imread(str(source / f"exo/{camera_name}/images/{source_frame:05d}.jpg"))
            if image is None:
                raise FileNotFoundError(source / f"exo/{camera_name}/images/{source_frame:05d}.jpg")
            rectified = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cv2.imwrite(str(out / f"gt/{output_name}/{output_index:05d}.png"), rectified)
            if output_index == 0:
                cv2.imwrite(str(out / f"qc/{output_name}_undistorted_00000.jpg"), rectified,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
        output_cameras[output_name] = dict(
            source_cam=camera_name, colmap_camera_id=camera_id,
            calibration_source_frame=int(Path(record["name"]).stem),
            frame_index=list(range(args.frames)), source_frame=source_frames,
            K_out=K_out.tolist(), w2c=w2c.tolist(), K_fisheye=K.tolist(),
            dist=D.reshape(-1).tolist(), fish_size=[camera["width"], camera["height"]],
            crop=[0, 0, camera["width"], camera["height"]],
            out_size=[args.width, args.height], camera_model="OPENCV_FISHEYE")

    cameras_payload = dict(scene="EgoHumans/02_legoassemble/001_legoassemble",
                           window=dict(start=args.start, frames=args.frames, stride=1),
                           world_frame="aria01_COLMAP_metric", persons=person_ids,
                           cams=output_cameras)
    (out / "gt/cameras.json").write_text(json.dumps(cameras_payload, indent=2), encoding="utf-8")
    (out / "masks/sam_boxes.json").write_text(json.dumps(sam_boxes, indent=2), encoding="utf-8")
    (out / "annotations/source_bboxes_camA.json").write_text(json.dumps(
        {person: sam_boxes[person]["camA"] for person in person_ids}, indent=2), encoding="utf-8")
    (out / "annotations/source_bboxes_camB.json").write_text(json.dumps(
        {person: sam_boxes[person]["camB"] for person in person_ids}, indent=2), encoding="utf-8")

    axis_a = output_cameras["camA"]["w2c"][2][:3]
    axis_b = output_cameras["camB"]["w2c"][2][:3]
    angle = float(np.degrees(np.arccos(np.clip(np.dot(axis_a, axis_b) /
                                               np.linalg.norm(axis_a) / np.linalg.norm(axis_b), -1, 1))))
    manifest = dict(source=str(source), output=str(out), source_frames=source_frames,
                    persons=person_ids, source_ids=source_ids, colmap_scale=scale,
                    calibration_policy="nearest_to_clip_midpoint", optical_axis_angle_deg=angle,
                    camera_models={name: "OPENCV_FISHEYE" for name in camera_specs},
                    rectified_size=[args.width, args.height])
    (out / "scene_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    config = dict(
        scene="EgoHumans/02_legoassemble/001_legoassemble",
        window=dict(t0=args.start, stride=1, T=args.frames),
        cams=dict(A="cam04", B="cam06"), out_res=[args.width, args.height],
        render_res=[args.width, args.height],
        background=dict(mode="strict", bg_mode="strict", camA="single_image_inpaint",
                        camB="neutral_gray", camC="ground_neutral",
                        camA_path=str(out / "runs/run_bg_strict/camA_i0_inpaint.png"),
                        camB_color=[128, 128, 128], oracle_debug=False),
        models=dict(sd_inpaint="/root/.cache/huggingface/hub/models--runwayml--stable-diffusion-inpainting/snapshots/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"),
        lhmpp=dict(occlusion_asset_set="final"),
    )
    config_path = WORK / "configs/egohumans_legoassemble.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
