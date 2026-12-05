import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from prepare_egohumans_clip import map_box, nearest_record, parse_cameras, parse_images, pose_matrix


def parse_camera_specs(value):
    specs = {}
    for item in value.split(","):
        tag, camera = item.split("=", 1)
        if tag in specs:
            raise ValueError(f"duplicate camera tag: {tag}")
        specs[tag] = camera
    if "camA" not in specs or len(specs) < 3:
        raise ValueError("camera specs must include camA and at least two target cameras")
    return specs


def normalize_bbox_records(path):
    records = np.load(path, allow_pickle=True)
    if isinstance(records, np.ndarray) and records.shape == ():
        records = records.item()
    if isinstance(records, dict):
        iterable = [{"human_name": key, "bbox": value} for key, value in records.items()]
    else:
        iterable = list(records)
    result = {}
    for item in iterable:
        if not isinstance(item, dict):
            continue
        name = item.get("human_name", item.get("name"))
        box = item.get("bbox", item.get("box"))
        if name is None or box is None:
            continue
        if isinstance(name, bytes):
            name = name.decode()
        if isinstance(box, dict):
            box = box.get("bbox", box.get("box"))
        result[str(name)] = np.asarray(box, np.float64)
    return result


def projected_box(vertices, w2c, K, width, height):
    xyz = (w2c[:3, :3] @ vertices.T).T + w2c[:3, 3]
    z = xyz[:, 2]
    valid = z > 0.05
    u = K[0, 0] * xyz[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
    v = K[1, 1] * xyz[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not valid.any():
        raise ValueError("person has no valid projected vertices")
    return np.array([u[valid].min(), v[valid].min(), u[valid].max(), v[valid].max()])


def auto_camera_specs(records, primary, cameras, smpl, scale):
    axes, visibility, max_depth = {}, {}, {}
    for record in records:
        camera = record["name"].split("/")[0]
        if not camera.startswith("cam") or camera in axes:
            continue
        w2c = pose_matrix(record) @ primary
        w2c[:3, :] /= scale
        axis = w2c[2, :3]
        axes[camera] = axis / np.linalg.norm(axis)
        camera_record = cameras[record["camera_id"]]
        params = camera_record["params"]
        K = np.array([[params[0], 0, params[2]], [0, params[1], params[3]], [0, 0, 1]])
        visible, depths = [], []
        for person in smpl.values():
            vertices = np.asarray(person["vertices"], np.float64)
            xyz = (w2c[:3, :3] @ vertices.T).T + w2c[:3, 3]
            z = xyz[:, 2]
            u = K[0, 0] * xyz[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
            v = K[1, 1] * xyz[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
            valid = ((z > 0.05) & (u >= 0) & (u < camera_record["width"])
                     & (v >= 0) & (v < camera_record["height"]))
            visible.append(int(valid.sum()))
            depths.append(float(z[valid].mean()) if valid.any() else float("inf"))
        visibility[camera] = visible
        max_depth[camera] = max(depths)
    best = None
    for source_camera, source_axis in axes.items():
        if not all(count > 0 for count in visibility[source_camera]) or max_depth[source_camera] > 18.0:
            continue
        candidates = []
        for target, target_axis in axes.items():
            if (target == source_camera or not all(count > 0 for count in visibility[target])
                    or max_depth[target] > 30.0):
                continue
            angle = float(np.degrees(np.arccos(np.clip(np.dot(source_axis, target_axis), -1, 1))))
            if 45.0 <= angle <= 135.0:
                candidates.append((abs(angle - 90.0), angle, target))
        if len(candidates) < 3:
            continue
        candidates.sort()
        score = (-len(candidates), max_depth[source_camera], sum(item[0] for item in candidates[:3]))
        if best is None or score < best[0]:
            best = (score, source_camera, candidates[:3])
    if best is None:
        raise ValueError("no source camera has three visible 45-135 degree targets")
    _, source_camera, targets = best
    return {"camA": source_camera, **{f"cam{chr(ord('A') + index)}": item[2]
                                      for index, item in enumerate(targets, 1)}}


def load_bboxes(source, camera, frame, source_ids, smpl, w2c, K, width, height):
    candidates = [
        source / f"processed_data/bboxes/{camera}/rgb/{frame:05d}.npy",
        source / f"processed_data/bboxes/{camera}/{frame:05d}.npy",
        source / f"processed_data/bbox/{camera}/{frame:05d}.npy",
    ]
    records = {}
    for path in candidates:
        if path.exists():
            records = normalize_bbox_records(path)
            break
    result = {}
    used_dataset_boxes = True
    for source_id in source_ids:
        if source_id in records:
            result[source_id] = records[source_id]
        else:
            used_dataset_boxes = False
            result[source_id] = projected_box(
                np.asarray(smpl[source_id]["vertices"], np.float64), w2c, K, width, height)
    return result, used_dataset_boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--cameras", default=None,
                        help="explicit tag=camera mapping; auto-select when omitted")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    started = time.time()
    source = args.source.resolve()
    if not source.is_relative_to(Path("/mnt/d/Datasets")):
        raise ValueError("dynamic clips must come from the trusted local /mnt/d/Datasets tree")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()) and not args.force:
        raise FileExistsError(f"output is non-empty: {out}")
    if args.cameras:
        camera_specs = parse_camera_specs(args.cameras)
    else:
        camera_specs = None
    for directory in ("gt", "masks", "smplx", "qc", "annotations"):
        (out / directory).mkdir(parents=True, exist_ok=True)

    colmap = source / "colmap/workplace"
    cameras = parse_cameras(colmap / "cameras.txt")
    records = parse_images(colmap / "images.txt")
    transform_path = colmap / "colmap_from_aria_transforms.pkl"
    scale_path = colmap / "scale.npy"
    if scale_path.exists():
        primary = np.linalg.inv(np.load(scale_path, allow_pickle=False))
        scale = float(np.linalg.norm(primary[:3, :3], ord=2))
        world_frame = "colmap_metric"
        calibration_policy = "dataset_scale_npy_inverse"
    elif transform_path.exists():
        with open(transform_path, "rb") as handle:
            from_aria = pickle.load(handle)
        primary = from_aria["aria01"]
        scale = float(np.linalg.norm(primary[:3, :3], ord=2))
        world_frame = "aria01_COLMAP_metric"
        calibration_policy = "colmap_from_aria_transforms"
    else:
        primary = np.eye(4)
        scale = 1.0
        world_frame = "colmap_metric"
        calibration_policy = "direct_colmap_no_aria_transform"
    source_frames = list(range(args.start, args.start + args.frames * args.stride, args.stride))
    first_smpl = np.load(source / f"processed_data/smpl/{source_frames[0]:05d}.npy",
                         allow_pickle=True).item()
    source_ids = sorted(first_smpl)
    person_ids = [f"person_{index}" for index in range(len(source_ids))]
    if camera_specs is None:
        camera_specs = auto_camera_specs(records, primary, cameras, first_smpl, scale)
    (out / "persons.json").write_text(json.dumps({
        "persons": [{"id": person, "source_id": source_id}
                    for person, source_id in zip(person_ids, source_ids)]
    }, indent=2), encoding="utf-8")

    output_cameras = {}
    sam_boxes = {person: {} for person in person_ids}
    bbox_sources = {}
    for tag, camera_name in camera_specs.items():
        (out / "gt" / tag).mkdir(parents=True, exist_ok=True)
        matching = [record for record in records if record["name"].startswith(camera_name + "/")]
        if not matching:
            raise KeyError(f"camera {camera_name} not found in COLMAP images.txt")
        camera_id = matching[0]["camera_id"]
        camera = cameras[camera_id]
        if camera["model"] != "OPENCV_FISHEYE":
            raise ValueError(f"{camera_name} is {camera['model']}, expected OPENCV_FISHEYE")
        params = camera["params"]
        K = np.array([[params[0], 0, params[2]], [0, params[1], params[3]], [0, 0, 1]], np.float64)
        D = params[4:8].reshape(4, 1)
        sx, sy = args.width / camera["width"], args.height / camera["height"]
        K_out = K * np.array([[sx, 1, sx], [1, sy, sy], [1, 1, 1]], np.float64)
        record = nearest_record(records, camera_name, source_frames[len(source_frames) // 2])
        w2c = pose_matrix(record) @ primary
        w2c[:3, :] /= scale
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), K_out, (args.width, args.height), cv2.CV_32FC1)
        smpl = np.load(source / f"processed_data/smpl/{source_frames[0]:05d}.npy",
                       allow_pickle=True).item()
        boxes, used_dataset_boxes = load_bboxes(
            source, camera_name, source_frames[0], source_ids, smpl,
            w2c, K_out, args.width, args.height)
        bbox_sources[tag] = "dataset_bbox" if used_dataset_boxes else "smpl_projection"
        for source_id, person in zip(source_ids, person_ids):
            mapped_box = map_box(
                boxes[source_id], K, D, K_out, args.width, args.height)
            box_area = max(0.0, mapped_box[2] - mapped_box[0]) * max(0.0, mapped_box[3] - mapped_box[1])
            if box_area <= 0 or box_area >= 0.98 * args.width * args.height:
                mapped_box = map_box(
                    projected_box(np.asarray(smpl[source_id]["vertices"], np.float64),
                                  w2c, K_out, args.width, args.height),
                    K, D, K_out, args.width, args.height)
                used_dataset_boxes = False
                bbox_sources[tag] = "smpl_projection"
            sam_boxes[person][tag] = mapped_box
        for output_index, source_frame in enumerate(source_frames):
            image_path = source / f"exo/{camera_name}/images/{source_frame:05d}.jpg"
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            rectified = cv2.remap(
                image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cv2.imwrite(str(out / f"gt/{tag}/{output_index:05d}.png"), rectified)
            if output_index == 0:
                cv2.imwrite(str(out / f"qc/{tag}_undistorted_00000.jpg"), rectified,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
        output_cameras[tag] = dict(
            source_cam=camera_name, colmap_camera_id=camera_id,
            calibration_source_frame=int(Path(record["name"]).stem),
            frame_index=list(range(args.frames)), source_frame=source_frames,
            K_out=K_out.tolist(), w2c=w2c.tolist(), K_fisheye=K.tolist(),
            dist=D.reshape(-1).tolist(), fish_size=[camera["width"], camera["height"]],
            crop=[0, 0, camera["width"], camera["height"]],
            out_size=[args.width, args.height], camera_model="OPENCV_FISHEYE")

    axis_a = np.asarray(output_cameras["camA"]["w2c"])[2, :3]
    angles = {}
    for tag, camera in output_cameras.items():
        if tag == "camA":
            continue
        axis = np.asarray(camera["w2c"])[2, :3]
        angles[tag] = float(np.degrees(np.arccos(np.clip(
            np.dot(axis_a, axis) / np.linalg.norm(axis_a) / np.linalg.norm(axis), -1, 1))))
    novel = [tag for tag, angle in angles.items() if 45.0 <= angle <= 135.0]
    if len(novel) < 2:
        raise ValueError(f"need at least two 45-135 degree target views, got {angles}")

    scene = str(source.relative_to("/mnt/d/Datasets")) if source.is_relative_to("/mnt/d/Datasets") else str(source)
    cameras_payload = dict(
        scene=scene, window=dict(start=args.start, frames=args.frames, stride=args.stride),
        world_frame=world_frame, persons=person_ids, cams=output_cameras)
    (out / "gt/cameras.json").write_text(json.dumps(cameras_payload, indent=2), encoding="utf-8")
    (out / "masks/sam_boxes.json").write_text(json.dumps(sam_boxes, indent=2), encoding="utf-8")
    for tag in camera_specs:
        (out / f"annotations/source_bboxes_{tag}.json").write_text(json.dumps(
            {person: sam_boxes[person][tag] for person in person_ids}, indent=2), encoding="utf-8")

    manifest = dict(
        source=str(source), output=str(out), source_frames=source_frames,
        persons=person_ids, source_ids=source_ids, colmap_scale=scale,
        calibration_policy=calibration_policy, optical_axis_angle_deg=angles,
        eligible_novel_views=novel, bbox_sources=bbox_sources,
        rectified_size=[args.width, args.height], elapsed_sec=time.time() - started)
    (out / "scene_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    config = dict(
        scene=scene, window=dict(t0=args.start, stride=args.stride, T=args.frames),
        cams={tag: camera["source_cam"] for tag, camera in output_cameras.items()},
        out_res=[args.width, args.height], render_res=[args.width, args.height],
        background=dict(
            mode="strict", bg_mode="strict", camA="single_image_inpaint",
            camB="neutral_gray", camC="neutral_gray", camD="neutral_gray",
            camA_path=str(out / "runs/run_bg_strict/camA_i0_inpaint.png"),
            camB_color=[128, 128, 128], oracle_debug=False),
        models=dict(sd_inpaint="/root/.cache/huggingface/hub/models--runwayml--stable-diffusion-inpainting/snapshots/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"),
        lhmpp=dict(occlusion_asset_set="final_multiview_v2_patched"))
    (out / "pipeline_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
