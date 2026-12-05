import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
DEFAULT_OUT = WORK / "outputs/01_hugging_clip0"
PERSON_RE = re.compile(r"^person_(\d+)$")


def get_out_root():
    return Path(os.environ.get("LIVECROWD_OUT", str(DEFAULT_OUT)))


def person_sort_key(person):
    match = PERSON_RE.match(str(person))
    return (0, int(match.group(1))) if match else (1, str(person))


def discover_persons(out_root=None, source_dir="smplx"):
    root = Path(out_root) if out_root is not None else get_out_root()
    manifest = root / "persons.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        persons = data.get("persons", data) if isinstance(data, dict) else data
        if persons and isinstance(persons[0], dict):
            persons = [item["id"] for item in persons]
        return sorted(persons, key=person_sort_key)
    source = root / source_dir
    persons = [path.stem for path in source.glob("person_*.npz")]
    if not persons:
        persons = [path.name for path in root.glob("person_*") if path.is_dir()]
    return sorted(persons, key=person_sort_key)


def save_person_manifest(out_root, source_ids):
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    records = [{"id": f"person_{index}", "source_id": source_id}
               for index, source_id in enumerate(source_ids)]
    (root / "persons.json").write_text(
        json.dumps({"persons": records}, indent=2), encoding="utf-8")
    return [record["id"] for record in records]


def palette_bgr(count):
    base = [
        (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255),
        (255, 0, 255), (255, 255, 0), (0, 128, 255), (128, 0, 255),
        (255, 128, 0), (128, 255, 0), (0, 255, 128), (255, 0, 128),
    ]
    if count <= len(base):
        return base[:count]
    hsv = np.zeros((count, 1, 3), np.uint8)
    hsv[:, 0, 0] = np.linspace(0, 179, count, dtype=np.uint8)
    hsv[:, 0, 1:] = 255
    return [tuple(int(v) for v in color[0]) for color in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)]


def write_instance(frame_path, instance_ids):
    frame_path = Path(frame_path)
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(instance_ids)
    if ids.ndim != 2 or ids.dtype.kind not in "iu":
        raise ValueError("instance_ids must be a 2-D integer array")
    count = max(int(ids.max()) + 1, 1)
    colors = palette_bgr(count)
    palette = np.zeros((*ids.shape, 3), np.uint8)
    for index, color in enumerate(colors):
        palette[ids == index] = color
    cv2.imwrite(str(frame_path), palette)
    id_dir = frame_path.parent.parent / "instance_id"
    id_dir.mkdir(parents=True, exist_ok=True)
    encoded = np.where(ids < 0, 255, ids).astype(np.uint8)
    cv2.imwrite(str(id_dir / frame_path.name), encoded)


def load_instance_masks(instance_path, persons):
    instance_path = Path(instance_path)
    id_path = instance_path.parent.parent / "instance_id" / instance_path.name
    if id_path.exists():
        ids = cv2.imread(str(id_path), cv2.IMREAD_UNCHANGED)
        if ids is None:
            raise FileNotFoundError(id_path)
        return {person: ids == index for index, person in enumerate(persons)}
    image = cv2.imread(str(instance_path))
    if image is None:
        raise FileNotFoundError(instance_path)
    colors = palette_bgr(len(persons))
    return {person: np.all(image == np.asarray(color, np.uint8), axis=2)
            for person, color in zip(persons, colors)}


def load_sam2_rgb_masks(out_root, cam, frame, persons, required=False):
    root = Path(out_root) / f"masks_sam2_{cam}" / "frames"
    result = {}
    for person in persons:
        path = root / f"{frame:05d}_{person}.png"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            if required:
                raise FileNotFoundError(path)
            return None
        result[person] = image > 0
    return result


def union_mask(masks):
    arrays = [np.asarray(mask, bool) for mask in masks if mask is not None]
    if not arrays:
        raise ValueError("at least one mask is required")
    return np.logical_or.reduce(arrays)
