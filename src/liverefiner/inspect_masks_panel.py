"""Build mask-audit panels for the AR-FG conditions (per scene, per camera)."""
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
COND = WORK / "outputs/liverefiner/v4_heldout_eval/ar/conditions"
OUT = WORK / "outputs/liverefiner/v4_heldout_eval/mask_audit"
TILE = (416, 240)
STRIP = 26
SAMPLES = {81: [0, 20, 40, 60, 80], 48: [0, 12, 24, 36, 47]}


def read_png(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 127


def read_sequence(directory):
    paths = sorted(Path(directory).glob("*.png"))
    return [read_png(path) for path in paths]


def read_mask_sequence(directory):
    paths = sorted(Path(directory).glob("*.png"))
    return [read_mask(path) for path in paths]


def read_mask_map(directory):
    return {int(path.stem): read_mask(path) for path in Path(directory).glob("*.png")}


def overlay(image, mask):
    output = image.copy()
    output[~mask] = (output[~mask] * 0.35).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (0, 0, 255), 2)
    return output


def mask_visual(mask):
    return cv2.cvtColor((mask.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)


def tile(image, text):
    image = cv2.resize(image, TILE, interpolation=cv2.INTER_AREA)
    strip = np.zeros((STRIP, TILE[0], 3), np.uint8)
    cv2.putText(strip, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([strip, image])


def build_scene(scene):
    rows = []
    for cam, total in (("camA", 81), ("camB", 81), ("camC", 48)):
        base_dir = COND / scene / cam / ("gt_rgb" if cam != "camC" else "coarse_rgb")
        bases = read_sequence(base_dir)
        mask_list = read_mask_sequence(COND / scene / cam / "masks")
        if not (len(bases) == len(mask_list) == total):
            raise AssertionError(f"{scene}/{cam}: {len(bases)}/{len(mask_list)} != {total}")
        for kind in ("overlay", "mask"):
            cells = []
            for frame_index in SAMPLES[total]:
                mask = mask_list[frame_index]
                fraction = mask.mean() * 100
                if kind == "overlay":
                    image = overlay(bases[frame_index], mask)
                    cells.append(tile(image, f"{scene} {cam} f{frame_index:03d} FG {fraction:.1f}%"))
                else:
                    cells.append(tile(mask_visual(mask), f"mask f{frame_index:03d} {fraction:.1f}%"))
            rows.append(cells)
    width = max(len(row) for row in rows)
    cell_h, cell_w = TILE[1] + STRIP, TILE[0]
    canvas = np.zeros((cell_h * len(rows), cell_w * width, 3), np.uint8)
    for row_index, cells in enumerate(rows):
        y = row_index * cell_h
        for column, cell in enumerate(cells):
            x = column * cell_w
            canvas[y:y + cell_h, x:x + cell_w] = cell
    path = OUT / f"panel_masks_{scene}.jpg"
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{scene}: {path} {canvas.shape}", flush=True)
    return path


def refinement_cell(gt, old, new, text, new_label="filled"):
    rows = [
        tile(overlay(gt, old), f"{text} | old"),
        tile(overlay(gt, new), f"{text} | {new_label}"),
        tile(mask_visual(new), f"{text} | mask"),
    ]
    return np.vstack(rows)


def build_refinement_comparison(scene, old_root_name="human_masks",
                                new_root_name="human_masks_v2", tag="v2"):
    old_root = OUT / old_root_name
    new_root = OUT / new_root_name
    rows = []
    for cam in ("camA", "camB"):
        bases = read_sequence(COND / scene / cam / "gt_rgb")
        old_masks = read_mask_map(old_root / scene / cam)
        new_masks = read_mask_map(new_root / scene / cam)
        cells = []
        for frame_index in SAMPLES[81]:
            cells.append(refinement_cell(bases[frame_index], old_masks[frame_index],
                                         new_masks[frame_index],
                                         f"{cam} f{frame_index:03d}", tag))
        rows.append(cells)
    cell_h = 3 * (TILE[1] + STRIP)
    canvas = np.zeros((cell_h * len(rows), TILE[0] * len(rows[0]), 3), np.uint8)
    for row_index, cells in enumerate(rows):
        y = row_index * cell_h
        for column, cell in enumerate(cells):
            x = column * TILE[0]
            canvas[y:y + cell_h, x:x + TILE[0]] = cell
    path = OUT / f"panel_human_masks_{tag}_{scene}.jpg"
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"{scene} {tag}: {path} {canvas.shape}", flush=True)
    return path


def build_refinement_zoom(scene, frames, old_root_name="human_masks",
                          new_root_name="human_masks_v2", tag="v2"):
    old_root = OUT / old_root_name
    new_root = OUT / new_root_name
    cells = []
    for cam, frame_index in frames:
        gt = read_png(COND / scene / cam / "gt_rgb" / f"{frame_index:05d}.png")
        old = read_mask(old_root / scene / cam / f"{frame_index:05d}.png")
        new = read_mask(new_root / scene / cam / f"{frame_index:05d}.png")
        cells.append(refinement_cell(gt, old, new, f"{cam} f{frame_index:03d}", tag))
    cell_h = 3 * (TILE[1] + STRIP)
    canvas = np.hstack(cells)
    path = OUT / f"zoom_human_masks_{tag}_{scene}.jpg"
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 96])
    print(f"{scene} zoom: {path} {canvas.shape}", flush=True)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for scene in ("hugging", "legoassemble"):
        build_scene(scene)
        build_refinement_comparison(scene)
        build_refinement_comparison(scene, "human_masks_v2", "human_masks_v3", "v3")
    build_refinement_zoom("hugging", [("camA", 20), ("camA", 40), ("camB", 40)])
    build_refinement_zoom("legoassemble", [("camA", 20), ("camA", 80), ("camB", 40)])
    build_refinement_zoom("hugging", [("camA", 20), ("camA", 40), ("camB", 40)],
                          "human_masks_v2", "human_masks_v3", "v3")
    build_refinement_zoom("legoassemble", [("camA", 0), ("camA", 20), ("camA", 80)],
                          "human_masks_v2", "human_masks_v3", "v3")


if __name__ == "__main__":
    main()
