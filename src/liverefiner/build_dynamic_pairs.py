import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def numeric_pngs(directory):
    return sorted(path for path in Path(directory).glob("*.png") if path.stem.isdigit())


def build_gt(clip, tag, output, frames):
    gt_paths = numeric_pngs(clip / "gt" / tag)
    if len(gt_paths) != frames:
        raise ValueError(f"{tag} GT frame count {len(gt_paths)} != {frames}")
    output.mkdir(parents=True, exist_ok=True)
    if tag == "camA":
        for index, path in enumerate(gt_paths):
            cv2.imwrite(str(output / f"{index:05d}.png"), cv2.imread(str(path)))
        return
    mask_dir = clip / f"masks_sam2_{tag}" / "frames"
    for index, gt_path in enumerate(gt_paths):
        mask_path = mask_dir / f"{index:05d}_union.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)
        gt = cv2.imread(str(gt_path))
        if gt.shape[:2] != mask.shape:
            mask = cv2.resize(mask, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        foreground = mask > 127
        composite = np.full_like(gt, 128)
        composite[foreground] = gt[foreground]
        cv2.imwrite(str(output / f"{index:05d}.png"), composite)


def panel(clip, tag, pair_dir, frames):
    indices = sorted(set([0, frames // 2, frames - 1]))
    tiles = []
    for index in indices:
        coarse = cv2.imread(str(pair_dir / "coarse_rgb" / f"{index:05d}.png"))
        gt = cv2.imread(str(pair_dir / "gt_rgb" / f"{index:05d}.png"))
        depth = cv2.imread(str(pair_dir / "depth_dir" / f"{index:05d}.png"))
        normal = cv2.imread(str(pair_dir / "normal_dir" / f"{index:05d}.png"))
        row = np.full((480, 832 * 4, 3), 24, np.uint8)
        for column, image in enumerate((coarse, depth, normal, gt)):
            if image is None:
                raise FileNotFoundError((pair_dir, index, column))
            if image.shape[:2] != (480, 832):
                image = cv2.resize(image, (832, 480), interpolation=cv2.INTER_AREA)
            row[:, column * 832:(column + 1) * 832] = image
        cv2.putText(row, f"{tag} f{index:03d} | coarse | depth | normal | GT",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        tiles.append(row)
    cv2.imwrite(str(pair_dir / "panel_f000_mid_last.jpg"), np.vstack(tiles),
                [cv2.IMWRITE_JPEG_QUALITY, 94])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--condition-root", type=Path, required=True)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--views", default="camA,camB,camC,camD")
    args = parser.parse_args()
    frames = len(numeric_pngs(args.clip / "gt/camA"))
    records = []
    for tag in args.views.split(","):
        view_type = "same_view" if tag == "camA" else "cross_view"
        pair_id = f"{args.dataset}_{args.sequence}_{tag}"
        pair_dir = args.pair_root / pair_id
        pair_dir.mkdir(parents=True, exist_ok=True)
        build_gt(args.clip, tag, pair_dir / "gt_rgb", frames)
        source = args.condition_root / tag
        for modality in ("coarse", "depth", "normal", "instance"):
            if modality == "coarse":
                target = pair_dir / "coarse_rgb"
                target.mkdir(parents=True, exist_ok=True)
                for path in numeric_pngs(source / "coarse"):
                    cv2.imwrite(str(target / path.name), cv2.imread(str(path)))
            else:
                target = pair_dir / f"{modality}_dir"
                target.mkdir(parents=True, exist_ok=True)
                for path in numeric_pngs(source / modality):
                    cv2.imwrite(str(target / path.name), cv2.imread(str(path)))
        if tag == "camA":
            fg_dir = pair_dir / "fg_mask_dir"
            fg_dir.mkdir(parents=True, exist_ok=True)
            video_masks = args.clip / "masks_sam2_camA/frames"
            union_paths = sorted(video_masks.glob("*_union.png"))
            if len(union_paths) != frames:
                raise FileNotFoundError(
                    f"camA requires {frames} SAM2 union masks, found {len(union_paths)} in {video_masks}")
            for path in union_paths:
                cv2.imwrite(str(fg_dir / path.name), cv2.imread(str(path)))
        else:
            fg_dir = args.clip / f"masks_sam2_{tag}/frames"
        if len(list(fg_dir.glob("*_union.png"))) != frames:
            raise ValueError(f"{tag} foreground mask count != {frames}: {fg_dir}")
        panel(args.clip, tag, pair_dir, frames)
        records.append({
            "pair_id": pair_id, "split": args.split, "dataset": args.dataset,
            "sequence": args.sequence, "view": tag, "view_type": view_type,
            "ref_file_path": str(args.clip / "gt/camA/00000.png"),
            "start_file_path": str(args.clip / "gt/camA/00000.png") if tag == "camA" else None,
            "target_gt_path": str(pair_dir / "gt_rgb"),
            "gt_rgb_dir": str(pair_dir / "gt_rgb"),
            "coarse_rgb_dir": str(pair_dir / "coarse_rgb"),
            "depth_dir": str(pair_dir / "depth_dir"),
            "normal_dir": str(pair_dir / "normal_dir"),
            "instance_dir": str(pair_dir / "instance_dir"),
            "fg_mask_dir": str(fg_dir),
            "resolution": [832, 480],
        })
    manifest = args.pair_root / f"pairs_{args.dataset}_{args.sequence}.jsonl"
    manifest.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    print(json.dumps({"pairs": len(records), "manifest": str(manifest)}, indent=2))


if __name__ == "__main__":
    main()
