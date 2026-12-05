import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CELL = (416, 240)
HEADER = 30
FRAMES = (0, 10, 20)


def read(path, size=CELL):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--eval", action="append", required=True,
                        help="step=/path/to/eval/split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, default=None)
    args = parser.parse_args()
    record = next(json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
                  if json.loads(line)["pair_id"] == args.pair_id)
    gt_dir = args.gt_dir or Path(record["gt_rgb_dir"])
    columns = []
    for item in args.eval:
        step, root = item.split("=", 1)
        columns.append((step, Path(root) / args.pair_id / "pred_rgb"))
    columns.append(("GT", gt_dir))
    width = CELL[0] * len(columns)
    height = HEADER + CELL[1] * len(FRAMES)
    canvas = np.full((height, width, 3), 20, dtype=np.uint8)
    for col, (label, directory) in enumerate(columns):
        cv2.putText(canvas, label, (col * CELL[0] + 8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for row, frame in enumerate(FRAMES):
        y = HEADER + row * CELL[1]
        for col, (_, directory) in enumerate(columns):
            image = read(Path(directory) / f"{frame:05d}.png")
            x = col * CELL[0]
            canvas[y:y + CELL[1], x:x + CELL[0]] = image
        cv2.putText(canvas, f"f{frame:03d}", (6, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
