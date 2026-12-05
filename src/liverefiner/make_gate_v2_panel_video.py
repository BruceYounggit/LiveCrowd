#!/usr/bin/env python3
"""Merge the four v2 gate comparison cases into one labeled panel video."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
PAIR_ROOT = WORK / "outputs/liverefiner/test_eval/pairs"
OURS_ROOT = WORK / "outputs/liverefiner/v2_coarse_anchored/eval_step1000_s080/test"
ZS_ROOTS = {
    "hugging": WORK / "outputs/01_hugging_clip0/runs/run_wan_md_81_20261128",
    "legoassemble": WORK / "outputs/liverefiner/baselines/livecrowd_zs_legoassemble_21",
}
OUT = WORK / "outputs/liverefiner/phase3/gate_v2_videos"
FFMPEG = "/usr/bin/ffmpeg"
FFPROBE = "/usr/bin/ffprobe"
FPS = 16
FRAMES = 21
HEADER_H = 40
TITLE_H = 30

CASES = [
    ("hugging", "camA", "hugging | CamA (full-frame target)", "GT"),
    ("hugging", "camB", "hugging | CamB (cross-view target)", "CamB GT (review only)"),
    ("legoassemble", "camA", "legoassemble | CamA (full-frame target)", "GT"),
    ("legoassemble", "camB", "legoassemble | CamB (cross-view target)", "CamB GT (review only)"),
]
METHODS = ["Patched v2 4DGS", "LiveCrowd-ZS (frozen s=0.55)", "LiveRefiner v2 (Ours)"]


def numeric_pngs(directory):
    return sorted(path for path in Path(directory).glob("*.png") if path.stem.isdigit())


def read_frames(directory, count):
    paths = numeric_pngs(directory)
    if len(paths) < count:
        raise FileNotFoundError(f"{directory}: {len(paths)} frames < {count}")
    frames = [cv2.imread(str(path)) for path in paths[:count]]
    if any(frame is None for frame in frames):
        raise RuntimeError(f"unreadable frame in {directory}")
    return frames


def text_strip(width, height, text, scale=0.7, color=(255, 255, 255)):
    strip = np.full((height, width, 3), 24, np.uint8)
    cv2.putText(strip, text, (10, height - 8), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 2, cv2.LINE_AA)
    return strip


def encode(frames, out_path):
    height, width = frames[0].shape[:2]
    command = [FFMPEG, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(np.ascontiguousarray(frame).tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}")


def ffprobe(path, expected_frames):
    raw = subprocess.check_output(
        [FFPROBE, "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries",
         "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
         "-of", "json", str(path)])
    stream = json.loads(raw)["streams"][0]
    report = {
        "file": path.name,
        "codec": stream["codec_name"],
        "width": stream["width"],
        "height": stream["height"],
        "fps": stream["r_frame_rate"],
        "nb_frames": int(stream["nb_read_frames"]),
    }
    if report["codec"] != "h264" or report["nb_frames"] != expected_frames:
        raise AssertionError(f"{path.name}: {report}")
    return report


def load_case(sequence, cam):
    pair_id = f"test_{sequence}_{cam}"
    pair = PAIR_ROOT / pair_id
    return [
        read_frames(pair / "coarse_rgb", FRAMES),
        read_frames(ZS_ROOTS[sequence] / f"{cam}_s0.55/frames", FRAMES),
        read_frames(OURS_ROOT / pair_id / "pred_rgb", FRAMES),
        read_frames(pair / "gt_rgb", FRAMES),
    ]


def main():
    loaded = [load_case(sequence, cam) for sequence, cam, _, _ in CASES]
    width = loaded[0][0][0].shape[1]
    height = loaded[0][0][0].shape[0]
    header = np.full((HEADER_H, width * 4, 3), 24, np.uint8)
    labels = METHODS + ["GT (review only)"]
    for col, name in enumerate(labels):
        cv2.putText(header, name, (10 + col * width, HEADER_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    panels = []
    for index in range(FRAMES):
        rows = []
        for (_, _, title, _), frames in zip(CASES, loaded):
            rows.append(text_strip(width * 4, TITLE_H, title))
            rows.append(np.hstack([frames[col][index] for col in range(4)]))
        panels.append(np.vstack([header] + rows))

    out_path = OUT / "panel_compare_4cases_21f.mp4"
    encode(panels, out_path)
    report = ffprobe(out_path, FRAMES)
    cv2.imwrite(str(OUT / "panel_compare_4cases_f010.jpg"), panels[10])
    (OUT / "panel_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
