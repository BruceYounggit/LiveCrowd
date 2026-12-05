#!/usr/bin/env python3
"""Compose 21-frame four-column comparison videos from the v2 gate frames."""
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
STRIP = 34
FRAMES = 21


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


def label(frame, text):
    strip = np.zeros((STRIP, frame.shape[1], 3), np.uint8)
    cv2.putText(strip, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([strip, frame])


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


def main():
    reports = {}
    for sequence in ("hugging", "legoassemble"):
        for cam in ("camA", "camB"):
            pair_id = f"test_{sequence}_{cam}"
            pair = PAIR_ROOT / pair_id
            if cam == "camB":
                gt_label = "Raw CamB GT (review only)"
            else:
                gt_label = "GT"
            source = {
                "Patched v2 4DGS": pair / "coarse_rgb",
                "LiveCrowd-ZS (frozen s=0.55)": ZS_ROOTS[sequence] / f"{cam}_s0.55/frames",
                "LiveRefiner v2 (Ours)": OURS_ROOT / pair_id / "pred_rgb",
                gt_label: pair / "gt_rgb",
            }
            stacks = []
            for name, directory in source.items():
                stacks.append([label(frame, name) for frame in read_frames(directory, FRAMES)])
            panels = [np.hstack([stacks[c][i] for c in range(len(stacks))])
                      for i in range(FRAMES)]
            out_path = OUT / f"compare_{sequence}_{cam}_21f.mp4"
            encode(panels, out_path)
            reports[str(out_path.relative_to(OUT))] = ffprobe(out_path, FRAMES)
            print(f"{out_path.name}: 4 columns x {FRAMES} frames", flush=True)
    (OUT / "ffprobe_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
