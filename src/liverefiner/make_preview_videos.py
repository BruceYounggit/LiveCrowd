#!/usr/bin/env python3
"""Build playable MP4s for the v2 81-frame preview, verified with ffprobe."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/liverefiner/phase3/video_preview_v2_81f"
FFMPEG = "/usr/bin/ffmpeg"
FFPROBE = "/usr/bin/ffprobe"
FPS = 16
STRIP = 34

SCENES = {
    "hugging": {
        "root": WORK / "outputs/01_hugging_clip0",
        "suffix": "",
    },
    "legoassemble": {
        "root": WORK / "outputs/ego_legoassemble_clip0",
        "suffix": "_patched",
    },
}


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
    if report["codec"] != "h264":
        raise AssertionError(f"{path.name}: codec {report['codec']}")
    if report["nb_frames"] != expected_frames:
        raise AssertionError(f"{path.name}: {report['nb_frames']} frames, expected {expected_frames}")
    if report["fps"] != "16/1":
        raise AssertionError(f"{path.name}: fps {report['fps']}")
    return report


def main():
    reports = {}
    for scene, meta in SCENES.items():
        root = meta["root"]
        suffix = meta["suffix"]
        seg = OUT / scene
        mine = {}
        for cam, frames in (("camA", 81), ("camB", 81), ("camC", 48)):
            pred_dir = seg / cam / "pred_rgb"
            ours = read_frames(pred_dir, frames)
            if len(numeric_pngs(pred_dir)) != frames:
                raise AssertionError(f"{pred_dir}: expected exactly {frames} frames")
            mine[cam] = ours
            standalone = seg / (f"camC_orbit_ours_{frames}f.mp4" if cam == "camC" else f"{cam}_ours_{frames}f.mp4")
            encode(ours, standalone)
            reports[str(standalone.relative_to(OUT))] = ffprobe(standalone, frames)

        for cam, tag, extra in (
                ("camA", "camA", ("gt", "GT")),
                ("camB", "camB", ("gt", "Raw CamB GT (review only)"))):
            if suffix:
                coarse_dir = root / f"coarse_renders_backdistilled_v2{suffix}" / cam / "coarse"
            else:
                coarse_dir = root / "coarse_renders_backdistilled_v2" / cam / "coarse"
            coarse = read_frames(coarse_dir, 81)
            gt = read_frames(root / extra[0] / cam, 81)
            panels = [np.hstack([label(coarse[i], "Patched v2 4DGS"),
                                 label(mine[cam][i], f"LiveRefiner v2 (Ours)"),
                                 label(gt[i], extra[1])]) for i in range(81)]
            out_path = seg / f"compare_{tag}_81f.mp4"
            encode(panels, out_path)
            reports[str(out_path.relative_to(OUT))] = ffprobe(out_path, 81)

        orbit_coarse = read_frames(seg / "camC" / "conditions" / "coarse", 48)
        panels = [np.hstack([label(orbit_coarse[i], "Patched v2 4DGS"),
                             label(mine["camC"][i], "LiveRefiner v2 (Ours)")])
                  for i in range(48)]
        out_path = seg / "compare_camC_orbit_48f.mp4"
        encode(panels, out_path)
        reports[str(out_path.relative_to(OUT))] = ffprobe(out_path, 48)
        print(f"{scene}: {len(reports)} files so far", flush=True)

    (OUT / "ffprobe_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
