#!/usr/bin/env python3
"""Build the AR-FG comparison MP4s and the AR-vs-MultiDiffusion panel."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/liverefiner/phase3/video_ar_fg_v2_81f"
OLD = WORK / "outputs/liverefiner/phase3/video_preview_v2_81f"
FFMPEG = "/usr/bin/ffmpeg"
FFPROBE = "/usr/bin/ffprobe"
FPS = 16
STRIP = 34

SCENES = {
    "hugging": {"root": WORK / "outputs/01_hugging_clip0", "suffix": ""},
    "legoassemble": {"root": WORK / "outputs/ego_legoassemble_clip0", "suffix": "_patched"},
}
PANEL_FRAMES = [0, 20, 40, 60, 80]


def numeric_pngs(directory):
    return sorted(path for path in Path(directory).glob("*.png") if path.stem.isdigit())


def read_frames(directory, count):
    paths = numeric_pngs(directory)
    if len(paths) != count:
        raise FileNotFoundError(f"{directory}: {len(paths)} frames != {count}")
    frames = [cv2.imread(str(path)) for path in paths]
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
    report = {"file": path.name, "codec": stream["codec_name"],
              "width": stream["width"], "height": stream["height"],
              "fps": stream["r_frame_rate"], "nb_frames": int(stream["nb_read_frames"])}
    if report["codec"] != "h264":
        raise AssertionError(f"{path.name}: codec {report['codec']}")
    if report["nb_frames"] != expected_frames:
        raise AssertionError(f"{path.name}: {report['nb_frames']} frames, expected {expected_frames}")
    if report["fps"] != "16/1":
        raise AssertionError(f"{path.name}: fps {report['fps']}")
    return report


def build_panel(seg, conditions, tag, gt_cam):
    md = read_frames(OLD / tag / "camA" / "pred_rgb", 81)
    ar = read_frames(seg / "camA" / "pred_rgb", 81)
    gt = read_frames(conditions / f"gt_fg/{gt_cam}", 81)
    headers = ["Old MultiDiffusion (Sec 47)", "New AR Clean-Gray (Ours)", "GT (FG)"]
    header_height = 36
    row_label_width = 96
    cells = []
    for frame_index in PANEL_FRAMES:
        row = [md[frame_index], ar[frame_index], gt[frame_index]]
        cells.append(row)
    height, width = cells[0][0].shape[:2]
    canvas = np.zeros((header_height + len(PANEL_FRAMES) * height,
                       row_label_width + len(headers) * width, 3), np.uint8)
    for column, text in enumerate(headers):
        cv2.putText(canvas, text, (row_label_width + column * width + 10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    for row_index, frame_index in enumerate(PANEL_FRAMES):
        y = header_height + row_index * height
        cv2.putText(canvas, f"f{frame_index:03d}", (8, y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        for column, image in enumerate(cells[row_index]):
            x = row_label_width + column * width
            canvas[y:y + height, x:x + width] = image
    path = seg / "panel_ar_vs_md_f00_f80.jpg"
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return path


def main():
    reports = {}
    for scene, meta in SCENES.items():
        seg = OUT / scene
        conditions = OUT / "_conditions" / scene
        ours = {cam: read_frames(seg / cam / "pred_rgb", 81) for cam in ("camA", "camB")}
        orbit = read_frames(seg / "camC" / "pred_rgb", 48)
        coarse_a = read_frames(conditions / "coarse_fggray/camA", 81)
        coarse_b = read_frames(conditions / "coarse_fggray/camB", 81)
        gt_a = read_frames(conditions / "gt_fg/camA", 81)
        gt_b = read_frames(conditions / "gt_fg/camB", 81)

        panels = [np.hstack([label(coarse_a[i], "Patched v2 4DGS (FG)"),
                             label(ours["camA"][i], "LiveRefiner v2 AR-FG (Ours)"),
                             label(gt_a[i], "CamA GT (FG)")])
                  for i in range(81)]
        path = seg / "compare_camA_fg_ar_81f.mp4"
        encode(panels, path)
        reports[str(path.relative_to(OUT))] = ffprobe(path, 81)

        panels = [np.hstack([label(coarse_b[i], "Patched v2 4DGS (FG)"),
                             label(ours["camB"][i], "LiveRefiner v2 AR-FG (Ours)"),
                             label(gt_b[i], "CamB GT (FG, review only)")])
                  for i in range(81)]
        path = seg / "compare_camB_fg_ar_81f.mp4"
        encode(panels, path)
        reports[str(path.relative_to(OUT))] = ffprobe(path, 81)

        orbit_coarse = read_frames(seg / "camC" / "conditions/coarse", 48)
        panels = [np.hstack([label(orbit_coarse[i], "Patched v2 4DGS (FG)"),
                             label(orbit[i], "LiveRefiner v2 AR-FG (Ours)")])
                  for i in range(48)]
        path = seg / "compare_camC_orbit_ar_48f.mp4"
        encode(panels, path)
        reports[str(path.relative_to(OUT))] = ffprobe(path, 48)

        panel = build_panel(seg, conditions, scene, "camA")
        print(f"{scene}: videos ok, panel {panel.name}", flush=True)

    (OUT / "ffprobe_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
