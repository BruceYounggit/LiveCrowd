"""Build V4 ROI AR-FG comparison MP4s and the v2-vs-V4 keyframe panel."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/liverefiner/v4_heldout_eval/ar"
OLD = WORK / "outputs/liverefiner/phase3/video_ar_fg_v2_81f"
FFMPEG = "/usr/bin/ffmpeg"
FFPROBE = "/usr/bin/ffprobe"
FPS = 16
STRIP = 34
TILE = (416, 240)
PANEL_FRAMES = [0, 20, 40, 60, 80]


def read_frames(directory, count):
    paths = sorted(Path(directory).glob("*.png"))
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
    if report["codec"] != "h264" or report["fps"] != "16/1":
        raise AssertionError(f"{path.name}: {report}")
    if report["nb_frames"] != expected_frames:
        raise AssertionError(f"{path.name}: {report['nb_frames']} != {expected_frames}")
    return report


def build_panel(scenes):
    headers = ["v2 AR-FG full-frame (Sec 48)", "V4 AR-FG ROI", "GT ROI"]
    header_height, row_label = 36, 240
    cells = []
    for scene in scenes:
        v2 = read_frames(OLD / scene / "camA/pred_rgb", 81)
        v4 = read_frames(OUT / scene / "camA/pred_rgb", 81)
        gt = read_frames(OUT / "conditions" / scene / "camA/gt_rgb", 81)
        for index in PANEL_FRAMES:
            cells.append((f"{scene} f{index:03d}",
                          [v2[index], v4[index], gt[index]]))
    height, width = TILE[1], TILE[0]

    def tile(image):
        return cv2.resize(image, TILE, interpolation=cv2.INTER_AREA)

    canvas = np.zeros((header_height + len(cells) * height,
                       row_label + len(headers) * width, 3), np.uint8)
    for column, text in enumerate(headers):
        cv2.putText(canvas, text, (row_label + column * width + 10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    for row_index, (text, images) in enumerate(cells):
        y = header_height + row_index * height
        cv2.putText(canvas, text, (8, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
        for column, image in enumerate(images):
            x = row_label + column * width
            canvas[y:y + height, x:x + width] = tile(image)
    path = OUT / "panel_v4_vs_v2_ar_81f.jpg"
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return path


def main():
    reports = {}
    for scene in ("hugging", "legoassemble"):
        seg = OUT / scene
        cond = OUT / "conditions" / scene
        ours = {cam: read_frames(seg / cam / "pred_rgb", 81) for cam in ("camA", "camB")}
        orbit = read_frames(seg / "camC/pred_rgb", 48)
        coarse_a = read_frames(cond / "camA/coarse_rgb", 81)
        coarse_b = read_frames(cond / "camB/coarse_rgb", 81)
        coarse_c = read_frames(cond / "camC/coarse_rgb", 48)
        gt_a = read_frames(cond / "camA/gt_rgb", 81)
        gt_b = read_frames(cond / "camB/gt_rgb", 81)

        panels = [np.hstack([label(coarse_a[i], "Coarse 4DGS ROI"),
                             label(ours["camA"][i], "V4 AR-FG ROI (Ours)"),
                             label(gt_a[i], "CamA GT ROI")]) for i in range(81)]
        path = seg / "compare_camA_v4_roi_ar_81f.mp4"
        encode(panels, path)
        reports[str(path.relative_to(OUT))] = ffprobe(path, 81)

        panels = [np.hstack([label(coarse_b[i], "Coarse 4DGS ROI"),
                             label(ours["camB"][i], "V4 AR-FG ROI (Ours)"),
                             label(gt_b[i], "CamB GT ROI (review only)")]) for i in range(81)]
        path = seg / "compare_camB_v4_roi_ar_81f.mp4"
        encode(panels, path)
        reports[str(path.relative_to(OUT))] = ffprobe(path, 81)

        panels = [np.hstack([label(coarse_c[i], "Coarse 4DGS ROI"),
                             label(orbit[i], "V4 AR-FG ROI (Ours)")]) for i in range(48)]
        path = seg / "compare_camC_orbit_v4_roi_48f.mp4"
        encode(panels, path)
        reports[str(path.relative_to(OUT))] = ffprobe(path, 48)
        print(f"{scene}: videos ok", flush=True)
    panel = build_panel(("hugging", "legoassemble"))
    print(f"panel: {panel}", flush=True)
    (OUT / "ffprobe_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
