"""Sample and cache COCO detections for fixed-camera clips."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from biomimicry.project import io
from biomimicry.project.runner import ProjectError

MODEL = "ssdlite320_mobilenet_v3_large/COCO_V1"


@dataclass
class Video:
    path: Path
    fps: Fraction
    width: int
    height: int
    duration: float
    rotation: int
    rotation_override: int | None

    @property
    def size(self) -> tuple[int, int]:
        rotation = self.rotation if self.rotation_override is None else self.rotation_override
        return (self.height, self.width) if rotation % 180 else (self.width, self.height)

    @property
    def input_args(self) -> list[str]:
        override = self.rotation_override
        rotation = ["-display_rotation", str(override)] if override is not None else []
        return [*rotation, "-i", str(self.path)]


def probe(path: Path, rotation: int | None = None) -> Video:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ProjectError(f"could not probe video {path.name}: {result.stderr.strip()}")
    data = json.loads(result.stdout)
    if not data["streams"]:
        raise ProjectError(f"{path.name} has no video stream")
    s = data["streams"][0]
    angle = next(
        (x["rotation"] for x in s.get("side_data_list", []) if "rotation" in x),
        s.get("tags", {}).get("rotate", 0),
    )
    # Phone files can have slightly variable timestamps. Keep decoded frame indices and
    # use the nominal stream rate for the constant-rate output.
    rate = s.get("r_frame_rate", "0/0")
    if rate == "0/0":
        rate = s.get("avg_frame_rate", "0/0")
    if rate == "0/0" or Fraction(rate) <= 0:
        raise ProjectError(f"{path.name} has no usable frame rate")
    return Video(
        path,
        Fraction(rate),
        int(s["width"]),
        int(s["height"]),
        float(s.get("duration") or data["format"].get("duration") or 0),
        int(angle),
        rotation,
    )


def frames(video: Video, interval: tuple[int, int] | None = None):
    """Yield exactly the indexed displayed frames, in decode order."""
    w, h = video.size
    filters = [f"settb={1 / video.fps}", "setpts=N", "setsar=1"]
    if interval:
        filters.insert(0, f"trim=start_frame={interval[0]}:end_frame={interval[1]}")
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        *video.input_args,
        "-map",
        "0:v:0",
        "-vf",
        ",".join(filters),
        "-an",
        "-fps_mode",
        "passthrough",
        "-threads",
        "1",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as process:
        try:
            assert process.stdout is not None
            while raw := process.stdout.read(w * h * 3):
                if len(raw) != w * h * 3:
                    raise ProjectError(f"{video.path.name}: incomplete decoded frame")
                yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            if process.wait():
                raise ProjectError(f"{video.path.name}: ffmpeg decoding failed")
        finally:
            if process.poll() is None:
                process.terminate()


def detections(
    video: Video, subject_class: str, stride: int, confidence: float, cache: Path, progress
):
    """Rows are sampled-frame number, COCO label, xyxy and confidence."""
    try:
        import torch
        import torchvision
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )
    except ImportError as exc:
        raise ProjectError("install the clips extra with uv sync --extra clips") from exc

    key = io.hash_obj(
        [
            io.sha256_file(video.path),
            video.rotation_override,
            MODEL,
            torch.__version__,
            torchvision.__version__,
            subject_class,
            stride,
            confidence,
        ]
    )
    hit = cache / (key.split(":")[-1] + ".npz")
    if hit.exists():
        with np.load(hit, allow_pickle=False) as d:
            return d["rows"], int(d["count"]), d["background"]

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    categories = weights.meta["categories"]
    if subject_class not in categories or subject_class in {"N/A", "__background__", "person"}:
        raise ProjectError(f"{subject_class!r} is not a supported COCO subject class")
    labels = {categories.index(name) for name in (subject_class, "person")}
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = ssdlite320_mobilenet_v3_large(weights=weights, score_thresh=confidence).eval()
    w, h = video.size
    rows, batch, indices, backgrounds = [], [], [], []

    def infer():
        with torch.inference_mode():
            predictions = model(batch)
        for i, pred in zip(indices, predictions, strict=True):
            for label, box, score in zip(
                pred["labels"], pred["boxes"], pred["scores"], strict=True
            ):
                if int(label) in labels:
                    x0, y0, x1, y1 = box.tolist()
                    rows.append(
                        [
                            i,
                            int(label) == categories.index("person"),
                            x0 * w / 320,
                            y0 * h / 320,
                            x1 * w / 320,
                            y1 * h / 320,
                            float(score),
                        ]
                    )
        batch.clear()
        indices.clear()

    count = 0
    background_stride = max(1, round(float(video.fps) * video.duration / 31))
    for i, frame in enumerate(frames(video)):
        count = i + 1
        if i % background_stride == 0:
            backgrounds.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if i % stride == 0:
            rgb = cv2.resize(frame, (320, 320), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
            batch.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255))
            indices.append(i)
            if len(batch) == 8:
                infer()
        if i and i % 600 == 0:
            progress(f"{video.path.name}: detected through frame {i}")
    if batch:
        infer()
    if not count:
        raise ProjectError(f"{video.path.name}: no frames decoded")
    rows = np.asarray(rows).reshape(-1, 7)
    background = np.median(backgrounds, axis=0).astype(np.uint8)
    cache.mkdir(parents=True, exist_ok=True)
    io.write_npz(hit, {"rows": rows, "count": np.array(count), "background": background})
    return rows, count, background
