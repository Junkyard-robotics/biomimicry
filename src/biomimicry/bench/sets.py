"""Clips with reference motion: our synthetic examples, MV-SyDog and 3DDogs.

A clip is one camera of one sequence. Its video, its subject boxes and its reference leg chains are
prepared once under ``<data root>/derived/bench/<set>/<clip>/`` and registered as derived from the
set, so the leak check knows them. Nothing here writes into the repository.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from biomimicry.bench import score
from biomimicry.capture.cameras import VIEW_LABELS
from biomimicry.datasets import restricted

MIN_FRAMES = 24


@dataclass
class Clip:
    set: str
    id: str
    dir: Path
    video: Path
    fps: float
    ref: np.ndarray  # (F, 4, 4, 3) reference leg chains, any rigid frame
    view: str  # the label a person would give the clip
    boxes: Path | None  # one subject box per frame, or None when the subject fills the frame
    backbone_fps: float  # rate handed to the backbone; 0 keeps every frame


def work_root() -> Path:
    return restricted.data_root() / "derived" / "bench"


def nearest_view(forward: np.ndarray, left: np.ndarray, to_camera: np.ndarray) -> str:
    """The view label closest to the camera direction, given the subject's forward and left."""
    az = np.degrees(np.arctan2(to_camera @ left, to_camera @ forward))
    labels = {k: v[0] for k, v in VIEW_LABELS.items() if v[1] == 0.0}
    return min(labels, key=lambda k: abs((labels[k] - az + 180.0) % 360.0 - 180.0))


def encode(images: list[Path], out: Path, fps: float, width: int | None = None) -> None:
    listing = out.with_suffix(".txt")
    # one video frame per image, no more: the reference is indexed by frame
    listing.write_text("".join(f"file '{p}'\nduration {1.0 / fps}\n" for p in images))
    scale = ["-vf", f"scale={width}:-2"] if width else []
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), *scale,
           "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out)]  # fmt: skip
    subprocess.run(cmd, check=True)
    listing.unlink()


def video_frames(path: Path) -> int:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=nb_read_frames",
           "-of", "csv=p=0", str(path)]  # fmt: skip
    return int(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip() or 0)


def _load(folder: Path, name: str, set_name: str) -> Clip | None:
    meta = folder / "clip.json"
    if not meta.exists():
        return None
    m = json.loads(meta.read_text())
    if m.get("skipped"):
        return None
    boxes = folder / "boxes.json"
    return Clip(set_name, name, folder, folder / "video.mp4", m["fps"], np.load(folder / "ref.npy"), m["view"],
                boxes if boxes.exists() else None, m["backbone_fps"])  # fmt: skip


def _save(
    folder: Path, ref: np.ndarray, fps: float, view: str, backbone_fps: float, boxes=None, **extra
) -> None:
    np.save(folder / "ref.npy", ref)
    if boxes is not None:
        (folder / "boxes.json").write_text(json.dumps({"dog_boxes": boxes}))
    (folder / "clip.json").write_text(
        json.dumps({"fps": fps, "view": view, "backbone_fps": backbone_fps, **extra})
    )


# --- our synthetic examples -------------------------------------------------------------------


def synthetic(examples: Path, names: list[str], layout: list) -> Iterator[Clip]:
    for example in sorted(examples.glob("synth_*")):
        truth = example / "truth" / "a.npz"
        if not truth.exists():
            continue
        info = json.loads((example / "truth" / "a.json").read_text())
        view = next(iter(info["views"]))
        video = next(iter(sorted((example / "media").glob(f"a_{view}*.mp4"))), None)
        if video is None:
            continue
        with np.load(truth) as t:
            ref = score.chains(t[f"{view}__kp3d"], names, layout)
        folder = work_root() / "synthetic" / example.name
        folder.mkdir(parents=True, exist_ok=True)
        yield Clip(
            "synthetic", example.name, folder, video, float(info["fps"]), ref, view, None, 30.0
        )


# --- MV-SyDog ---------------------------------------------------------------------------------

_MV_ACTIONS = ("walk", "trot")
_MV_CAMERAS = ("001", "003", "005")


def _mv_prepare(seq: Path, cam: str, folder: Path, names: list[str], layout: list) -> None:
    steps = sorted(
        int(re.match(r"step(\d+)\.", p.name).group(1)) for p in seq.glob("step*.frame_data.json")
    )
    images, points, boxes, times = [], [], [], []
    for step in steps:
        data = json.loads((seq / f"step{step}.frame_data.json").read_text())
        capture = next((c for c in data.get("captures", []) if c["id"] == cam), None)
        image = seq / f"step{step}.{cam}.png"
        if capture is None or not image.exists():
            continue
        ann = next(
            (a for a in capture["annotations"] if a["@type"].endswith("KeypointAnnotation")), None
        )
        if ann is None or not ann["values"]:
            continue
        kps = sorted(ann["values"][0]["keypoints"], key=lambda k: k["index"])
        xy = np.array([k["location"] for k in kps])
        seen = np.array([k["state"] > 0 for k in kps])
        if seen.sum() < 8:
            continue
        images.append(image)
        points.append([k["cameraCartesianLocation"] for k in kps])
        boxes.append(
            [
                float(xy[seen, 0].min()),
                float(xy[seen, 1].min()),
                float(xy[seen, 0].max()),
                float(xy[seen, 1].max()),
            ]
        )
        times.append(float(data["timestamp"]))
    if len(images) < MIN_FRAMES:
        (folder / "clip.json").write_text(
            json.dumps({"skipped": "too few frames with the subject"})
        )
        return
    pts = np.array(points, dtype=float)  # camera frame: x right, y up, z forward (left-handed)
    at = lambda n: pts[:, names.index(n)].mean(0)  # noqa: E731
    forward, left = at("Neck") - at("Hips"), at("LeftScapula") - at("RightScapula")
    flat = lambda v: np.array([v[0], 0.0, v[2]]) / np.hypot(v[0], v[2])  # noqa: E731
    view = nearest_view(flat(forward), flat(left), np.array([0.0, 0.0, -1.0]))
    # the frame time of the set's own motion files: 0.1 s
    encode(images, folder / "video.mp4", 10.0)
    _save(folder, score.chains(pts, names, layout), 10.0, view, 0.0, boxes, frames=len(images))


def mvsydog(layout: list | None = None, limit: int | None = None) -> Iterator[Clip]:
    root = restricted.data_root() / "mvsydog"
    count = 0
    for action in sorted(
        p for p in root.glob("*_*") if p.is_dir() and p.name.split("_")[-1] in _MV_ACTIONS
    ):
        defs = action / "annotation_definitions.json"
        if not defs.exists():
            continue
        template = next(
            a["template"]
            for a in json.loads(defs.read_text())["annotationDefinitions"]
            if "template" in a
        )
        names = [k["label"] for k in sorted(template["keypoints"], key=lambda k: k["index"])]
        for seq in sorted(action.glob("sequence.*"), key=lambda p: int(p.name.split(".")[1])):
            for cam in _MV_CAMERAS:
                name = f"{action.name}.{seq.name.split('.')[1]}.{cam}"
                folder = work_root() / "mvsydog" / name
                if not (folder / "clip.json").exists():
                    if len(list(seq.glob(f"step*.{cam}.png"))) < MIN_FRAMES:
                        continue  # still arriving
                    folder.mkdir(parents=True, exist_ok=True)
                    _mv_prepare(seq, cam, folder, names, layout)
                clip = _load(folder, name, "mvsydog")
                if clip is not None:
                    yield clip
                    count += 1
                    if limit and count >= limit:
                        return


# --- 3DDogs -----------------------------------------------------------------------------------

_DOG_LABEL = 18  # COCO
_3D_CAMERA = "101"  # the colour camera of the sample; 122 holds depth
_3D_MIN_FRAMES = (
    16  # the trials are trimmed to the pass over the walkway: the dog is whole for about 0.3 s
)
_3D_RULE = (
    2  # version of the rule below, kept in clip.json so that a change prepares the clips again
)


def _dog_boxes(images: list[Path]) -> list[list[float] | None]:
    """The best dog box of each frame from the torchvision detector the clip tools already use."""
    import cv2
    import torch
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    model = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    ).eval()
    out = []
    with torch.no_grad():
        for path in images:
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            found = model([torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0])[0]
            best = None
            for box, label, conf in zip(
                found["boxes"], found["labels"], found["scores"], strict=True
            ):
                if (
                    int(label) == _DOG_LABEL
                    and float(conf) >= 0.4
                    and (best is None or float(conf) > best[1])
                ):
                    best = ([float(v) for v in box], float(conf))
            out.append(best[0] if best else None)
    return out


def _3d_prepare(trial: Path, optical: Path, folder: Path, layout: list) -> None:
    import cv2

    images = sorted((trial / "Images" / _3D_CAMERA).glob("*.png"))
    lines = optical.read_text().splitlines()
    fps = float(lines[0].split()[1])
    head = next(i for i, l in enumerate(lines) if l.split()[:1] == ["frame_num"])
    names = lines[head].split()[1:]
    rows = np.array([[float(v) for v in l.split()] for l in lines[head + 1 :] if l.strip()])
    markers = rows[:, 1:].reshape(len(rows), len(names), 3)
    number = {int(n): i for i, n in enumerate(rows[:, 0])}
    height, width = cv2.imread(str(images[0])).shape[:2]
    boxes = _dog_boxes(images)
    # the subject is in view while its box exists and touches neither side of the frame; a miss of
    # the detector of up to two frames inside such a run is bridged with the neighbouring boxes
    inside = np.array(
        [b is not None and b[0] > 0.005 * width and b[2] < 0.995 * width for b in boxes]
    )
    for i in range(1, len(boxes) - 1):
        if boxes[i] is None and inside[i - 1]:
            nxt = next((k for k in (i + 1, i + 2) if k < len(boxes) and inside[k]), None)
            if nxt is not None:
                for k in range(i, nxt):
                    boxes[k] = [
                        float(v) for v in (np.array(boxes[i - 1]) + np.array(boxes[nxt])) / 2
                    ]
                    inside[k] = True
    inside &= np.array([int(p.stem) in number for p in images])
    best, start = (0, 0), None
    for i, on in enumerate([*inside, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    a, b = best
    if b - a < _3D_MIN_FRAMES:
        (folder / "clip.json").write_text(json.dumps({"skipped": "the subject is whole in view for too few frames",
                                                      "rule": _3D_RULE}))  # fmt: skip
        return
    shrink = 1024 / width
    encode(images[a:b], folder / "video.mp4", fps, width=1024)
    ref = score.chains(markers[[number[int(p.stem)] for p in images[a:b]]], names, layout)
    centre = [0.5 * (boxes[i][0] + boxes[i][2]) for i in (a, b - 1)]
    view = (
        "side_right" if centre[1] > centre[0] else "side_left"
    )  # walking to the right shows the right side
    _save(
        folder,
        ref,
        fps,
        view,
        0.0,
        [[v * shrink for v in boxes[i]] for i in range(a, b)],
        frames=b - a,
        rule=_3D_RULE,
    )


def dogs3d(layout: list | None = None, limit: int | None = None) -> Iterator[Clip]:
    root = restricted.data_root() / "3ddogs" / "Data"
    count = 0
    for trial in sorted(root.glob("RGBD/*/d*_t*")):
        m = re.fullmatch(r"(d\d+_t\d+)([ab])", trial.name)
        if not m:
            continue
        found = sorted(root.glob(f"Optical/*/cam_local/{m.group(1)}_{m.group(2)}/{_3D_CAMERA}.txt"))
        if not found or not any((trial / "Images" / _3D_CAMERA).glob("*.png")):
            continue
        folder = work_root() / "3ddogs" / trial.name
        done = folder / "clip.json"
        state = json.loads(done.read_text()) if done.exists() else {}
        stale = state.get("rule") != _3D_RULE or (
            not state.get("skipped") and video_frames(folder / "video.mp4") != state["frames"]
        )
        if stale:
            folder.mkdir(parents=True, exist_ok=True)
            _3d_prepare(trial, found[0], folder, layout)
        clip = _load(folder, trial.name, "3ddogs")
        if clip is not None:
            yield clip
            count += 1
            if limit and count >= limit:
                return
