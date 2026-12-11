"""Keypoint sources behind one interface: ``detect(video) -> keypoints[frame, joint, (x, y, confidence)]``.

Three sources ship with v1:

* ``truth_projection``: for synthetic examples. Exact projections from the ground-truth file
  with seeded noise, confidence jitter and dropouts. It tests the geometry alone.
* ``precomputed``: keypoints produced elsewhere (for instance on a rented GPU) and placed next
  to the media as ``keypoints_in/<clip>.npz`` with arrays ``xy`` (F, J, 2), ``confidence`` (F, J)
  and ``names``.
* ``superanimal_quadruped``: DeepLabCut 3 with the SuperAnimal-Quadruped model. The weights are
  for research use only; every output that used them says so (V10). DeepLabCut is not a
  dependency of this package: point ``JY_BIO_DLC_PYTHON`` at an interpreter that has it.

Results are cached under ``cache/keypoints/`` by the hash of the clip and of the settings.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from biomimicry.project import io
from biomimicry.project.runner import MissingData

RESEARCH_ONLY = {"superanimal_quadruped"}
PRIVACY_PADDING = (
    0.15  # guard band around a person box, as a share of the box; same as the clip preparation
)


@dataclass
class Detection:
    names: list[str]  # detector keypoint names
    xy: np.ndarray  # (F, J, 2) pixels
    confidence: np.ndarray  # (F, J)
    fps: float
    size: tuple[int, int]
    detector: str
    canonical: bool = False  # names are already canonical keypoints


def video_info(path: Path) -> tuple[float, int, tuple[int, int]]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise MissingData(f"cannot open {path.name}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return float(fps), n, size


def truth_projection(base: Path, source, seed: int, noise_px: float) -> Detection:
    set_id = source.capture_set
    truth = base / "truth" / f"{set_id}.npz"
    if not truth.exists():
        raise MissingData(f"no ground truth for capture set {set_id!r}")
    arrays, _ = io.read_npz(truth)
    info = io.read_json(base / "truth" / f"{set_id}.json")
    names = io.read_json(base / "truth" / "truth.json")["keypoints"]
    exact = arrays[f"{source.view}__kp2d"]
    rng = np.random.default_rng([seed, zlib.crc32(f"{set_id}/{source.view}".encode())])
    xy = exact + noise_px * rng.standard_normal(exact.shape)
    conf = np.clip(0.9 + 0.05 * rng.standard_normal(exact.shape[:2]), 0.5, 1.0)
    drop = rng.random(exact.shape[:2]) < 0.01  # a detector loses a point now and then
    conf[drop] = 0.05
    xy[drop] += 25.0 * rng.standard_normal((int(drop.sum()), 2))
    return Detection(
        names,
        xy,
        conf,
        float(info["fps"]),
        tuple(info["image_size"]),
        "truth_projection",
        canonical=True,
    )


def precomputed(base: Path, source) -> Detection:
    path = base / "keypoints_in" / (Path(source.file).stem + ".npz")
    if not path.exists():
        raise MissingData(f"no precomputed keypoints at {path.name}")
    with np.load(path, allow_pickle=False) as d:
        names = [str(n) for n in d["names"]]
        xy, conf = d["xy"].astype(float), d["confidence"].astype(float)
        detector = str(d["detector"]) if "detector" in d.files else "precomputed"
        canonical = bool(d["canonical"]) if "canonical" in d.files else detector == "precomputed"
    fps, _, size = (
        video_info(base / source.file)
        if (base / source.file).exists()
        else (source.fps or 30.0, 0, (0, 0))
    )
    return Detection(names, xy, conf, float(source.fps or fps), size, detector, canonical=canonical)


_DLC_SCRIPT = """
import sys, json, glob, os
import numpy as np, pandas as pd, deeplabcut
video, out, device = sys.argv[1], sys.argv[2], sys.argv[3]
dest = os.path.dirname(out)
deeplabcut.video_inference_superanimal(
    [video], superanimal_name="superanimal_quadruped", model_name="hrnet_w32",
    detector_name="fasterrcnn_resnet50_fpn_v2", video_adapt=False, dest_folder=dest, device=device,
    plot_trajectories=False, create_labeled_video=False, max_individuals=1,
)
h5 = sorted(glob.glob(os.path.join(dest, os.path.splitext(os.path.basename(video))[0] + "*.h5")))[-1]
df = pd.read_hdf(h5)
parts = list(dict.fromkeys(df.columns.get_level_values("bodyparts")))
cols = df.columns
def col(part, coord):
    sel = [c for c in cols if c[cols.names.index("bodyparts")] == part and c[cols.names.index("coords")] == coord]
    return df[sel[0]].to_numpy(dtype=float)
xy = np.stack([np.stack([col(p, "x"), col(p, "y")], -1) for p in parts], 1)
conf = np.stack([col(p, "likelihood") for p in parts], 1)
np.savez(out, xy=xy, confidence=np.nan_to_num(conf), names=np.array(parts), detector=np.array("superanimal_quadruped"))
"""


def dlc_python() -> str | None:
    """An interpreter that can import DeepLabCut, or None."""
    chosen = os.environ.get("JY_BIO_DLC_PYTHON")
    if chosen and Path(chosen).exists():
        return chosen
    try:
        import deeplabcut  # noqa: F401

        return sys.executable
    except Exception:
        return None


def superanimal(video: Path, work: Path, device: str = "auto") -> Detection:
    python = dlc_python()
    if python is None:
        raise MissingData(
            "the SuperAnimal detector is not installed: set JY_BIO_DLC_PYTHON to an interpreter with "
            "DeepLabCut 3, or provide keypoints_in/<clip>.npz"
        )
    work.mkdir(parents=True, exist_ok=True)
    script = work / "run_superanimal.py"
    script.write_text(_DLC_SCRIPT)
    local = work / video.name
    shutil.copyfile(video, local)
    out = work / (video.stem + ".keypoints.npz")
    last = ""
    for dev in [device] if device != "auto" else ["mps", "cpu"]:  # MPS first, then CPU
        env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
        run = subprocess.run(
            [python, str(script), str(local), str(out), dev],
            capture_output=True,
            text=True,
            env=env,
        )
        if run.returncode == 0 and out.exists():
            with np.load(out, allow_pickle=False) as d:
                names = [str(n) for n in d["names"]]
                xy, conf = d["xy"].astype(float), d["confidence"].astype(float)
            fps, _, size = video_info(video)
            return Detection(names, xy, conf, fps, size, "superanimal_quadruped")
        last = (run.stderr or run.stdout)[-400:]
    raise MissingData(f"the SuperAnimal detector failed on {video.name}: {last}")


def choose(detector: str, base: Path, source) -> str:
    if detector != "auto":
        return detector
    example = base / "example.yaml"
    configured = io.read_yaml(example).get("detector", "auto") if example.exists() else "auto"
    if configured != "auto":
        return configured
    if (base / "keypoints_in" / (Path(source.file).stem + ".npz")).exists():
        return "precomputed"
    return "superanimal_quadruped"


def masked_video(base: Path, source) -> Path:
    """Resolve a prepared clip only inside its declared public directory."""
    base = base.resolve()
    public = (base / source.file).parent
    path = (base / source.file).resolve()
    if (
        not source.public_safe
        or public.name != "public"
        or path.parent != public.resolve()
        or not public.resolve().is_relative_to(base)
        or public.resolve().relative_to(base).parts not in {("media", "public"), ("public",)}
    ):
        raise ValueError(
            f"pass {source.view} must use a file under public/ that is declared safe to publish"
        )
    return path


def detector_video(base: Path, source, cache: Path) -> Path:
    """The copy of a walking pass the keypoint detector reads: people blacked out.

    The published file may show a person who agreed to appear. The detector must still never see
    them, or it can lock onto their legs; the boxes of the sidecar are masked on a private copy.
    """
    video = masked_video(base, source)
    people = io.read_json(base / source.sidecar)["person_boxes"]
    if not any(people):
        return video
    padding = PRIVACY_PADDING
    key = io.hash_obj([io.sha256_file(video), people, padding, "mask-v1"]).split(":")[1][:24]
    out = cache / f"masked-{key}.mp4"
    if out.exists():
        return out
    cache.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps, size = cap.get(cv2.CAP_PROP_FPS), (int(cap.get(3)), int(cap.get(4)))
    tmp = out.with_suffix(".part.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for box in people[i] if i < len(people) else []:
            box = np.asarray(box, dtype=float)
            pad = (box[2:] - box[:2]) * padding + 3
            x0, y0 = np.maximum(np.floor(box[:2] - pad).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(box[2:] + pad).astype(int), size)
            frame[y0:y1, x0:x1] = 0
        writer.write(frame)
        i += 1
    writer.release()
    cap.release()
    tmp.replace(out)
    return out


def showcase_video(base: Path, source) -> Path | None:
    if source.sidecar:
        return masked_video(base, source) if source.owner and source.licence else None
    path = (base / source.file).resolve()
    capture_dirs = [base.resolve(), (base / "media").resolve()]
    if any(path.is_relative_to(d / k) for d in capture_dirs for k in ("raw", "clips")):
        return None
    return path


def detect(detector: str, base: Path, source, seed: int, noise_px: float, cache: Path) -> Detection:
    name = choose(detector, base, source)
    if name == "truth_projection":
        return truth_projection(base, source, seed, noise_px)
    if name == "precomputed":
        return precomputed(base, source)
    if name == "superanimal_quadruped":
        if not (base / source.file).exists():
            raise MissingData(f"media file {source.file} is missing")
        video = detector_video(base, source, cache) if source.sidecar else base / source.file
        key = io.hash_obj([io.sha256_file(video), name, "v1"]).split(":")[1][:24]
        hit = cache / f"{key}.npz"
        if hit.exists():
            with np.load(hit, allow_pickle=False) as d:
                fps, _, size = video_info(video)
                return Detection(
                    [str(n) for n in d["names"]], d["xy"], d["confidence"], fps, size, name
                )
        det = superanimal(video, cache / f"work-{key}")
        cache.mkdir(parents=True, exist_ok=True)
        hit.write_bytes(
            io.npz_bytes({"xy": det.xy, "confidence": det.confidence, "names": np.array(det.names)})
        )
        return det
    raise MissingData(f"unknown keypoint source {name!r}")


def to_canonical(
    det: Detection, mapping: dict[str, str], keypoints: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Detector keypoints mapped to the canonical list; unmapped ones are NaN with confidence 0."""
    F = len(det.xy)
    xy = np.full((F, len(keypoints), 2), np.nan)
    conf = np.zeros((F, len(keypoints)))
    lookup = {n: n for n in det.names} if det.canonical else mapping
    for i, name in enumerate(det.names):
        target = lookup.get(name)
        if target in keypoints:
            j = keypoints.index(target)
            xy[:, j], conf[:, j] = det.xy[:, i], det.confidence[:, i]
    return xy, conf


def smooth_tracks(xy: np.ndarray, conf: np.ndarray, min_conf: float, window: int, max_gap: int):
    """Confidence-weighted smoothing in time.

    Points under ``min_conf`` are treated as missing. Gaps of up to ``max_gap`` frames are bridged
    by the weighted window (with lowered confidence); longer gaps stay marked as NaN.
    Returns smoothed tracks, their confidence and the number of bridged and unbridged frames.
    """
    F, J, _ = xy.shape
    ok = (conf >= min_conf) & np.isfinite(xy).all(-1)
    half = max(1, window // 2)
    reach = max(half, max_gap // 2 + 1)
    offsets = np.arange(-reach, reach + 1)
    kernel = np.exp(-0.5 * (offsets / max(half / 1.5, 0.5)) ** 2)
    w = np.where(ok, conf, 0.0)
    x = np.nan_to_num(xy) * w[..., None]
    pad_w = np.pad(w, ((reach, reach), (0, 0)))
    pad_x = np.pad(x, ((reach, reach), (0, 0), (0, 0)))
    num = sum(k * pad_x[reach + o : reach + o + F] for k, o in zip(kernel, offsets, strict=True))
    den = sum(k * pad_w[reach + o : reach + o + F] for k, o in zip(kernel, offsets, strict=True))
    out = num / np.maximum(den, 1e-12)[..., None]
    # distance to the nearest valid frame decides whether a missing frame is bridged
    idx = np.arange(F)
    dist = np.full((F, J), np.inf)
    gap = np.zeros((F, J), dtype=int)
    for j in range(J):
        valid = idx[ok[:, j]]
        if len(valid):
            pos = np.searchsorted(valid, idx)
            before = valid[np.clip(pos - 1, 0, len(valid) - 1)]
            after = valid[np.clip(pos, 0, len(valid) - 1)]
            dist[:, j] = np.minimum(np.abs(idx - before), np.abs(after - idx))
            inside = (pos > 0) & (pos < len(valid))
            gap[:, j] = np.where(inside, after - before - 1, F)
    bridged = ~ok & (gap <= max_gap) & (den > 1e-9)
    lost = ~ok & ~bridged
    out[lost] = np.nan
    out_conf = np.where(ok, conf, np.where(bridged, min_conf * 0.5 + 0.0 * conf, 0.0))
    return out, out_conf, int(bridged.sum()), int(lost.sum())
