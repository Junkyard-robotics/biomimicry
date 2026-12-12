"""The three candidates of the bake-off, each reduced to leg chains per frame.

A  the single-view rule of the first release: detector keypoints, unseen joints placed by rule, the
   sagittal lift with the template for the direction the camera cannot see. Frame by frame: the
   clips of the reference sets are shorter than the cycles the first release pools.
B  MoCapAnything V2 positions, as predicted.
C  B made rigid and corrected by the detector's 2D keypoints: the predicted positions, moved in the
   image plane towards the detections, are tracked by a fixed-length skeleton with mink.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from biomimicry.adapters import mink_ik, mocapanything
from biomimicry.bench import score
from biomimicry.bench.sets import Clip
from biomimicry.capture import cycle as cyc
from biomimicry.capture import detectors, unseen
from biomimicry.capture.cameras import VIEW_LABELS, look_rotation
from biomimicry.capture.fusion import ViewCycle, lift_single
from biomimicry.fit import rotations as rot
from biomimicry.project import io
from biomimicry.project.params import DEFAULTS
from biomimicry.subjects import Subject

DETECTOR = "superanimal_quadruped"


def keypoints(clip: Clip, subject: Subject, names: list[str]):
    """Detector keypoints of the clip on our names: raw (seen only) and completed, in pixels."""
    hit = clip.dir / f"keypoints-{io.sha256_file(clip.video)[:10]}.npz"
    old = clip.dir / "keypoints.npz"  # written before the cache carried the hash of the clip
    if not hit.exists() and old.exists():
        with np.load(old, allow_pickle=False) as d:
            if len(d["xy"]) == len(clip.ref):
                old.rename(hit)
    if hit.exists():
        with np.load(hit, allow_pickle=False) as d:
            det = detectors.Detection(
                [str(n) for n in d["names"]], d["xy"], d["confidence"], clip.fps, (0, 0), DETECTOR
            )
    else:
        if not os.environ.get("JY_BIO_DLC_PYTHON"):
            os.environ["JY_BIO_DLC_PYTHON"] = str(
                Path.home() / "junkyard-study" / "dlc" / "venv" / "bin" / "python"
            )
        det = detectors.superanimal(clip.video, clip.dir / "detector")
        np.savez(hit, names=np.array(det.names), xy=det.xy, confidence=det.confidence)
    p = DEFAULTS["keypoints"]
    rules = subject.detectors[DETECTOR]
    raw_xy, raw_conf = detectors.to_canonical(det, rules["map"], names)
    seen = np.where(raw_conf >= float(p["min_confidence"]), raw_conf, 0)
    xy, conf, _ = unseen.place(
        names, raw_xy, seen, subject.rest, rules["infer"], list(subject.end_effectors), {}
    )
    xy, conf, _, _ = detectors.smooth_tracks(xy, conf, float(p["min_confidence"]), int(p["smooth_window_frames"]),
                                             int(p["max_gap_frames"]))  # fmt: skip
    return raw_xy, seen, xy, conf


def candidate_a(clip: Clip, subject: Subject, names: list[str], kp) -> np.ndarray | None:
    _, _, xy, conf = kp
    root = [
        names.index(n) for n in subject.root.points if (conf[:, names.index(n)] > 0).mean() > 0.2
    ]
    if len(root) < 2:
        return None
    tracks, _, _ = cyc.normalise(np.where((conf > 0)[..., None], xy, np.nan), conf, root)
    view = ViewCycle(clip.view, tracks, conf, look_rotation(*VIEW_LABELS[clip.view]), 1.0)
    X = lift_single(view, subject, names).X
    X[~(conf > 0) | ~np.isfinite(tracks).all(-1)] = np.nan
    return score.chains(X, names, subject.benchmark["chains"]["own"])


def backbone(clip: Clip) -> mocapanything.Motion:
    return mocapanything.run(
        clip.video, clip.dir / "backbone", fps=clip.backbone_fps, boxes=clip.boxes
    )


def spread(chain: np.ndarray, frames: list[int], total: int) -> np.ndarray:
    out = np.full((total, *chain.shape[1:]), np.nan)
    ok = [i for i, f in enumerate(frames) if f < total]
    out[[frames[i] for i in ok]] = chain[ok]
    return out


def candidate_b(clip: Clip, subject: Subject, motion: mocapanything.Motion) -> np.ndarray:
    layout = subject.benchmark["chains"]["backbone"]
    return spread(score.chains(motion.pose, motion.names, layout), motion.frames, len(clip.ref))


def rig_points(motion: mocapanything.Motion, names: list[str], rig: dict[str, str]) -> np.ndarray:
    """The backbone's joints that stand for our keypoints (``benchmark.backbone_rig`` of the subject)."""
    short = [n.split("_", 1)[1] if n.startswith("Bip01_") else n for n in motion.names]
    return np.stack([motion.pose[:, short.index(rig[n])] for n in names], axis=1)


def candidate_c(clip: Clip, subject: Subject, names: list[str], kp, motion: mocapanything.Motion,
                pull: float = 0.7, min_confidence: float = 0.5) -> np.ndarray:  # fmt: skip
    raw_xy, seen, _, _ = kp
    T = rig_points(
        motion, names, subject.benchmark["backbone_rig"]
    )  # x image right, y up, z towards the camera
    used = [f for f in motion.frames if f < len(raw_xy)]
    T = T[: len(used)]
    # 2D evidence: one scale for the clip, one shift per frame, then pull the image-plane part
    u = raw_xy[used] * np.array([1.0, -1.0])
    w = np.where((seen[used] >= min_confidence) & np.isfinite(u).all(-1), 1.0, 0.0)
    if w.sum() > 8 * len(used):
        n = np.maximum(w.sum(1, keepdims=True), 1.0)[..., None]
        uc = np.nan_to_num(u) - (w[..., None] * np.nan_to_num(u)).sum(1, keepdims=True) / n
        mean = (w[..., None] * T[..., :2]).sum(1, keepdims=True) / n
        tc = T[..., :2] - mean
        scale = (w[..., None] * tc * uc).sum() / (w[..., None] * tc * tc).sum()
        if scale > 0:
            wanted = uc / scale + mean
            T[..., :2] += pull * w[..., None] * (wanted - T[..., :2])
    if clip.fps >= 20 and len(T) >= 9:
        T = savgol_filter(T, 7, 2, axis=0)
    # to our axes (z up), then one rigid turn for the clip so that the trunk sits like the template
    T = T[..., [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    trunk = [names.index(n) for n in subject.root.points]
    template = np.array([subject.rest[n] for n in names], dtype=float)
    turn, _ = rot.kabsch(
        template[trunk] - template[trunk].mean(0), T[0, trunk] - T[0, trunk].mean(0)
    )
    T = (T - T[:1, trunk].mean(1, keepdims=True)) @ turn
    # a rest pose with the bone lengths of this clip: trunk scaled, each bone at its median length
    body = np.median(np.linalg.norm(T[:, trunk[:2]].mean(1) - T[:, trunk[2:4]].mean(1), axis=-1))
    rest = {
        n: template[names.index(n)] * body / subject.reference_length() for n in subject.root.points
    }
    for link in subject.links:
        if link.parent is None:
            continue
        o, t = names.index(link.origin), names.index(link.tip)
        length = np.median(np.linalg.norm(T[:, t] - T[:, o], axis=-1))
        rest[link.tip] = rest[link.origin] + rot.unit(template[t] - template[o]) * length
    fit = mink_ik.solve(subject, names, rest, T)
    return spread(
        score.chains(fit.positions, names, subject.benchmark["chains"]["own"]), used, len(clip.ref)
    )
