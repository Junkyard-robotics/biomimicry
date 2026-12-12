"""The mean cycle from a motion backbone instead of the single-view lift (docs/method.md, 5.4).

A backbone predicts a 3D pose per frame. For each walking pass its joints that stand for our
keypoints are pulled, in the image plane, towards the detector's 2D keypoints (one scale per pass,
one shift per frame), turned to the walking frame of the view label, centred on the trunk and
scaled to body lengths. Frames are then pooled by gait phase, the same phase the 2D cycles use.
What comes out replaces the fused cycle; the rigid skeleton is fitted to it afterwards, so bone
lengths are those of the skeleton whatever the backbone predicted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from biomimicry.fit import rotations as rot
from biomimicry.subjects import Subject

HEADING = {"side_right": 1.0, "side_left": -1.0}  # travel direction in the image, by view label


def rig_points(pose: np.ndarray, rig_names: list[str], names: list[str], rig: dict[str, str]):
    """(F, J, 3) of our keypoints from the rig joints; NaN where the rig has no stand-in."""
    short = [n.split("_", 1)[1] if n.startswith("Bip01_") else n for n in rig_names]
    out = np.full((len(pose), len(names), 3), np.nan)
    for j, n in enumerate(names):
        if rig.get(n) in short:
            out[:, j] = pose[:, short.index(rig[n])]
    return out


def pull(T: np.ndarray, xy: np.ndarray, conf: np.ndarray, strength: float, min_confidence: float):
    """Move the image-plane part of ``T`` (x right, y up) towards the 2D keypoints (pixels, y down)."""
    T = T.copy()
    u = xy * np.array([1.0, -1.0])
    w = np.where(
        (conf >= min_confidence) & np.isfinite(u).all(-1) & np.isfinite(T).all(-1), 1.0, 0.0
    )
    if w.sum() < 8 * len(T):
        return T, 0.0
    n = np.maximum(w.sum(1, keepdims=True), 1.0)[..., None]
    uc = np.nan_to_num(u) - (w[..., None] * np.nan_to_num(u)).sum(1, keepdims=True) / n
    mean = (w[..., None] * np.nan_to_num(T[..., :2])).sum(1, keepdims=True) / n
    tc = np.nan_to_num(T[..., :2]) - mean
    scale = (w[..., None] * tc * uc).sum() / max((w[..., None] * tc * tc).sum(), 1e-12)
    if scale <= 0:
        return T, 0.0
    wanted = uc / scale + mean
    before = np.sqrt((w * np.sum((wanted - np.nan_to_num(T[..., :2])) ** 2, -1)).sum() / w.sum())
    T[..., :2] += strength * w[..., None] * (wanted - np.nan_to_num(T[..., :2]))
    return T, float(before)


def to_walking_frame(T: np.ndarray, view: str) -> np.ndarray:
    """Camera axes (x right, y up, z towards the camera) to x forward, y left, z up."""
    s = HEADING[view]
    return np.stack([s * T[..., 0], -s * T[..., 2], T[..., 1]], -1)


def pooled(
    passes: list[tuple[np.ndarray, np.ndarray]],
    subject: Subject,
    names: list[str],
    K: int,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean cycle (K, J, 3) in body lengths from (positions (F, J, 3), phase (F,)) of every pass."""
    root = [names.index(k) for k in subject.root.points if k in names]
    ref = [[names.index(k) for k in side] for side in subject.reference]
    total = np.zeros((K, len(names), 3))
    weight = np.zeros((K, len(names)))
    for X, phase in passes:
        have = [j for j in root if np.isfinite(X[:, j]).all()]
        X = X - np.mean(X[:, have], axis=1, keepdims=True)
        length = np.median(np.linalg.norm(X[:, ref[0]].mean(1) - X[:, ref[1]].mean(1), axis=-1))
        X = X * subject.reference_length() / length
        at = (phase % 1.0) * K
        lo = np.floor(at).astype(int) % K
        frac = at - np.floor(at)
        ok = np.isfinite(X).all(-1)
        for f in range(len(X)):
            for k, share in ((lo[f], 1 - frac[f]), ((lo[f] + 1) % K, frac[f])):
                total[k] += np.where(ok[f][:, None], X[f], 0.0) * share
                weight[k] += ok[f] * share
    out = np.full((K, len(names), 3), np.nan)
    grid = np.arange(K)
    for j in range(len(names)):
        seen = weight[:, j] > 1e-6
        if seen.sum() < K // 4:
            continue
        mean = total[seen, j] / weight[seen, j, None]
        for c in range(3):  # empty phase bins are bridged around the cycle
            out[:, j, c] = np.interp(grid, grid[seen], mean[:, c], period=K)
    present = np.isfinite(out).all((0, 2))
    out[:, present] = rot.periodic_smooth(out[:, present], cutoff)
    return out, weight


def cycle(project, capture, cycles: dict, shifts: np.ndarray, subject: Subject, names: list[str],
          K: int, params: dict, min_confidence: float, progress) -> tuple[np.ndarray, np.ndarray, dict]:  # fmt: skip
    from biomimicry.adapters import mocapanything
    from biomimicry.capture import detectors, pass_keypoints

    rig = subject.benchmark["backbone_rig"]
    by_file = {s.file: s for s in project.active_sources()}
    passes, info = [], {}
    for i, cv in enumerate(capture.views):
        if cv.view not in HEADING:
            raise ValueError(f"the backbone path reads side views only, not {cv.view!r}")
        c = cycles[cv.view]
        files = cv.passes or [cv.file]
        for n, file in enumerate(files):
            key = f"pass_phase__{n}" if f"pass_phase__{n}" in c or len(files) > 1 else "phase"
            if key not in c:
                continue  # no complete cycle in this pass: it has no phase to pool by
            source = by_file[file]
            progress(f"backbone: {file}")
            video = (detectors.detector_video(project.media_dir, source, project.path("cache/keypoints"))
                     if source.sidecar else project.media_dir / file)  # fmt: skip
            boxes = project.media_dir / source.sidecar if source.sidecar else None
            motion = mocapanything.run(
                Path(video), project.path("cache/backbone"), fps=0.0, boxes=boxes
            )
            kp = project.load_arrays(pass_keypoints.artifact(cv.view, n))
            used = [f for f in motion.frames if f < len(kp["raw_xy"])]
            T = rig_points(motion.pose[: len(used)], motion.names, names, rig)
            T, gap = pull(
                T,
                kp["raw_xy"][used],
                kp["raw_confidence"][used],
                float(params["backbone_pull"]),
                min_confidence,
            )
            phase = c[key][used] + float(shifts[i])
            X = to_walking_frame(T, cv.view)
            left = [
                names.index(a)
                for a, _ in subject.symmetry
                if np.isfinite(X[:, names.index(a)]).all()
            ]
            right = [
                names.index(b)
                for _, b in subject.symmetry
                if np.isfinite(X[:, names.index(b)]).all()
            ]
            info[file] = {"frames": len(used), "seconds": round(motion.seconds, 1), "device": motion.device,
                          "image_plane_gap_before_pull": round(gap, 4),
                          "left_is_left": bool(np.nanmean(X[:, left, 1]) > np.nanmean(X[:, right, 1]))}  # fmt: skip
            passes.append((X, phase))
    if not passes:
        raise ValueError("no pass has a complete cycle to pool the backbone's poses by")
    X, weight = pooled(passes, subject, names, K, float(params["smooth_cutoff_harmonic"]))
    return X, weight, info
