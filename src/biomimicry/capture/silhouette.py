"""Body-segment widths from silhouettes, by simple background subtraction.

The background colour of every image row is taken from the left and right borders of that row,
which copes with a plain wall above a plain floor. For each bone, the silhouette is measured
across the bone at its middle; the half-width over the bone's image length is kept, so no camera
scale is needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def subject_mask(frame: np.ndarray, threshold: float = 28.0, border: int = 12) -> np.ndarray:
    f = frame.astype(np.float32)
    edge = np.concatenate([f[:, :border], f[:, -border:]], axis=1)
    background = np.median(edge, axis=1)[:, None, :]
    return np.linalg.norm(f - background, axis=-1) > threshold


def _half_width(
    mask: np.ndarray, mid: np.ndarray, normal: np.ndarray, limit: float
) -> float | None:
    h, w = mask.shape
    reach = []
    for sign in (1.0, -1.0):
        d = 0.0
        while d < limit:
            x, y = mid + sign * (d + 1.0) * normal
            if (
                not (0 <= int(round(y)) < h and 0 <= int(round(x)) < w)
                or not mask[int(round(y)), int(round(x))]
            ):
                break
            d += 1.0
        if d >= limit:
            return None  # ran into another body part
        reach.append(d)
    if not mask[int(np.clip(round(mid[1]), 0, h - 1)), int(np.clip(round(mid[0]), 0, w - 1))]:
        return None
    return (reach[0] + reach[1] + 1.0) / 2.0


def width_ratios(video: Path, xy: np.ndarray, conf: np.ndarray, bones: dict[str, tuple[np.ndarray, np.ndarray]],
                 frames: int = 24) -> dict[str, tuple[float, float, int]]:  # fmt: skip
    """Per bone: median of (half-width / bone image length), its spread and the sample count.

    ``bones`` maps a name to two index arrays; each end of the bone is the mean of the keypoints
    listed (so the trunk can run from the shoulder line to the hip line).
    """
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(np.unique(np.linspace(0, min(total, len(xy)) - 1, frames).astype(int)).tolist())
    ends = {}
    for name, (ia, ib) in bones.items():
        ok = (conf[:, ia] > 0).all(1) & (conf[:, ib] > 0).all(1)
        a, b = np.nanmean(xy[:, ia], axis=1), np.nanmean(xy[:, ib], axis=1)
        length = np.where(ok, np.linalg.norm(b - a, axis=-1), np.nan)
        ends[name] = (a, b, length, np.nanmax(length) if np.isfinite(length).any() else np.nan)
    samples: dict[str, list[float]] = {n: [] for n in bones}
    index = 0
    while index <= max(wanted, default=-1):
        okay, frame = cap.read()
        if not okay:
            break
        if index in wanted:
            mask = subject_mask(frame)
            for name, (a, b, length, longest) in ends.items():
                L = length[index]
                if not np.isfinite(L) or 0.75 * longest > L or L < 6:
                    continue  # foreshortened or unseen in this frame
                d = (b[index] - a[index]) / L
                hw = _half_width(
                    mask, (a[index] + b[index]) / 2, np.array([-d[1], d[0]]), limit=1.2 * L
                )
                if hw is not None:
                    samples[name].append(hw / L)
        index += 1
    cap.release()
    return {
        n: (float(np.median(v)), float(np.std(v)), len(v))
        for n, v in samples.items()
        if len(v) >= 3
    }
