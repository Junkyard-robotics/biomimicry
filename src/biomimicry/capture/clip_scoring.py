"""Tracking, pass segmentation and box-based walking measurements."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import detrend, find_peaks, savgol_filter


@dataclass(frozen=True)
class Thresholds:
    detector_class: str
    detect_every: int = 3
    detector_floor: float = 0.08
    subject_confidence: float = 0.32
    person_confidence: float = 0.20
    track_gap_s: float = 0.25
    tracking_distance: float = 0.45
    min_track_s: float = 0.25
    margin: float = 0.03
    moving_box_lengths_s: float = 0.25
    motion_smoothing_s: float = 0.19
    min_pass_s: float = 0.45
    end_trim_s: float = 0.4
    speed_deviation: float = 0.20
    min_cycles: int = 2
    period_s: tuple[float, float] = (0.48, 1.25)
    min_periodicity: float = 0.20
    max_occlusion: float = 0.15
    max_height_change: float = 0.10
    max_length_change: float = 0.10
    head_change: float = 0.06
    foreground_threshold: int = 22
    privacy_padding: float = 0.15
    relaxation: float = 0.05
    preferred_cycles: int = 3  # passes with fewer are kept only when a side has too few, and marked
    passes_per_side: int = 3
    short_min_cycles: int = (
        0  # last resort: in-frame fragments, cycles counted later from keypoints
    )
    short_end_trim_s: float = 0.1


@dataclass
class Pass:
    start: int
    end: int
    side: str
    trim_start: int
    trim_end: int
    scores: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    heads: list[bool] = field(default_factory=list)
    occluded: list[bool] = field(default_factory=list)
    filename: str = ""
    rank: int | None = None


def runs(a: np.ndarray):
    edges = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    return ((int(i), int(j), a[i]) for i, j in pairwise(edges) if i < j)


def associate(rows: np.ndarray, max_gap: int, distance: float) -> list[np.ndarray]:
    """One-to-one assignment against a short constant-velocity prediction."""
    tracks: list[list[np.ndarray]] = []
    active: list[int] = []
    for frame in np.unique(rows[:, 0]):
        found = rows[rows[:, 0] == frame]
        active = [j for j in active if frame - tracks[j][-1][0] <= max_gap]
        costs = np.full((len(active), len(found)), 1e6)
        for i, j in enumerate(active):
            last = tracks[j][-1]
            box = last[2:6]
            size = box[2:] - box[:2]
            predicted = box
            if len(tracks[j]) > 1:
                prev = tracks[j][-2]
                velocity = (box - prev[2:6]) / (last[0] - prev[0])
                predicted = box + velocity * min(frame - last[0], max_gap / 3)
            delta = (
                np.linalg.norm(
                    (found[:, 2:6] - predicted) / np.tile(np.maximum(8, size), 2), axis=1
                )
                / 2
            )
            costs[i] = np.where(delta <= distance, delta, 1e6)
        used = set()
        ii, jj = linear_sum_assignment(costs)
        for i, k in zip(ii, jj, strict=True):
            if costs[i, k] < 1e6:
                tracks[active[i]].append(found[k])
                used.add(k)
        for k, row in enumerate(found):
            if k not in used:
                active.append(len(tracks))
                tracks.append([row])
    return [np.asarray(track) for track in tracks]


def subject_track(rows: np.ndarray, count: int, fps: float, cfg: Thresholds) -> np.ndarray:
    tracks = associate(
        rows[(rows[:, 1] == 0) & (rows[:, -1] >= cfg.subject_confidence)],
        round(cfg.track_gap_s * fps),
        cfg.tracking_distance,
    )
    tracks = [t for t in tracks if len(t) * cfg.detect_every >= cfg.min_track_s * fps]
    path = np.full((count, 5), np.nan)
    if not tracks:
        return path
    # A walk can leave the frame and re-enter. Retain the longest track, then add
    # compatible non-overlapping fragments; never switch to a simultaneous animal.
    tracks.sort(key=lambda t: (-(t[-1, 0] - t[0, 0]), -t[:, -1].mean(), t[0, 0]))
    anchor = tracks[0]
    typical = np.median(anchor[:, 4:6] - anchor[:, 2:4], axis=0)
    for track in tracks:
        start, end = int(track[0, 0]), int(track[-1, 0]) + 1
        if np.isfinite(path[start:end, 0]).any():
            continue
        size = np.median(track[:, 4:6] - track[:, 2:4], axis=0)
        if np.max(np.abs(np.log(np.maximum(size, 1) / np.maximum(typical, 1)))) > np.log(2):
            continue
        path[start:end] = np.column_stack(
            [np.interp(np.arange(start, end), track[:, 0], track[:, k]) for k in range(2, 7)]
        )
    return path


def people_tracks(rows: np.ndarray, count: int, fps: float, cfg: Thresholds) -> list[list]:
    tracks = associate(
        rows[(rows[:, 1] == 1) & (rows[:, -1] >= cfg.person_confidence)],
        round(fps * cfg.track_gap_s),
        cfg.tracking_distance,
    )
    output: list[list] = [[] for _ in range(count)]
    for t in tracks:
        start = max(0, int(t[0, 0]) - cfg.detect_every + 1)
        end = min(count, int(t[-1, 0]) + cfg.detect_every)
        interpolated = np.column_stack(
            [np.interp(np.arange(start, end), t[:, 0], t[:, k]) for k in range(2, 6)]
        )
        for i, box in enumerate(interpolated, start):
            output[i].append(box)
    return output


def find_passes(
    track: np.ndarray,
    size: tuple[int, int],
    fps: float,
    cfg: Thresholds,
) -> tuple[list[Pass], np.ndarray, np.ndarray]:
    passes = []
    speed = np.full(len(track), np.nan)
    smooth = track.copy()
    w, h = size
    for start, end, valid in runs(np.isfinite(track[:, 0])):
        if not valid or end - start < 3:
            continue
        boxes = track[start:end, :4]
        sigma = fps * cfg.motion_smoothing_s
        # Linear padding for velocity helps preserve a steady approach to the frame edge.
        window = min((end - start - 1) // 2 * 2 + 1, 2 * round(sigma * 2) + 1)
        if window < 5:
            continue
        centre = (boxes[:, 0] + boxes[:, 2]) / 2
        velocity = savgol_filter(centre, window, 2, deriv=1) * fps
        speed[start:end] = velocity
        smooth[start:end, :4] = gaussian_filter1d(
            median_filter(boxes, size=(max(1, round(fps * 0.10) | 1), 1)),
            sigma,
            axis=0,
            mode="nearest",
        )
        inside = (
            (boxes[:, 0] >= w * cfg.margin)
            & (boxes[:, 2] <= w * (1 - cfg.margin))
            & (boxes[:, 1] >= h * cfg.margin)
            & (boxes[:, 3] <= h * (1 - cfg.margin))
        )
        min_speed = cfg.moving_box_lengths_s * np.median(boxes[:, 2] - boxes[:, 0])
        direction = np.where(inside & (np.abs(velocity) >= min_speed), np.sign(velocity), 0)
        for a, b, d in runs(direction):
            if d == 0 or b - a < fps * cfg.min_pass_s:
                continue
            side = "side_right" if d > 0 else "side_left"
            edge = round(fps * cfg.end_trim_s)
            left, right = a + edge, b - edge
            p = Pass(start + a, start + b, side, start + left, start + right)
            if left >= right:
                p.reasons.append("too short after end trim")
            else:
                mid = np.median(velocity[left:right])
                steady = np.abs(velocity[left:right] / mid - 1) <= cfg.speed_deviation
                good = [(x, y) for x, y, ok in runs(steady) if ok]
                if good:
                    x, y = max(good, key=lambda span: span[1] - span[0])
                    p.trim_start, p.trim_end = start + left + x, start + left + y
                    p.scores["median_speed_px_s"] = abs(mid)
                    p.scores["speed_steadiness"] = float(
                        1 - np.mean(np.abs(velocity[left + x : left + y] / mid - 1))
                    )
                else:
                    p.reasons.append("no steady speed interval")
            passes.append(p)
    return passes, smooth, speed


def foreground(frame: np.ndarray, background: np.ndarray, box: np.ndarray, threshold: int):
    x0, y0, x1, y1 = box.astype(int)
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray, background[y0:y1, x0:x1])
    mask = np.uint8(diff >= threshold)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.resize(mask.astype(np.float32), (48, 32), interpolation=cv2.INTER_AREA)


def image_features(frame, background, box, side, people, cfg):
    silhouette = foreground(frame, background, box, cfg.foreground_threshold)
    if side == "side_left":
        silhouette = silhouette[:, ::-1]
    # The middle band tracks the visible torso. Full box width is influenced by the
    # head and tail, even when the trunk stays parallel to the camera.
    columns = np.flatnonzero(silhouette[10:21].mean(axis=0) > 0.35)
    trunk_width = float(np.ptp(columns) * (box[2] - box[0]) / 48) if len(columns) > 1 else np.nan
    precise = frame.copy() if people else frame
    for person in people:
        x0, y0, x1, y1 = person.astype(int)
        area = precise[y0:y1, x0:x1]
        area[:] = background[y0:y1, x0:x1, None]
    mask = foreground(precise, background, box, cfg.foreground_threshold)
    if side == "side_left":
        mask = mask[:, ::-1]
    # Dog silhouette features in box coordinates. The forward upper region is a head proxy.
    legs = cv2.resize(mask[17:], (12, 5), interpolation=cv2.INTER_AREA).ravel()
    trunk, head = silhouette[9:19, 12:34], silhouette[:15, 24:]
    positions = []
    for region, offset in [(trunk, (12, 9)), (head, (24, 0))]:
        yy, xx = np.indices(region.shape)
        total = region.sum()
        positions.append(
            np.array([(region * xx).sum(), (region * yy).sum()]) / total + offset
            if total >= 4
            else np.full(2, np.nan)
        )
    return legs, (positions[1] - positions[0]) / [48, 32], trunk_width


def periodicity(signal: np.ndarray, fps: float, cfg: Thresholds) -> tuple[float, float]:
    """Choose a repeat interval in the configured stride band from spatial leg features."""
    lo, hi = [round(t * fps) for t in cfg.period_s]
    hi = min(hi, (len(signal) - 1) // 2)
    if hi <= lo:
        return np.nan, 0.0
    x = detrend(gaussian_filter1d(signal, max(0.5, fps * 0.035), axis=0), axis=0)
    cor = []
    for lag in range(lo - 1, hi + 2):
        a, b = x[:-lag], x[lag:]
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        cor.append(float(np.sum(a * b) / norm) if norm > 1e-8 else 0.0)
    peaks = find_peaks(cor)[0]
    if not len(peaks):
        return np.nan, max(0.0, max(cor[1:-1]))
    k = int(peaks[np.argmax(np.asarray(cor)[peaks])])
    return (lo + k - 1) / fps, cor[k]


def overlaps(box: np.ndarray, other: np.ndarray) -> bool:
    return bool(np.all(np.minimum(box[2:], other[2:]) > np.maximum(box[:2], other[:2])))


def variation(x: np.ndarray) -> float:
    return float(np.ptp(np.percentile(x, [10, 90])) / np.median(x))


def score(p: Pass, features, track, smooth, people, fps, cfg: Thresholds, shoulder_height):
    a, b = p.trim_start, p.trim_end
    if b <= a or p.reasons:
        return
    boxes = smooth[a:b, :4]
    wh = boxes[:, 2:] - boxes[:, :2]
    lower = track[a:b, :4].copy()
    lower[:, 1] = (lower[:, 1] + lower[:, 3]) / 2
    p.occluded = [
        any(overlaps(box, person) for person in actual)
        for box, actual in zip(lower, people[a:b], strict=True)
    ]
    legs, head, trunk = [np.asarray(x) for x in zip(*features, strict=True)]
    head_valid = np.isfinite(head).all(1)
    median = np.median(head[head_valid], axis=0) if head_valid.any() else np.full(2, np.nan)
    p.heads = (np.linalg.norm(head - median, axis=1) > cfg.head_change).tolist()
    period, repeat = periodicity(legs, fps, cfg)
    cycles = (b - a) / (fps * period) if np.isfinite(period) else 0.0
    observed = np.flatnonzero(np.isfinite(trunk))
    length = wh[:, 0]
    if len(observed) >= len(trunk) * 0.7:
        length = gaussian_filter1d(
            np.interp(np.arange(len(trunk)), observed, trunk[observed]),
            cfg.motion_smoothing_s * fps,
            mode="nearest",
        )
    p.scores.update(
        duration_s=(b - a) / fps,
        period_s=period,
        period_from=None,
        box_length_px=float(np.median(wh[:, 0])),
        periodicity=repeat,
        estimated_cycles=cycles,
        full_cycles=int(cycles),
        height_change=variation(wh[:, 1]),
        length_change=variation(length),
        occlusion=np.mean(p.occluded),
        detection_confidence=np.median(track[a:b, 4]),
        head_turn_fraction=np.mean(p.heads),
        head_proxy_coverage=np.mean(head_valid),
        shoulder_height_px=None,
        metres_per_pixel=None,
    )
    if shoulder_height is not None:
        # With boxes alone the withers are estimated from the subject template's standing ratio.
        height_m, ratio = shoulder_height
        p.scores["shoulder_height_px"] = np.median(wh[:, 1]) * ratio
        p.scores["metres_per_pixel"] = height_m / p.scores["shoulder_height_px"]


def rejection(p: Pass, cfg: Thresholds) -> list[str]:
    s = p.scores
    bad = list(p.reasons)
    if bad:
        return bad
    own = s.get("period_from") is None  # a period taken from other passes has no repeat score
    if cfg.min_cycles > 0 and (
        s["full_cycles"] < cfg.min_cycles or (own and s["periodicity"] < cfg.min_periodicity)
    ):
        bad.append(f"fewer than {cfg.min_cycles} supported gait cycle(s)")
    for name, limit, label in [
        ("height_change", cfg.max_height_change, "box-height change"),
        ("length_change", cfg.max_length_change, "apparent body-length change"),
        ("occlusion", cfg.max_occlusion, "lower-body occlusion"),
    ]:
        if s[name] >= limit and not (name != "occlusion" and s.get("straightness_reviewed")):
            bad.append(f"{label} at or above {limit:.0%}")
    return bad
