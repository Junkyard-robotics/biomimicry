"""Cycle extraction and phase alignment.

A periodic motion filmed from any direction is reduced to one canonical cycle:

1. the period comes from the summed autocorrelation of the phase signals (the end effectors
   seen from the trunk), the phase from their common analytic signal;
2. every keypoint track is resampled on ``samples`` phase steps and averaged over all complete
   cycles, the spread across cycles being kept as uncertainty;
3. phase zero is moved to the touchdown of the reference end effector, so separately filmed
   views line up.

The functions work on tracks of any dimension, so the same code serves 2D views (modes A and C)
and triangulated 3D tracks (mode B).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert

from biomimicry.fit import rotations as rot


def fill_gaps(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN along axis 0 (ends held), for signal analysis only."""
    x = np.array(x, dtype=float)
    flat = x.reshape(len(x), -1)
    idx = np.arange(len(x))
    for c in range(flat.shape[1]):
        ok = np.isfinite(flat[:, c])
        if ok.sum() >= 2:
            flat[:, c] = np.interp(idx, idx[ok], flat[ok, c])
        else:
            flat[:, c] = 0.0
    return flat.reshape(x.shape)


def normalise(
    xy: np.ndarray,
    conf: np.ndarray,
    root_idx: list[int],
    period_frames: float | None = None,
    rescale: bool = True,
):
    """Centre every frame on the root points and divide by a slowly varying size.

    Returns the normalised tracks, the centre (F, D) and the size (F,). A root point missing in a
    frame does not move the centre: each point votes with its usual offset removed.
    """
    pts = np.where((conf > 0)[..., None], xy, np.nan)
    root = pts[:, root_idx]
    centre = np.nanmean(root, axis=1)
    for _ in range(2):
        offset = np.nanmedian(root - centre[:, None], axis=0)
        centre = np.nanmean(root - offset[None], axis=1)
    centre = fill_gaps(centre)
    size = np.sqrt(np.nanmean(np.sum((root - centre[:, None]) ** 2, -1), axis=1))
    size = fill_gaps(size)
    win = int(max(5, round(1.5 * period_frames))) if period_frames else max(5, len(size) // 4)
    win = min(win | 1, len(size) - (1 - len(size) % 2))
    pad = np.pad(size, win // 2, mode="edge")
    size = np.array([np.median(pad[i : i + win]) for i in range(len(size))])
    if not rescale:  # metric tracks (calibrated views): centre only
        size = np.ones_like(size)
    return (pts - centre[:, None]) / size[:, None, None], centre, size


def estimate_period(signals: np.ndarray, min_frames: float = 6.0) -> tuple[float, float]:
    """Period in frames from the summed autocorrelation, and the height of its peak (0..1)."""
    x = fill_gaps(signals)
    x = x - x.mean(0)
    n = len(x)
    spec = np.fft.rfft(x, n=2 * n, axis=0)
    acf = np.fft.irfft(np.abs(spec) ** 2, axis=0)[:n].sum(1)
    acf = acf / np.maximum(acf[0], 1e-12) * n / np.maximum(n - np.arange(n), 1)  # unbiased
    hi = n // 2
    lo = int(min_frames)
    below = np.flatnonzero(acf[:hi] < 0.3)
    if len(below):
        lo = max(lo, int(below[0]))
    peaks = [i for i in range(max(lo, 1), hi - 1) if acf[i] >= acf[i - 1] and acf[i] > acf[i + 1]]
    if not peaks:
        return short_clip_period(x, max(lo, 1))
    best = max(acf[i] for i in peaks)
    i = next(i for i in peaks if acf[i] >= 0.85 * best)
    denom = acf[i - 1] - 2 * acf[i] + acf[i + 1]
    shift = 0.5 * (acf[i - 1] - acf[i + 1]) / denom if abs(denom) > 1e-12 else 0.0
    return float(i + shift), float(min(1.0, acf[i]))


def short_clip_period(x: np.ndarray, lo: int, min_overlap: float = 0.2) -> tuple[float, float]:
    """Period of a clip shorter than two cycles, from how well it repeats itself after a lag.

    The autocorrelation needs two periods. Here the clip is compared with itself shifted by every
    lag that still leaves ``min_overlap`` of it in common; the mismatch is divided by the energy of
    the two overlapping parts, so it is 0 for an exact repeat and near 1 for unrelated motion.
    """
    n = len(x)
    hi = int(np.floor(n * (1.0 - min_overlap)))
    if hi - lo < 3:
        return float("nan"), 0.0
    lags = np.arange(lo, hi + 1)
    d = np.ones(len(lags))
    for k, lag in enumerate(lags):
        a, b = x[:-lag], x[lag:]
        a, b = a - a.mean(0), b - b.mean(0)  # each part about its own mean: drift does not count
        energy = float(np.sum(a * a) + np.sum(b * b))
        if energy > 1e-12:
            d[k] = float(np.sum((b - a) ** 2)) / energy
    dips = [k for k in range(1, len(d) - 1) if d[k] <= d[k - 1] and d[k] < d[k + 1]]
    if not dips:
        return float("nan"), 0.0
    best = min(d[k] for k in dips)
    if best > 0.5:  # the clip does not repeat itself
        return float("nan"), 0.0
    k = next(k for k in dips if d[k] <= best + 0.1)
    denom = d[k - 1] - 2 * d[k] + d[k + 1]
    shift = 0.5 * (d[k - 1] - d[k + 1]) / denom if abs(denom) > 1e-12 else 0.0
    return float(lags[k] + shift), float(max(0.0, 1.0 - d[k]))


def phase_track(signals: np.ndarray, period_frames: float) -> np.ndarray:
    """Unwrapped phase in cycles for every frame, from the common analytic signal."""
    x = fill_gaps(signals)
    x = x - x.mean(0)
    n = len(x)
    pad = int(round(period_frames))  # mirror padding tames the ends of the Hilbert transform
    xp = np.concatenate([2 * x[:1] - x[pad:0:-1], x, 2 * x[-1:] - x[-2 : -pad - 2 : -1]], 0)
    freqs = np.fft.rfftfreq(len(xp))
    f0 = 1.0 / period_frames
    band = (freqs > 0.6 * f0) & (freqs < 1.5 * f0)
    xb = np.fft.irfft(np.fft.rfft(xp, axis=0) * band[:, None], n=len(xp), axis=0)
    z = hilbert(xb, axis=0)
    cov = z.conj().T @ z
    _, vecs = np.linalg.eigh(cov)
    common = z @ vecs[:, -1]  # eigenvector ~ conj(amplitudes): channels add in phase
    phase = np.unwrap(np.angle(common))[pad : pad + n] / (2 * np.pi)
    if phase[-1] < phase[0]:
        phase = -phase
    return np.maximum.accumulate(slow_part(phase, period_frames))


def slow_part(phase: np.ndarray, period_frames: float) -> np.ndarray:
    """A steady gait changes speed slowly: keep the trend of the phase over about one period."""
    n = len(phase)
    t = np.arange(n)
    line = np.polyval(np.polyfit(t, phase, 1), t)
    win = int(min(max(3, round(period_frames)) | 1, n - (1 - n % 2)))
    dev = np.pad(phase - line, win // 2, mode="reflect")
    kernel = np.hanning(win + 2)[1:-1]
    return line + np.convolve(dev, kernel / kernel.sum(), mode="valid")


def refine_phase(
    signals: np.ndarray,
    phase: np.ndarray,
    period_frames: float,
    samples: int = 64,
    reach: float = 0.12,
) -> np.ndarray:
    """Sharpen a phase track by matching every frame to the cycle template it produced."""
    x = fill_gaps(signals)
    n = len(x)
    for _ in range(2):
        bins = np.floor(np.mod(phase, 1.0) * samples).astype(int)
        template = np.stack(
            [
                x[bins == b].mean(0) if (bins == b).any() else np.full(x.shape[1], np.nan)
                for b in range(samples)
            ]
        )
        template = rot.periodic_lowpass(
            fill_gaps(np.concatenate([template] * 3))[samples : 2 * samples], 12
        )
        offsets = np.linspace(-reach, reach, 25)
        cost = np.stack(
            [
                np.sum((rot.periodic_interp(template, phase + o + 0.5 / samples) - x) ** 2, -1)
                for o in offsets
            ],
            1,
        )
        i = np.clip(np.argmin(cost, 1), 1, len(offsets) - 2)
        r = np.arange(n)
        a, b, c = cost[r, i - 1], cost[r, i], cost[r, i + 1]
        frac = np.where(np.abs(a - 2 * b + c) > 1e-12, 0.5 * (a - c) / (a - 2 * b + c), 0.0)
        best = offsets[i] + np.clip(frac, -1, 1) * (offsets[1] - offsets[0])
        phase = np.maximum.accumulate(slow_part(phase + best, period_frames))
    return phase


@dataclass
class Cycle:
    mean: np.ndarray  # (K, J, D)
    spread: np.ndarray  # (K, J) spread across cycles
    weight: np.ndarray  # (K, J) mean confidence times the share of cycles that saw the point
    stack: np.ndarray  # (C, K, J, D) every complete cycle
    stack_weight: np.ndarray  # (C, K, J)
    phase: np.ndarray  # (F,) unwrapped phase of every frame, zero at the anchor
    period_frames: float
    cycles: float  # complete cycles and fractions covered by the clip
    periodicity: float


def resample_cycles(
    tracks: np.ndarray,
    conf: np.ndarray,
    phase: np.ndarray,
    samples: int,
    max_gap: int = 5,
    excluded: np.ndarray | None = None,
):
    """Every complete cycle of ``tracks`` (F, J, D) on ``samples`` phase steps.

    A clip that covers one cycle or more but no complete one between two anchors (a short pass)
    gives a single cycle read from its first period, wrapped so that sample 0 is still phase 0.
    """
    first, last = int(np.ceil(phase[0] - 1e-9)), int(np.floor(phase[-1] + 1e-9))
    F, J, D = tracks.shape
    frames = np.arange(F)
    count = max(0, last - first)
    wrapped = count == 0 and phase[-1] - phase[0] >= 1.0
    if wrapped:
        count = 1
    stack = np.full((count, samples, J, D), np.nan)
    weight = np.zeros((count, samples, J))
    if count == 0:
        return stack, weight
    target = first + (np.arange(count)[:, None] + np.arange(samples)[None] / samples)
    if wrapped:
        target = phase[0] + np.mod(np.arange(samples)[None] / samples - phase[0], 1.0)
    at = np.interp(target.reshape(-1), phase, frames)  # fractional frame of every sample
    for j in range(J):
        ok = np.isfinite(tracks[:, j]).all(-1) & (conf[:, j] > 0)
        if ok.sum() < 2:
            continue
        idx = frames[ok]
        near = np.abs(
            at[:, None]
            - idx[np.clip(np.searchsorted(idx, at)[:, None] + np.array([-1, 0]), 0, len(idx) - 1)]
        ).min(1)
        valid = near <= max_gap / 2 + 0.5
        if excluded is not None:
            valid &= ~excluded[np.rint(at).astype(int), j]
        for d in range(D):
            stack[:, :, j, d] = np.where(
                valid, np.interp(at, idx, tracks[ok, j, d]), np.nan
            ).reshape(count, samples)
        weight[:, :, j] = np.where(valid, np.interp(at, idx, conf[ok, j]), 0.0).reshape(
            count, samples
        )
    return stack, weight


def average_cycles(stack: np.ndarray, weight: np.ndarray):
    """Weighted mean over cycles with outlying cycles discarded; spread and combined weight."""
    C = stack.shape[0]
    w = np.where(np.isfinite(stack).all(-1), weight, 0.0)
    x = np.nan_to_num(stack)
    if C >= 4:
        med = np.nanmedian(np.where(w[..., None] > 0, stack, np.nan), axis=0)
        dev = np.linalg.norm(x - np.nan_to_num(med), axis=-1)
        mad = np.nanmedian(np.where(w > 0, dev, np.nan), axis=0)
        w = np.where(dev > 4.0 * np.maximum(mad, 1e-9)[None] + 1e-9, 0.0, w)
    tot = w.sum(0)
    mean = (w[..., None] * x).sum(0) / np.maximum(tot, 1e-12)[..., None]
    var = (w * np.sum((x - mean[None]) ** 2, -1)).sum(0) / np.maximum(tot, 1e-12)
    seen = (w > 0).sum(0)
    mean = np.where((tot > 0)[..., None], mean, np.nan)
    spread = np.where(seen > 1, np.sqrt(var), np.nan)
    combined = np.where(tot > 0, tot / np.maximum(seen, 1) * seen / max(C, 1), 0.0)
    return mean, spread, combined


def stance_mask(
    foot: np.ndarray,
    up: np.ndarray | None,
    forward: np.ndarray | None,
    height_fraction: float = 0.2,
) -> np.ndarray:
    """Samples of a cycle where a foot, seen from the trunk, is on the ground.

    ``up`` and ``forward`` are directions in the coordinates of ``foot`` (K, D), or None when the
    view cannot see them. Stance needs every visible cue: the foot is low, it is not moving
    vertically, and it moves backwards relative to the trunk.
    """
    K = len(foot)
    mask = np.ones(K, dtype=bool)
    if up is not None:
        h = foot @ up
        dh = rot.periodic_derivative(h, 1.0, harmonics=10)
        mask &= (h - h.min()) < height_fraction * max(np.ptp(h), 1e-12)
        mask &= np.abs(dh) < 0.3 * max(np.abs(dh).max(), 1e-12)
    if forward is not None:
        da = rot.periodic_derivative(foot @ forward, 1.0, harmonics=10)
        mask &= da < 0
    return mask


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """Start index and length of the longest run of True in a periodic mask."""
    K = len(mask)
    if mask.all():
        return 0, K
    if not mask.any():
        return 0, 0
    start0 = int(np.flatnonzero(~mask)[0])
    rolled = np.roll(mask, -start0)
    best, cur, best_start = 0, 0, 0
    for i, m in enumerate(rolled):
        cur = cur + 1 if m else 0
        if cur > best:
            best, best_start = cur, i - cur + 1
    return (best_start + start0) % K, best


def touchdown_phase(
    foot: np.ndarray,
    up: np.ndarray | None,
    forward: np.ndarray | None,
    height_fraction: float = 0.2,
) -> tuple[float, float]:
    """Phase (cycles) at which the foot lands and at which it lifts, within the given cycle.

    When the view sees the direction of travel, the instants are refined to the zero crossings
    of the fore-aft velocity relative to the trunk.
    """
    K = len(foot)
    start, length = longest_run(stance_mask(foot, up, forward, height_fraction))
    if length == 0:
        return float("nan"), float("nan")
    td, lo = float(start), float(start + length)
    if forward is not None:
        da = rot.periodic_derivative(foot @ forward, 1.0, harmonics=10)

        def crossing(i: int) -> float:  # zero of da between samples i-1 and i
            a, b = da[(i - 1) % K], da[i % K]
            return (i - 1) + (a / (a - b) if abs(a - b) > 1e-12 else 0.5)

        if da[(start - 1) % K] >= 0 > da[start % K]:
            td = crossing(start)
        end = start + length
        if da[(end - 1) % K] < 0 <= da[end % K]:
            lo = crossing(end)
    return (td / K) % 1.0, (lo / K) % 1.0


def extract_cycle(
    tracks: np.ndarray,
    conf: np.ndarray,
    signal_idx: list[int],
    zero_idx: int,
    samples: int,
    up: np.ndarray | None,
    forward: np.ndarray | None,
    max_gap: int = 5,
    height_fraction: float = 0.2,
    period_hint: float | None = None,
    excluded: np.ndarray | None = None,
    require_touchdown: bool = False,
) -> Cycle:
    """The canonical cycle of normalised ``tracks`` (F, J, D), phase zero at the anchor event."""
    F = len(tracks)
    signals = tracks[:, signal_idx].reshape(F, -1)
    period, periodicity = estimate_period(signals)
    if not np.isfinite(period):
        if period_hint is None:
            raise ValueError("no periodic motion found in the phase signals")
        period = period_hint
    phase = refine_phase(signals, phase_track(signals, period), period, samples)
    stack, weight = resample_cycles(tracks, conf, phase, samples, max_gap, excluded)
    if len(stack) == 0:
        raise ValueError("the clip holds less than one complete cycle")
    mean, _, _ = average_cycles(stack, weight)
    foot = mean[:, zero_idx]
    if excluded is not None:
        if np.isfinite(foot).all(-1).sum() < samples // 2:
            raise ValueError("too few reference foot samples to align the pass")
        foot = fill_gaps(np.concatenate([foot] * 3))[samples : 2 * samples]
    td, _ = touchdown_phase(foot, up, forward, height_fraction)
    if require_touchdown and not np.isfinite(td):
        raise ValueError("could not find reference touchdown in the pass")
    if np.isfinite(td):
        phase = phase - (np.floor(phase[0]) + td)
        phase = phase - np.floor(phase[0])  # keep the first frame in cycle 0
    stack, weight = resample_cycles(tracks, conf, phase, samples, max_gap, excluded)
    mean, spread, combined = average_cycles(stack, weight)
    return Cycle(
        mean=mean, spread=spread, weight=combined, stack=stack, stack_weight=weight, phase=phase,
        period_frames=period, cycles=float(phase[-1] - phase[0]), periodicity=periodicity,
    )  # fmt: skip
