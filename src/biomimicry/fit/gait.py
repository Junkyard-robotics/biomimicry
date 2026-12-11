"""Contacts, root motion and the canonical frame, from the cycle of the end effectors.

Everything here starts from positions relative to the trunk centre over one cycle. A foot in
stance does not move in the world, so the stance feet give the velocity of the trunk; integrated
over the cycle this gives the stride. The ground plane through the footfalls gives "up", and the
stride gives "forward". No frame is assumed beforehand, which is what lets separately filmed or
arbitrarily calibrated views end up in the same canonical frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from biomimicry.capture.cycle import longest_run
from biomimicry.fit import rotations as rot


@dataclass
class GaitFit:
    stance: np.ndarray  # (K, E) bool
    confidence: np.ndarray  # (K, E)
    root: np.ndarray  # (K, 3) periodic part of the trunk-centre path
    stride: np.ndarray  # (3,) displacement per cycle
    up: np.ndarray
    forward: np.ndarray
    touchdown: np.ndarray  # (E,) cycles
    liftoff: np.ndarray  # (E,)
    duty: np.ndarray  # (E,)
    slip: np.ndarray  # (E,) largest travel of a planted foot
    ground: float  # height of the ground under the trunk-centred positions' origin path


def planted_mask(speed: np.ndarray, low: np.ndarray, threshold: float) -> np.ndarray:
    """Stance samples with hysteresis: clearly slow samples seed a stance, which then extends
    over neighbours that are merely not fast. A blip of noise inside a stance does not split it."""
    K = len(speed)
    seeds = (speed < threshold) & low
    loose = rot.close_gaps((speed < 2 * threshold) & low, K // 12)
    out = np.zeros(K, dtype=bool)
    if not seeds.any() or loose.all():
        return loose & seeds.any()
    first = int(np.flatnonzero(~loose)[0])  # start the walk on a sample that is not stance
    run: list[int] = []
    for i in range(first, first + K + 1):
        j = i % K
        if loose[j] and i < first + K:
            run.append(j)
            continue
        if run and seeds[run].any():
            out[run] = True
        run = []
    return out


def analyse(
    feet: np.ndarray, height_fraction: float = 0.2, speed_fraction: float = 0.25, harmonics: int = 8
) -> GaitFit:
    """Contacts and root motion from foot positions ``feet`` (K, E, 3) relative to the trunk."""
    K, E, _ = feet.shape
    vel = rot.periodic_derivative(feet, 1.0, harmonics=harmonics)  # per cycle
    up = rot.unit(-feet.reshape(-1, 3).mean(0))
    flat = vel.reshape(-1, 3)
    flat = flat - np.outer(flat @ up, up)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    forward = vt[0]
    h = feet @ up
    if np.sum((vel @ forward) * (h - h.mean(0))) < 0:  # a lifted foot travels forward
        forward = -forward
    low = np.zeros((K, E), dtype=bool)
    runs = []
    for e in range(E):
        hh = h[:, e] - h[:, e].min()
        low[:, e] = hh < 2 * height_fraction * max(np.ptp(hh), 1e-12)
        first = (hh < height_fraction * max(np.ptp(hh), 1e-12)) & (vel[:, e] @ forward < 0)
        runs.append(longest_run(rot.close_gaps(first, K // 16)))
    k = np.arange(K)
    stance = np.zeros((K, E), dtype=bool)
    V = np.zeros((K, 3))
    world_speed = np.zeros((K, E))
    for _ in range(4):
        # The trunk velocity comes from the middle of each stance only, and is kept smooth: two
        # feet that move alike (a diagonal pair) must not pass for planted during their swing.
        core = np.zeros((K, E), dtype=bool)
        for e, (start, length) in enumerate(runs):
            trim = int(np.ceil(0.25 * length))
            core[(start + np.arange(trim, max(length - trim, trim + 1))) % K, e] = length > 0
        n = core.sum(1)
        if not n.any():
            raise ValueError("no stance found: the end effectors never rest")
        raw = -(vel * core[..., None]).sum(1) / np.maximum(n, 1)[:, None]
        ok = n > 0
        for c in range(3):
            raw[:, c] = np.interp(
                k, np.concatenate([k[ok] - K, k[ok], k[ok] + K]), np.tile(raw[ok, c], 3)
            )
        V = rot.periodic_lowpass(raw, 4)
        world_speed = np.linalg.norm(vel + V[:, None], axis=-1)
        mean_speed = np.linalg.norm(V, axis=-1).mean()
        new_runs = []
        stance = np.zeros((K, E), dtype=bool)
        for e in range(E):
            start, length = longest_run(
                planted_mask(world_speed[:, e], low[:, e], speed_fraction * mean_speed)
            )
            new_runs.append((start, length))
            stance[(start + np.arange(length)) % K, e] = True
        if new_runs == runs:
            break
        runs = new_runs
    # Direction of travel: the sweep of every foot over its stance. Left and right feet land
    # half a cycle apart, so the sideways sway of the trunk cancels in the sum.
    sweep = np.zeros(3)
    for e, (start, length) in enumerate(runs):
        if length > 1:
            sweep -= feet[(start + length - 1) % K, e] - feet[start % K, e]
    direction = rot.unit(sweep) if np.linalg.norm(sweep) > 1e-9 else rot.unit(V.mean(0))
    stride = direction * float(V.mean(0) @ direction)
    root = np.cumsum(V - V.mean(0), axis=0) / K
    root = root - root.mean(0)

    def planted_path(e: int) -> np.ndarray:
        """World positions of foot ``e`` along its stance (the trunk advances by the stride)."""
        start, length = runs[e]
        idx = start + np.arange(length)
        return root[idx % K] + idx[:, None] / K * stride[None] + feet[idx % K, e]

    # ground plane through the planted feet
    planted = np.concatenate([planted_path(e) for e in range(E)])
    centre = planted.mean(0)
    _, _, vt = np.linalg.svd(planted - centre, full_matrices=False)
    normal = vt[2] if vt[2] @ up > 0 else -vt[2]
    if abs(normal @ up) < 0.8:  # degenerate footprint (all feet in a line): keep the first guess
        normal = up
    fwd = rot.unit(stride - (stride @ normal) * normal)
    touchdown, liftoff, duty, slip = (np.full(E, np.nan) for _ in range(4))
    speed_mean = np.linalg.norm(V, axis=-1).mean()
    rel = world_speed / max(speed_mean, 1e-12)
    confidence = np.where(stance, np.clip(1.0 - rel, 0, 1), np.clip(rel, 0, 1))
    # Timing thresholds sit some way up the speed ramp of the swing (10 % and 20 % of the foot's
    # peak speed). Smoothing spreads the corner where the ramp starts, but a symmetric smoother
    # leaves a straight ramp untouched away from that corner: the line through two points up
    # the ramp still aims at the true start. Scaling with the peak keeps both points on the
    # straight part whether the swing is long (a walk) or short (a trot).
    RAMP = (0.10, 0.20)

    def onset(speed: np.ndarray, edge: int, direction: int) -> float:
        """Where the foot starts to move next to the stance edge ``edge``.

        Going outwards from inside the stance, take the first sample above the high threshold,
        come back to the last sample under the low one, and extend the line through the two
        crossings to zero speed. Small blips of speed inside the stance are ignored this way.
        ``direction`` +1 follows time (lift-off), -1 runs back (touchdown)."""
        seq = speed[(edge + direction * np.arange(0, K // 2)) % K]
        lo_thr, hi_thr = RAMP[0] * speed.max(), RAMP[1] * speed.max()
        high = np.flatnonzero((seq[:-1] > hi_thr) & (seq[1:] > hi_thr))  # two samples in a row
        if not len(high) or high[0] == 0:
            return float(edge)
        b = int(high[0])
        below = np.flatnonzero(seq[:b] < lo_thr)
        if not len(below):
            return float(edge)
        a = int(below[-1])
        u1 = a + (lo_thr - seq[a]) / max(seq[a + 1] - seq[a], 1e-12)
        u2 = b - 1 + (hi_thr - seq[b - 1]) / max(seq[b] - seq[b - 1], 1e-12)
        return edge + direction * max(0.0, u1 - max(u2 - u1, 0.0))

    def edges(e: int) -> tuple[float, float] | None:
        start, length = runs[e]
        if length in (0, K):
            return None
        inset = min(K // 8, length // 2)  # start the outward walk from inside the stance
        td = onset(world_speed[:, e], start + inset, -1)
        lo = onset(world_speed[:, e], start + length - 1 - inset, +1)
        return td, lo

    for e in range(E):
        found = edges(e)
        if found is None:
            continue
        td, lo = found
        touchdown[e], liftoff[e] = (td / K) % 1.0, (lo / K) % 1.0
        duty[e] = min((lo - td) / K, 1.0)
        p = planted_path(e)
        slip[e] = float(np.linalg.norm(p - p.mean(0), axis=1).max() * 2)
    return GaitFit(
        stance=stance, confidence=confidence, root=root, stride=stride, up=normal, forward=fwd,
        touchdown=touchdown, liftoff=liftoff, duty=duty, slip=slip, ground=float(centre @ normal),
    )  # fmt: skip


def canonical_rotation(fit: GaitFit, lateral: np.ndarray | None = None) -> np.ndarray:
    """Rotation whose rows are forward, left and up: applying it puts positions in the canonical frame.

    ``lateral`` is the cycle mean of (left minus right) over the mirrored keypoints. When given, it
    fixes the heading: over a cycle a left-right symmetric gait is its own mirror image, which pins
    the sagittal plane far better than the direction of the stride does.
    """
    z = fit.up
    if lateral is not None and np.linalg.norm(lateral - (lateral @ z) * z) > 1e-9:
        y = rot.unit(lateral - (lateral @ z) * z)
        x = np.cross(y, z)
        if x @ fit.forward < 0:  # mislabelled sides: trust the direction of travel
            x, y = fit.forward, rot.unit(np.cross(z, fit.forward))
    else:
        x = fit.forward
        y = rot.unit(np.cross(z, x))
    return np.stack([x, y, z])


def lateral_axis(X: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray | None:
    """Cycle mean of left minus right over mirrored keypoints of positions ``X`` (K, J, 3)."""
    if not pairs:
        return None
    diff = [np.nanmean(X[:, a] - X[:, b], axis=0) for a, b in pairs]
    diff = [d for d in diff if np.isfinite(d).all()]
    return np.sum(diff, axis=0) if diff else None
