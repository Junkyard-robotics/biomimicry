"""Step 2b: cycle extraction and phase alignment per view."""

from __future__ import annotations

import numpy as np

from biomimicry.capture import cycle as cyc
from biomimicry.capture.cameras import look_rotation
from biomimicry.project import Ctx
from biomimicry.subjects import load_subject

UP, FORWARD = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])


def image_direction(R: np.ndarray | None, axis: np.ndarray) -> np.ndarray | None:
    """Direction of a world axis in the image, or None when the view barely sees it."""
    if R is None:
        return None
    d = R[:2] @ axis
    n = float(np.linalg.norm(d))
    return d / n if n > 0.35 else None


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["cycle"]
    capture = project.load("capture")
    subject = load_subject(project.file.subject_class)
    names = subject.keypoints
    K = int(p["samples"])
    root_idx = [names.index(k) for k in subject.root.points]
    signal_idx = [names.index(k) for k in subject.phase["signals"]]
    zero_idx = names.index(subject.phase["zero"]["effector"])
    periods, counts = {}, {}
    for cv in capture.views:
        kp = project.load_arrays(f"keypoints/{cv.view}.npz")
        # Cycle averaging works on the unfiltered points (low-confidence ones removed): averaging
        # over cycles already removes noise, and a time filter would flatten a fast gait.
        fps = float(kp["fps"])
        conf = np.where(
            kp["raw_confidence"] >= float(ctx.params["keypoints"]["min_confidence"]),
            kp["raw_confidence"],
            0.0,
        )
        xy = np.where((conf > 0)[..., None], kp["raw_xy"], np.nan)
        have_root = [j for j in root_idx if (conf[:, j] > 0).mean() > 0.2]
        have_signal = [j for j in signal_idx if (conf[:, j] > 0).mean() > 0.2]
        if len(have_root) < 2 or not have_signal:
            raise ValueError(
                f"view {cv.view}: too few trunk or end-effector keypoints to find the cycle"
            )
        first, _, _ = cyc.normalise(xy, conf, have_root)
        period, _ = cyc.estimate_period(
            first[:, have_signal].reshape(len(xy), -1), min_frames=0.2 * fps
        )
        tracks, centre, size = cyc.normalise(
            xy, conf, have_root, period if np.isfinite(period) else None
        )
        R = look_rotation(cv.azimuth_deg, cv.elevation_deg) if cv.azimuth_deg is not None else None
        c = cyc.extract_cycle(tracks, conf, have_signal, zero_idx if zero_idx in have_signal else have_signal[0], K,
                              image_direction(R, UP), image_direction(R, FORWARD), int(ctx.params["keypoints"]["max_gap_frames"]),
                              float(p["stance_height_fraction"]))  # fmt: skip
        periods[cv.view] = c.period_frames / fps
        counts[cv.view] = c.cycles
        ctx.numbers[cv.view] = {"period_s": round(periods[cv.view], 4), "cycles": round(c.cycles, 2),
                                "complete_cycles": len(c.stack), "periodicity": round(c.periodicity, 3)}  # fmt: skip
        ctx.write_arrays(f"cycles/{cv.view}.npz", "cycle", {
            "mean": c.mean, "spread": c.spread, "weight": c.weight, "stack": c.stack.astype(np.float32),
            "stack_weight": c.stack_weight.astype(np.float32), "phase": c.phase, "centre": centre, "size": size,
            "period_s": np.array(periods[cv.view]), "fps": np.array(fps), "names": np.array(names),
        })  # fmt: skip
    few = {v: round(n, 2) for v, n in counts.items() if n < float(p["min_cycles"])}
    ctx.gate("cycles_per_view", "At least 3 full cycles per view", not few, value=round(min(counts.values()), 2),
             threshold=f">= {p['min_cycles']}", unit="cycles", detail=f"fewer in {few}" if few else None)  # fmt: skip
    if capture.mode == "B" and len(periods) > 1:
        vals = np.array(list(periods.values()))
        spread = float((vals.max() - vals.min()) / np.median(vals))
        ctx.gate("period_agreement", "Period agreement between synchronised views", spread <= float(p["period_tolerance"]),
                 value=spread, threshold=f"<= {p['period_tolerance']}")  # fmt: skip
