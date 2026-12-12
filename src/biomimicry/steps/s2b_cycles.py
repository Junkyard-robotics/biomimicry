"""Step 2b: cycle extraction and phase alignment per view."""

from __future__ import annotations

import numpy as np

from biomimicry.capture import cycle as cyc
from biomimicry.capture import pass_keypoints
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


def measure_pass(kp, root_idx, signal_idx, zero_idx, R, p, keypoints, pooled, metric):
    fps = float(kp["fps"])
    conf = np.where(
        kp["raw_confidence"] >= float(keypoints["min_confidence"]), kp["raw_confidence"], 0.0
    )
    xy = np.where((conf > 0)[..., None], kp["raw_xy"], np.nan)
    have_root = [j for j in root_idx if (conf[:, j] > 0).mean() > 0.2]
    have_signal = [j for j in signal_idx if (conf[:, j] > 0).mean() > 0.2]
    if len(have_root) < 2 or not have_signal:
        raise ValueError("too few trunk or end-effector keypoints to find the cycle")
    if pooled and zero_idx not in have_signal:
        raise ValueError("missing the reference foot needed to align this pass")
    first, _, _ = cyc.normalise(xy, conf, have_root)
    period, _ = cyc.estimate_period(
        first[:, have_signal].reshape(len(xy), -1), min_frames=0.2 * fps
    )
    tracks, centre, size = cyc.normalise(
        xy, conf, have_root, period if np.isfinite(period) else None, rescale=not metric
    )
    if metric:
        tracks *= float(kp["metres_per_pixel"])
        size /= float(kp["metres_per_pixel"])
    hint = float(kp.get("period_hint_s", np.nan)) * fps
    c = cyc.extract_cycle(
        tracks,
        conf,
        have_signal,
        zero_idx if zero_idx in have_signal else have_signal[0],
        int(p["samples"]),
        image_direction(R, UP),
        image_direction(R, FORWARD),
        int(keypoints["max_gap_frames"]),
        float(p["stance_height_fraction"]),
        period_hint=hint if np.isfinite(hint) else None,
        excluded=kp.get("excluded"),
        require_touchdown=pooled,
    )
    if pooled and not len(c.stack):
        raise ValueError("no complete cycle at the reference phase")
    return c, centre, size, fps


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["cycle"]
    capture = project.load("capture")
    subject = load_subject(project.file.subject_class)
    names = subject.keypoints
    root_idx = [names.index(k) for k in subject.root.points]
    signal_idx = [names.index(k) for k in subject.phase["signals"]]
    zero_idx = names.index(subject.phase["zero"]["effector"])
    periods, counts = {}, {}
    for cv in capture.views:
        R = look_rotation(cv.azimuth_deg, cv.elevation_deg) if cv.azimuth_deg is not None else None
        files = cv.passes or [cv.file]
        paths = [pass_keypoints.artifact(cv.view, i) for i in range(len(files))]
        inputs = [project.load_arrays(path) for path in paths]
        metric = bool(cv.passes) and all(
            np.isfinite(kp.get("metres_per_pixel", np.nan)) for kp in inputs
        )
        measured, details = [], {}
        for file, path, kp in zip(files, paths, inputs, strict=True):
            try:
                c, centre, size, fps = measure_pass(
                    kp,
                    root_idx,
                    signal_idx,
                    zero_idx,
                    R,
                    p,
                    ctx.params["keypoints"],
                    bool(cv.passes),
                    metric,
                )
            except ValueError as exc:
                if not cv.passes:
                    raise ValueError(f"view {cv.view}: {exc}") from exc
                details[file] = {"complete_cycles": 0, "reason": str(exc)}
                continue
            measured.append((c, centre, size, fps, file, path))
            details[file] = {"complete_cycles": len(c.stack), "period_s": round(c.period_frames / fps, 4),
                             "periodicity": round(c.periodicity, 3)}  # fmt: skip
        if not measured:
            counts[cv.view] = 0
            ctx.numbers[cv.view] = {"complete_cycles": 0, "passes": details}
            continue

        representative, centre, size, fps, file, path = measured[0]
        stack = np.concatenate([item[0].stack for item in measured])
        weights = np.concatenate([item[0].stack_weight for item in measured])
        mean, spread, weight = (
            cyc.average_cycles(stack, weights)
            if cv.passes
            else (representative.mean, representative.spread, representative.weight)
        )
        times = [c.period_frames / hz for c, _, _, hz, _, _ in measured]
        periods[cv.view] = float(np.median(times))
        counts[cv.view] = len(stack) if cv.passes else representative.cycles
        ctx.numbers[cv.view] = {"period_s": round(periods[cv.view], 4), "cycles": round(counts[cv.view], 2),
                                "complete_cycles": len(stack), "periodicity": round(representative.periodicity, 3)}  # fmt: skip
        arrays = {}
        if cv.passes:
            for (
                item
            ) in measured:  # the phase of every frame of every pass that has a complete cycle
                arrays[f"pass_phase__{files.index(item[4])}"] = item[0].phase
            ctx.numbers[cv.view].update(passes=details, used_measured_scale=metric)
            arrays = {"file": np.array(file), "keypoints": np.array(path),
                      "clip_period_s": np.array(representative.period_frames / fps)}  # fmt: skip
        ctx.write_arrays(f"cycles/{cv.view}.npz", "cycle", arrays | {
            "mean": mean, "spread": spread, "weight": weight, "stack": stack.astype(np.float32),
            "stack_weight": weights.astype(np.float32), "phase": representative.phase, "centre": centre, "size": size,
            "period_s": np.array(periods[cv.view]), "fps": np.array(fps), "names": np.array(names),
        })  # fmt: skip

    few = {v: round(n, 2) for v, n in counts.items() if n < float(p["min_cycles"])}
    ctx.gate("cycles_per_view", f"At least {p['min_cycles']} full cycles per view", not few, value=round(min(counts.values()), 2),
             threshold=f">= {p['min_cycles']}", unit="cycles", detail=f"fewer in {few}" if few else None,
             blocking=min(counts.values()) < 1)  # fewer than asked is reported and goes on; none stops  # fmt: skip
    if capture.mode == "B" and len(periods) > 1:
        vals = np.array(list(periods.values()))
        spread = float((vals.max() - vals.min()) / np.median(vals))
        ctx.gate("period_agreement", "Period agreement between synchronised views", spread <= float(p["period_tolerance"]),
                 value=spread, threshold=f"<= {p['period_tolerance']}")  # fmt: skip
