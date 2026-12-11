"""Step 2a: 2D keypoints per view, mapped to canonical names and smoothed."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from biomimicry.capture import detectors
from biomimicry.project import Ctx, Project
from biomimicry.subjects import load_subject


def reads(project: Project) -> list[Path]:
    base = project.media_dir
    out = []
    for s in project.active_sources():
        out += [base / s.file, base / "keypoints_in" / (Path(s.file).stem + ".npz")]
        if s.capture_set:
            out.append(base / "truth" / f"{s.capture_set}.npz")
    return out


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["keypoints"]
    capture = project.load("capture")
    subject = load_subject(project.file.subject_class)
    names = subject.keypoints
    by_view = {s.view: s for s in project.active_sources()}
    gate_idx = [names.index(k) for k in subject.gate_joints]
    medians, low_frames, absent_all = {}, {}, set(names)
    for cv in capture.views:
        source = by_view[cv.view]
        ctx.progress(f"keypoints: {cv.view}")
        det = detectors.detect(capture.detector, project.media_dir, source, ctx.seed, float(p["synthetic_noise_px"]),
                               project.path("cache/keypoints"))  # fmt: skip
        if det.detector in detectors.RESEARCH_ONLY:
            ctx.research_only.append(det.detector)
        mapping = subject.detectors.get(det.detector, {}).get("map", {})
        raw_xy, raw_conf = detectors.to_canonical(det, mapping, names)
        xy, conf, bridged, lost = detectors.smooth_tracks(raw_xy, raw_conf, float(p["min_confidence"]),
                                                          int(p["smooth_window_frames"]), int(p["max_gap_frames"]))  # fmt: skip
        seen = [n for j, n in enumerate(names) if (conf[:, j] > 0).mean() > 0.2]
        absent_all &= set(names) - set(seen)
        g = raw_conf[:, [j for j in gate_idx if names[j] in seen]]
        medians[cv.view] = float(np.median(g)) if g.size else 0.0
        low_frames[cv.view] = (
            int((g < float(p["min_confidence"])).any(1).sum()) if g.size else len(raw_conf)
        )
        ctx.numbers[cv.view] = {"frames": len(xy), "fps": det.fps, "detector": det.detector, "bridged_points": bridged,
                                "lost_points": lost, "median_confidence": round(medians[cv.view], 3),
                                "frames_below_threshold": low_frames[cv.view]}  # fmt: skip
        ctx.write_arrays(f"keypoints/{cv.view}.npz", "keypoints", {
            "xy": xy, "confidence": conf, "raw_xy": raw_xy, "raw_confidence": raw_conf, "names": np.array(names),
            "fps": np.array(det.fps), "image_size": np.array(det.size),
        })  # fmt: skip
    worst = min(medians, key=medians.get)
    ctx.gate("keypoint_confidence", "Median confidence on end effectors and main leg joints",
             medians[worst] >= float(p["gate_median_confidence"]), value=medians[worst],
             threshold=f">= {p['gate_median_confidence']}", blocking=True,
             detail=f"lowest view: {worst}; frames with a gate joint under {p['min_confidence']}: {low_frames}")  # fmt: skip
    if absent_all:
        ctx.notes.append(
            "keypoints no view provides (marked absent downstream): "
            + ", ".join(sorted(absent_all))
        )
    if "truth_projection" in {
        v["detector"] for v in ctx.numbers.values() if isinstance(v, dict) and "detector" in v
    }:
        ctx.notes.append(
            "keypoints are exact projections of the synthetic ground truth plus noise, not a detector"
        )
