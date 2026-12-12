"""Step 2a: 2D keypoints per view, mapped to canonical names and smoothed."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from biomimicry.capture import detectors, pass_keypoints, unseen
from biomimicry.project import Ctx, Project, io
from biomimicry.subjects import load_subject


def reads(project: Project) -> list[Path]:
    base = project.media_dir
    out = []
    for s in project.active_sources():
        out += [base / s.file, base / "keypoints_in" / (Path(s.file).stem + ".npz")]
        if s.sidecar:
            out.append(base / s.sidecar)
        if s.capture_set:
            out.append(base / "truth" / f"{s.capture_set}.npz")
    return out


def run(ctx: Ctx) -> None:
    project, p = ctx.project, ctx.params["keypoints"]
    capture = project.load("capture")
    subject = load_subject(project.file.subject_class)
    names = subject.keypoints
    by_file = {s.file: s for s in project.active_sources()}
    gate_idx = [names.index(k) for k in subject.gate_joints]
    medians, low_frames, absent_all = {}, {}, set(names)
    inferred_all: set[str] = set()
    height = project.requirements.known_dimensions.get("shoulder_height_m")
    measured = (
        float(height.value)
        if height
        and height.provenance == "measured"
        and isinstance(height.value, (int, float))
        and height.value > 0
        else None
    )
    for cv in capture.views:
        confidences, smoothed = [], []
        for i, file in enumerate(cv.passes or [cv.file]):
            source = by_file[file]
            ctx.progress(f"keypoints: {file if cv.passes else cv.view}")
            det = detectors.detect(capture.detector, project.media_dir, source, ctx.seed, float(p["synthetic_noise_px"]),
                                   project.path("cache/keypoints"))  # fmt: skip
            if det.detector in detectors.RESEARCH_ONLY:
                ctx.research_only.append(det.detector)
            mapping = subject.detectors.get(det.detector, {}).get("map", {})
            raw_xy, raw_conf = detectors.to_canonical(det, mapping, names)
            arrays = {}
            rules = subject.detectors.get(det.detector, {}).get("infer")
            if rules and not det.canonical:
                known = project.requirements.known_dimensions
                ratios = {}
                for joint, rule in rules["joints"].items():
                    pair = [
                        known.get(k)
                        for k in rules.get("bone_lengths", {}).get(rule.get("lengths"), ())
                    ]
                    if len(pair) == 2 and all(
                        d is not None and d.provenance == "measured" and d.value for d in pair
                    ):
                        ratios[joint] = float(pair[0].value) / float(pair[1].value)
                seen_conf = np.where(raw_conf >= float(p["min_confidence"]), raw_conf, 0)
                standing = subject.standing_pose(project.requirements.standing_landmarks)
                fixed = {
                    joint: unseen.template_coordinates(standing, tuple(rules["frame"]), joint)
                    for joint in rules["joints"]
                    if joint in standing and all(k in standing for k in rules["frame"])
                }
                raw_xy, raw_conf, placed = unseen.place(names, raw_xy, seen_conf, subject.rest, rules,
                                                        list(subject.end_effectors), ratios, fixed)  # fmt: skip
                arrays["inferred"] = np.array([n in {q.name for q in placed} for n in names])
                inferred_all.update(q.name for q in placed)
                ctx.numbers.setdefault("inferred_joints", {})[file if cv.passes else cv.view] = {
                    q.name: {"a": q.a, "b": q.b, "length_px": q.length_px, "length_change": q.length_change,
                             "bone_ratio": q.ratio, "expected_ratio": q.expected_ratio,
                             "ratio_from": "measured" if q.name in ratios else "template", "frames": q.frames,
                             "placed_from": "measured standing pose" if q.name in fixed else "fit"}
                    for q in placed
                }  # fmt: skip
            if source.sidecar:
                sidecar = io.read_json(project.media_dir / source.sidecar)
                refined, affected = pass_keypoints.refine(
                    sidecar,
                    raw_xy,
                    np.where(raw_conf >= float(p["min_confidence"]), raw_conf, 0),
                    subject,
                    measured,
                )
                ctx.write_text(f"clip_sidecars/{Path(file).stem}.json", io.dumps_json(refined))
                raw_conf = np.where(affected, 0, raw_conf)
                scores = refined["scores"]
                arrays = {"excluded": affected, "metres_per_pixel": np.array(scores["metres_per_pixel"] or np.nan),
                          "period_hint_s": np.array(scores["period_s"] or np.nan)}  # fmt: skip
            xy, conf, bridged, lost = detectors.smooth_tracks(raw_xy, raw_conf, float(p["min_confidence"]),
                                                              int(p["smooth_window_frames"]), int(p["max_gap_frames"]))  # fmt: skip
            confidences.append(raw_conf)
            smoothed.append(conf)
            key = file if cv.passes else cv.view
            ctx.numbers[key] = {"frames": len(xy), "fps": det.fps, "detector": det.detector,
                                "bridged_points": bridged, "lost_points": lost}  # fmt: skip
            ctx.write_arrays(pass_keypoints.artifact(cv.view, i), "keypoints", arrays | {
                "xy": xy, "confidence": conf, "raw_xy": raw_xy, "raw_confidence": raw_conf, "names": np.array(names),
                "fps": np.array(det.fps), "image_size": np.array(det.size),
            })  # fmt: skip
        raw = np.concatenate(confidences)
        tracked = np.concatenate(smoothed)
        seen = [n for j, n in enumerate(names) if (tracked[:, j] > 0).mean() > 0.2]
        absent_all &= set(names) - set(seen)
        g = raw[:, [j for j in gate_idx if names[j] in seen]]
        medians[cv.view] = float(np.median(g)) if g.size else 0.0
        low_frames[cv.view] = (
            int((g < float(p["min_confidence"])).any(1).sum()) if g.size else len(raw)
        )
        ctx.numbers.setdefault(cv.view, {}).update(
            median_confidence=round(medians[cv.view], 3), frames_below_threshold=low_frames[cv.view]
        )
    worst = min(medians, key=medians.get)
    ctx.gate("keypoint_confidence", "Median confidence on end effectors and main leg joints",
             medians[worst] >= float(p["gate_median_confidence"]), value=medians[worst],
             threshold=f">= {p['gate_median_confidence']}", blocking=True,
             detail=f"lowest view: {worst}; frames with a gate joint under {p['min_confidence']}: {low_frames}")  # fmt: skip
    if inferred_all:
        ctx.notes.append(
            "joints the detector does not mark, placed from the trunk frame and a constant bone length "
            "(inferred, low confidence): " + ", ".join(sorted(inferred_all))
        )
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
