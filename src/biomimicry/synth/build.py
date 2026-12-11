"""``jy-bio synth``: an example folder with clips and ground truth from a recipe.

Writes, under the output folder:

* ``truth/cycle.npz`` and ``truth/truth.json``: the canonical cycle (positions, link rotations,
  joint angles and axes, contacts), joint types, bone lengths and gait numbers;
* ``truth/<set>.npz`` and ``truth/<set>.json``: per view, the exact 2D and 3D keypoints of every
  frame, the phase of every frame and the true camera;
* ``calibration/<set>.json`` for synchronised sets (what a calibration would give);
* ``media/<set>_<view>.mp4``, ``sources.yaml``, ``requirements.yaml`` and ``example.yaml``.

Truth files are never read by the pipeline steps, except by the ``truth_projection`` keypoint
source, which stands in for a detector by adding noise to the exact projections.
"""

from __future__ import annotations

import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from biomimicry.capture.cameras import look_rotation
from biomimicry.contracts import SCHEMA_VERSION
from biomimicry.project import io
from biomimicry.subjects import load_subject
from biomimicry.synth.gait import Walker, scaled_subject

SAMPLES = 64
OWNER = "Junkyard contributors"


def _seed(*parts: Any) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def canonical_truth(walker: Walker, zero_effector: str) -> dict[str, Any]:
    """The cycle on 64 samples, phase 0 at the touchdown of the reference foot."""
    s = walker.subject
    P = walker.touchdown[zero_effector] + np.arange(SAMPLES) / SAMPLES
    pose = walker.pose(P)
    centre = pose.keypoints[:, [pose.names.index(k) for k in s.root.points]].mean(1)
    arrays = {
        "positions": pose.keypoints - centre[:, None],
        "root_position": centre - centre[0] * np.array([1.0, 1.0, 0.0]),
        "contact": pose.contact.astype(np.uint8),
    }
    for link, R in pose.link_rot.items():
        arrays[f"rot__{link}"] = R
    for joint, a in pose.angles.items():
        arrays[f"angle__{joint}"] = a
        arrays[f"axis__{joint}"] = pose.axes[joint]
    rest = {k: s.rest[k] for k in s.keypoints}
    ground = min(rest[e][2] for e in s.end_effectors)
    dims = {}
    for name, spec in s.dimensions.items():
        if "between" in spec:
            a, b = (np.mean([rest[k] for k in side], axis=0) for side in spec["between"])
            dims[name + "_m"] = float(np.linalg.norm(a - b))
        elif "height_of" in spec:
            dims[name + "_m"] = float(np.mean([rest[k][2] for k in spec["height_of"]]) - ground)
    info = {
        "schema_version": SCHEMA_VERSION,
        "samples": SAMPLES,
        "keypoints": pose.names,
        "end_effectors": list(s.end_effectors),
        "joint_types": pose.types,
        "bone_lengths_m": {
            l: float(np.linalg.norm(s.rest[t] - s.rest[o])) for l, o, t in s.bones()
        },
        "body_length_m": s.reference_length(),
        "dimensions": dims,
        "gait": {
            "period_s": walker.period,
            "stride_length_m": walker.stride,
            "speed_m_s": walker.stride / walker.period,
            "duty_factor": walker.duty,
            "touchdown_cycle": {
                e: (walker.touchdown[e] - walker.touchdown[zero_effector]) % 1.0
                for e in s.end_effectors
            },
        },
    }
    return {"arrays": arrays, "info": info}


def build_example(recipe_path: Path, out: Path, render: bool = True, only: list[str] | None = None,
                  progress=lambda _m: None) -> dict[str, Any]:  # fmt: skip
    recipe = io.read_yaml(recipe_path)
    name = recipe["name"]
    base = load_subject(recipe["subject"])
    subject = scaled_subject(base, recipe.get("proportions", {}), recipe["body_length_m"])
    walker = Walker(subject, recipe)
    zero = base.phase["zero"]["effector"]
    unit = subject.reference_length()
    names = subject.keypoints
    out.mkdir(parents=True, exist_ok=True)

    truth = canonical_truth(walker, zero)
    io.write_npz(out / "truth/cycle.npz", truth["arrays"])
    io.write_json(out / "truth/truth.json", truth["info"])

    sources, sets, clips = [], [], []
    width, height = recipe.get("resolution", [960, 540])
    for set_id, cap in recipe["captures"].items():
        fps, duration = float(cap["fps"]), float(cap["duration_s"])
        n = round(fps * duration)
        t = np.arange(n) / fps
        arrays: dict[str, np.ndarray] = {}
        views_info, calibration = {}, {}
        for view in cap["views"]:
            label = view["view"]
            speed = float(view.get("speed", 1.0))
            P = (
                walker.touchdown[zero]
                + float(view.get("start_phase", 0.0))
                + speed * t / walker.period
            )
            drift = float(cap.get("proportion_drift", 0.0))
            w = walker
            if drift:
                rng = np.random.default_rng(_seed(name, set_id, label, "drift"))
                factors = {
                    l.id: float(1 + drift * rng.standard_normal())
                    for l in base.links
                    if l.tip and not base.mirror_link(l.id)
                }
                for l in (
                    base.links
                ):  # the same factor on both sides: a drifting generator keeps symmetry
                    m = base.mirror_link(l.id)
                    if l.tip and m and m not in factors:
                        factors[l.id] = float(1 + drift * rng.standard_normal())
                merged = {
                    k: recipe.get("proportions", {}).get(k, 1.0) * v for k, v in factors.items()
                }
                w = Walker(
                    scaled_subject(
                        base, {**recipe.get("proportions", {}), **merged}, recipe["body_length_m"]
                    ),
                    recipe,
                )
            pose = w.pose(P)
            centre = pose.keypoints[:, [names.index(k) for k in subject.root.points]].mean(1)
            if not cap.get("tracking", False):  # walk through the middle of the frame
                shift = np.array([centre[n // 2, 0], 0.0, 0.0])
                pose = replace(pose, keypoints=pose.keypoints - shift)
                centre = centre - shift
            az, el = float(view["azimuth_deg"]), float(view.get("elevation_deg", 0.0))
            R = look_rotation(az, el)
            dist = float(view.get("distance_bl", 10.0)) * unit
            height_m = float(np.mean(centre[:, 2])) * float(view.get("aim_height", 0.75))
            target = np.zeros((n, 3))
            target[:, 2] = height_m
            if cap.get("tracking", False):
                target[:, 0] = centre[:, 0]
                target[:, 1] = float(np.mean(centre[:, 1]))
            eye = target - dist * R[2]
            fov_x = float(view.get("fov_deg", 30.0))
            focal = (width / 2) / np.tan(np.radians(fov_x) / 2) * float(view.get("size", 1.0))
            tvec = -np.einsum("ij,nj->ni", R, eye)
            cam = pose.keypoints @ R.T + tvec[:, None]
            u = focal * cam[..., :2] / cam[..., 2:3] + np.array([width / 2, height / 2])
            arrays[f"{label}__kp2d"] = u
            arrays[f"{label}__kp3d"] = pose.keypoints
            arrays[f"{label}__phase"] = P - walker.touchdown[zero]
            arrays[f"{label}__contact"] = pose.contact.astype(np.uint8)
            views_info[label] = {
                "azimuth_deg": az, "elevation_deg": el, "focal_px": float(focal),
                "principal_px": [width / 2, height / 2], "rotation": R, "tracking": bool(cap.get("tracking", False)),
                "speed": speed, "start_phase": float(view.get("start_phase", 0.0)), "size": float(view.get("size", 1.0)),
                "period_s": walker.period / speed, "translation_m": tvec[0],
            }  # fmt: skip
            if cap["mode"] == "B":
                calibration[label] = {
                    "model": "pinhole", "rotation": R, "translation_m": tvec[0], "focal_px": float(focal),
                    "principal_px": [width / 2, height / 2],
                }  # fmt: skip
            file = f"media/{set_id}_{label}.mp4"
            sources.append({
                "file": file, "view": label,
                "azimuth_deg": view.get("nominal_azimuth_deg"), "elevation_deg": view.get("nominal_elevation_deg"),
                "owner": OWNER, "licence": "CC-BY-4.0", "origin": "rendered", "capture_set": set_id,
                "tool": "jy-bio synth (three.js)", "tool_terms": None, "prompt": None, "fps": fps,
                "t0_s": 0.0 if cap["mode"] == "B" else None,
                "notes": "Computer-rendered ground truth; stands in for " + ("an AI-generated view." if cap.get("imitates") == "ai_generated" else "a filmed view."),
            })  # fmt: skip
            fov_y = float(np.degrees(2 * np.arctan((height / 2) / focal)))
            clips.append(
                (
                    file,
                    subject if not drift else w.subject,
                    pose.keypoints,
                    eye,
                    target,
                    -R[1],
                    fov_y,
                    fps,
                )
            )
        io.write_npz(out / f"truth/{set_id}.npz", arrays)
        io.write_json(out / f"truth/{set_id}.json", {
            "schema_version": SCHEMA_VERSION, "mode": cap["mode"], "fps": fps, "frames": n,
            "image_size": [width, height], "views": views_info,
        })  # fmt: skip
        if calibration:
            io.write_json(out / f"calibration/{set_id}.json", {
                "schema_version": SCHEMA_VERSION, "how": "given", "unit": "m", "image_size": [width, height],
                "views": calibration,
            })  # fmt: skip
        sets.append({"id": set_id, "mode": cap["mode"], "calibration": f"calibration/{set_id}.json" if calibration else None,
                     "title": cap.get("title", "")})  # fmt: skip

    io.write_yaml(out / "sources.yaml", {"schema_version": SCHEMA_VERSION, "sources": sources})
    declared = {"value": round(subject.reference_length(), 6), "unit": "m", "provenance": "synthetic", "confidence": 1.0,
                "note": "Declared by the synthetic recipe; not a physical measurement."}  # fmt: skip
    io.write_yaml(out / "requirements.yaml", {
        "schema_version": SCHEMA_VERSION,
        "intended_function": recipe.get("intended_function", "Walk on flat ground."),
        "motion_intent": recipe.get("motion_intent", "Steady walking cycle."),
        "target_scale": {"body_length_m": declared},
        "known_dimensions": {"body_length_m": declared},
        "mass_kg": None,
        "assumptions": ["Flat ground.", "Steady periodic gait.", "Synthetic subject: every quantity is tagged synthetic."],
        "unknowns": ["mass", "joint torque", "joint limits"],
    })  # fmt: skip
    io.write_yaml(out / "example.yaml", {
        "schema_version": SCHEMA_VERSION, "name": name, "title": recipe.get("title", name),
        "description": recipe.get("description", ""), "subject_class": recipe["subject"],
        "detector": "truth_projection", "primary": recipe.get("primary", sets[-1]["id"]), "capture_sets": sets,
        "status": "ready",
    })  # fmt: skip

    if render:
        from playwright.sync_api import sync_playwright

        from biomimicry.synth.render import render_clip
        from biomimicry.viewer.bundle import headless_page

        with sync_playwright() as pw:
            browser, page = headless_page(pw, width, height)
            try:
                for file, subj, kp, eye, target, up, fov_y, fps in clips:
                    if only and not any(file.startswith(f"media/{o}_") for o in only):
                        continue
                    progress(f"render {file}")
                    render_clip(
                        subj,
                        names,
                        kp,
                        eye,
                        target,
                        up,
                        fov_y,
                        (width, height),
                        fps,
                        out / file,
                        page=page,
                    )
            finally:
                browser.close()
    return {"name": name, "out": str(out), "capture_sets": sets, "clips": [c[0] for c in clips]}
