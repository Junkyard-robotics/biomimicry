"""Default parameters of every step. A project overrides them under ``params`` in project.yaml.

Nothing here depends on a subject: subject-dependent values live in ``subjects/`` (V6).
Thresholds are provisional and reported next to every gate that uses them.
"""

from __future__ import annotations

import copy
from typing import Any

DEFAULTS: dict[str, Any] = {
    "keypoints": {
        "smooth_window_frames": 5,
        "max_gap_frames": 5,
        "min_confidence": 0.3,
        "gate_median_confidence": 0.6,
        "synthetic_noise_px": 1.5,
    },
    "cycle": {
        "samples": 64,
        "min_cycles": 3,
        "period_tolerance": 0.10,
        "stance_height_fraction": 0.2,
    },
    "fusion": {
        "provenance_factor": {"filmed": 1.0, "ai_generated": 0.3, "rendered": 1.0},
        "camera_prior_deg": 25.0,
        "perspective_prior": 0.15,
        "bone_constancy_weight": 4.0,
        "symmetry_weight": 4.0,
        "template_weight": 0.3,
        "smooth_cutoff_harmonic": 7,
        "robust_scale": 0.03,
        "bone_disagreement": 0.15,
        "downweight": 0.25,
        "refine_phase": True,
        "backbone": "none",  # "mocapanything": the mean cycle comes from the backbone, pulled to the 2D keypoints
        "backbone_pull": 0.7,
        "max_phase_shift_cycle": 0.08,
    },
    "skeleton": {
        "symmetry_tolerance": 0.10,
        "silhouette_frames": 24,
        "scale_dimension": None,
        "standing_tolerance": 0.03,  # standing skeleton against the measured standing pose
    },
    "motion": {
        "ik_residual_fraction": 0.05,
        "slip_fraction": 0.03,
        "stance_speed_fraction": 0.25,
        "harmonics": 8,
        "solver": "mink",  # "geometric" is the rule of the first release, kept as the baseline
        "stance_cost": 100.0,
        "posture_cost": 0.01,
        "stance_min_confidence": 0.5,  # a stance foot is pinned only where the contact is this sure
        "smooth_cost": 0.0,  # > 0: a second solve held near the low-passed joint coordinates
        "smooth_harmonics": 5,
        "not_observed": [],  # links held in the standing pose whatever the keypoints say
        "observed_min_confidence": 0.0,  # links whose tip keypoint is less sure are held too
    },
    "kinematics": {
        "harmonics": 6,
        "noise_floor_deg": 1.0,
        "expected_prior": 0.6,
        "margin_small": 6.0,
        "small_range_deg": 10.0,
        "bootstrap": 24,
        "type_cycles": 3,  # pooled cycles needed before the data may replace an anatomical prior
        "replace_share": 0.9,  # an alternative replaces the prior type when it wins this share of resamples
        "replace_margin": 20.0,  # ... and beats the prior by this score in the median
        "stability_runs": 20,  # perturbed reruns of the type decision
        "bootstrap_spread_deg": 12.0,
        "foot_path_fraction": 0.05,
        "replay_tolerance_m": 0.001,
        "alternatives": {},
    },
    "shell": {
        "offset_fraction": 0.18,
        "seam_gap_fraction": 0.012,
        "clearance_fraction": 0.004,
        "interpenetration_blocking": False,
    },
}


def merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_path(tree: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    for key in keys[:-1]:
        tree = tree.setdefault(key, {})
    tree[keys[-1]] = value


def get_path(tree: dict, dotted: str) -> Any:
    for key in dotted.split("."):
        tree = tree[key]
    return tree
