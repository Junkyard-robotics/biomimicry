"""Steps 2 and 1 on the single side view: skeleton, motion and gait against the known answer."""

import json
from pathlib import Path

import numpy as np

from biomimicry import api
from biomimicry.project import Project

ROOT = Path(__file__).resolve().parents[1]
TRUTH = json.loads((ROOT / "examples" / "synth_dog" / "truth" / "truth.json").read_text())


def test_pipeline_reaches_motion(project_a):
    steps = api.status(project_a)["steps"]
    assert all(steps[s]["status"] == "ok" for s in ("s0", "s2a", "s2b", "s2c", "s1", "s2d"))


def test_gait_close_to_the_known_answer(project_a):
    gait = json.loads((project_a / "gait.json").read_text())
    want = TRUTH["gait"]
    assert abs(gait["period_s"]["value"] / want["period_s"] - 1) < 0.02
    assert abs(gait["stride_length_m"]["value"] / want["stride_length_m"] - 1) < 0.05
    for foot, info in gait["feet"].items():
        assert abs(info["duty_factor"]["value"] - want["duty_factor"]) < 0.04, foot
    assert gait["period_s"]["provenance"] == "synthetic", "a rendered clip is not an observation"


def test_leg_bones_close_to_the_known_answer(project_a):
    skeleton = json.loads((project_a / "skeleton.json").read_text())
    checked = 0
    for link in skeleton["links"]:
        want = TRUTH["bone_lengths_m"].get(link["id"])
        if want and link["length_m"] and link["id"].endswith(("_l", "_r")):
            assert abs(link["length_m"]["value"] / want - 1) < 0.10, link["id"]
            checked += 1
    assert checked >= 12


def test_motion_arrays_are_complete(project_a):
    arrays = Project(project_a).load_arrays("motion.npz")
    samples, joints = arrays["positions"].shape[:2]
    assert samples == 64 and np.isfinite(arrays["positions"]).all()
    assert arrays["confidence"].shape[-1] == joints
    assert arrays["provenance"].shape[-2:] == (joints, 3), (
        "one provenance per coordinate of every joint"
    )
    # link rotations reproduce the positions they were built from
    assert (
        np.abs(arrays["fk_positions"] - arrays["positions"]).max() < 0.05 * TRUTH["body_length_m"]
    )
