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


def test_short_pass_gives_a_period_and_one_cycle():
    """A pass of about one and a half cycles (usual for filmed animals) still yields a cycle."""
    import numpy as np

    from biomimicry.capture import cycle as cyc

    period, frames = 37.0, 60  # 1.6 cycles
    t = np.arange(frames) / period
    rng = np.random.default_rng(3)
    legs = [0.0, 0.5, 0.25, 0.75]
    tracks = np.zeros((frames, 6, 2))
    tracks[:, 0, 0], tracks[:, 1, 0] = -1.0, 1.0  # two trunk points
    for j, lag in enumerate(legs):
        a = 2 * np.pi * (t - lag)
        tracks[:, 2 + j, 0] = 0.6 * np.sin(a) + 0.15 * np.sin(2 * a)
        tracks[:, 2 + j, 1] = -1.0 + 0.2 * np.maximum(0.0, np.cos(a))
    tracks += rng.normal(0, 0.01, tracks.shape)
    conf = np.ones(tracks.shape[:2])
    signals = tracks[:, 2:].reshape(frames, -1)
    found, strength = cyc.estimate_period(signals)
    assert abs(found - period) / period < 0.05 and strength > 0.8
    c = cyc.extract_cycle(
        tracks, conf, [2, 3, 4, 5], 2, 64, np.array([0.0, -1.0]), np.array([1.0, 0.0])
    )
    assert len(c.stack) == 1 and np.isfinite(c.mean[:, 2:]).all() and 1.4 < c.cycles < 1.8
    noise = rng.normal(0, 1, (frames, 8))
    assert not np.isfinite(cyc.estimate_period(noise)[0]) or cyc.estimate_period(noise)[1] < 0.6


def test_unseen_shoulder_and_hip_are_placed_near_the_truth():
    """A detector with three points per leg: the joint next to the trunk is placed, not observed."""
    import numpy as np
    from tests_support import EXAMPLES

    from biomimicry.capture import unseen
    from biomimicry.subjects import load_subject

    subject = load_subject("quadruped")
    names = subject.keypoints
    truth = np.load(EXAMPLES / "synth_dog" / "truth" / "a.npz")
    xy = truth["side_left__kp2d"].astype(float)
    conf = np.ones(xy.shape[:2])
    rules = subject.detectors["superanimal_quadruped"]["infer"]
    hidden = list(rules["joints"])
    seen_xy, seen_conf = xy.copy(), conf.copy()
    for name in hidden:
        seen_xy[:, names.index(name)] = np.nan
        seen_conf[:, names.index(name)] = 0.0
    out_xy, out_conf, placed = unseen.place(
        names, seen_xy, seen_conf, subject.rest, rules, list(subject.end_effectors)
    )
    assert {p.name for p in placed} == set(hidden)
    trunk = np.linalg.norm(
        xy[:, names.index("head_base")] - xy[:, names.index("tail_base")], axis=-1
    ).mean()
    for name in hidden:
        j = names.index(name)
        error = np.linalg.norm(out_xy[:, j] - xy[:, j], axis=-1).mean() / trunk
        assert error < 0.08, (name, error)  # within 8 % of the trunk-frame length
        assert 0 < out_conf[:, j].max() <= 0.35  # low confidence: an inference
    # a joint the detector does give is left alone
    again, _, none = unseen.place(names, xy, conf, subject.rest, rules, list(subject.end_effectors))
    assert not none and np.array_equal(again, xy)
