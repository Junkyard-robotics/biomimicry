"""The reused solvers: mink on the skeleton (constant bones, planted feet), and the prior-first type rule."""

import numpy as np

from biomimicry.adapters import mink_ik
from biomimicry.fit import joints, lm
from biomimicry.fit import rotations as rot
from biomimicry.project.params import DEFAULTS
from biomimicry.subjects import load_subject


def _subject():
    subject = load_subject("quadruped")
    names = list(subject.keypoints)
    rest = {n: np.array(subject.rest[n], dtype=float) for n in names}
    return subject, names, rest


def test_mink_keeps_bone_lengths_and_plants_the_stance_feet():
    subject, names, rest = _subject()
    K = 16
    rng = np.random.default_rng(3)
    base = np.array([rest[n] for n in names])
    sway = 0.03 * np.sin(2 * np.pi * np.arange(K) / K)
    targets = base[None] + rng.normal(0, 0.01, (K, len(names), 3))
    targets[:, :, 0] += sway[:, None]
    effectors = list(subject.end_effectors)
    stance = np.zeros((K, len(effectors)), dtype=bool)
    stance[:, 0] = True
    stance[2:9, 1] = True
    stride = np.array([0.4, 0.0, 0.0])
    e_idx = [names.index(e) for e in effectors]
    ground = float(base[e_idx, 2].mean())
    stance[:, 0] = np.arange(K) < 10
    planted = mink_ik.planted_targets(targets[:, e_idx], stance, stride, ground)
    fit = mink_ik.solve(subject, names, rest, targets, None, planted, stance)
    for link in subject.links:
        if link.parent is None:
            continue
        length = np.linalg.norm(
            fit.positions[:, names.index(link.tip)] - fit.positions[:, names.index(link.origin)],
            axis=1,
        )
        assert np.ptp(length) < 1e-9, f"{link.id} changes length"
        assert abs(length[0] - np.linalg.norm(rest[link.tip] - rest[link.origin])) < 1e-9
    for e in range(2):
        on = stance[:, e]
        world = fit.positions[on, e_idx[e]] + np.arange(K)[on, None] / K * stride
        assert np.linalg.norm(world - world.mean(0), axis=1).max() < 2e-3, "a planted foot slides"
    assert np.sqrt(np.nanmean((fit.positions - targets) ** 2)) < 0.03
    again = mink_ik.solve(subject, names, rest, targets, None, planted, stance)
    assert again.q.tobytes() == fit.q.tobytes()


def test_small_solver_matches_a_known_minimum_and_repeats_exactly():
    def res(x):
        return np.array([10 * (x[1] - x[0] ** 2), 1 - x[0], 0.1 * (x[2] - 2.0)])

    one = lm.solve(res, np.array([-1.2, 1.0, 0.0]), max_nfev=2000)
    two = lm.solve(res, np.array([-1.2, 1.0, 0.0]), max_nfev=2000)
    assert np.allclose(one.x, [1.0, 1.0, 2.0], atol=1e-5)
    assert one.x.tobytes() == two.x.tobytes()


def _fits(scores: dict[str, float]):
    out = []
    for model, score in scores.items():
        f = joints.JointFit.__new__(joints.JointFit)
        f.model, f.score = model, score
        out.append(f)
    return sorted(out, key=lambda f: f.score)


def test_prior_is_kept_unless_a_richer_model_wins_clearly_and_repeatably():
    full = _fits({"hinge": 60.0, "universal": 70.0, "fixed": 500.0, "ball": np.inf})
    # a poorer model that wins every resample is listed, not chosen
    d = joints.decide(
        "universal", full, [{"hinge": 60.0, "universal": 68.0, "fixed": 500.0}] * 24, 0.9, 20.0
    )
    assert d["model"] == "universal" and not d["replaced"] and d["runner"] == "hinge"
    # a richer model replaces the prior when it wins 90 % of resamples by the margin
    strong = [{"hinge": 200.0, "universal": 90.0, "fixed": 900.0}] * 23 + [
        {"hinge": 80.0, "universal": 90.0, "fixed": 900.0}
    ]
    d = joints.decide(
        "hinge",
        _fits({"hinge": 200.0, "universal": 90.0, "fixed": 900.0, "ball": np.inf}),
        strong,
        0.9,
        20.0,
    )
    assert d["model"] == "universal" and d["replaced"]
    # ... but not when it wins less often, or by less
    weak = [{"hinge": 100.0, "universal": 90.0, "fixed": 900.0}] * 24
    assert joints.decide("hinge", full, weak, 0.9, 20.0)["model"] == "hinge"
    split = strong[:12] + [{"hinge": 80.0, "universal": 90.0, "fixed": 900.0}] * 12
    assert joints.decide("hinge", full, split, 0.9, 20.0)["model"] == "hinge"
    # without resamples the prior stands
    assert joints.decide("universal", full, [], 0.9, 20.0)["model"] == "universal"
    # a prior the capture cannot show is stood in for by the richest model below it
    d = joints.decide("universal", full, [], 0.9, 20.0, hidden={"universal"})
    assert d["model"] == "hinge" and d["stand_in"]


def test_a_noisy_hinge_is_fitted_as_a_hinge_about_the_right_axis():
    K = 64
    phase = 2 * np.pi * np.arange(K) / K
    axis = rot.unit(np.array([0.1, 1.0, 0.05]))
    rng = np.random.default_rng(0)
    Q = rot.axis_rot(axis, 0.5 * np.sin(phase)) @ rot.exp(rng.normal(0, 0.01, (K, 3)))
    fits = joints.select(
        Q,
        np.array([0.0, 0.0, -1.0]),
        np.full(K, 0.02),
        np.full(K, 0.05),
        None,
        DEFAULTS["kinematics"],
    )
    best = fits[0]
    assert best.model == "hinge"
    assert np.degrees(rot.angle_between(best.axes_parent()[0], axis, axial=True)) < 2.0
