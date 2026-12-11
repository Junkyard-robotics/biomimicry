"""Unit tests of the fitting core on data with a known answer."""

import numpy as np

from biomimicry.contracts.base import Provenance, weakest
from biomimicry.fit import joints
from biomimicry.fit import rotations as rot

K = 64
T = np.arange(K) / K * 2 * np.pi
BONE = np.array([0.0, 0.0, -1.0])
P = {"harmonics": 6, "noise_floor_deg": 1.0, "expected_prior": 0.6, "margin_small": 6.0}


def relative(axes, angles, seed=0, noise_deg=0.0):
    A = rot.exp(np.array([0.2, -0.1, 0.3]))
    Q = np.repeat(A[None], K, 0)
    for axis, angle in zip(axes, angles, strict=True):
        Q = Q @ rot.axis_rot(np.asarray(axis, float), angle)
    if noise_deg:
        rng = np.random.default_rng(seed)
        Q = Q @ rot.exp(np.radians(noise_deg) * rng.standard_normal((K, 3)))
    return Q


def sigmas(deg):
    return np.full(K, np.radians(deg)), np.full(K, np.radians(deg))


def test_hinge_is_selected_and_axis_recovered():
    Q = relative([[0, 1, 0]], [0.5 * np.sin(T)], noise_deg=0.5)
    candidates = joints.select(Q, BONE, *sigmas(0.5), "hinge", P)
    chosen = candidates[0]
    assert chosen.model == "hinge"
    axis = rot.exp(np.array([0.2, -0.1, 0.3])) @ np.array([0, 1.0, 0])
    got = joints.world_axes(chosen, np.repeat(np.eye(3)[None], K, 0))[:, 0]
    assert np.degrees(rot.angle_between(got, axis, axial=True)).max() < 2.0
    assert {c.model for c in candidates} == {"fixed", "hinge", "universal", "ball"}


def test_two_axis_joint_is_not_called_a_hinge():
    Q = relative([[1, 0, 0], [0, 1, 0]], [0.25 * np.cos(T), 0.5 * np.sin(T)], noise_deg=0.3)
    chosen = joints.select(Q, BONE, *sigmas(0.3), "hinge", P)[0]
    assert chosen.model == "universal"


def test_still_joint_is_fixed():
    Q = relative([[0, 1, 0]], [np.zeros(K)], noise_deg=0.4)
    chosen = joints.select(Q, BONE, *sigmas(0.4), "hinge", P)[0]
    assert chosen.model == "fixed"


def test_weakest_provenance_wins():
    assert weakest("observed", "synthetic") == Provenance.synthetic
    assert weakest("measured", "observed") == Provenance.observed
    assert weakest("inferred", "observed", "measured") == Provenance.inferred
