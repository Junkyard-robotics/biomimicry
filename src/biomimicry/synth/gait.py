"""Synthetic walking subject with exact ground truth.

A legged subject from ``subjects/`` is animated from a recipe (proportions, gait timing, trunk
motion). Feet are planted without slip during stance and follow a smooth arc in swing; each leg
is solved in closed form, so every joint angle, joint axis and contact is known exactly.

Joint model of the generator (the truth the pipeline is scored against):

* first joint of a leg: two axes, abduction about the trunk's forward axis, then flexion;
* other leg joints: hinges about the leg plane's normal;
* other links (neck, tail, ...): a hinge about a recipe-given axis, or fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from biomimicry.fit import rotations as rot
from biomimicry.subjects import Subject


def scaled_subject(
    subject: Subject, proportions: dict[str, float], body_length_m: float
) -> Subject:
    """The subject with link lengths multiplied by ``proportions`` and rest positions in metres."""
    rest = {k: v.copy() for k, v in subject.rest.items()}
    root = subject.root
    centre = subject.reference_centre()
    stretch = np.array(
        [
            proportions.get("trunk_length", 1.0),
            proportions.get("trunk_width", 1.0),
            proportions.get("trunk_depth", 1.0),
        ]
    )
    for k in root.points:
        rest[k] = centre + (subject.rest[k] - centre) * stretch

    def factor(link_id: str) -> float:
        if link_id in proportions:
            return proportions[link_id]
        mirror = subject.mirror_link(link_id)
        return proportions.get(mirror, 1.0) if mirror else 1.0

    for link in subject.links:  # parents come first in the template order
        if link.origin and link.tip:
            rest[link.tip] = rest[link.origin] + factor(link.id) * (
                subject.rest[link.tip] - subject.rest[link.origin]
            )
    scaled = replace(subject, rest=rest)
    unit = body_length_m / scaled.reference_length()
    return replace(scaled, rest={k: v * unit for k, v in rest.items()})


def _smooth(u: np.ndarray) -> np.ndarray:
    return 10 * u**3 - 15 * u**4 + 6 * u**5


@dataclass
class Pose:
    """Everything known about the subject at N instants."""

    phase: np.ndarray  # (N,) unwrapped, in cycles
    keypoints: np.ndarray  # (N, J, 3) world, metres
    names: list[str]
    trunk_pos: np.ndarray  # (N, 3) reference centre
    link_rot: dict[str, np.ndarray]  # link id -> (N, 3, 3) world rotation (rest = identity)
    angles: dict[str, np.ndarray]  # joint id -> (N, dof) radians
    axes: dict[str, np.ndarray]  # joint id -> (N, dof, 3) world axes
    contact: np.ndarray  # (N, E) bool
    types: dict[str, str]


class Walker:
    def __init__(self, subject: Subject, recipe: dict[str, Any]):
        self.subject = subject  # already scaled, rest in metres
        g = recipe["gait"]
        self.unit = subject.reference_length()
        self.period = float(g["period_s"])
        self.stride = float(g["stride_bl"]) * self.unit
        self.duty = float(g["duty_factor"])
        self.touchdown = {k: float(v) for k, v in g["touchdown"].items()}
        self.step_height = float(g.get("step_height_bl", 0.1)) * self.unit
        self.stance_offset = float(g.get("stance_offset_bl", 0.0)) * self.unit
        self.circumduction = float(g.get("circumduction_bl", 0.04)) * self.unit
        self.crouch = float(g.get("crouch", 0.96))
        self.trunk = recipe.get("trunk", {})
        self.distal = recipe.get("distal", {})
        self.appendages = recipe.get("appendages", {})
        self.centre = subject.reference_centre()
        self.ground = min(subject.rest[e][2] for e in subject.end_effectors)
        self.names = subject.keypoints

    # -- trunk -------------------------------------------------------------------------
    def _trunk(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t, u = self.trunk, self.unit
        w = 2 * np.pi * P
        height = (self.centre[2] - self.ground) * self.crouch
        pos = np.stack(
            [
                self.stride * P + t.get("surge_bl", 0.0) * u * np.sin(2 * w + 0.4),
                t.get("sway_bl", 0.0) * u * np.sin(w + 0.9),
                height + t.get("bob_bl", 0.0) * u * np.cos(2 * w + 0.3),
            ],
            -1,
        )
        R = (
            rot.rz(np.radians(t.get("yaw_deg", 0.0)) * np.sin(w + 0.2))
            @ rot.ry(np.radians(t.get("pitch_deg", 0.0)) * np.sin(2 * w + 1.1))
            @ rot.rx(np.radians(t.get("roll_deg", 0.0)) * np.sin(w + 2.0))
        )
        return pos, R

    # -- one foot in the world -----------------------------------------------------------
    def _foot(self, effector: str, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        chain = self.subject.chain(effector)
        hip = self.subject.rest[chain[0].origin] - self.centre
        tau, beta = self.touchdown[effector], self.duty
        n = np.floor(P - tau)
        psi = (P - tau) - n
        stance = psi < beta
        u = np.clip((psi - beta) / (1 - beta), 0, 1)
        side = np.sign(hip[1]) if abs(hip[1]) > 1e-9 else 0.0
        rest_foot = self.subject.rest[effector] - self.centre
        x0 = self.stride * (n + tau) + rest_foot[0] + self.stride * beta / 2
        x = x0 + np.where(stance, 0.0, self.stride * _smooth(u))
        y = rest_foot[1] + side * (
            self.stance_offset + np.where(stance, 0.0, self.circumduction * np.sin(np.pi * u) ** 2)
        )
        z = np.where(stance, 0.0, self.step_height * np.sin(np.pi * u) ** 2)
        return np.stack([x, y, z], -1), stance, np.where(stance, psi / beta, u)

    # -- the whole pose --------------------------------------------------------------------
    def pose(self, phase: np.ndarray) -> Pose:
        P = np.asarray(phase, dtype=float)
        s = self.subject
        pos, R = self._trunk(P)
        kp: dict[str, np.ndarray] = {}
        link_rot = {s.root.id: R}
        angles, axes, types = {}, {}, {}
        for k in s.root.points:
            kp[k] = pos + np.einsum("nij,j->ni", R, s.rest[k] - self.centre)
        contact = []
        for effector in s.end_effectors:
            chain = s.chain(effector)
            foot, stance, local = self._foot(effector, P)
            contact.append(stance)
            origin = kp[chain[0].origin]
            q = np.einsum("nji,nj->ni", R, foot - origin)  # foot seen from the hip, trunk frame
            alpha = np.arctan2(q[:, 1], -q[:, 2])
            X, D = q[:, 0], np.hypot(q[:, 1], q[:, 2])
            vecs = [s.rest[l.tip] - s.rest[l.origin] for l in chain]
            lengths = [float(np.linalg.norm(v)) for v in vecs]
            rest_pitch = [float(np.arctan2(v[0], -v[2])) for v in vecs]
            if len(chain) == 3:
                d = self.distal.get(effector, self.distal.get("default", {}))
                a = np.radians(d.get("stance_deg", 8.0))
                b = np.radians(d.get("swing_deg", -30.0))
                gamma = rest_pitch[2] + np.where(
                    stance,
                    a * np.cos(np.pi * local),
                    -a * np.cos(np.pi * local) + b * np.sin(np.pi * local) ** 2,
                )
                X2, D2 = X - lengths[2] * np.sin(gamma), D - lengths[2] * np.cos(gamma)
            elif len(chain) == 2:
                gamma, X2, D2 = None, X, D
            else:
                raise ValueError(
                    f"leg to {effector} has {len(chain)} links; the generator handles 2 or 3"
                )
            l1, l2 = lengths[0], lengths[1]
            reach = np.hypot(X2, D2)
            if np.any(reach > (l1 + l2) * 0.999):
                raise ValueError(
                    f"leg to {effector} cannot reach its footfall: shorten the stride or crouch more"
                )
            bend = np.sign(np.cross([vecs[0][0], -vecs[0][2]], [vecs[1][0], -vecs[1][2]])) or 1.0
            a1 = np.arccos(np.clip((l1**2 + reach**2 - l2**2) / (2 * l1 * reach), -1, 1))
            knee = np.arccos(np.clip((l1**2 + l2**2 - reach**2) / (2 * l1 * l2), -1, 1))
            omega = np.arctan2(X2, D2)
            th1 = omega + bend * a1
            th2 = th1 - bend * (np.pi - knee)
            pitches = [th1, th2] + ([gamma] if gamma is not None else [])
            plane = R @ rot.rx(alpha)
            flex_axis = plane[:, :, 1]
            prev = None
            for i, link in enumerate(chain):
                link_rot[link.id] = plane @ rot.ry(-(pitches[i] - rest_pitch[i]))
                kp[link.tip] = kp[link.origin] + np.einsum("nij,j->ni", link_rot[link.id], vecs[i])
                rel = pitches[i] - rest_pitch[i] - (0.0 if prev is None else prev)
                prev = pitches[i] - rest_pitch[i]
                if i == 0:
                    angles[link.joint] = np.stack([alpha, rel], -1)
                    axes[link.joint] = np.stack([R[:, :, 0], flex_axis], 1)
                    types[link.joint] = "universal"
                else:
                    angles[link.joint] = rel[:, None]
                    axes[link.joint] = flex_axis[:, None, :]
                    types[link.joint] = "hinge"
        w = 2 * np.pi * P
        for link in s.links:  # the remaining links, parents first
            if link.id in link_rot:
                continue
            parent = link_rot[link.parent]
            spec = self.appendages.get(link.id)
            if spec:
                axis = rot.unit(np.array(spec["axis"], dtype=float))
                ang = np.radians(spec["amplitude_deg"]) * np.sin(
                    spec.get("harmonic", 1) * w + 2 * np.pi * spec.get("phase", 0.0)
                )
                link_rot[link.id] = parent @ rot.axis_rot(axis, ang)
                angles[link.joint] = ang[:, None]
                axes[link.joint] = np.einsum("nij,j->ni", parent, axis)[:, None, :]
                types[link.joint] = "hinge"
            else:
                link_rot[link.id] = parent
                angles[link.joint] = np.zeros((len(P), 0))
                axes[link.joint] = np.zeros((len(P), 0, 3))
                types[link.joint] = "fixed"
            kp[link.tip] = kp[link.origin] + np.einsum(
                "nij,j->ni", link_rot[link.id], s.rest[link.tip] - s.rest[link.origin]
            )
        return Pose(
            phase=P,
            keypoints=np.stack([kp[k] for k in self.names], 1),
            names=self.names,
            trunk_pos=pos,
            link_rot=link_rot,
            angles=angles,
            axes=axes,
            contact=np.stack(contact, -1),
            types=types,
        )
