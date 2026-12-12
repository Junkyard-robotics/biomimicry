"""Inverse kinematics on a fixed skeleton, by mink (Apache-2.0) on a MuJoCo model.

The skeleton of a subject becomes a MuJoCo model: a free root body and one body per link, attached by
a ball joint at the link's origin, with a site at every keypoint. Bone lengths are part of the model,
so they are constant by construction (V17). mink then finds, for every sample of the cycle, the pose
whose sites are closest to the target keypoints. A foot in stance gets a strong position task on its
planted point, so foot slip is removed by the solver and not hidden.

Nothing here is specific to a subject: joint types are not assumed (every joint is a ball), and the
roll about a bone, which positions do not show, is held near the rest pose by a weak posture task.
"""

from __future__ import annotations

from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from biomimicry.subjects import Subject

SOLVER = "daqp"


def versions() -> dict[str, str]:
    from importlib.metadata import version

    return {"mink": version("mink"), "mujoco": version("mujoco"), "daqp": version("daqp")}


def skeleton_xml(subject: Subject, names: list[str], rest: dict[str, np.ndarray]) -> str:
    """MJCF of the skeleton in its rest pose: free root, ball joints, a site per keypoint."""
    root = subject.root
    pts = [k for k in root.points if k in names]
    centre = np.mean([rest[k] for k in pts], axis=0)

    def v(x) -> str:
        return " ".join(f"{float(c):.9g}" for c in x)

    inertial = '<inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>'

    def body(link, origin_parent: np.ndarray, depth: int) -> str:
        pad = "  " * depth
        origin = rest[link.origin]
        out = f'{pad}<body name="{link.id}" pos="{v(origin - origin_parent)}">\n'
        out += f'{pad}  <joint name="{link.id}" type="ball"/>\n{pad}  {inertial}\n'
        out += f'{pad}  <site name="{link.tip}" pos="{v(rest[link.tip] - origin)}"/>\n'
        for child in subject.children(link.id):
            out += body(child, origin, depth + 1)
        return out + f"{pad}</body>\n"

    xml = '<mujoco model="skeleton">\n  <option gravity="0 0 0"/>\n  <worldbody>\n'
    xml += f'    <body name="{root.id}" pos="{v(centre)}">\n      <freejoint name="{root.id}"/>\n      {inertial}\n'
    for k in pts:
        xml += f'      <site name="{k}" pos="{v(rest[k] - centre)}"/>\n'
    for child in subject.children(root.id):
        xml += body(child, centre, 3)
    return xml + "    </body>\n  </worldbody>\n</mujoco>\n"


@dataclass
class Fit:
    rotations: dict[str, np.ndarray]  # link id -> (K, 3, 3), identity in the rest pose
    centre: np.ndarray  # (K, 3) centre of the root keypoints
    positions: np.ndarray  # (K, J, 3) keypoints of the rigid skeleton
    q: np.ndarray  # (K, nq) coordinates of the MuJoCo model, to start a later solve from
    iterations: int


def track(
    model: mujoco.MjModel,
    sites: list[str],
    targets: np.ndarray,
    weights: np.ndarray,
    start: np.ndarray,
    posture: np.ndarray,
    posture_target: np.ndarray | None = None,
    passes: int = 2,
    max_iterations: int = 60,
    tolerance: float = 1e-7,
    lm_damping: float = 1.0,
    damping: float = 1e-4,
) -> tuple[np.ndarray, int]:
    """Coordinates (K, nq) whose ``sites`` follow ``targets`` (K, S, 3) with ``weights`` (K, S).

    ``start`` is one configuration (the solve walks along the cycle from it, ``passes`` times, so that
    every sample starts from a converged neighbour) or one per sample. ``posture`` (nv) is the cost
    that holds each degree of freedom near ``posture_target`` (default: the start) where the targets
    leave it free.
    """
    K = len(targets)
    configuration = mink.Configuration(model)
    per_sample = np.ndim(start) == 2
    hold = mink.PostureTask(model, cost=posture)
    frame = [
        mink.FrameTask(n, "site", position_cost=1.0, orientation_cost=0.0, lm_damping=lm_damping)
        for n in sites
    ]
    out = np.zeros((K, model.nq))
    used = 0
    q = np.array(start[0] if per_sample else start, dtype=float)
    if posture_target is not None:
        hold.set_target(posture_target)
    elif not per_sample:
        hold.set_target(q)
    for _ in range(1 if per_sample else passes):
        for k in range(K):
            if per_sample:
                q = np.array(start[k], dtype=float)
                if posture_target is None:
                    hold.set_target(q)
            configuration.update(q)
            tasks: list = [hold]
            for s, task in enumerate(frame):
                target, cost = targets[k, s], float(weights[k, s])
                if not np.all(np.isfinite(target)) or cost <= 0:
                    continue
                task.set_position_cost(cost)
                task.set_target(mink.SE3.from_translation(np.asarray(target, dtype=float)))
                tasks.append(task)
            for _i in range(max_iterations):
                velocity = mink.solve_ik(configuration, tasks, 1.0, SOLVER, damping=damping)
                configuration.integrate_inplace(velocity, 1.0)
                used += 1
                if float(np.max(np.abs(velocity))) < tolerance:
                    break
            q = configuration.q.copy()
            out[k] = q
    return out, used


def site_positions(model: mujoco.MjModel, q: np.ndarray, sites: list[str]) -> np.ndarray:
    data = mujoco.MjData(model)
    out = np.zeros((len(q), len(sites), 3))
    for k in range(len(q)):
        data.qpos[:] = q[k]
        mujoco.mj_kinematics(model, data)
        for s, n in enumerate(sites):
            out[k, s] = data.site(n).xpos
    return out


def solve(
    subject: Subject,
    names: list[str],
    rest: dict[str, np.ndarray],
    targets: np.ndarray,
    weights: np.ndarray | None = None,
    planted: np.ndarray | None = None,
    stance: np.ndarray | None = None,
    stance_cost: float = 100.0,
    posture_cost: float = 1e-2,
    start: np.ndarray | None = None,
    smooth_cost: float = 0.0,
    smooth_harmonics: int = 5,
) -> Fit:
    """Poses of the rigid skeleton closest to ``targets`` (K, J, 3) over a periodic cycle.

    ``weights`` (K, J) scale the position task of each keypoint. ``stance`` (K, E) says when each end
    effector is planted and ``planted`` (K, E, 3) where; those tasks get ``stance_cost``. ``start``
    (K, nq) restarts from an earlier solution (used when the same cycle is solved again with small
    changes of the targets).
    """
    K = len(targets)
    model = mujoco.MjModel.from_xml_string(skeleton_xml(subject, names, rest))
    sites = [n for n in names if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) >= 0]
    idx = [names.index(n) for n in sites]
    w = (np.ones((K, len(names))) if weights is None else np.array(weights, dtype=float))[:, idx]
    x = np.array(targets[:, idx], dtype=float)
    effectors = list(subject.end_effectors)
    if stance is not None:
        for e, n in enumerate(effectors):
            if n in sites:
                s = sites.index(n)
                on = stance[:, e] & np.all(np.isfinite(planted[:, e]), axis=-1)
                x[on, s] = planted[on, e]
                w[on, s] = stance_cost
    rest_q = mink.Configuration(model).q.copy()
    posture = np.full(model.nv, posture_cost)
    posture[:6] = 0.0
    if start is None:
        first = rest_q.copy()
        first[:3] += np.nanmean(targets[0], axis=0) - np.mean([rest[n] for n in names], axis=0)
        q, used = track(model, sites, x, w, first, posture, rest_q)
    else:
        q, used = track(
            model, sites, x, w, start, posture, rest_q, max_iterations=6, tolerance=1e-6
        )
    if smooth_cost > 0:
        # Temporal smoothness: the coordinates of the first solve, low-passed around the cycle, are
        # what a second solve is held near while it still follows the targets and the planted feet.
        calm = q.copy()
        quats = [(3, 7)] + [
            (int(model.jnt_qposadr[j]), int(model.jnt_qposadr[j]) + 4)
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL
        ]
        for a, b in quats:
            for k in range(1, K):
                if calm[k, a:b] @ calm[k - 1, a:b] < 0:
                    calm[k, a:b] *= -1
        spectrum = np.fft.rfft(calm, axis=0)
        spectrum[smooth_harmonics + 1 :] = 0
        calm = np.fft.irfft(spectrum, n=K, axis=0)
        for a, b in quats:
            calm[:, a:b] /= np.linalg.norm(calm[:, a:b], axis=1, keepdims=True)
        hold = np.full(model.nv, smooth_cost)
        hold[:6] = smooth_cost
        q, more = track(model, sites, x, w, calm, hold, None, max_iterations=20, tolerance=1e-6)
        used += more
    data = mujoco.MjData(model)
    links = [l.id for l in subject.links]
    rotations = {l: np.zeros((K, 3, 3)) for l in links}
    positions = np.full((K, len(names), 3), np.nan)
    pts = [n for n in subject.root.points if n in names]
    for k in range(K):
        data.qpos[:] = q[k]
        mujoco.mj_kinematics(model, data)
        for l in links:
            rotations[l][k] = data.body(l).xmat.reshape(3, 3)
        for n in sites:
            positions[k, names.index(n)] = data.site(n).xpos
    centre = positions[:, [names.index(n) for n in pts]].mean(1)
    return Fit(rotations, centre, positions, q, used)


def planted_targets(
    positions: np.ndarray, stance: np.ndarray, stride: np.ndarray, ground: float = 0.0
) -> np.ndarray:
    """Where each stance foot is planted, in the frame that walks in place.

    ``positions`` (K, E, 3) are the end effectors over the cycle with the trunk walking in place; in
    the world the trunk advances by ``stride`` per cycle, so a planted foot is one fixed world point
    seen to slide backwards. The point is the mean of the foot's world positions over its stance, on
    the ground.
    """
    K, E, _ = positions.shape
    out = np.full((K, E, 3), np.nan)
    for e in range(E):
        on = stance[:, e]
        if not on.any() or on.all():
            continue
        start = next(k for k in range(K) if on[k] and not on[k - 1])
        length = next(i for i in range(K) if not on[(start + i) % K])
        run = start + np.arange(length)
        world = positions[run % K, e] + run[:, None] / K * stride[None]
        point = world.mean(0)
        point[2] = ground
        out[run % K, e] = point - run[:, None] / K * stride[None]
    return out
