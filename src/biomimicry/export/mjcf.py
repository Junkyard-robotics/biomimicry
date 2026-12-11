"""MJCF export of the fitted kinematic graph, and its replay in MuJoCo.

The model is kinematic: gravity and contacts are switched off, and segment masses are nominal
(uniform density), present only because a simulator needs them. Joints carry no range: observed
ranges are not limits (V11).
"""

from __future__ import annotations

from xml.sax.saxutils import quoteattr

import numpy as np

from biomimicry.fit import rotations as rot
from biomimicry.fit.model import KinematicModel

ROOT_JOINTS = [("root_x", "slide", "1 0 0"), ("root_y", "slide", "0 1 0"), ("root_z", "slide", "0 0 1"),
               ("root_rx", "hinge", "1 0 0"), ("root_ry", "hinge", "0 1 0"), ("root_rz", "hinge", "0 0 1")]  # fmt: skip
NATURAL_FREQUENCY = 1000.0  # rad/s of every position servo


def _v(x) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.asarray(x).ravel())


def _quat(R: np.ndarray) -> str:
    rv = rot.log(R)
    angle = float(np.linalg.norm(rv))
    axis = rv / angle if angle > 1e-12 else np.array([1.0, 0, 0])
    return _v([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])


def build(model: KinematicModel, name: str, radii: dict[str, float], segments: dict[str, tuple[np.ndarray, np.ndarray]],
          header: str, gains: dict[str, float] | None = None) -> str:  # fmt: skip
    """MJCF text. ``segments`` gives the capsule end points of every link in its own frame."""
    children: dict[str, list] = {}
    for j in model.joints:
        children.setdefault(j.parent, []).append(j)
    lines = [
        f"<!-- {header} -->",
        f"<mujoco model={quoteattr(name)}>",
        '  <compiler angle="radian" autolimits="false"/>',
        '  <option gravity="0 0 0" timestep="0.00025" integrator="implicitfast"><flag contact="disable"/></option>',
        '  <default><geom type="capsule" density="1000" rgba="0.75 0.77 0.8 1" contype="0" conaffinity="0"/>'
        '<site size="0.004" rgba="0.9 0.3 0.1 1"/><joint armature="0.0005"/></default>',
        "  <worldbody>",
    ]
    servo: list[str] = []

    def body(link: str, joint, depth: int) -> None:
        pad = "  " * depth
        if joint is None:
            lines.append(f'{pad}<body name="{link}" pos="0 0 0">')
            for jn, kind, axis in ROOT_JOINTS:
                lines.append(f'{pad}  <joint name="{jn}" type="{kind}" axis="{axis}"/>')
                servo.append(jn)
        else:
            lines.append(
                f'{pad}<body name="{link}" pos="{_v(joint.origin)}" quat="{_quat(joint.home)}">'
            )
            for i, axis in enumerate(joint.axes):
                lines.append(
                    f'{pad}  <joint name="{joint.id}:{i}" type="hinge" axis="{_v(axis)}"/>'
                )
                servo.append(f"{joint.id}:{i}")
        a, b = segments[link]
        lines.append(
            f'{pad}  <geom name="{link}_geom" fromto="{_v(a)} {_v(b)}" size="{radii[link]:.6g}"/>'
        )
        for kp, (owner, offset) in model.points.items():
            if owner == link:
                lines.append(f'{pad}  <site name="kp_{kp}" pos="{_v(offset)}"/>')
        for child in children.get(link, []):
            body(child.child, child, depth + 1)
        lines.append(f"{pad}</body>")

    body(model.root, None, 2)
    lines.append("  </worldbody>")
    lines.append("  <actuator>")
    for jn in servo:
        kp = (gains or {}).get(jn, 1.0)
        lines.append(f'    <position name="servo_{jn}" joint="{jn}" kp="{kp:.6g}" dampratio="1"/>')
    lines += ["  </actuator>", "</mujoco>"]
    return "\n".join(lines) + "\n"


def servo_gains(xml: str) -> dict[str, float]:
    """Position gains that give every joint the same natural frequency at the reference pose."""
    import mujoco

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    out = {}
    for a in range(m.nu):
        j = m.actuator_trnid[a, 0]
        out[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)] = float(
            M[m.jnt_dofadr[j], m.jnt_dofadr[j]] * NATURAL_FREQUENCY**2
        )
    return out


def qpos_of(root_pos: np.ndarray, root_rot: np.ndarray, q: np.ndarray) -> np.ndarray:
    """MuJoCo coordinates (samples, 6 + ndof): root slides, root XYZ angles, joint angles."""
    return np.concatenate([root_pos, rot.euler_xyz(rot.exp(root_rot)), q], axis=-1)


def replay(xml: str, qpos: np.ndarray, period: float, sites: list[str], slow: float = 4.0) -> dict:
    """Kinematic check and position-controlled replay of one cycle.

    Returns the site paths MuJoCo computes directly from the coordinates (``kinematic``) and
    those it reaches under position control (``controlled``), both on the cycle samples. The
    comparison with the fitted model is left to the caller.
    """
    import mujoco

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    K = len(qpos)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in sites]
    kinematic = np.zeros((K, len(sites), 3))
    for k in range(K):
        d.qpos[:] = qpos[k]
        mujoco.mj_forward(m, d)
        kinematic[k] = d.site_xpos[ids]
    T = period * slow
    spec = np.fft.rfft(qpos, axis=0)
    freq = 2j * np.pi * np.arange(spec.shape[0]) / T

    def at(t: float, order: int = 0) -> np.ndarray:
        terms = spec * (np.exp(freq * t) * freq**order)[:, None]
        return ((terms[0].real if order == 0 else 0.0) + 2 * terms[1:].real.sum(0)) / K

    # A critically damped servo answers as w^2 / (s + w)^2. Feeding it q + 2 q'/w + q''/w^2 undoes
    # that lag exactly for a joint of constant inertia; what is left comes from inertia coupling.
    w = NATURAL_FREQUENCY

    def command(t: float) -> np.ndarray:
        return at(t) + 2.0 / w * at(t, 1) + at(t, 2) / w**2

    d.qpos[:] = at(0.0)
    d.qvel[:] = at(0.0, 1)
    mujoco.mj_forward(m, d)
    steps = int(round(T / m.opt.timestep))
    controlled = np.zeros((K, len(sites), 3))
    marks = {int(round(k * steps / K)): k for k in range(K)}
    worst_tracking = 0.0
    for i in range(steps):
        if i in marks:
            controlled[marks[i]] = d.site_xpos[ids]
            worst_tracking = max(
                worst_tracking, float(np.abs(d.qpos - at(i * m.opt.timestep)).max())
            )
        d.ctrl[:] = command(i * m.opt.timestep)
        mujoco.mj_step(m, d)
    return {
        "kinematic": kinematic,
        "controlled": controlled,
        "slow_factor": slow,
        "tracking_rad": worst_tracking,
    }
