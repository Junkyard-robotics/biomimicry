"""URDF export (a tree; an animal has no kinematic loops) and its check in Pinocchio.

Joints are ``continuous`` so that no limit has to be invented: observed ranges are not limits.
A joint with several degrees of freedom becomes a chain of one-axis joints through massless
intermediate links. The root link floats: load it with a free-flyer base.
"""

from __future__ import annotations

from xml.sax.saxutils import quoteattr

import numpy as np

from biomimicry.fit import rotations as rot
from biomimicry.fit.model import KinematicModel


def _v(x) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.asarray(x).ravel())


def _rpy(R: np.ndarray) -> str:
    """URDF fixed-axis roll-pitch-yaw of a rotation matrix (R = Rz(y) Ry(p) Rx(r))."""
    pitch = np.arcsin(np.clip(-R[2, 0], -1, 1))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return _v([roll, pitch, yaw])


def build(
    model: KinematicModel,
    name: str,
    radii: dict[str, float],
    segments: dict[str, tuple[np.ndarray, np.ndarray]],
    header: str,
) -> str:
    lines = ['<?xml version="1.0"?>', f"<!-- {header} -->", f"<robot name={quoteattr(name)}>"]

    def link(link_id: str, visual: bool = True) -> None:
        if not visual:
            lines.append(f'  <link name="{link_id}"/>')
            return
        a, b = segments[link_id]
        length = float(np.linalg.norm(b - a))
        mid = (a + b) / 2
        d = rot.unit(b - a) if length > 1e-9 else np.array([0.0, 0.0, 1.0])
        from biomimicry.fit.frames import shortest_arc

        R = shortest_arc(np.array([[0.0, 0.0, 1.0]]), d[None])[0]
        lines.append(f'  <link name="{link_id}">')
        lines.append(
            f'    <visual><origin xyz="{_v(mid)}" rpy="{_rpy(R)}"/><geometry><cylinder radius="{radii[link_id]:.6g}" length="{max(length, 1e-4):.6g}"/></geometry></visual>'
        )
        lines.append("  </link>")

    link(model.root)
    for j in model.joints:
        link(j.child)
        parent = j.parent
        if len(j.axes) == 0:
            lines.append(f'  <joint name="{j.id}" type="fixed"><parent link="{parent}"/><child link="{j.child}"/>'
                         f'<origin xyz="{_v(j.origin)}" rpy="{_rpy(j.home)}"/></joint>')  # fmt: skip
        for i, axis in enumerate(j.axes):
            last = i == len(j.axes) - 1
            child = j.child if last else f"{j.child}__dof{i}"
            if not last:
                link(child, visual=False)
            origin = (
                f'<origin xyz="{_v(j.origin)}" rpy="{_rpy(j.home)}"/>'
                if i == 0
                else '<origin xyz="0 0 0" rpy="0 0 0"/>'
            )
            lines.append(f'  <joint name="{j.id}:{i}" type="continuous"><parent link="{parent}"/><child link="{child}"/>'
                         f'{origin}<axis xyz="{_v(axis)}"/></joint>')  # fmt: skip
            parent = child
    for kp, (owner, offset) in model.points.items():
        lines.append(f'  <link name="kp_{kp}"/>')
        lines.append(
            f'  <joint name="kp_{kp}_fixed" type="fixed"><parent link="{owner}"/><child link="kp_{kp}"/><origin xyz="{_v(offset)}" rpy="0 0 0"/></joint>'
        )
    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def pinocchio_points(
    path: str,
    model: KinematicModel,
    root_pos: np.ndarray,
    root_rot: np.ndarray,
    q: np.ndarray,
    names: list[str],
) -> np.ndarray:
    """Keypoint positions (samples, J, 3) computed by Pinocchio from the URDF file."""
    import pinocchio as pin

    pm = pin.buildModelFromUrdf(str(path), pin.JointModelFreeFlyer())
    data = pm.createData()
    order = model.coordinate_names()
    out = np.zeros((len(q), len(names), 3))
    for k in range(len(q)):
        qp = pin.neutral(pm)
        qp[:3] = root_pos[k]
        qp[3:7] = pin.Quaternion(rot.exp(root_rot[k])).coeffs()
        for i, coord in enumerate(order):
            joint = pm.joints[pm.getJointId(coord)]
            if joint.nq == 2:  # an unbounded revolute joint is stored as (cos, sin)
                qp[joint.idx_q : joint.idx_q + 2] = [np.cos(q[k, i]), np.sin(q[k, i])]
            else:
                qp[joint.idx_q] = q[k, i]
        pin.framesForwardKinematics(pm, data, qp)
        for j, n in enumerate(names):
            out[k, j] = data.oMf[pm.getFrameId(f"kp_{n}")].translation
    return out
