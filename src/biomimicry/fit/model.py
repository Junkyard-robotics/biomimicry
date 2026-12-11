"""The fitted kinematic model: a tree of links joined by one-axis rotations.

A joint with d degrees of freedom is d rotations applied in order about axes fixed in the child
frame, after a constant "home" rotation:

    R_child = R_parent * home * Rot(axis_1, q_1) * ... * Rot(axis_d, q_d)

which is exactly how MJCF and URDF describe joints, so the exports are literal. The root is free
(position and rotation vector).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from biomimicry.fit import rotations as rot


@dataclass
class MJoint:
    id: str
    parent: str
    child: str
    type: str
    origin: np.ndarray  # (3,) in the parent link frame
    home: np.ndarray  # (3, 3)
    axes: np.ndarray  # (d, 3) child frame


class KinematicModel:
    def __init__(self, root: str, joints: list[MJoint], points: dict[str, tuple[str, np.ndarray]]):
        self.root = root
        self.joints = joints  # parents before children
        self.points = points  # keypoint -> (link, offset in the link frame)
        self.slices, n = {}, 0
        for j in joints:
            self.slices[j.id] = slice(n, n + len(j.axes))
            n += len(j.axes)
        self.ndof = n
        self.links = [root] + [j.child for j in joints]

    def coordinate_names(self) -> list[str]:
        return [f"{j.id}:{i}" for j in self.joints for i in range(len(j.axes))]

    def fk(self, root_pos: np.ndarray, root_rot: np.ndarray, q: np.ndarray):
        """Link rotations and origins. Inputs may carry a leading sample axis."""
        R = {self.root: rot.exp(root_rot)}
        p = {self.root: np.asarray(root_pos, dtype=float)}
        for j in self.joints:
            Rj = R[j.parent] @ j.home
            qs = q[..., self.slices[j.id]]
            for i in range(len(j.axes)):
                Rj = Rj @ rot.axis_rot(j.axes[i], qs[..., i])
            R[j.child] = Rj
            p[j.child] = p[j.parent] + R[j.parent] @ j.origin
        return R, p

    def keypoints(self, root_pos, root_rot, q, names: list[str]) -> np.ndarray:
        R, p = self.fk(root_pos, root_rot, q)
        return np.stack(
            [p[self.points[k][0]] + R[self.points[k][0]] @ self.points[k][1] for k in names],
            axis=-2,
        )

    def ik(
        self,
        target: np.ndarray,
        names: list[str],
        root_pos,
        root_rot,
        q,
        weights: np.ndarray | None = None,
    ):
        """Least-squares pose that reproduces keypoint ``target`` (J, 3), started from the given pose."""
        w = np.ones(len(names)) if weights is None else weights
        x0 = np.concatenate([root_pos, root_rot, q])

        def res(x):
            return ((self.keypoints(x[:3], x[3:6], x[6:], names) - target) * w[:, None]).ravel()

        sol = least_squares(res, x0, method="trf", max_nfev=30, xtol=1e-10, ftol=1e-10)
        return sol.x[:3], sol.x[3:6], sol.x[6:]

    def chain_dofs(self, link: str) -> list[int]:
        """Indices of the coordinates between the root and ``link``."""
        by_child = {j.child: j for j in self.joints}
        out: list[int] = []
        while link in by_child:
            s = self.slices[by_child[link].id]
            out = list(range(s.start, s.stop)) + out
            link = by_child[link].parent
        return out

    def point_jacobian(
        self, keypoint: str, root_pos, root_rot, q, dofs: list[int], eps: float = 1e-6
    ) -> np.ndarray:
        base = self.keypoints(root_pos, root_rot, q, [keypoint])[0]
        J = np.zeros((3, len(dofs)))
        for c, i in enumerate(dofs):
            dq = q.copy()
            dq[i] += eps
            J[:, c] = (self.keypoints(root_pos, root_rot, dq, [keypoint])[0] - base) / eps
        return J
