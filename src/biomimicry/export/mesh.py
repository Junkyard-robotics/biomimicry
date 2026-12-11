"""Triangle meshes built from parameters: capsules, lofted covers, discs. Plain numpy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from biomimicry.fit import rotations as rot


@dataclass
class Mesh:
    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3) int
    normals: np.ndarray | None = None

    def with_normals(self) -> Mesh:
        v, f = self.vertices, self.faces
        n = np.zeros_like(v)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        for i in range(3):
            np.add.at(n, f[:, i], fn)
        return Mesh(v, f, rot.unit(n))

    def transformed(self, R: np.ndarray, t: np.ndarray) -> Mesh:
        return Mesh(
            self.vertices @ R.T + t,
            self.faces,
            None if self.normals is None else self.normals @ R.T,
        )


def merge(meshes: list[Mesh]) -> Mesh:
    verts, faces, offset = [], [], 0
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + offset)
        offset += len(m.vertices)
    return Mesh(np.concatenate(verts), np.concatenate(faces)).with_normals()


def basis(
    direction: np.ndarray, hint: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit ``d`` and two unit vectors across it; ``hint`` fixes the first one when given."""
    d = rot.unit(np.asarray(direction, dtype=float))
    h = np.asarray(hint, dtype=float) if hint is not None else np.array([0.0, 1.0, 0.0])
    if abs(d @ rot.unit(h)) > 0.95:
        h = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = rot.unit(h - (h @ d) * d)
    return d, u, np.cross(d, u)


def loft(centres: np.ndarray, us: np.ndarray, vs: np.ndarray, a: np.ndarray, b: np.ndarray, power: float = 2.0,
         segments: int = 24, cap: bool = True) -> Mesh:  # fmt: skip
    """A skin through superellipse sections: section i is centred at ``centres[i]`` with half
    widths ``a[i]`` along ``us[i]`` and ``b[i]`` along ``vs[i]``; ``power`` 2 is an ellipse,
    higher values square the section off."""
    n = len(centres)
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    c, s = np.cos(ang), np.sin(ang)
    e = 2.0 / power
    cu, sv = np.sign(c) * np.abs(c) ** e, np.sign(s) * np.abs(s) ** e
    rings = [centres[i] + np.outer(a[i] * cu, us[i]) + np.outer(b[i] * sv, vs[i]) for i in range(n)]
    verts = np.concatenate(rings)
    faces = []
    for i in range(n - 1):
        for j in range(segments):
            p, q = i * segments + j, i * segments + (j + 1) % segments
            faces += [[p, q, p + segments], [q, q + segments, p + segments]]
    if cap:
        verts = np.concatenate([verts, centres[:1], centres[-1:]])
        first, last = n * segments, n * segments + 1
        for j in range(segments):
            faces.append([first, (j + 1) % segments, j])
            faces.append([last, (n - 1) * segments + j, (n - 1) * segments + (j + 1) % segments])
    return Mesh(verts, np.array(faces)).with_normals()


def capsule(
    p0: np.ndarray, p1: np.ndarray, radius: float, segments: int = 16, rings: int = 5
) -> Mesh:
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    length = float(np.linalg.norm(p1 - p0))
    d, u, v = basis(p1 - p0 if length > 1e-9 else np.array([0.0, 0.0, 1.0]))
    t = np.linspace(0, np.pi / 2, rings + 1)
    back = [(p0 - d * radius * np.cos(x), radius * np.sin(x)) for x in t[1:]]
    front = [(p1 + d * radius * np.cos(x), radius * np.sin(x)) for x in t[::-1][:-1]]
    stations = [(p0 - d * radius, radius * 1e-3), *back, *front, (p1 + d * radius, radius * 1e-3)]
    centres = np.array([s[0] for s in stations])
    r = np.array([s[1] for s in stations])
    n = len(stations)
    return loft(centres, np.tile(u, (n, 1)), np.tile(v, (n, 1)), r, r, segments=segments)


def disc(
    centre: np.ndarray, axis: np.ndarray, radius: float, thickness: float, segments: int = 20
) -> Mesh:
    d, u, v = basis(axis)
    half = thickness / 2
    bevel = min(half * 0.5, radius * 0.2)
    zs = np.array([-half, -half + bevel, half - bevel, half])
    rs = np.array([radius - bevel, radius, radius, radius - bevel])
    centres = np.asarray(centre)[None] + zs[:, None] * d[None]
    return loft(centres, np.tile(u, (4, 1)), np.tile(v, (4, 1)), rs, rs, segments=segments)
