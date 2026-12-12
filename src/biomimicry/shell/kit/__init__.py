"""Robot shell kit: parametric parts that show the kinematic model instead of hiding it.

Every part is a function of a few lengths and directions and returns :class:`Piece` meshes in the
frame of the link it is bound to. A subject config maps its link covers and joint types to parts
(``shell_kit`` in ``subjects/<class>.yaml``), so another subject class reuses the kit. The parts are
a concept: no mass, no collision role, no claim that they can be manufactured.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from biomimicry.export import mesh
from biomimicry.fit import rotations as rot

#: Materials: off-white panels, dark housings, one accent colour.
MATERIALS = {
    "panel": {"color": (0.92, 0.91, 0.88), "metallic": 0.0, "roughness": 0.55},
    "housing": {"color": (0.13, 0.14, 0.16), "metallic": 0.55, "roughness": 0.38},
    "accent": {"color": (0.96, 0.42, 0.10), "metallic": 0.1, "roughness": 0.5},
    "pad": {"color": (0.22, 0.23, 0.25), "metallic": 0.0, "roughness": 0.9},
}


@dataclass
class Piece:
    tag: str  # suffix of the node name
    mesh: mesh.Mesh
    material: str
    kind: str  # the cover kind written to shell.json


def ring(
    centre: np.ndarray,
    axis: np.ndarray,
    radius: float,
    tube: float,
    around: int = 36,
    across: int = 10,
) -> mesh.Mesh:
    """A torus about ``axis``."""
    d, u, v = mesh.basis(axis)
    a = np.linspace(0, 2 * np.pi, around, endpoint=False)
    b = np.linspace(0, 2 * np.pi, across, endpoint=False)
    out = np.cos(a)[:, None] * u[None] + np.sin(a)[:, None] * v[None]  # (around, 3)
    verts = (
        np.asarray(centre)[None, None]
        + (radius + tube * np.cos(b))[None, :, None] * out[:, None]
        + (tube * np.sin(b))[None, :, None] * d[None, None]
    ).reshape(-1, 3)
    faces = []
    for i in range(around):
        for j in range(across):
            p, q = i * across + j, i * across + (j + 1) % across
            r, s = ((i + 1) % around) * across + j, ((i + 1) % around) * across + (j + 1) % across
            faces += [[p, r, q], [q, r, s]]
    return mesh.Mesh(verts, np.array(faces)).with_normals()


def half_shell(a: np.ndarray, b: np.ndarray, ra: float, rb: float, hint: np.ndarray, side: float, seam: float,
               thickness: float = 0.16, power: float = 2.0, arc: int = 16) -> mesh.Mesh:  # fmt: skip
    """One of the two plates of a link cover: half of a tapered tube from ``a`` to ``b``, on the
    ``side`` (+1 or -1) of the plane through the bone and ``hint``, set back from that plane by
    half the ``seam``. The plate has a thickness (a share of its radius), so it reads as a panel."""
    d, u, v = mesh.basis(b - a, hint)
    length = float(np.linalg.norm(b - a))
    chamfer = min(0.3 * max(ra, rb), 0.25 * length)
    ts = np.array([0.0, chamfer, length - chamfer, length]) / max(length, 1e-9)
    shrink = np.array([0.82, 1.0, 1.0, 0.82])
    ang = np.linspace(0.0, np.pi, arc)
    e = 2.0 / power
    cu = np.sign(np.cos(ang)) * np.abs(np.cos(ang)) ** e
    sv = np.abs(np.sin(ang)) ** e
    rows = []
    for inner in (1.0, 1.0 - thickness):
        for t, k in zip(ts, shrink, strict=True):
            r = (ra + t * (rb - ra)) * k * inner
            centre = a + t * (b - a)
            rows.append(centre[None] + np.outer(r * cu, u) + side * np.outer(r * sv + seam / 2, v))
    n = len(ts)
    verts = np.concatenate(rows)
    idx = lambda layer, i, j: (layer * n + i) * arc + j  # noqa: E731
    faces = []
    flip = side > 0

    def quad(p, q, r, s, turn):
        faces.extend([[p, q, r], [q, s, r]] if turn else [[p, r, q], [q, r, s]])

    for i in range(n - 1):
        for j in range(arc - 1):
            quad(idx(0, i, j), idx(0, i, j + 1), idx(0, i + 1, j), idx(0, i + 1, j + 1), flip)
            quad(idx(1, i, j), idx(1, i, j + 1), idx(1, i + 1, j), idx(1, i + 1, j + 1), not flip)
        for j in (0, arc - 1):  # the two seam edges
            quad(idx(0, i, j), idx(1, i, j), idx(0, i + 1, j), idx(1, i + 1, j), flip == (j == 0))
    for i, turn in ((0, not flip), (n - 1, flip)):  # the two end rims
        for j in range(arc - 1):
            quad(idx(0, i, j), idx(0, i, j + 1), idx(1, i, j), idx(1, i, j + 1), turn)
    return mesh.Mesh(verts, np.array(faces)).with_normals()


def box(a: np.ndarray, b: np.ndarray, half_u: float, half_v: float, hint: np.ndarray) -> mesh.Mesh:
    d, u, v = mesh.basis(b - a, hint)
    c = np.array([a, b])
    return mesh.loft(
        c,
        np.tile(u, (2, 1)),
        np.tile(v, (2, 1)),
        np.full(2, half_u),
        np.full(2, half_v),
        power=8.0,
        segments=24,
    )


# --- parts ----------------------------------------------------------------------------------------


def hinge_housing(
    axis: np.ndarray, radius: float, width: float, shift: float = 0.0, both_faces: bool = True
) -> list[Piece]:
    """A cylinder on the fitted axis with an end cap and an axis mark. ``shift`` moves it along the
    axis (a housing on the side of a limb sits outboard); ``both_faces`` caps and marks both ends."""
    axis = rot.unit(axis)
    lip = 0.12 * width
    out = [
        Piece("", mesh.disc(axis * shift, axis, radius, width, segments=32), "housing", "housing")
    ]
    for sign, tag in ((1.0, "_cap_a"), (-1.0, "_cap_b"))[: 2 if both_faces else 1]:
        at = axis * (shift + sign * (width / 2 + lip / 2))
        out.append(
            Piece(tag, mesh.disc(at, axis, 1.08 * radius, lip, segments=32), "housing", "housing")
        )
        out.append(Piece(tag.replace("cap", "mark"), mesh.disc(at + axis * sign * lip * 0.6, axis, 0.24 * radius, lip, segments=20),
                         "accent", "axis_mark"))  # fmt: skip
    return out


def gimbal_housing(axis_1: np.ndarray, axis_2: np.ndarray, radius: float) -> list[Piece]:
    """Two nested rings, one about each fitted axis, around a small hub."""
    tube = 0.15 * radius
    return [
        Piece("_ring_1", ring(np.zeros(3), axis_1, radius - tube, tube), "housing", "gimbal"),
        Piece(
            "_ring_2", ring(np.zeros(3), axis_2, 0.68 * radius - tube, tube), "housing", "gimbal"
        ),
        Piece("_hub", mesh.capsule(np.zeros(3), np.zeros(3), 0.34 * radius), "accent", "axis_mark"),
    ]


def actuator(axis: np.ndarray, radius: float, length: float, offset: float) -> list[Piece]:
    """A motor-sized cylinder on the joint axis, beside the housing. A placeholder, labelled concept."""
    axis = rot.unit(axis)
    return [
        Piece(
            "", mesh.disc(axis * offset, axis, radius, length, segments=28), "housing", "actuator"
        )
    ]


def link_cover(
    a: np.ndarray, b: np.ndarray, ra: float, rb: float, hint: np.ndarray, seam: float
) -> list[Piece]:
    """Two half-shell plates with a seam between them, tapered from ``ra`` to ``rb``. The plates
    stay inside the radius: the seam is taken out of it."""
    ra, rb = ra - seam / 2, rb - seam / 2
    return [
        Piece("_a", half_shell(a, b, ra, rb, hint, 1.0, seam), "panel", "limb"),
        Piece("_b", half_shell(a, b, ra, rb, hint, -1.0, seam), "panel", "limb"),
    ]


def head_module(a: np.ndarray, b: np.ndarray, radius: float, hint: np.ndarray) -> list[Piece]:
    """A tapered nose cone with a dark sensor bar across its front."""
    d, u, v = mesh.basis(b - a, hint)
    length = float(np.linalg.norm(b - a))
    ts = np.array([0.0, 0.12, 0.6, 1.0, 1.12])
    r = radius * np.array([0.8, 1.0, 0.85, 0.55, 0.3])
    centres = a[None] + (ts * length)[:, None] * d[None]
    cone = mesh.loft(
        centres, np.tile(u, (5, 1)), np.tile(v, (5, 1)), r, r * 0.9, power=2.0, segments=28
    )
    bar_at = a + d * 0.75 * length + v * 0.55 * radius * np.sign(v[2] if abs(v[2]) > 0.3 else 1.0)
    bar = box(
        bar_at - u * 0.55 * radius, bar_at + u * 0.55 * radius, 0.08 * radius, 0.12 * radius, d
    )
    return [Piece("", cone, "panel", "head"), Piece("_sensor", bar, "housing", "sensor")]


def trunk_module(a: np.ndarray, b: np.ndarray, half_width: float, half_height: float, seam: float,
                 lateral: np.ndarray, front_at_a: bool) -> list[Piece]:  # fmt: skip
    """A chassis in three sections with panel lines between them and a sensor bar at the head end."""
    d = rot.unit(b - a)
    a2, b2 = a - d * 0.9 * half_height, b + d * 0.9 * half_height
    cuts = [0.0, 0.3, 0.7, 1.0]
    labels = ["front", "mid", "rear"] if front_at_a else ["rear", "mid", "front"]
    taper = lambda t: 1.0 - 0.16 * abs(2 * t - 1) ** 2  # noqa: E731
    out = []
    _, u, v = mesh.basis(d, lateral)
    for i, label in enumerate(labels):
        s = a2 + (b2 - a2) * cuts[i] + d * (seam / 2 if i else 0.0)
        e = a2 + (b2 - a2) * cuts[i + 1] - d * (seam / 2 if i < 2 else 0.0)
        ts = np.linspace(cuts[i], cuts[i + 1], 4)
        centres = s[None] + np.linspace(0, 1, 4)[:, None] * (e - s)[None]
        wu = np.array([half_width * taper(t) for t in ts])
        wv = np.array([half_height * taper(t) for t in ts])
        out.append(Piece(f"_{label}", mesh.loft(centres, np.tile(u, (4, 1)), np.tile(v, (4, 1)), wu, wv, power=4.2, segments=32),
                         "panel", "trunk"))  # fmt: skip
    head_end, sign = (a2, -1.0) if front_at_a else (b2, 1.0)
    up = v if v[2] > 0 else -v
    at = head_end - d * sign * 0.06 * half_height + up * 0.45 * half_height
    out.append(Piece("_sensor", box(at - u * 0.6 * half_width, at + u * 0.6 * half_width, 0.07 * half_height, 0.1 * half_height, d),
                     "housing", "sensor"))  # fmt: skip
    return out


def chain_segments(
    a: np.ndarray, b: np.ndarray, radius: float, axis: np.ndarray, count: int = 4
) -> list[Piece]:
    """A chain of short links: repeated small housings on a thin spine (necks and tails)."""
    d = rot.unit(b - a)
    out = [Piece("_spine", mesh.capsule(a, b, 0.32 * radius, segments=14), "housing", "segment")]
    for i in range(count):
        t = (i + 0.5) / count
        r = radius * (1.0 - 0.35 * t)
        centre = a + t * (b - a)
        out.append(
            Piece(
                f"_seg{i}",
                mesh.disc(centre, d, r, 0.55 * float(np.linalg.norm(b - a)) / count, segments=24),
                "panel",
                "segment",
            )
        )
    return out


def foot_pad(centre: np.ndarray, normal: np.ndarray, radius: float) -> list[Piece]:
    """A pad under an end effector. The viewer lights it while the gait file says the foot is planted."""
    return [
        Piece("", mesh.disc(centre, normal, radius, 0.5 * radius, segments=24), "pad", "foot_pad")
    ]


PARTS = {
    "hinge_housing": hinge_housing, "gimbal_housing": gimbal_housing, "actuator": actuator, "link_cover": link_cover,
    "head_module": head_module, "trunk_module": trunk_module, "chain_segments": chain_segments, "foot_pad": foot_pad,
}  # fmt: skip
