"""Clearance by construction: size every part inside the gap its neighbours leave over the cycle.

Each part is wrapped in a capsule (a segment and a radius, in the frame of its link) that contains
it. The capsules are carried through the fitted motion; where two that are not joined come closer
than their radii plus the wanted clearance, both are shrunk, down to a floor. What still touches
after that is an exception, listed with its phase. Because every capsule contains its part, no
exception means no interpenetration between the parts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Solid:
    id: str
    link: str  # the link whose frame carries it
    p0: np.ndarray
    p1: np.ndarray
    radius: float
    joined: set[str] = field(default_factory=set)  # ids of solids it is built to meet
    floor: float = 0.6  # smallest share of the nominal radius
    scale: float = 1.0
    box: np.ndarray | None = (
        None  # half extents along the link axes, centred between p0 and p1: a chassis
    )


def _closest(p1, q1, p2, q2, samples: int = 13) -> np.ndarray:
    """Smallest distance between two moving segments, per frame: (K,). Sampled along both."""
    t = np.linspace(0.0, 1.0, samples)
    a = p1[:, None] + t[None, :, None] * (q1 - p1)[:, None]
    b = p2[:, None] + t[None, :, None] * (q2 - p2)[:, None]
    return np.sqrt(((a[:, :, None] - b[:, None]) ** 2).sum(-1)).min(axis=(1, 2))


def world(solids: list[Solid], Rw: dict, pw: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        s.id: (
            pw[s.link] + np.einsum("kij,j->ki", Rw[s.link], s.p0),
            pw[s.link] + np.einsum("kij,j->ki", Rw[s.link], s.p1),
        )
        for s in solids
    }


def _to_box(box: Solid, other: Solid, ends: dict, Rw: dict, pw: dict) -> np.ndarray:
    """Points along ``other`` in the frame of the box, relative to its centre: (K, S, 3)."""
    t = np.linspace(0.0, 1.0, 13)
    p, q = ends[other.id]
    pts = p[:, None] + t[None, :, None] * (q - p)[:, None]
    local = np.einsum("kji,ksj->ksi", Rw[box.link], pts - pw[box.link][:, None])
    return local - 0.5 * (box.p0 + box.p1)


def _box_gap(local: np.ndarray, box: Solid, other: Solid) -> tuple[float, int]:
    """Smallest gap between the box at its current scale and the other solid, and the frame."""
    half = box.box * np.array(
        [1.0, box.scale, box.scale]
    )  # the chassis slims; its length is the spine
    outside = np.maximum(np.abs(local) - half, 0.0)
    d = np.sqrt((outside**2).sum(-1)).min(axis=1) - other.radius * other.scale
    k = int(np.argmin(d))
    return float(d[k]), k


def fit(
    solids: list[Solid], Rw: dict, pw: dict, clearance: float, passes: int = 12
) -> tuple[list[dict], float]:
    """Shrink the solids in place until the clearance holds; returns the exceptions and the
    smallest gap left between any two solids that are not joined (negative when they touch)."""
    ends = world(solids, Rw, pw)
    K = len(next(iter(ends.values()))[0])
    pairs, boxed = [], []
    for i, a in enumerate(solids):
        for b in solids[i + 1 :]:
            if b.id in a.joined or a.id in b.joined:
                continue
            if a.box is not None or b.box is not None:
                box, other = (a, b) if a.box is not None else (b, a)
                boxed.append((box, other, _to_box(box, other, ends, Rw, pw)))
                continue
            d = _closest(*ends[a.id], *ends[b.id])
            k = int(np.argmin(d))
            pairs.append((a, b, float(d[k]), k))
    for _ in range(passes):
        factor = {s.id: 1.0 for s in solids}
        for a, b, d, _k in pairs:
            have = a.radius * a.scale + b.radius * b.scale
            if have + clearance > d:
                # the part that can still shrink gives way; a part at its floor does not
                room = [(s, s.scale - s.floor) for s in (a, b)]
                total = sum(r for _, r in room)
                if total <= 1e-9:
                    continue
                over = have + clearance - d
                for s, r in room:
                    cut = over * (r / total) / s.radius
                    factor[s.id] = min(factor[s.id], max(s.scale - cut, s.floor) / s.scale)
        for box, other, local in boxed:
            if _box_gap(local, box, other)[0] < clearance:
                for s in (box, other):  # both give way a step at a time
                    factor[s.id] = min(factor[s.id], max(0.93 * s.scale, s.floor) / s.scale)
        if all(f >= 1.0 - 1e-9 for f in factor.values()):
            break
        for s in solids:
            s.scale *= factor[s.id]
    exceptions, smallest = [], np.inf
    found = [(a, b, d - a.radius * a.scale - b.radius * b.scale, k) for a, b, d, k in pairs]
    found += [(box, other, *_box_gap(local, box, other)) for box, other, local in boxed]
    for a, b, gap, k in found:
        smallest = min(smallest, gap)
        if gap < 0:
            exceptions.append({"a": a.id, "b": b.id, "links": [a.link, b.link], "depth_m": round(-gap, 5),
                               "at_cycle": round(k / K, 3)})  # fmt: skip
    return exceptions, float(smallest)
