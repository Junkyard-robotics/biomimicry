"""Joints a detector does not mark, placed from the ones it does.

Some detectors give three points per leg where the template has four. The joint nearest the trunk
(shoulder, hip) is then not seen at all. It is fixed to the trunk, so in the image it is a fixed
point of the trunk frame; and the bone below it keeps its length. Both facts together place it:

* the trunk frame of a frame of video runs from one trunk keypoint to another, with the
  perpendicular pointing away from the paws;
* the unseen joint is the point ``a, b`` of that frame, the same in every frame, whose distance to
  the next joint down the leg changes least over the pass;
* two weak priors keep the answer anatomical when the leg hardly moves: the template's own
  ``a, b``, and the template's ratio between the unseen bone and the next bone (or the ratio of two
  hand-measured lengths when both are given).

The result is an inference, not an observation: it is written with a low confidence and listed so
that the skeleton step can tag it ``inferred``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

PRIOR_SIGMA = 0.15  # of the trunk-frame length: how far from the template position is unsurprising
RATIO_SIGMA = 0.25  # relative: how far from the expected bone ratio is unsurprising
PRIOR_SHARE = 0.3  # weight of each prior against the constant-length condition


@dataclass
class Placed:
    name: str
    a: float
    b: float
    length_px: float  # median distance to the next joint
    length_change: float  # its spread over the pass, relative
    ratio: float  # to the next bone down
    expected_ratio: float
    frames: int


def _perp(u: np.ndarray) -> np.ndarray:
    return np.stack([-u[..., 1], u[..., 0]], -1)


def _sagittal(rest: dict[str, np.ndarray], name: str) -> np.ndarray:
    return np.array([rest[name][0], rest[name][2]])  # forward, up


def template_coordinates(rest: dict[str, np.ndarray], frame: tuple[str, str], name: str):
    """``a, b`` of a template joint in the trunk frame, with ``b`` positive away from the ground."""
    t, n = _sagittal(rest, frame[0]), _sagittal(rest, frame[1])
    u = n - t
    v = _perp(u)
    if v[1] < 0:  # up is positive
        v = -v
    d = _sagittal(rest, name) - t
    return float(d @ u / (u @ u)), float(d @ v / (v @ v))


def place(
    names: list[str],
    xy: np.ndarray,
    conf: np.ndarray,
    rest: dict[str, np.ndarray],
    rules: dict,
    paws: list[str],
    measured_ratio: dict[str, float] | None = None,
    fixed: dict[str, tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[Placed]]:
    """Fill the unseen joints of ``xy`` (F, J, 2) and ``conf`` (F, J); returns what was placed."""
    xy, conf = xy.copy(), conf.copy()
    frame = tuple(rules["frame"])
    it, in_ = names.index(frame[0]), names.index(frame[1])
    seen = lambda j: (conf[:, j] > 0) & np.isfinite(xy[:, j]).all(-1)  # noqa: E731
    T, N = xy[:, it], xy[:, in_]
    u = N - T
    v = _perp(u)
    trunk = seen(it) & seen(in_)
    paw_idx = [names.index(p) for p in paws if p in names]
    side = []
    for j in paw_idx:
        ok = trunk & seen(j)
        if ok.any():
            side.append(np.median(np.sum((xy[ok, j] - T[ok]) * v[ok], -1)))
    if not side or trunk.sum() < 8:
        return xy, conf, []
    if np.median(side) > 0:  # the perpendicular must point away from the paws
        v = -v
    placed = []
    for name, rule in rules["joints"].items():
        j, jn, jt = names.index(name), names.index(rule["next"]), names.index(rule["then"])
        if seen(j).mean() > 0.2:  # the detector does give it
            continue
        ok = trunk & seen(jn)
        both = ok & seen(jt)
        if ok.sum() < 8 or both.sum() < 8:
            continue
        a0, b0 = template_coordinates(rest, frame, name)
        expected = (measured_ratio or {}).get(name) or float(
            np.linalg.norm(_sagittal(rest, name) - _sagittal(rest, rule["next"]))
            / np.linalg.norm(_sagittal(rest, rule["next"]) - _sagittal(rest, rule["then"]))
        )
        size = np.linalg.norm(u[ok], axis=-1)
        lower = float(np.median(np.linalg.norm(xy[both, jn] - xy[both, jt], axis=-1)))
        n = int(ok.sum())
        share = np.sqrt(PRIOR_SHARE * n)

        def distance(x, ok=ok, jn=jn):
            p = T[ok] + x[0] * u[ok] + x[1] * v[ok]
            return np.linalg.norm(p - xy[ok, jn], axis=-1)

        def res(x, a0=a0, b0=b0, expected=expected, size=size, lower=lower, share=share, distance=distance):  # fmt: skip
            d = distance(x)
            return np.concatenate([
                (d - d.mean()) / np.median(size),
                [share * (x[0] - a0) / PRIOR_SIGMA, share * (x[1] - b0) / PRIOR_SIGMA,
                 share * (d.mean() / lower / expected - 1.0) / RATIO_SIGMA],
            ])  # fmt: skip

        if fixed and name in fixed:  # measured standing pose: a fixed point of the trunk frame
            a, b = fixed[name]
        else:
            sol = least_squares(res, np.array([a0, b0]), method="lm")
            a, b = (float(c) for c in sol.x)
        d = distance(np.array([a, b]))
        xy[trunk, j] = T[trunk] + a * u[trunk] + b * v[trunk]
        conf[:, j] = np.where(trunk, float(rules.get("confidence", 0.35)), 0.0)
        placed.append(Placed(name, round(a, 4), round(b, 4), round(float(np.median(d)), 2),
                             round(float(np.std(d) / np.median(d)), 4), round(float(np.median(d) / lower), 3),
                             round(expected, 3), n))  # fmt: skip
    return xy, conf, placed
