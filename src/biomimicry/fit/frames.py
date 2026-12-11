"""Link orientations from joint positions (the inverse-kinematics fit of docs/method.md).

Positions fix the direction of every bone but not the roll about it. The roll is taken from
what the skeleton does offer: the plane a limb bends in. For every link:

* the root is a rigid fit of its keypoints (Kabsch);
* other links point along their bone, and roll so that the limb's bending plane matches the one
  of the rest pose. Each neighbouring joint votes with weight sin^2(bend): a straight joint
  says nothing about the plane, and the vote falls back on carrying the parent's roll over
  (the smallest rotation that points the bone correctly).

Every link frame is aligned with the root frame in the rest pose, so a link rotation is the
identity at rest. Uncertainties of the direction and of the roll are returned alongside; the
joint-model selection uses them so that an unobservable roll does not pass for a degree of
freedom.
"""

from __future__ import annotations

import numpy as np

from biomimicry.fit import rotations as rot
from biomimicry.subjects import Subject

EPS_FALLBACK = 0.02


def shortest_arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotations (K, 3, 3) taking unit vectors ``a`` to ``b`` along the shortest arc."""
    axis = np.cross(a, b)
    s = np.linalg.norm(axis, axis=-1)
    c = np.sum(a * b, -1)
    angle = np.arctan2(s, c)
    return rot.exp(axis / np.maximum(s, 1e-12)[..., None] * angle[..., None])


def _plane_normal(points: np.ndarray) -> np.ndarray | None:
    """Normal of the plane a rest-pose limb lies in, or None when it is straight."""
    p = points - points.mean(0)
    _, sv, vt = np.linalg.svd(p, full_matrices=False)
    if len(sv) < 2 or sv[1] < 0.02 * sv[0]:
        return None
    return vt[2] if len(vt) > 2 else None


def limb(subject: Subject, link_id: str) -> list[str]:
    """Link ids of the unbranched run of links through ``link_id`` (root excluded)."""
    run = [link_id]
    cur = subject.link(link_id)
    while (
        cur.parent
        and subject.link(cur.parent).parent is not None
        and len(subject.children(cur.parent)) == 1
    ):
        cur = subject.link(cur.parent)
        run.insert(0, cur.id)
    cur = subject.link(link_id)
    while len(subject.children(cur.id)) == 1:
        cur = subject.children(cur.id)[0]
        run.append(cur.id)
    return run


def root_frames(X: np.ndarray, subject: Subject, names: list[str], rest: dict[str, np.ndarray]):
    """Rotation and centre of the root link per sample, and the rigid-fit residual."""
    pts = [k for k in subject.root.points if k in names]
    idx = [names.index(k) for k in pts]
    A = np.array([rest[k] for k in pts])
    A = A - A.mean(0)
    K = len(X)
    R = np.zeros((K, 3, 3))
    centre = X[:, idx].mean(1)
    res = np.zeros(K)
    planar = np.linalg.matrix_rank(A, tol=1e-6 * np.abs(A).max()) >= 2 and len(pts) >= 3
    for k in range(K):
        B = X[k, idx] - centre[k]
        if planar:
            R[k], _ = rot.kabsch(A, B)
        else:  # two points only: point the trunk axis, keep z up
            R[k] = shortest_arc(rot.unit(A[0] - A[-1])[None], rot.unit(B[0] - B[-1])[None])[0]
        res[k] = np.sqrt(np.mean(np.sum((A @ R[k].T - B) ** 2, -1)))
    return R, centre, res


def link_frames(
    X: np.ndarray,
    subject: Subject,
    names: list[str],
    rest: dict[str, np.ndarray],
    sigma: np.ndarray | None = None,
):
    """World rotations (K, 3, 3) per link, with direction and roll uncertainties in radians.

    Returns ``(rotations, sigma_dir, sigma_roll, root_centre)`` as dicts keyed by link id.
    """
    K = len(X)
    sig = np.full(X.shape[:2], 1e-3) if sigma is None else np.nan_to_num(sigma, nan=1.0)
    pos = lambda k: X[:, names.index(k)]  # noqa: E731
    s_of = lambda k: sig[:, names.index(k)]  # noqa: E731
    R_root, centre, _ = root_frames(X, subject, names, rest)
    root = subject.root
    out = {root.id: R_root}
    span = (
        max(np.linalg.norm(rest[a] - rest[b]) for a in root.points for b in root.points)
        if len(root.points) > 1
        else 1.0
    )
    s_root = np.mean([s_of(k) for k in root.points], axis=0) / max(span / 2, 1e-9)
    s_dir, s_roll = {root.id: s_root}, {root.id: s_root}
    lateral_rest = np.array([0.0, 1.0, 0.0])
    for link in subject.links:
        if link.parent is None or not (link.origin and link.tip):
            continue
        bone = pos(link.tip) - pos(link.origin)
        L = np.linalg.norm(bone, axis=-1)
        b = bone / np.maximum(L, 1e-12)[:, None]
        rest_vec = rest[link.tip] - rest[link.origin]
        b_rest = rot.unit(rest_vec)
        parent = out[link.parent]
        # carry the parent's roll over: smallest rotation that points the bone correctly
        carried = shortest_arc(np.einsum("kij,j->ki", parent, b_rest), b) @ parent
        run = limb(subject, link.id)
        chain_pts = [rest[subject.link(run[0]).origin]] + [rest[subject.link(i).tip] for i in run]
        n_rest = _plane_normal(np.array(chain_pts)) if len(run) > 1 else None
        if n_rest is None:
            n_rest = lateral_rest - (lateral_rest @ b_rest) * b_rest
            if np.linalg.norm(n_rest) < 1e-6:
                n_rest = np.array([0.0, 0.0, 1.0]) - b_rest[2] * b_rest
            votes = []
        else:
            if n_rest @ lateral_rest < 0:
                n_rest = -n_rest
            votes = []
            i = run.index(link.id)
            neighbours = ([subject.link(run[i - 1])] if i > 0 else []) + (
                [subject.link(run[i + 1])] if i + 1 < len(run) else []
            )
            for nb in neighbours:
                other = pos(nb.tip) - pos(nb.origin)
                n = np.cross(bone, other) if nb.parent == link.id else np.cross(other, bone)
                sin_bend = np.linalg.norm(n, axis=-1) / np.maximum(
                    L * np.linalg.norm(other, axis=-1), 1e-12
                )
                votes.append(
                    (
                        n,
                        sin_bend,
                        np.linalg.norm(other, axis=-1),
                        s_of(nb.tip) if nb.parent == link.id else s_of(nb.origin),
                    )
                )
        n_rest = rot.unit(n_rest - (n_rest @ b_rest) * b_rest)
        rest_frame = rot.frame_from(b_rest, n_rest)
        expected = np.einsum(
            "kij,j->ki", carried, n_rest
        )  # where the plane normal would be without roll change
        acc = EPS_FALLBACK * expected
        info = np.full(K, EPS_FALLBACK**2 * 1.0)  # (1 rad)^-2 scaled: the fallback knows little
        point_sigma = np.sqrt(s_of(link.origin) ** 2 + s_of(link.tip) ** 2)
        for n, sin_bend, other_len, other_sigma in votes:
            n_unit = rot.unit(n)
            n_unit = n_unit * np.where(np.sum(n_unit * expected, -1) < 0, -1.0, 1.0)[:, None]
            acc = acc + (sin_bend**2)[:, None] * n_unit
            lever = np.maximum(np.minimum(L, other_len) * sin_bend, 1e-9)
            info = (
                info
                + sin_bend**2
                / np.maximum(np.sqrt(point_sigma**2 + other_sigma**2) / lever, 1e-6) ** 2
                * sin_bend**0
            )
        cur_frame = rot.frame_from(b, acc)
        out[link.id] = cur_frame @ rest_frame.T
        s_dir[link.id] = point_sigma / np.maximum(L, 1e-9)
        roll = np.full(K, 1.0)
        if votes:
            best = np.min(
                [
                    np.sqrt(point_sigma**2 + v[3] ** 2)
                    / np.maximum(np.minimum(L, v[2]) * v[1], 1e-9)
                    for v in votes
                ],
                axis=0,
            )
            roll = np.minimum(1.0, best)
        s_roll[link.id] = roll
        del info
    return out, s_dir, s_roll, centre


def forward_positions(rotations: dict[str, np.ndarray], centre: np.ndarray, subject: Subject, names: list[str],
                      rest: dict[str, np.ndarray]) -> np.ndarray:  # fmt: skip
    """Joint positions (K, J, 3) of rigid links with the given rotations, from the root outwards."""
    K = len(centre)
    P = np.full((K, len(names), 3), np.nan)
    root = subject.root
    pts = [k for k in root.points if k in names]
    c_rest = np.mean([rest[k] for k in pts], axis=0)
    for k in pts:
        P[:, names.index(k)] = centre + np.einsum("kij,j->ki", rotations[root.id], rest[k] - c_rest)
    for link in subject.links:
        if link.parent is None or not (link.origin and link.tip):
            continue
        P[:, names.index(link.tip)] = P[:, names.index(link.origin)] + np.einsum(
            "kij,j->ki", rotations[link.id], rest[link.tip] - rest[link.origin]
        )
    return P
