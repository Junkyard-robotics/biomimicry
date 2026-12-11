"""From per-view canonical cycles to one 3D cycle.

* mode A (:func:`lift_single`): one scaled-orthographic view; the direction the camera cannot
  see is filled from the template through the prior rows of the triangulation core;
* mode C (:func:`fuse`): several unsynchronised, uncalibrated views. Cameras start at the
  nominal pose of their view label, phases are aligned by 3D consistency, then cameras, phase
  shifts, bone lengths and the 3D cycle are refined together by non-linear least squares.

Positions are relative to the trunk centre (the mean of the root keypoints) in template units.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from biomimicry.capture.cameras import Camera, triangulate
from biomimicry.fit import rotations as rot
from biomimicry.subjects import Subject


@dataclass
class ViewCycle:
    view: str
    mean: np.ndarray  # (K, J, 2) normalised
    weight: np.ndarray  # (K, J)
    nominal: np.ndarray  # (3, 3) nominal rotation
    factor: float  # provenance factor
    spread: np.ndarray | None = None


@dataclass
class Fused:
    X: np.ndarray  # (K, J, 3), NaN where no view saw the keypoint
    sigma: np.ndarray  # (K, J) position uncertainty, same unit as X
    cameras: list[Camera]
    shifts: np.ndarray  # (V,) phase shift applied to each view, in cycles
    view_weight: np.ndarray  # (V,)
    contribution: np.ndarray  # (V, J) share of the fusion weight
    residual: np.ndarray  # (V, J) reprojection RMS in model units
    bone_disagreement: np.ndarray  # (V,)
    flags: dict[str, list[str]] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def template_cycle(subject: Subject, names: list[str], K: int) -> np.ndarray:
    rest = subject.rest_array(names) - subject.reference_centre()
    return np.broadcast_to(rest, (K, *rest.shape)).copy()


def initial_scale(subject: Subject, R: np.ndarray) -> float:
    """Scale of a view whose tracks were divided by the RMS radius of the root keypoints."""
    root = np.array([subject.rest[k] for k in subject.root.points]) - subject.reference_centre()
    radius = np.sqrt(np.mean(np.sum((root @ R[:2].T) ** 2, -1)))
    return 1.0 / max(radius, 1e-9)


def reference_length(X: np.ndarray, subject: Subject, names: list[str]) -> np.ndarray:
    a = X[:, [names.index(k) for k in subject.reference[0]]].mean(1)
    b = X[:, [names.index(k) for k in subject.reference[1]]].mean(1)
    return np.linalg.norm(a - b, axis=-1)


def shifted(view: ViewCycle, shift: float) -> tuple[np.ndarray, np.ndarray]:
    """The view's cycle and weights read ``shift`` cycles later, so sample k is model phase k/K."""
    K = len(view.mean)
    phase = np.arange(K) / K - shift
    w = rot.periodic_interp(np.where(np.isfinite(view.mean).all(-1), view.weight, 0.0), phase)
    x = rot.periodic_interp(np.nan_to_num(view.mean), phase)
    return x, w


def lift_single(view: ViewCycle, subject: Subject, names: list[str]) -> Fused:
    """Mode A: sagittal-plane lift of one view; out-of-plane values come from the template."""
    K = len(view.mean)
    cam = Camera(
        view.view, "scaled_orthographic", view.nominal, scale=initial_scale(subject, view.nominal)
    )
    prior = template_cycle(subject, names, K)
    for _ in range(3):  # the scale that gives the template's reference length
        X, _ = triangulate(
            [cam], view.mean[None], view.weight[None], prior=prior, prior_weight=1e-4
        )
        measured = np.nanmean(reference_length(X, subject, names))
        cam.scale *= measured / subject.reference_length()
    X, _ = triangulate([cam], view.mean[None], view.weight[None], prior=prior, prior_weight=1e-4)
    seen = (view.weight > 0).any(0)
    X[:, ~seen] = np.nan
    spread = (
        np.nan_to_num(view.spread if view.spread is not None else np.zeros(view.weight.shape))
        / cam.scale
    )
    return Fused(
        X=X, sigma=spread, cameras=[cam], shifts=np.zeros(1), view_weight=np.ones(1),
        contribution=seen[None].astype(float), residual=np.zeros((1, len(names))), bone_disagreement=np.zeros(1),
    )  # fmt: skip


def align_phases(
    views: list[ViewCycle], cams: list[Camera], prior: np.ndarray, ref: int
) -> np.ndarray:
    """Whole-sample phase shift of every view that makes the views agree in 3D.

    Views are added one at a time; for each, every shift of the cycle is tried and the one with
    the smallest reprojection error after triangulation with the views already aligned is kept.
    """
    K = len(views[0].mean)
    order = [ref] + sorted(
        (i for i in range(len(views)) if i != ref), key=lambda i: -views[i].factor
    )
    shifts = np.zeros(len(views))
    done = [ref]
    for i in order[1:]:
        costs = np.zeros(K)
        base = [shifted(views[d], shifts[d]) for d in done]
        for step in range(K):
            xi, wi = shifted(views[i], step / K)
            pts = np.stack([b[0] for b in base] + [xi])
            w = np.stack(
                [b[1] * views[d].factor for b, d in zip(base, done, strict=True)]
                + [wi * views[i].factor]
            )
            group = [cams[d] for d in done] + [cams[i]]
            X, _ = triangulate(group, pts, np.sqrt(w), prior=prior, prior_weight=3e-2)
            err = sum(
                (w[v] * np.sum((group[v].project(X) - pts[v]) ** 2, -1)).sum()
                for v in range(len(group))
            )
            costs[step] = err
        best = int(np.argmin(costs))
        shifts[i] = (best / K + 0.5) % 1.0 - 0.5
        done.append(i)
    return shifts


def _bones(subject: Subject, names: list[str], present: np.ndarray):
    """Index pairs held at constant length, their template lengths and the mirrored pairs."""
    pairs, lengths, tags = [], [], []
    for link, a, b in subject.bones():
        if present[names.index(a)] and present[names.index(b)]:
            pairs.append((names.index(a), names.index(b)))
            lengths.append(np.linalg.norm(subject.rest[a] - subject.rest[b]))
            tags.append(link)
    root = [k for k in subject.root.points if present[names.index(k)]]
    for i, a in enumerate(root):
        for b in root[i + 1 :]:
            pairs.append((names.index(a), names.index(b)))
            lengths.append(np.linalg.norm(subject.rest[a] - subject.rest[b]))
            tags.append(f"{subject.root.id}:{a}-{b}")
    mirror = {names.index(a): names.index(b) for a, b in subject.symmetry}
    mirror |= {v: k for k, v in mirror.items()}
    index = {p: i for i, p in enumerate(pairs)} | {(b, a): i for i, (a, b) in enumerate(pairs)}
    sym = set()
    for i, (a, b) in enumerate(pairs):
        j = index.get((mirror.get(a, a), mirror.get(b, b)))
        if j is not None and j != i:
            sym.add((min(i, j), max(i, j)))
    return np.array(pairs), np.array(lengths), tags, sorted(sym)


def fuse(views: list[ViewCycle], subject: Subject, names: list[str], p: dict, weights: np.ndarray | None = None,
         progress=lambda _m: None) -> Fused:  # fmt: skip
    """Mode C: joint refinement of cameras, phase shifts, bone lengths and the 3D cycle."""
    V, (K, J, _) = len(views), views[0].mean.shape
    L_ref = subject.reference_length()
    view_weight = np.ones(V) if weights is None else np.asarray(weights, dtype=float)
    cams = [
        Camera(
            v.view, "scaled_orthographic", v.nominal.copy(), scale=initial_scale(subject, v.nominal)
        )
        for v in views
    ]
    prior = template_cycle(subject, names, K)
    # the reference view anchors timing: strongest provenance, then the most lateral
    ref = max(
        range(V),
        key=lambda i: (
            views[i].factor * view_weight[i],
            abs(views[i].nominal[2, 1]) * (1 - abs(views[i].nominal[2, 2])),
        ),
    )
    coarse = align_phases(views, cams, prior, ref)
    present = np.array([any((v.weight[:, j] > 0).any() for v in views) for j in range(J)])
    P = np.flatnonzero(present)
    pos = {j: i for i, j in enumerate(P)}
    nP = len(P)
    obs0 = [shifted(v, coarse[i]) for i, v in enumerate(views)]
    X0, _ = triangulate(cams, np.stack([o[0] for o in obs0]), np.sqrt(np.stack([o[1] * v.factor for o, v in zip(obs0, views, strict=True)])), prior=prior, prior_weight=3e-2)  # fmt: skip
    X0 = np.where(np.isfinite(X0), X0, prior)[:, P]
    pairs_full, L_tmpl, _, sym = _bones(subject, names, present)
    pairs = np.array([[pos[a], pos[b]] for a, b in pairs_full])
    B = len(pairs)
    root_idx = [pos[names.index(k)] for k in subject.root.points if present[names.index(k)]]
    front = [pos[names.index(k)] for k in subject.reference[0] if present[names.index(k)]]
    back = [pos[names.index(k)] for k in subject.reference[1] if present[names.index(k)]]
    others = [i for i in range(V) if i != ref]

    nX, nC = K * nP * 3, 7 * V
    oX, oL, oC, oD = 0, nX, nX + B, nX + B + nC
    n_par = oD + len(others)
    sr = float(p["robust_scale"]) * L_ref
    wb, ws, wt = (
        float(p[k]) for k in ("bone_constancy_weight", "symmetry_weight", "template_weight")
    )
    # Fourth-difference smoothing acts as a low-pass: it weighs as much as the data at the
    # cut-off harmonic and 16 times less one octave below, so the gait itself is left alone.
    wsm = (L_ref / sr) / float(p["smooth_cutoff_harmonic"]) ** 4
    cam_sigma = np.radians(float(p["camera_prior_deg"]))
    kappa_sigma = float(p["perspective_prior"])
    refine_phase = bool(p.get("refine_phase", True))
    d4 = (K / (2 * np.pi)) ** 4
    sqrt_w = [np.sqrt(view_weight[i] * views[i].factor) for i in range(V)]

    last_root, other_roots = root_idx[-1], root_idx[:-1]

    def unpack(x):
        # The trunk centre is the origin at every phase: the last root keypoint is not free,
        # it is minus the sum of the others. Its own entries in ``x`` are held at zero.
        X = x[oX:oL].reshape(K, nP, 3).copy()
        X[:, last_root] = -X[:, other_roots].sum(1)
        L = x[oL:oC]
        cam = x[oC:oD].reshape(V, 7)
        delta = np.zeros(V)
        delta[others] = x[oD:]
        return X, L, cam, delta

    def residuals(x):
        X, L, cam, delta = unpack(x)
        out = []
        for i, v in enumerate(views):
            R = rot.exp(cam[i, :3]) @ v.nominal
            obs, w = shifted(v, coarse[i] + (delta[i] if refine_phase else 0.0))
            pred = (
                np.exp(cam[i, 3]) * (X @ R[:2].T) / (1.0 + cam[i, 6] * (X @ R[2]))[..., None]
                + cam[i, 4:6]
            )
            r = (sqrt_w[i] * np.sqrt(w[:, P])[..., None] * (pred - obs[:, P]) / sr).ravel()
            # soft-L1 on the reprojection only: priors and gauge rows stay quadratic
            out.append(np.sign(r) * np.sqrt(2.0 * (np.sqrt(1.0 + r * r) - 1.0)))
        seg = np.linalg.norm(X[:, pairs[:, 0]] - X[:, pairs[:, 1]], axis=-1)
        out.append((wb * (seg - L[None]) / L_ref).ravel())
        out.append(np.array([ws * (L[i] - L[j]) / L_ref for i, j in sym]))
        out.append(wt * (L - L_tmpl) / L_ref)
        out.append(x[oX:oL].reshape(K, nP, 3)[:, last_root].ravel())
        out.append(
            30.0
            * (np.linalg.norm(X[:, front].mean(1) - X[:, back].mean(1), axis=-1) - L_ref)
            / L_ref
        )
        out.append((cam[:, :3] / cam_sigma).ravel())
        out.append(cam[:, 6] * L_ref / kappa_sigma)
        fourth = (
            np.roll(X, -2, 0)
            - 4 * np.roll(X, -1, 0)
            + 6 * X
            - 4 * np.roll(X, 1, 0)
            + np.roll(X, 2, 0)
        )
        out.append((wsm * d4 * fourth / L_ref).ravel())
        return np.concatenate(out)

    def sparsity():
        xi = lambda k, j, c: oX + (k * nP + j) * 3 + c  # noqa: E731
        cols_of = lambda j: other_roots if j == last_root else [j]  # noqa: E731
        rows_total = V * K * nP * 2 + K * B + len(sym) + B + K * 3 + K + V * 3 + V + K * nP * 3
        S = lil_matrix((rows_total, n_par), dtype=np.int8)
        r = 0
        for i in range(V):
            dcol = oD + others.index(i) if i in others else None
            for k in range(K):
                for j in range(nP):
                    for c2 in range(2):
                        S[r, [xi(k, m, d) for m in cols_of(j) for d in range(3)]] = 1
                        S[r, oC + 7 * i : oC + 7 * i + 4] = 1
                        S[r, [oC + 7 * i + 4 + c2, oC + 7 * i + 6]] = 1
                        if dcol is not None:
                            S[r, dcol] = 1
                        r += 1
        for k in range(K):
            for b, (a, c) in enumerate(pairs):
                S[
                    r,
                    [xi(k, m, d) for m in {*cols_of(a), *cols_of(c)} for d in range(3)] + [oL + b],
                ] = 1
                r += 1
        for i, j in sym:
            S[r, [oL + i, oL + j]] = 1
            r += 1
        for b in range(B):
            S[r, oL + b] = 1
            r += 1
        for k in range(K):
            for c in range(3):
                S[r, xi(k, last_root, c)] = 1
                r += 1
        for k in range(K):
            S[r, [xi(k, m, c) for j in front + back for m in cols_of(j) for c in range(3)]] = 1
            r += 1
        for i in range(V):
            for c in range(3):
                S[r, oC + 7 * i + c] = 1
                r += 1
        for i in range(V):
            S[r, oC + 7 * i + 6] = 1
            r += 1
        for k in range(K):
            for j in range(nP):
                for c in range(3):
                    S[r, [xi((k + d) % K, m, c) for d in (-2, -1, 0, 1, 2) for m in cols_of(j)]] = 1
                    r += 1
        return S.tocsr()

    x0 = np.zeros(n_par)
    X0 = X0 - X0[:, root_idx].mean(1, keepdims=True)
    X0[:, last_root] = 0.0
    x0[oX:oL] = X0.ravel()
    x0[oL:oC] = np.median(np.linalg.norm(X0[:, pairs[:, 0]] - X0[:, pairs[:, 1]], axis=-1), axis=0)
    for i in range(V):
        x0[oC + 7 * i + 3] = np.log(cams[i].scale)
    lo, hi = np.full(n_par, -np.inf), np.full(n_par, np.inf)
    lo[oL:oC] = 1e-4
    for i in range(V):
        lo[oC + 7 * i : oC + 7 * i + 3], hi[oC + 7 * i : oC + 7 * i + 3] = -1.2, 1.2
        lo[oC + 7 * i + 6], hi[oC + 7 * i + 6] = 0.0, 0.5 / L_ref
    lo[oD:], hi[oD:] = -float(p["max_phase_shift_cycle"]), float(p["max_phase_shift_cycle"])
    progress(f"refining {n_par} parameters over {V} views")
    sol = least_squares(residuals, x0, jac_sparsity=sparsity(), bounds=(lo, hi),                         x_scale="jac", method="trf", tr_solver="lsmr", max_nfev=120, xtol=1e-6, ftol=1e-6)  # fmt: skip
    X, L, cam, delta = unpack(sol.x)
    shifts = coarse + (delta if refine_phase else 0.0)
    full = np.full((K, J, 3), np.nan)
    full[:, P] = X
    out_cams, residual, contribution, disagreement = (
        [],
        np.zeros((V, J)),
        np.zeros((V, J)),
        np.zeros(V),
    )
    num, den, den2 = np.zeros((K, J)), np.zeros((K, J)), np.zeros((K, J))
    for i, v in enumerate(views):
        R = rot.exp(cam[i, :3]) @ v.nominal
        c = Camera(
            v.view,
            "scaled_orthographic",
            R,
            scale=float(np.exp(cam[i, 3])),
            offset=cam[i, 4:6].copy(),
            kappa=float(cam[i, 6]),
        )
        out_cams.append(c)
        obs, w = shifted(v, shifts[i])
        w = w * view_weight[i] * v.factor
        err2 = np.sum((c.project(np.nan_to_num(full)) - obs) ** 2, -1) / c.scale**2
        residual[i] = np.sqrt((w * err2).sum(0) / np.maximum(w.sum(0), 1e-12))
        contribution[i] = w.sum(0)
        num += w * err2
        den += w
        den2 += w**2
        ratios = []
        for a, b in pairs_full[: len(subject.bones())] if len(pairs_full) else []:
            po = np.linalg.norm(obs[:, a] - obs[:, b], axis=-1)
            pp = np.linalg.norm(c.project(full[:, a]) - c.project(full[:, b]), axis=-1)
            full_len = c.scale * np.linalg.norm(full[:, a] - full[:, b], axis=-1)
            good = (pp > 0.5 * full_len) & (w[:, a] > 0) & (w[:, b] > 0)
            if good.sum() >= K // 8:
                ratios.append(np.median(po[good] / pp[good]))
        disagreement[i] = float(np.mean(np.abs(np.array(ratios) - 1.0))) if ratios else np.nan
    contribution = contribution / np.maximum(contribution.sum(0, keepdims=True), 1e-12)
    # Standard error of the fused position: the views' disagreement over the square root of the
    # spare measurements (two image coordinates per effective view against three unknowns).
    n_views = den**2 / np.maximum(den2, 1e-12)
    sigma = np.sqrt(num / np.maximum(den, 1e-12)) / np.sqrt(np.maximum(n_views - 1.5, 0.5))
    sigma[:, ~present] = np.nan
    return Fused(
        X=full, sigma=sigma, cameras=out_cams, shifts=shifts, view_weight=view_weight, contribution=contribution,
        residual=residual, bone_disagreement=disagreement,
        info={"reference_view": views[ref].view, "cost": float(sol.cost), "evaluations": int(sol.nfev),
              "coarse_shifts": coarse.tolist(), "bone_lengths": dict(zip(_bones(subject, names, present)[2], L.tolist(), strict=True))},
    )  # fmt: skip


def retriangulate(cams: list[Camera], means: np.ndarray, weights: np.ndarray, prior: np.ndarray | None = None,
                  prior_weight: float = 0.0) -> np.ndarray:  # fmt: skip
    """3D cycle from already aligned view cycles and fixed cameras (used by the bootstrap)."""
    X, _ = triangulate(cams, means, np.sqrt(weights), prior=prior, prior_weight=prior_weight)
    return X
