"""Joint identification: axis fitting and model selection (docs/method.md and 5.7.2).

For one joint, ``Q[k]`` is the rotation of the child link in the parent link's frame at sample
k. Four models are fitted, each of the form ``Q[k] ~ A * E_d(q[k]) * B`` with constant rotations
``A`` and ``B`` and ``E_d`` the first d factors of ``Rx(q1) Ry(q2) Rz(q3)``:

    fixed (d = 0), hinge (d = 1), universal (d = 2, perpendicular axes), ball (d = 3).

The misfit is the leftover rotation, split into roll about the child bone and the two bending
directions, each divided by its own uncertainty. A model is scored by

    score = chi2 * (n_eff / n) + parameters * ln(n_eff) - 2 ln(prior)

a Bayesian information criterion in which the cycle counts as ``n_eff`` independent values (a
cycle is band-limited: 64 samples do not carry 64 independent observations). Each coordinate is
a truncated Fourier series whose order is chosen by the same criterion, so a slow sway costs less than a busy flexion profile. The prior comes
from the subject config. Lower is better; the runner-up is kept when the gap is small.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from biomimicry.fit import rotations as rot

DOF = {"fixed": 0, "hinge": 1, "universal": 2, "ball": 3}
CONSTANTS = {"fixed": 3, "hinge": 5, "universal": 6, "ball": 6}
_E = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]


def euler_part(angles: np.ndarray, d: int) -> np.ndarray:
    out = np.broadcast_to(np.eye(3), (*angles.shape[:-1], 3, 3)).copy()
    for i in range(d):
        out = out @ rot.axis_rot(_E[i], angles[..., i])
    return out


@dataclass
class JointFit:
    model: str
    home: np.ndarray  # (3, 3) child rotation in the parent frame at zero coordinates
    axes: np.ndarray  # (d, 3) axes in the child frame, applied in order
    angles: np.ndarray  # (K, d) radians, zero mean
    residual: np.ndarray  # (K,) leftover rotation angle, radians
    chi2: float
    score: float = 0.0
    prior: float = 0.0
    A: np.ndarray = field(default_factory=lambda: np.eye(3))
    B: np.ndarray = field(default_factory=lambda: np.eye(3))
    orders: list[int] = field(default_factory=list)  # harmonics kept per coordinate
    degenerate: bool = False  # one coordinate stays still: a simpler model says the same

    @property
    def dof(self) -> int:
        return DOF[self.model]

    @property
    def residual_deg(self) -> float:
        return float(np.degrees(np.sqrt(np.mean(self.residual**2))))

    def rotations(self, angles: np.ndarray | None = None) -> np.ndarray:
        q = self.angles if angles is None else angles
        out = np.broadcast_to(self.home, (*q.shape[:-1], 3, 3)).copy()
        for i in range(self.dof):
            out = out @ rot.axis_rot(self.axes[i], q[..., i])
        return out

    def axes_parent(self) -> np.ndarray:
        """Axes in the parent frame at zero coordinates."""
        return self.axes @ self.home.T


def _whiten(
    delta: np.ndarray, bone: np.ndarray, s_bend: np.ndarray, s_roll: np.ndarray
) -> np.ndarray:
    e = rot.log(delta)
    roll = e @ bone
    perp = e - roll[:, None] * bone
    return np.concatenate([perp / s_bend[:, None], (roll / s_roll)[:, None]], axis=1)


def effective_harmonics(x: np.ndarray, most: int, floor: float) -> int:
    """Number of harmonics of a periodic coordinate that the information criterion pays for.

    Dropping harmonics above h leaves an RMS misfit r(h); keeping them costs 2 parameters each.
    The order minimises ``n * (r(h) / floor)^2 + (2h + 1) * ln(n)`` with n = 2 * most + 1, the
    number of independent values of one band-limited coordinate."""
    power = 2 * np.abs(np.fft.rfft(x - x.mean()) / len(x))[1:] ** 2
    n = 2 * most + 1
    cost = [
        n * power[h:].sum() / max(floor, 1e-9) ** 2 + (2 * h + 1) * np.log(n)
        for h in range(most + 1)
    ]
    return int(np.argmin(cost))


def _finish(model: str, Q: np.ndarray, A: np.ndarray, B: np.ndarray, bone, s_bend, s_roll, harmonics: int | None = None,
            floor: float = 1e-9) -> JointFit:  # fmt: skip
    d = DOF[model]
    ang = rot.euler_xyz(np.einsum("ji,kjl,ml->kim", A, Q, B))[:, :d]
    orders = []
    if harmonics is not None and d:
        ang = np.unwrap(ang, axis=0)
        orders = [effective_harmonics(ang[:, i], harmonics, floor) for i in range(d)]
        ang = np.stack([rot.periodic_lowpass(ang[:, i], h) for i, h in enumerate(orders)], axis=1)
    mean = ang.mean(0) if d else np.zeros(0)
    home = A @ euler_part(mean, d) @ B
    axes = []
    for i in range(d):  # axis i in the child frame: later factors at their mean undo their turn
        back = np.eye(3)
        for j in range(d - 1, i, -1):
            back = back @ rot.axis_rot(_E[j], -mean[j])
        axes.append(B.T @ back @ _E[i])
    fit = JointFit(
        model, home, np.array(axes).reshape(d, 3), ang - mean, np.zeros(len(Q)), 0.0, A=A, B=B
    )
    fit.orders = orders
    delta = np.einsum("kji,kjl->kil", fit.rotations(), Q)
    fit.residual = np.linalg.norm(rot.log(delta), axis=-1)
    fit.chi2 = float(np.sum(_whiten(delta, bone, s_bend, s_roll) ** 2))
    return fit


def _signed(P: np.ndarray) -> np.ndarray:
    """Principal directions with a fixed sign: a singular vector is only known up to its sign.

    The largest component of each of the first two directions is made positive (a small margin
    keeps the choice stable when two components are nearly equal); the third completes a right
    hand. Without this the same data can give an axis and its opposite from one run to the next.
    """
    out = np.array(P, dtype=float)
    for c in range(2):
        v = out[:, c]
        lead = int(np.argmax(np.abs(v) * np.array([1.0 + 2e-6, 1.0 + 1e-6, 1.0])))
        if v[lead] < 0:
            out[:, c] = -v
    out[:, 2] = np.cross(out[:, 0], out[:, 1])
    return out


def fit_model(model: str, Q: np.ndarray, bone: np.ndarray, s_bend: np.ndarray, s_roll: np.ndarray,
              start: tuple[np.ndarray, np.ndarray] | None = None, harmonics: int | None = None,
              floor: float = 1e-9) -> JointFit:  # fmt: skip
    """Least-squares fit of one joint model to relative rotations ``Q`` (K, 3, 3)."""
    d = DOF[model]
    mean = rot.mean_rotation(Q)
    if model == "fixed":
        return _finish(model, Q, np.eye(3), mean, bone, s_bend, s_roll, harmonics, floor)
    # principal directions of the motion about the mean, most observable first
    r = rot.log(np.einsum("ji,kjl->kil", mean, Q))
    w = 1.0 / np.sqrt(
        s_bend**2 + (r @ bone) ** 2 / np.maximum(np.sum(r**2, -1), 1e-12) * (s_roll**2 - s_bend**2)
    )
    _, _, vt = np.linalg.svd((r - r.mean(0)) * w[:, None], full_matrices=False)
    P = _signed(vt.T)
    if model == "ball":
        return _finish(model, Q, mean @ P, P.T, bone, s_bend, s_roll, harmonics, floor)

    def run(A0: np.ndarray, B0: np.ndarray) -> JointFit:
        def res(x):
            A, B = rot.exp(x[:3]) @ A0, B0 @ rot.exp(x[3:])
            ang = rot.euler_xyz(np.einsum("ji,kjl,ml->kim", A, Q, B)).copy()
            ang[:, d:] = 0.0
            delta = np.einsum("kji,kjl->kil", A @ euler_part(ang, d) @ B, Q)
            return _whiten(delta, bone, s_bend, s_roll).ravel()

        sol = least_squares(res, np.zeros(6), method="lm", max_nfev=600, xtol=1e-10, ftol=1e-10)
        return _finish(
            model, Q, rot.exp(sol.x[:3]) @ A0, B0 @ rot.exp(sol.x[3:]), bone, s_bend, s_roll
        )

    if start is not None:
        best = run(*start)
    else:
        tries = [run(mean @ P, P.T)]
        if model == "universal":  # either principal direction can be the parent-side axis
            P2 = P[:, [1, 0, 2]] * np.array([1.0, 1.0, -1.0])
            tries.append(run(mean @ P2, P2.T))
        best = min(tries, key=lambda f: f.chi2)  # judged before any truncation of the coordinates
    return (
        _finish(model, Q, best.A, best.B, bone, s_bend, s_roll, harmonics, floor)
        if harmonics is not None
        else best
    )


def select(Q: np.ndarray, bone: np.ndarray, s_bend: np.ndarray, s_roll: np.ndarray, expected: str | None, p: dict,
           forced: str | None = None) -> list[JointFit]:  # fmt: skip
    """Fits of the four models, best first (``forced`` puts one model first regardless of score)."""
    K = len(Q)
    floor = np.radians(float(p["noise_floor_deg"]))
    sb, sr = np.sqrt(s_bend**2 + floor**2), np.sqrt(s_roll**2 + floor**2)
    n_eff = 3 * (2 * int(p["harmonics"]) + 1)
    fits = []
    for model in DOF:
        f = fit_model(model, Q, bone, sb, sr, harmonics=int(p["harmonics"]), floor=floor)
        pe = float(p["expected_prior"])
        f.prior = (pe if model == expected else (1 - pe) / 3) if expected in DOF else 0.25
        params = sum(2 * h + 1 for h in f.orders) + CONSTANTS[model]
        f.score = f.chi2 * n_eff / (3 * K) + params * np.log(n_eff) - 2 * np.log(f.prior)
        if 0 in f.orders:  # a coordinate that does not move: the model below already covers this
            f.score = float("inf")
            f.degenerate = True
        fits.append(f)
    fits.sort(key=lambda f: f.score)
    if forced:
        fits.sort(key=lambda f: f.model != forced)
    return fits


def world_axes(
    fit: JointFit, parent_rotation: np.ndarray, angles: np.ndarray | None = None
) -> np.ndarray:
    """Axes in the world frame per sample, shape (K, d, 3); axis i has turned with coordinates < i."""
    q = fit.angles if angles is None else angles
    cur = parent_rotation @ fit.home
    out = []
    for i in range(fit.dof):
        out.append(np.einsum("kij,j->ki", cur, fit.axes[i]))
        cur = cur @ rot.axis_rot(fit.axes[i], q[:, i])
    return np.stack(out, axis=1) if out else np.zeros((len(parent_rotation), 0, 3))
