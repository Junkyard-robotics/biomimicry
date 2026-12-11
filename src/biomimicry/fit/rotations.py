"""Small rotation toolbox (rotation vectors, matrices), vectorised over leading axes."""

from __future__ import annotations

import numpy as np


def unit(v: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.where(n < 1e-12, 1.0, n)


def skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(v.shape[:-1])
    x, y, w = v[..., 0], v[..., 1], v[..., 2]
    return np.stack(
        [np.stack([z, -w, y], -1), np.stack([w, z, -x], -1), np.stack([-y, x, z], -1)], -2
    )


def exp(rv: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    rv = np.asarray(rv, dtype=float)
    theta = np.linalg.norm(rv, axis=-1)[..., None, None]
    k = skew(rv)
    small = theta < 1e-8
    t = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - theta**2 / 6, np.sin(t) / t)
    b = np.where(small, 0.5 - theta**2 / 24, (1 - np.cos(t)) / t**2)
    return np.eye(3) + a * k + b * (k @ k)


def log(r: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    r = np.asarray(r, dtype=float)
    cos = np.clip((np.trace(r, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    theta = np.arccos(cos)
    v = np.stack(
        [r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1
    )
    s = np.sin(theta)
    scale = np.where(s < 1e-8, 0.5, theta / (2 * np.where(s < 1e-8, 1.0, s)))
    out = v * scale[..., None]
    near_pi = theta > np.pi - 1e-4
    if np.any(near_pi):  # axis from the symmetric part
        flat = r.reshape(-1, 3, 3)
        res = out.reshape(-1, 3)
        for i in np.flatnonzero(near_pi.reshape(-1)):
            m = (flat[i] + np.eye(3)) / 2
            axis = np.sqrt(np.clip(np.diag(m), 0, None))
            j = int(np.argmax(axis))
            axis = m[j] / max(axis[j], 1e-12)
            res[i] = unit(axis) * theta.reshape(-1)[i]
        out = res.reshape(out.shape)
    return out


def axis_rot(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    return exp(np.asarray(axis, dtype=float) * np.asarray(angle, dtype=float)[..., None])


def rx(a):
    return axis_rot(np.array([1.0, 0, 0]), np.asarray(a))


def ry(a):
    return axis_rot(np.array([0, 1.0, 0]), np.asarray(a))


def rz(a):
    return axis_rot(np.array([0, 0, 1.0]), np.asarray(a))


def euler_xyz(m: np.ndarray) -> np.ndarray:
    """Angles (a, b, c) with ``m = Rx(a) Ry(b) Rz(c)``."""
    b = np.arcsin(np.clip(m[..., 0, 2], -1, 1))
    a = np.arctan2(-m[..., 1, 2], m[..., 2, 2])
    c = np.arctan2(-m[..., 0, 1], m[..., 0, 0])
    return np.stack([a, b, c], -1)


def mean_rotation(rs: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Chordal mean of rotation matrices."""
    w = np.ones(len(rs)) if weights is None else np.asarray(weights)
    m = np.einsum("k,kij->ij", w, rs)
    u, _, vt = np.linalg.svd(m)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    return u @ d @ vt


def kabsch(
    a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Rotation ``r`` and translation ``t`` with ``b ~ a @ r.T + t`` (weighted least squares)."""
    w = np.ones(len(a)) if w is None else np.asarray(w, dtype=float)
    w = w / w.sum()
    ca, cb = w @ a, w @ b
    h = (a - ca).T @ ((b - cb) * w[:, None])
    u, _, vt = np.linalg.svd(h)
    d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    r = vt.T @ d @ u.T
    return r, cb - r @ ca


def frame_from(primary: np.ndarray, secondary: np.ndarray) -> np.ndarray:
    """Orthonormal frames [e1 e2 e3] with e1 along ``primary`` and e2 near ``secondary``."""
    e1 = unit(primary)
    e2 = unit(secondary - np.sum(secondary * e1, -1, keepdims=True) * e1)
    return np.stack([e1, e2, np.cross(e1, e2)], -1)


def angle_between(a: np.ndarray, b: np.ndarray, axial: bool = False) -> np.ndarray:
    """Angle in radians between vectors; ``axial`` ignores the sign of an axis."""
    c = np.sum(unit(a) * unit(b), -1)
    if axial:
        c = np.abs(c)
    return np.arccos(np.clip(c, -1, 1))


def periodic_lowpass(x: np.ndarray, harmonics: int, axis: int = 0) -> np.ndarray:
    """Keep the first ``harmonics`` Fourier harmonics of a periodic signal."""
    spec = np.fft.rfft(x, axis=axis)
    idx = [slice(None)] * x.ndim
    idx[axis] = slice(harmonics + 1, None)
    spec[tuple(idx)] = 0
    return np.fft.irfft(spec, n=x.shape[axis], axis=axis)


def periodic_derivative(
    x: np.ndarray, period: float, order: int = 1, harmonics: int | None = None, axis: int = 0
) -> np.ndarray:
    """Spectral derivative of a periodic signal sampled evenly over one ``period``."""
    n = x.shape[axis]
    spec = np.fft.rfft(x, axis=axis)
    k = np.arange(spec.shape[axis])
    factor = (2j * np.pi * k / period) ** order
    if harmonics is not None:
        factor = np.where(k > harmonics, 0, factor)
    if n % 2 == 0 and order % 2 == 1:
        factor[-1] = 0  # the Nyquist term has no odd derivative
    shape = [1] * x.ndim
    shape[axis] = -1
    return np.fft.irfft(spec * factor.reshape(shape), n=n, axis=axis)


def periodic_interp(x: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Linear interpolation of a periodic signal ``x[k]`` (one cycle on axis 0) at ``phase`` in cycles."""
    n = x.shape[0]
    p = np.mod(np.asarray(phase, dtype=float), 1.0) * n
    i0 = np.floor(p).astype(int) % n
    f = (p - np.floor(p)).reshape(p.shape + (1,) * (x.ndim - 1))
    return x[i0] * (1 - f) + x[(i0 + 1) % n] * f


def periodic_smooth(x: np.ndarray, cutoff: float, axis: int = 0) -> np.ndarray:
    """Low-pass of a periodic signal with gain 1 / (1 + (h / cutoff)^8) at harmonic h.

    This is the closed form of a fourth-difference penalty that weighs as much as the data at
    the cut-off harmonic; the multi-view refinement applies the same penalty inside its solve.
    """
    spec = np.fft.rfft(x, axis=axis)
    h = np.arange(spec.shape[axis])
    shape = [1] * x.ndim
    shape[axis] = -1
    return np.fft.irfft(spec / (1.0 + (h / cutoff) ** 8).reshape(shape), n=x.shape[axis], axis=axis)


def close_gaps(mask: np.ndarray, width: int) -> np.ndarray:
    """Fill runs of False no longer than ``width`` in a periodic boolean mask."""
    K = len(mask)
    out = mask.copy()
    if mask.all() or not mask.any():
        return out
    start = int(np.flatnonzero(mask)[0])
    rolled = np.roll(mask, -start)
    i = 0
    while i < K:
        if not rolled[i]:
            j = i
            while j < K and not rolled[j]:
                j += 1
            if j - i <= width:
                out[(np.arange(i, j) + start) % K] = True
            i = j
        else:
            i += 1
    return out
