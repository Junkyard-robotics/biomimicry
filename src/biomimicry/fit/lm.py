"""A small Levenberg-Marquardt solver whose result does not depend on the linear-algebra backend (V7).

SciPy's ``least_squares`` hands the step computation to the platform's BLAS and LAPACK. On Apple's
Accelerate those round differently from one process to the next, so two runs on the same inputs gave
parameters about 1e-14 apart, which grew to 1e-9 in the outputs. The problems solved here are tiny (six
to a few dozen unknowns), so the normal equations are formed with exactly rounded sums (``math.fsum``)
and solved by an elimination written out in Python floats. Same inputs, same bytes, on every platform.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    x: np.ndarray
    cost: float
    nfev: int


def _solve(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting on plain floats; None when singular."""
    n = len(b)
    m = [[*row, rhs] for row, rhs in zip(a, b, strict=True)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-300:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            if f:
                m[r] = [u - f * v for u, v in zip(m[r], m[c], strict=True)]
    x = [0.0] * n
    for c in range(n - 1, -1, -1):
        x[c] = (m[c][n] - math.fsum(m[c][k] * x[k] for k in range(c + 1, n))) / m[c][c]
    return x


def solve(
    fun: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_nfev: int = 600,
    xtol: float = 1e-10,
    ftol: float = 1e-10,
    step: float = 1.5e-8,
) -> Solution:
    """Minimise ``sum(fun(x)**2)`` from ``x0`` with forward-difference Jacobians."""
    x = np.array(x0, dtype=float)
    n = len(x)
    r = np.asarray(fun(x), dtype=float)
    nfev = 1
    cost = math.fsum((r * r).tolist())
    lam = 1e-3
    while nfev + n < max_nfev:
        cols = []
        for j in range(n):
            h = step * max(1.0, abs(float(x[j])))
            xj = x.copy()
            xj[j] += h
            cols.append((np.asarray(fun(xj), dtype=float) - r) / h)
        nfev += n
        jtj = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for k in range(i, n):
                jtj[i][k] = jtj[k][i] = math.fsum((cols[i] * cols[k]).tolist())
        g = [math.fsum((cols[i] * r).tolist()) for i in range(n)]
        moved = False
        while nfev < max_nfev:
            damped = [
                [jtj[i][k] + (lam * max(jtj[i][i], 1e-12) if i == k else 0.0) for k in range(n)]
                for i in range(n)
            ]
            dx = _solve(damped, [-v for v in g])
            if dx is None:
                lam *= 10.0
                if lam > 1e12:
                    break
                continue
            trial = x + np.array(dx)
            rt = np.asarray(fun(trial), dtype=float)
            nfev += 1
            ct = math.fsum((rt * rt).tolist())
            if ct < cost:
                small_x = max(abs(d) for d in dx) <= xtol * (xtol + float(np.max(np.abs(x))))
                small_f = cost - ct <= ftol * cost
                x, r, cost, moved = trial, rt, ct, True
                lam = max(lam / 3.0, 1e-12)
                if small_x or small_f:
                    return Solution(x, 0.5 * cost, nfev)
                break
            lam *= 4.0
            if lam > 1e12:
                break
        if not moved:
            break
    return Solution(x, 0.5 * cost, nfev)
