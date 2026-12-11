"""Camera models and the single triangulation core shared by the three capture modes.

Frame conventions: world x forward, y left, z up. A camera rotation ``R`` maps world to camera,
with rows (right, down, forward); image y points down.

* ``scaled_orthographic``: ``u = scale * R[:2] @ X / (1 + kappa * R[2] @ X) + offset``. With
  ``kappa = 0`` this is a scaled-orthographic camera; ``kappa`` (one over the distance to the
  subject, in model units) lets parts further from a long lens look smaller.
* ``pinhole``: ``u = f * (R @ X + t)[:2] / (R @ X + t)[2] + c``

Both give two linear equations per observation in the unknown point, so one weighted
least-squares solve (:func:`triangulate`) serves mode A (one view plus template rows), mode B
(calibrated pinholes) and mode C (refined orthographic views).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from biomimicry.fit import rotations as rot

#: View label -> (azimuth, elevation) in degrees. Azimuth is the direction from the subject to
#: the camera, measured from forward (x) towards the subject's left (y).
VIEW_LABELS: dict[str, tuple[float, float]] = {
    "side_left": (90.0, 0.0),
    "side_right": (-90.0, 0.0),
    "front": (0.0, 0.0),
    "rear": (180.0, 0.0),
    "front_quarter_left": (45.0, 0.0),
    "front_quarter_right": (-45.0, 0.0),
    "rear_quarter_left": (135.0, 0.0),
    "rear_quarter_right": (-135.0, 0.0),
    "top": (90.0, 90.0),
}


def look_rotation(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    """World-to-camera rotation of a level camera looking at the subject."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    towards_camera = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    forward = -towards_camera
    up = np.array([0.0, 0.0, 1.0])
    if abs(forward @ up) > 0.999:  # looking straight down: head to the left of the frame
        right = np.array([-1.0, 0.0, 0.0])
    else:
        right = rot.unit(np.cross(forward, up))
    down = np.cross(forward, right)
    return np.stack([right, down, forward])


def view_angles(rotation: np.ndarray) -> tuple[float, float]:
    """(azimuth, elevation) in degrees of the camera direction seen from the subject."""
    d = -np.asarray(rotation)[2]
    return float(np.degrees(np.arctan2(d[1], d[0]))), float(
        np.degrees(np.arcsin(np.clip(d[2], -1, 1)))
    )


def nominal_angles(
    view: str, azimuth_deg: float | None, elevation_deg: float | None
) -> tuple[float, float]:
    if view in VIEW_LABELS:
        az, el = VIEW_LABELS[view]
        return (
            az if azimuth_deg is None else azimuth_deg,
            el if elevation_deg is None else elevation_deg,
        )
    if azimuth_deg is None:
        raise ValueError(f"view {view!r} is not a known label and gives no nominal azimuth")
    return azimuth_deg, elevation_deg or 0.0


@dataclass
class Camera:
    view: str
    model: str  # scaled_orthographic | pinhole
    R: np.ndarray
    scale: float = 1.0
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))
    focal: float = 1.0
    principal: np.ndarray = field(default_factory=lambda: np.zeros(2))
    kappa: float = 0.0

    def project(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.model == "scaled_orthographic":
            return (
                self.scale * (X @ self.R[:2].T) / (1.0 + self.kappa * (X @ self.R[2]))[..., None]
                + self.offset
            )
        c = X @ self.R.T + self.t
        return self.focal * c[..., :2] / c[..., 2:3] + self.principal

    def rows(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``A`` (..., 2, 3) and ``b`` (..., 2) with ``A @ X = b`` for observations ``u``."""
        u = np.asarray(u, dtype=float)
        if self.model == "scaled_orthographic":
            b = u - self.offset
            A = self.scale * self.R[:2] - self.kappa * b[..., None] * self.R[2]
            return A, b
        n = (u - self.principal) / self.focal  # normalised image coordinates
        A = self.R[:2] - n[..., None] * self.R[2]
        b = n * self.t[2] - self.t[:2]
        return A, b

    def depth(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X) @ self.R[2] + (self.t[2] if self.model == "pinhole" else 0.0)


def triangulate(
    cameras: list[Camera],
    points: np.ndarray,
    weights: np.ndarray,
    prior: np.ndarray | None = None,
    prior_weight: np.ndarray | float = 0.0,
    refine: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares 3D points from 2D observations.

    ``points`` is (V, ..., 2) and ``weights`` (V, ...). ``prior`` (..., 3) with ``prior_weight``
    (..., 3 or scalar) adds soft rows ``X = prior``: this is how mode A fills the direction the
    single camera cannot see. Missing observations have weight 0 (their values may be NaN).
    Returns the points and the smallest eigenvalue of the normal matrix (a conditioning measure).
    Pinhole views are refined by Gauss-Newton on the reprojection error.
    """
    points = np.asarray(points, dtype=float)
    w = np.where(np.isfinite(points).all(-1), np.asarray(weights, dtype=float), 0.0)
    pts = np.nan_to_num(points)
    shape = pts.shape[1:-1]
    pw = (
        np.broadcast_to(np.asarray(prior_weight, dtype=float), (*shape, 3))
        if prior is not None
        else None
    )

    def solve(
        rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        N = np.zeros((*shape, 3, 3))
        rhs = np.zeros((*shape, 3))
        for A, b, wv in rows:
            ww = (wv**2)[..., None, None]
            N += ww * np.einsum("...ri,...rj->...ij", A, A)
            rhs += (wv**2)[..., None] * np.einsum("...ri,...r->...i", A, b)
        if prior is not None:
            N += np.einsum("...i,ij->...ij", pw**2, np.eye(3))
            rhs += pw**2 * np.nan_to_num(prior)
        N += 1e-12 * np.eye(3)
        return np.linalg.solve(N, rhs[..., None])[..., 0], np.linalg.eigvalsh(N)[..., 0]

    X, cond = solve([(*cam.rows(pts[v]), w[v]) for v, cam in enumerate(cameras)])
    if any(c.model == "pinhole" for c in cameras):
        for _ in range(refine):  # reweight the linear rows by depth: Gauss-Newton on pixels
            rows = []
            for v, cam in enumerate(cameras):
                A, b = cam.rows(pts[v])
                wv = w[v]
                if cam.model == "pinhole":
                    wv = wv * cam.focal / np.maximum(np.abs(cam.depth(X)), 1e-9)
                rows.append((A, b, wv))
            X, _ = solve(rows)
    X = np.where((cond > 1e-10)[..., None], X, np.nan)
    return X, cond
