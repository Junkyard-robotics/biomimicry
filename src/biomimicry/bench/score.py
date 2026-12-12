"""Scores that do not depend on the skeleton of a method: leg joint angles and bone-length variation.

Every method and every reference is reduced to the same layout: four legs (fore left, fore right,
hind left, hind right), four points down each leg (shoulder or hip, elbow or stifle, carpus or hock,
paw). The two middle points of a leg carry an interior angle. Interior angles need no common frame,
scale or root, so a motion-capture marker set, a game rig and our template can be compared. Which
points those are on each skeleton is part of the subject config.
"""

from __future__ import annotations

import numpy as np

LEGS = ("fore_l", "fore_r", "hind_l", "hind_r")


def chains(points: np.ndarray, names: list[str], layout: list[list[str]]) -> np.ndarray:
    """(F, J, 3) points with ``names`` to (F, 4, 4, 3) leg chains. ``layout`` names the four points of
    each leg on this skeleton (``benchmark.chains`` of the subject config). Names may carry a rig prefix."""
    short = [n.split("_", 1)[1] if n.startswith("Bip01_") else n for n in names]
    out = np.full((len(points), 4, 4, 3), np.nan)
    for leg, wanted in enumerate(layout):
        for k, name in enumerate(wanted):
            if name in short:
                out[:, leg, k] = points[:, short.index(name)]
    return out


def angles(chain: np.ndarray) -> np.ndarray:
    """Interior angles in degrees at the two middle points of each leg: (F, 4, 2)."""
    up = chain[:, :, :-2] - chain[:, :, 1:-1]
    down = chain[:, :, 2:] - chain[:, :, 1:-1]
    cos = np.sum(up * down, -1) / (np.linalg.norm(up, axis=-1) * np.linalg.norm(down, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def bone_variation(chain: np.ndarray) -> np.ndarray:
    """Standard deviation over mean of each leg segment's length over the clip: (4, 3)."""
    length = np.linalg.norm(np.diff(chain, axis=2), axis=-1)
    with np.errstate(invalid="ignore"):
        return np.nanstd(length, axis=0) / np.nanmean(length, axis=0)


def position_error(est: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Distance of each leg point to the reference after the best similarity fit of each frame,
    as a share of the reference body length (shoulders to hips): (F, 16)."""
    out = np.full((len(ref), 16), np.nan)
    for f in range(len(ref)):
        a, b = est[f].reshape(16, 3), ref[f].reshape(16, 3)
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        if ok.sum() < 8:
            continue
        ca, cb = a[ok].mean(0), b[ok].mean(0)
        u, s, vt = np.linalg.svd((a[ok] - ca).T @ (b[ok] - cb))
        d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        scale = (s * np.diag(d)).sum() / ((a[ok] - ca) ** 2).sum()
        body = np.linalg.norm(b[[0, 4]].mean(0) - b[[8, 12]].mean(0))
        out[f, ok] = np.linalg.norm(scale * (a[ok] - ca) @ u @ d @ vt + cb - b[ok], axis=1) / body
    return out


def clip_score(est: np.ndarray | None, ref: np.ndarray, frames: np.ndarray | None = None) -> dict:
    """Scores of one method on one clip. ``frames`` restricts the comparison (same frames for all)."""
    if est is None:
        return {"failed": True}
    keep = np.ones(len(ref), bool) if frames is None else frames
    err = np.abs(angles(est) - angles(ref))[keep]
    ok = np.isfinite(err)
    if ok.mean() < 0.5:
        return {"failed": True}
    var = bone_variation(est[keep])
    # the offset between a skin marker and a joint centre is constant: the error left after removing
    # the mean of each angle is the part that says how well the movement is followed
    moved = angles(est)[keep] - np.nanmean(angles(est)[keep], axis=0)
    truth = angles(ref)[keep] - np.nanmean(angles(ref)[keep], axis=0)
    return {
        "failed": False,
        "angle_error_deg": float(np.nanmedian(err)),
        "angle_error_p90_deg": float(np.nanpercentile(err, 90)),
        "angle_movement_error_deg": float(np.nanmedian(np.abs(moved - truth))),
        "angle_error_by_joint_deg": [[float(v) for v in row] for row in np.nanmedian(err, axis=0)],
        "position_error": float(np.nanmedian(position_error(est[keep], ref[keep]))),
        "bone_variation": float(np.nanmedian(var)),
        "bone_variation_worst": float(np.nanmax(var)),
        "coverage": float(ok.mean()),
        "frames": int(keep.sum()),
    }


def summary(scores: list[dict]) -> dict:
    """Aggregate of a method over the clips of one set (medians over clips)."""
    done = [s for s in scores if not s.get("failed")]
    out = {"clips": len(scores), "failed": len(scores) - len(done)}
    for key in ("angle_error_deg", "angle_error_p90_deg", "angle_movement_error_deg", "position_error", "bone_variation",
                "bone_variation_worst", "coverage"):  # fmt: skip
        values = [s[key] for s in done if s.get(key) is not None and np.isfinite(s[key])]
        out[key] = round(float(np.median(values)), 4) if values else None
    out["frames"] = int(sum(s["frames"] for s in done))
    return out
