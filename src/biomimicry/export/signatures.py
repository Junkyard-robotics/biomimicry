"""Motion signatures in the format of the Junkyard library.

The descriptors are computed by the library's own public functions
(``junkyard.kin.signature``), so a foot path or joint profile from here can be compared with
the library's mechanisms without conversion. No library logic is reimplemented (V12).
"""

from __future__ import annotations

from importlib import metadata

import numpy as np
from junkyard.kin import signature as lib

LIBRARY_COMMIT = "51dceda2754b706ba17a7f1f8b25ea3874821c23"


def library_info() -> dict[str, str]:
    return {"package": "junkyard-robotics", "version": metadata.version("junkyard-robotics"), "commit": LIBRARY_COMMIT,
            "module": "junkyard.kin.signature"}  # fmt: skip


def path_signature(path: np.ndarray) -> dict:
    """Best plane of a closed 3D path and the library descriptor of the path in that plane."""
    origin = path.mean(0)
    _, sv, vt = np.linalg.svd(path - origin, full_matrices=False)
    u, v, n = vt[0], vt[1], vt[2]
    if np.linalg.det(np.stack([u, v, n])) < 0:
        n = -n
    flat = (path - origin) @ np.stack([u, v]).T
    out_of_plane = (path - origin) @ n
    size = float(np.linalg.norm(flat.max(0) - flat.min(0)))
    return {"plane_origin_m": origin, "plane_u": u, "plane_v": v, "plane_normal": n,
            "planarity": float(np.sqrt(np.mean(out_of_plane**2)) / max(size, 1e-12)), "size_m": size,
            "descriptor": lib.path_descriptor(flat)}  # fmt: skip


def profile_signature(values_deg: np.ndarray) -> dict:
    return {
        "range_deg": float(np.ptp(values_deg)),
        "descriptor": lib.profile_descriptor(np.asarray(values_deg)),
    }


def problems(paths: dict[str, list[float]], profiles: dict[str, list[float]]) -> list[str]:
    """Why a set of descriptors would not be accepted by the library; empty when it is fine."""
    out = []
    for name, d in paths.items():
        if len(d) != 4 * lib.PATH_HARMONICS:
            out.append(
                f"path {name}: {len(d)} numbers, the library expects {4 * lib.PATH_HARMONICS}"
            )
        elif lib.has_shape(d) and (
            abs(np.linalg.norm(d) - 1) > 1e-3 or lib.path_distance(d, d)[0] > 1e-2
        ):
            out.append(f"path {name}: descriptor is not normalised")
    for name, d in profiles.items():
        if len(d) != 2 * lib.PROFILE_HARMONICS:
            out.append(
                f"profile {name}: {len(d)} numbers, the library expects {2 * lib.PROFILE_HARMONICS}"
            )
        elif lib.has_shape(d) and (
            abs(np.linalg.norm(d) - 1) > 1e-3 or lib.profile_distance(d, d)[0] > 1e-2
        ):
            out.append(f"profile {name}: descriptor is not normalised")
    return out
