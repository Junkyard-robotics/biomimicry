"""BVH export of the fitted motion over one cycle (rotation order Z, X, Y)."""

from __future__ import annotations

import numpy as np

from biomimicry.fit.model import KinematicModel


def _zxy(R: np.ndarray) -> np.ndarray:
    """Angles (z, x, y) in degrees with R = Rz Rx Ry."""
    x = np.arcsin(np.clip(R[..., 2, 1], -1, 1))
    z = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    y = np.arctan2(-R[..., 2, 0], R[..., 2, 2])
    return np.degrees(np.stack([z, x, y], -1))


def build(
    model: KinematicModel, root_pos: np.ndarray, root_rot: np.ndarray, q: np.ndarray, period: float
) -> str:
    R, _ = model.fk(root_pos, root_rot, q)
    kids: dict[str, list] = {}
    for j in model.joints:
        kids.setdefault(j.parent, []).append(j)
    tips = {link: offset for _, (link, offset) in model.points.items() if link != model.root}
    lines, channels = ["HIERARCHY"], []

    def emit(link: str, offset: np.ndarray, parent: str | None, depth: int) -> None:
        pad = "  " * depth
        lines.append(f"{pad}{'ROOT' if parent is None else 'JOINT'} {link}")
        lines.append(f"{pad}{{")
        lines.append(
            f"{pad}  OFFSET {offset[0] * 100:.4f} {offset[1] * 100:.4f} {offset[2] * 100:.4f}"
        )
        if parent is None:
            lines.append(
                f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
            )
            channels.append(root_pos * 100)
            channels.append(_zxy(R[link]))
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Xrotation Yrotation")
            channels.append(_zxy(np.einsum("...ji,...jk->...ik", R[parent], R[link])))
        for j in kids.get(link, []):
            emit(j.child, j.origin, link, depth + 1)
        if not kids.get(link):
            t = tips.get(link, np.zeros(3))
            lines.extend(
                [
                    f"{pad}  End Site",
                    f"{pad}  {{",
                    f"{pad}    OFFSET {t[0] * 100:.4f} {t[1] * 100:.4f} {t[2] * 100:.4f}",
                    f"{pad}  }}",
                ]
            )
        lines.append(f"{pad}}}")

    emit(model.root, np.zeros(3), None, 0)
    data = np.concatenate(channels, axis=-1)
    lines += ["MOTION", f"Frames: {len(data)}", f"Frame Time: {period / len(data):.6f}"]
    lines += [" ".join(f"{v:.4f}" for v in row) for row in data]
    return "\n".join(lines) + "\n"
