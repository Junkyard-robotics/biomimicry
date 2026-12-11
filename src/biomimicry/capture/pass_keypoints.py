"""Refine filmed-pass sidecars using canonical keypoints."""

from __future__ import annotations

import numpy as np

from biomimicry.capture.clip_scoring import Thresholds


def artifact(view: str, index: int) -> str:
    label = f"{view}/pass{index + 1:02d}" if index else view
    return f"keypoints/{label}.npz"


def refine(sidecar: dict, xy, conf, subject, height) -> tuple[dict, np.ndarray]:
    names = subject.keypoints
    count = sidecar["end_frame"] - sidecar["start_frame"]
    if (
        len(xy) != count
        or len(sidecar["dog_boxes"]) != count
        or len(sidecar["person_boxes"]) != count
    ):
        raise ValueError("the pass sidecar and keypoints have different frame counts")
    cfg = Thresholds(**subject.clips)
    offset = sidecar["start_frame"]
    flagged = sidecar["flagged_frames"]
    dog = np.array(sidecar["dog_boxes"])
    head = np.isin(np.arange(count) + offset, flagged["head_turn"])
    head_names = {
        k for link in subject.links if link.cover == "head" for k in (*link.keypoints, link.origin)
    }
    head_points = [names.index(k) for k in names if k in head_names]
    root = [names.index(k) for k in subject.root.points]
    affected = np.zeros(conf.shape, dtype=bool)
    for i, people in enumerate(sidecar["person_boxes"]):
        if not people:
            affected[i] = True
        for p in people:
            box = np.asarray(p)
            # Match the person mask in the footage supplied to the detector.
            pad = (box[2:] - box[:2]) * cfg.privacy_padding + 3
            affected[i] |= ((xy[i] >= box[:2] - pad) & (xy[i] < box[2:] + pad)).all(-1)

    occluded = affected.copy()
    reliable = (conf > 0) & ~affected & np.isfinite(xy).all(-1)
    if head_points and root:
        valid = reliable[:, head_points].all(1) & reliable[:, root].all(1)
        if valid.sum() >= max(5, count // 3):
            relative = xy[valid][:, head_points].mean(1) - xy[valid][:, root].mean(1)
            relative /= np.maximum(dog[valid, 2:] - dog[valid, :2], 1)
            head[valid] = (
                np.linalg.norm(relative - np.median(relative, axis=0), axis=1) > cfg.head_change
            )
        affected[:, head_points] |= head[:, None]

    scores = sidecar["scores"].copy()
    method = sidecar.get("scale_method")
    shoulder_points = subject.dimensions.get("shoulder_height", {}).get("height_of", ())
    shoulders = [names.index(k) for k in shoulder_points]
    paws = [names.index(k) for k in subject.end_effectors]
    if height is not None and shoulders and paws:
        # Each frame uses the lowest confident paw and the visible shoulder(s). The upper
        # percentile of shoulder-to-paw distance favours stance over lifted feet.
        valid = reliable[:, shoulders].any(1) & reliable[:, paws].any(1)
        if valid.sum() >= max(5, count // 3):
            ys = xy[valid][:, shoulders, 1]
            seen = reliable[valid][:, shoulders]
            y_shoulder = np.sum(np.where(seen, ys, 0), axis=1) / seen.sum(1)
            y_ground = np.max(
                np.where(reliable[valid][:, paws], xy[valid][:, paws, 1], -np.inf), axis=1
            )
            px = float(np.percentile(y_ground - y_shoulder, 80))
            if px > 0:
                scores.update(shoulder_height_px=px, metres_per_pixel=height / px)
                method = "measured shoulder height / keypoint shoulder-to-ground distance"

    occlusion = {
        i + offset: [names[j] for j in np.flatnonzero(row)]
        for i, row in enumerate(occluded)
        if row.any()
    }
    refined = sidecar | {
        "scores": scores | {"head_turn_fraction": float(head.mean())},
        "scale_method": method,
        "flagged_frames": flagged
        | {
            "head_turn": (np.flatnonzero(head) + offset).tolist(),
            "occluded_keypoints": occlusion,
        },
    }
    return refined, affected
