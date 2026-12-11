"""Helpers shared by the steps that work on the skeleton."""

from __future__ import annotations

import numpy as np

from biomimicry.contracts.models import Skeleton
from biomimicry.subjects import Subject, load_subject


def skeleton_subject(sk: Skeleton) -> tuple[Subject, dict[str, np.ndarray], list[str]]:
    """The reduced subject of a project, its rest pose in metres and the present keypoints."""
    template = load_subject(sk.subject_class)
    rest = {j.id: np.array(j.rest_position_m.value) for j in sk.joints if j.present}
    subject = template.reduced(set(rest))
    return subject, rest, [k for k in template.keypoints if k in rest]
