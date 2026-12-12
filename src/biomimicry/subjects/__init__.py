"""Subject classes: a template skeleton plus a config. Adding a class is one YAML file (V6)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).parent


@dataclass(frozen=True)
class Link:
    id: str
    parent: str | None
    origin: str | None
    tip: str | None
    points: tuple[str, ...]
    joint: str | None
    expected: str | None
    radius: float
    cover: str
    merged_from: tuple[str, ...] = ()

    @property
    def keypoints(self) -> tuple[str, ...]:
        """Keypoints rigidly attached to this link, other than its origin."""
        return self.points + ((self.tip,) if self.tip else ())


@dataclass(frozen=True)
class Subject:
    id: str
    template_id: str
    template_licence: str
    links: tuple[Link, ...]
    rest: dict[str, np.ndarray]
    symmetry: tuple[tuple[str, str], ...]
    end_effectors: tuple[str, ...]
    phase: dict[str, Any]
    reference: tuple[tuple[str, ...], tuple[str, ...]]
    dimensions: dict[str, Any]
    named_joints: dict[str, tuple[str, ...]]
    gate_joints: tuple[str, ...]
    detectors: dict[str, Any]
    alternatives: tuple[dict[str, Any], ...]
    default_scale_m: float
    defaults: dict[str, Any] = field(default_factory=dict)
    absent: tuple[str, ...] = ()
    clips: dict[str, Any] = field(default_factory=dict)
    shell_kit: dict[str, Any] = field(default_factory=dict)
    benchmark: dict[str, Any] = field(default_factory=dict)
    link_dimensions: dict[str, str] = field(default_factory=dict)  # link id -> hand-measured length
    clips_shoulder_height_fraction: float = 1.0
    landmarks: dict[str, tuple[str, ...]] = field(
        default_factory=dict
    )  # photo landmark -> keypoints
    segments: tuple[
        dict[str, Any], ...
    ] = ()  # rigid bars inside a link, between two of its keypoints
    standing_gate: tuple[str, ...] = ()

    # -- structure ---------------------------------------------------------------------
    @property
    def keypoints(self) -> list[str]:
        """Every keypoint, root link first, in a stable order."""
        out: list[str] = []
        for link in self.links:
            for k in ((link.origin,) if link.origin else ()) + link.keypoints:
                if k not in out:
                    out.append(k)
        return out

    @property
    def root(self) -> Link:
        return next(link for link in self.links if link.parent is None)

    def link(self, link_id: str) -> Link:
        return next(link for link in self.links if link.id == link_id)

    def children(self, link_id: str) -> list[Link]:
        return [link for link in self.links if link.parent == link_id]

    def link_of(self, keypoint: str) -> Link:
        """The link a keypoint moves with (the link whose tip or point it is)."""
        return next(link for link in self.links if keypoint in link.keypoints)

    def chain(self, effector: str) -> list[Link]:
        """Links from the root's child down to the one carrying the end effector."""
        out, link = [], self.link_of(effector)
        while link.parent is not None:
            out.append(link)
            link = self.link(link.parent)
        return out[::-1]

    def bones(self) -> list[tuple[str, str, str]]:
        """(link id, origin keypoint, tip keypoint) for every link that has both."""
        return [(l.id, l.origin, l.tip) for l in self.links if l.origin and l.tip]

    def mirror_link(self, link_id: str) -> str | None:
        pairs = dict(self.symmetry) | {b: a for a, b in self.symmetry}
        tip = self.link(link_id).tip
        if tip in pairs:
            return self.link_of(pairs[tip]).id
        return None

    def rest_array(self, names: list[str] | None = None) -> np.ndarray:
        return np.array([self.rest[k] for k in (names or self.keypoints)])

    def reference_length(self, positions: dict[str, np.ndarray] | None = None) -> float:
        p = positions or self.rest
        a = np.mean([p[k] for k in self.reference[0]], axis=0)
        b = np.mean([p[k] for k in self.reference[1]], axis=0)
        return float(np.linalg.norm(a - b))

    def standing_pose(self, landmarks: dict[str, Any]) -> dict[str, np.ndarray]:
        """Keypoints of a measured standing pose (forward, height in metres) in x forward, y left, z up.

        The photo shows one side: both sides take the same sagittal position, and the half-widths the
        photo cannot give come from the template, scaled by the measured shoulder-to-hip distance.
        """
        flat = {
            k: np.asarray(landmarks[name].value, dtype=float)
            for name, keys in self.landmarks.items()
            if name in landmarks and landmarks[name].value is not None
            for k in keys
        }
        if not all(k in flat for side in self.reference for k in side):
            return {}
        a = np.mean([flat[k] for k in self.reference[0]], axis=0)
        b = np.mean([flat[k] for k in self.reference[1]], axis=0)
        width = float(np.linalg.norm(a - b)) / self.reference_length()
        return {k: np.array([v[0], self.rest[k][1] * width, v[1]]) for k, v in flat.items()}

    def reference_centre(self) -> np.ndarray:
        """Rest position of the centre the cycle is expressed around (mean of the root points)."""
        return np.mean([self.rest[k] for k in self.root.points], axis=0)

    # -- reduction when keypoints are absent ---------------------------------------------
    def reduced(self, present: set[str]) -> Subject:
        """The same subject without the keypoints that no view provides.

        A link whose tip is absent is merged into the link below it; a link left without a tip
        is dropped. Root points that are absent are removed from the root.
        """
        missing = [k for k in self.keypoints if k not in present]
        if not missing:
            return self
        links = {l.id: l for l in self.links}
        order = [l.id for l in self.links]
        changed = True
        while changed:
            changed = False
            for lid in order:
                link = links.get(lid)
                if link is None or link.parent is None:
                    continue
                kids = [k for k in links.values() if k.parent == lid]
                if link.tip in missing and len(kids) == 1:
                    kid = kids[0]
                    links[kid.id] = replace(
                        kid, parent=link.parent, origin=link.origin, joint=link.joint,
                        expected=link.expected, radius=max(kid.radius, link.radius),
                        merged_from=(*link.merged_from, link.id, *kid.merged_from),
                    )  # fmt: skip
                    del links[lid]
                    changed = True
                elif link.tip in missing or link.origin in missing:
                    for kid in kids:
                        links[kid.id] = replace(
                            kid, parent=None, origin=None
                        )  # orphan, dropped below
                    del links[lid]
                    changed = True
        root = self.root
        links[root.id] = replace(root, points=tuple(k for k in root.points if k not in missing))
        kept = [
            links[i] for i in order if i in links and (i == root.id or links[i].parent in links)
        ]
        kept_points = {k for l in kept for k in l.keypoints}
        return replace(
            self,
            links=tuple(kept),
            symmetry=tuple(p for p in self.symmetry if p[0] in kept_points and p[1] in kept_points),
            end_effectors=tuple(e for e in self.end_effectors if e in kept_points),
            reference=tuple(tuple(k for k in side if k in kept_points) for side in self.reference),
            absent=tuple(missing),
        )


def merged(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@lru_cache(maxsize=8)
def load_subject(subject_class: str) -> Subject:
    path = HERE / f"{subject_class}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in HERE.glob("*.yaml"))
        raise FileNotFoundError(f"unknown subject class {subject_class!r}; known: {known}")
    d = yaml.safe_load(path.read_text())
    if d.get("extends"):  # a variant: maps merge key by key, lists and values replace
        d = merged(yaml.safe_load((HERE / f"{d['extends']}.yaml").read_text()), d)
        extra = d.get("root_points_add") or []
        for l in d["links"]:
            if l.get("parent") is None:
                l["points"] = [*l.get("points", []), *extra]
    links = tuple(
        Link(
            id=l["id"],
            parent=l.get("parent"),
            origin=l.get("origin"),
            tip=l.get("tip"),
            points=tuple(l.get("points", ())),
            joint=l.get("joint"),
            expected=l.get("expected"),
            radius=float(l["radius"]),
            cover=l.get("cover", "limb"),
        )  # fmt: skip
        for l in d["links"]
    )
    return Subject(
        id=d["id"],
        template_id=d["template"]["id"],
        template_licence=d["template"]["licence"],
        links=links,
        rest={k: np.array(v, dtype=float) for k, v in d["rest"].items()},
        symmetry=tuple((a, b) for a, b in d["symmetry"]),
        end_effectors=tuple(d["end_effectors"]),
        phase=d["phase"],
        reference=tuple(tuple(side) for side in d["reference_length"]["between"]),
        dimensions=d.get("dimensions", {}),
        named_joints={k: tuple(v) for k, v in d.get("named_joints", {}).items()},
        gate_joints=tuple(d.get("gate_joints", ())),
        detectors=d.get("detectors", {}),
        alternatives=tuple(d.get("alternatives", ())),
        default_scale_m=float(d["default_scale_m"]),
        defaults=d.get("defaults") or {},
        clips=(d.get("clips") or {}).get("thresholds", {}),
        shell_kit=d.get("shell_kit") or {},
        benchmark=d.get("benchmark") or {},
        link_dimensions=d.get("link_dimensions") or {},
        clips_shoulder_height_fraction=(d.get("clips") or {}).get("shoulder_height_fraction", 1.0),
        landmarks={k: tuple(v) for k, v in (d.get("landmarks") or {}).items()},
        segments=tuple(d.get("segments") or ()),
        standing_gate=tuple(d.get("standing_gate") or ()),
    )


def subject_classes() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*.yaml"))
