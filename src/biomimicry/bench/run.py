"""Run the candidates over the clip sets and aggregate their scores."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from biomimicry.bench import candidates, score, sets
from biomimicry.datasets import restricted
from biomimicry.subjects import load_subject

CANDIDATES = ("A", "B", "C")


def clips_of(name: str, examples: Path, limit: int | None, names: list[str], layouts: dict):
    if name == "synthetic":
        return sets.synthetic(examples, names, layouts["own"])
    if name == "mvsydog":
        return sets.mvsydog(layouts["mvsydog"], limit)
    if name == "3ddogs":
        return sets.dogs3d(layouts["3ddogs"], limit)
    raise ValueError(f"unknown set {name!r}")


def run_clip(clip: sets.Clip, subject, names: list[str], refresh: bool = False) -> dict:
    """Scores of the three candidates on one clip; cached beside the clip. ``refresh`` scores again
    from the cached detector and backbone outputs."""
    hit = clip.dir / "scores.json"
    if hit.exists() and not refresh:
        return json.loads(hit.read_text())
    earlier = json.loads(hit.read_text()).get("seconds", {}) if hit.exists() else {}
    out: dict = {
        "clip": clip.id,
        "set": clip.set,
        "view": clip.view,
        "frames": len(clip.ref),
        "seconds": {},
        "errors": {},
    }
    chains: dict[str, np.ndarray | None] = dict.fromkeys(CANDIDATES)
    kp = motion = None
    t = time.time()
    try:
        kp = candidates.keypoints(clip, subject, names)
        chains["A"] = candidates.candidate_a(clip, subject, names, kp)
    except Exception as exc:  # a candidate that cannot run on a clip has failed on it
        out["errors"]["A"] = str(exc)[-300:]
    cached = "A" in earlier
    out["seconds"]["A"] = (
        earlier["A"] if cached and time.time() - t < 5 else round(time.time() - t, 2)
    )
    t = time.time()
    try:
        motion = candidates.backbone(clip)
        chains["B"] = candidates.candidate_b(clip, subject, motion)
        out["seconds"]["B"] = round(motion.seconds, 2)
        out["device"] = motion.device
    except Exception as exc:
        out["errors"]["B"] = str(exc)[-300:]
    t = time.time()
    if kp is not None and motion is not None:
        try:
            chains["C"] = candidates.candidate_c(clip, subject, names, kp, motion)
        except Exception as exc:
            out["errors"]["C"] = str(exc)[-300:]
    out["seconds"]["C"] = round(time.time() - t, 2)
    for (
        c
    ) in CANDIDATES:  # a candidate whose frames do not line up with the reference cannot be scored
        if chains[c] is not None and len(chains[c]) != len(clip.ref):
            out["errors"][c] = f"{len(chains[c])} frames for a reference of {len(clip.ref)}"
            chains[c] = None
    # the same frames for every candidate: those the backbone was given
    frames = np.zeros(len(clip.ref), bool)
    frames[
        [f for f in (motion.frames if motion else range(len(clip.ref))) if f < len(clip.ref)]
    ] = True
    # a clip whose reference lacks the leg markers on most frames says nothing about any candidate
    out["no_reference"] = bool(np.isfinite(score.angles(clip.ref)[frames]).mean() < 0.5)
    out["scores"] = {c: score.clip_score(chains[c], clip.ref, frames) for c in CANDIDATES}
    np.savez(clip.dir / "chains.npz", **{c: v for c, v in chains.items() if v is not None})
    hit.write_text(json.dumps(out, indent=1))
    if clip.set != "synthetic":
        restricted.register_derived([p for p in clip.dir.rglob("*") if p.is_file()])
    return out


def run(
    set_names: list[str], examples: Path, limit: int | None = None, say=print, refresh: bool = False
) -> dict:
    subject = load_subject("quadruped")
    names = list(subject.keypoints)
    result = {}
    for name in set_names:
        rows = []
        for clip in clips_of(name, examples, limit, names, subject.benchmark["chains"]):
            row = run_clip(clip, subject, names, refresh)
            if row.get("no_reference"):
                say(f"{name} {clip.id}: left out, the reference lacks the leg markers")
                continue
            rows.append(row)
            brief = {
                c: (None if s.get("failed") else round(s["angle_error_deg"], 1))
                for c, s in row["scores"].items()
            }
            say(f"{name} {clip.id}: median angle error {brief} {row['errors'] or ''}")
        result[name] = {
            "clips": len(rows),
            **{c: score.summary([r["scores"][c] for r in rows]) for c in CANDIDATES},
            "seconds_per_frame": {
                c: round(
                    float(
                        np.median(
                            [
                                r["seconds"][c] / max(r["frames"], 1)
                                for r in rows
                                if c in r["seconds"]
                            ]
                        )
                    ),
                    3,
                )
                for c in CANDIDATES
            }
            if rows
            else {},
        }
    return result
