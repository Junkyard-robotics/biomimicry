"""A sheet to look at before reading scores: the eight leg angles over a clip, per candidate."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from biomimicry.bench import score

COLOURS = {
    "reference": (20, 20, 20),
    "A": (200, 120, 0),
    "B": (40, 40, 220),
    "C": (0, 150, 0),
}  # BGR
JOINTS = ("elbow", "carpus", "stifle", "hock")


def sheet(folder: Path, ref: np.ndarray, out: Path, title: str = "") -> None:
    with np.load(folder / "chains.npz") as d:
        series = {"reference": score.angles(ref), **{c: score.angles(d[c]) for c in d.files}}
    w, h, pad = 420, 200, 34
    img = np.full((2 * h + 40, 4 * w, 3), 255, np.uint8)
    cv2.putText(
        img,
        title + "   " + "  ".join(series),
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    x = 8 + cv2.getTextSize(title + "   ", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
    for name in series:
        size = cv2.getTextSize(name + "  ", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
        cv2.line(img, (x, 32), (x + size - 12, 32), COLOURS[name], 3)
        x += size
    F = len(ref)
    for leg in range(4):
        for k in range(2):
            col, row = leg, k
            x0, y0 = col * w, 40 + row * h
            cv2.rectangle(img, (x0 + pad, y0 + 8), (x0 + w - 8, y0 + h - 22), (200, 200, 200), 1)
            label = f"{score.LEGS[leg]} {JOINTS[(leg // 2) * 2 + k]}  (40-180 deg)"
            cv2.putText(
                img,
                label,
                (x0 + pad, y0 + h - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (90, 90, 90),
                1,
                cv2.LINE_AA,
            )
            for name, a in series.items():
                v = a[:, leg, k]
                px = x0 + pad + (np.arange(F) / max(F - 1, 1) * (w - pad - 8)).astype(int)
                py = y0 + h - 22 - ((np.clip(v, 40, 180) - 40) / 140 * (h - 30))
                pts = [(int(a_), int(b_)) for a_, b_ in zip(px, py, strict=True) if np.isfinite(b_)]
                for p, q in pairwise(pts):
                    cv2.line(img, p, q, COLOURS[name], 2 if name == "reference" else 1, cv2.LINE_AA)
    cv2.imwrite(str(out), img)
