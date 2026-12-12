"""Lengths from one side-on standing photo with a scale stick (docs/method.md, section 6).

The photo is one perspective view, so a pixel scale holds only at one depth. The model here: the
subject stands on flat ground; every landmark of the near side lies in the vertical plane through
the two near paw contacts; the camera has no roll. A ground point at image row ``y`` then has a
scale proportional to ``y - horizon``, fixed by the stick. The horizon row and the focal length
are declared with a range in the landmark file, and the spread they cause is reported with every
length: these are lengths computed from a photo, good to a few centimetres.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import cv2
import numpy as np

from biomimicry.project import io


def _solve(marks: dict, horizon: float, focal: float) -> dict:
    stick = marks["scale"]
    (x0, y0), (x1, y1) = stick["marks_px"]
    px_per_m = float(np.hypot(x1 - x0, y1 - y0)) / stick["length_m"]
    ground_y = stick["ground_px"][1]
    points = marks["landmarks"]
    a, b = (np.array(points[k], dtype=float) for k in marks["ground_line"])
    cx = marks["image_size"][0] / 2

    def place(p):
        x, y = p
        gy = a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])  # ground row under this column
        s = px_per_m * (gy - horizon) / (ground_y - horizon)  # pixels per metre at that depth
        return np.array([(x - cx) / s, focal / s, (gy - y) / s])  # lateral, depth, height

    xyz = {k: place(v) for k, v in points.items()}
    front, rear = xyz[marks["ground_line"][1]], xyz[marks["ground_line"][0]]
    axis = (front - rear)[:2] / np.linalg.norm((front - rear)[:2])
    flat = {k: np.array([float(p[:2] @ axis), float(p[2])]) for k, p in xyz.items()}
    out = {}
    for name, (p, q) in marks["segments"].items():
        out[f"{name}_length_m"] = float(np.linalg.norm(flat[p] - flat[q]))
    for name, (p, q) in marks.get("horizontal", {}).items():
        out[f"{name}_m"] = float(abs(flat[p][0] - flat[q][0]))
    for name, p in marks["heights"].items():
        out[f"{name}_height_m"] = float(flat[p][1])
    return {"values": out, "flat": flat}


def measure(path: Path) -> dict:
    """Lengths and heights with the spread over the declared horizon and focal ranges."""
    marks = io.read_yaml(path)
    h, f = marks["camera"]["horizon_row_px"], marks["camera"]["focal_px"]
    mid = _solve(marks, h["value"], f["value"])
    trials = [_solve(marks, hh, ff)["values"] for hh, ff in product(h["range"], f["range"])]
    click = marks["camera"]["landmark_error_px"] / (
        np.hypot(*np.subtract(*marks["scale"]["marks_px"])) / marks["scale"]["length_m"]
    )
    result = {}
    for key, value in mid["values"].items():
        spread = max(abs(t[key] - value) for t in trials)
        result[key] = {
            "value": round(value, 3),
            "uncertainty_m": round(float(np.hypot(spread, click * np.sqrt(2))), 3),
        }
    return {"measurements": result, "flat": mid["flat"], "marks": marks}


def annotate(photo: Path, path: Path, out: Path) -> None:
    """The photo with the landmarks, the segments and their lengths drawn on it, for a person to check."""
    data = measure(path)
    marks = data["marks"]
    img = cv2.imread(str(photo))
    if img is None:
        raise FileNotFoundError(photo)
    pts = {k: tuple(int(round(c)) for c in v) for k, v in marks["landmarks"].items()}
    for name, (p, q) in marks["segments"].items():
        cv2.line(img, pts[p], pts[q], (40, 200, 255), 3, cv2.LINE_AA)
        mx, my = (pts[p][0] + pts[q][0]) // 2, (pts[p][1] + pts[q][1]) // 2
        label = f"{data['measurements'][name + '_length_m']['value'] * 100:.0f}"
        cv2.putText(img, label, (mx + 8, my), 0, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (mx + 8, my), 0, 0.6, (40, 200, 255), 2, cv2.LINE_AA)
    for (x0, y0), (x1, y1) in [marks["scale"]["marks_px"]]:
        cv2.line(img, (int(x0) - 14, int(y0)), (int(x0) + 14, int(y0)), (0, 255, 0), 2)
        cv2.line(img, (int(x1) - 14, int(y1)), (int(x1) + 14, int(y1)), (0, 255, 0), 2)
    for i, (name, p) in enumerate(pts.items(), 1):
        cv2.circle(img, p, 7, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, p, 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, str(i), (p[0] + 9, p[1] - 7), 0, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, str(i), (p[0] + 9, p[1] - 7), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    x0, y0, x1, y1 = marks.get("publish_crop_px") or (0, 0, img.shape[1], img.shape[0])
    img = img[y0:y1, x0:x1]
    legend = np.full((img.shape[0], 330, 3), 255, np.uint8)
    for i, name in enumerate(pts, 1):
        cv2.putText(
            legend, f"{i} {name}", (10, 24 + 22 * (i - 1)), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA
        )
    y = 24 + 22 * len(pts) + 14
    cv2.putText(legend, "computed from the photo (cm)", (10, y), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for j, (key, m) in enumerate(data["measurements"].items(), 1):
        text = (
            f"{key[:-2].replace('_', ' ')}: {m['value'] * 100:.1f} +-{m['uncertainty_m'] * 100:.1f}"
        )
        cv2.putText(legend, text, (10, y + 19 * j), 0, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack([img, legend]), [cv2.IMWRITE_JPEG_QUALITY, 88])
