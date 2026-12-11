"""Contact sheet: frames of every view with the detected keypoints, the fused skeleton and the
fitted model drawn over them. Looked at after every run, before reporting success."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from biomimicry.capture.cameras import Camera
from biomimicry.capture.detectors import showcase_video
from biomimicry.fit import rotations as rot
from biomimicry.project import Project, io
from biomimicry.steps.common import skeleton_subject

COLS = 4
TILE = (480, 270)
DETECTED, FUSED, FITTED = (40, 160, 255), (255, 255, 255), (60, 220, 60)  # BGR


def sheet(project: Project, out: Path | None = None) -> Path | None:
    import cv2

    if not project.path("motion.npz").exists():
        return None
    sk = project.load("skeleton")
    subject, _, names = skeleton_subject(sk)
    cams = project.load("cameras")
    motion = project.load_arrays("motion.npz")
    meta = project.load("motion")
    fused = project.load_arrays("fused.npz")
    scale = float(sk.scale.value)
    rel = motion["positions"] - motion["root_position"][:, None]
    layers = [(FUSED, rel)]
    if project.path("kinematics.npz").exists():
        kin = project.load_arrays("kinematics.npz")
        layers.append((FITTED, kin["positions"] - motion["root_position"][:, None]))
    bones = [(names.index(a), names.index(b)) for _, a, b in subject.bones()]
    capture = project.load("capture")
    calibration = (
        io.read_json(project.media_dir / capture.calibration) if capture.calibration else None
    )
    root_idx = [names.index(k) for k in subject.root.points]
    rows = []
    sources = {s.file: s for s in project.active_sources()}
    for view in meta.views:
        rec = next(c for c in cams.cameras if c.view == view.view)
        cyc = project.load_arrays(f"cycles/{view.view}.npz")
        kp = project.load_arrays(str(cyc.get("keypoints", f"keypoints/{view.view}.npz")))
        all_names = [str(n) for n in kp["names"]]
        sel = [all_names.index(n) for n in names]
        video = showcase_video(project.media_dir, sources[view.file])
        cap = cv2.VideoCapture(str(video)) if video is not None and video.exists() else None
        total = len(kp["xy"])
        frames = np.linspace(0, total - 1, COLS + 2).astype(int)[1:-1]
        size = [int(x) for x in kp["image_size"]]
        tiles = []
        for f in frames:
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, img = cap.read()
            else:
                ok, img = False, None
            if not ok:
                img = np.full((size[1], size[0], 3), 32, np.uint8)
            t = f / view.fps
            phase = (t - view.cycle_start_s) / view.period_s
            for colour, cycle in layers:
                X = rot.periodic_interp(cycle, np.array([phase]))[0]
                if rec.model == "pinhole":
                    # calibrated views see the walking subject: put the cycle where the trunk is in this frame
                    c = calibration["views"][rec.view]
                    cam = Camera(
                        rec.view,
                        "pinhole",
                        np.array(c["rotation"]),
                        t=np.array(c["translation_m"]),
                        focal=float(c["focal_px"]),
                        principal=np.array(c["principal_px"]),
                    )
                    i = min(int(f), len(fused["series_root_world"]) - 1)
                    uv = cam.project(
                        (X - X[root_idx].mean(0)) @ fused["canonical_rotation"]
                        + fused["series_root_world"][i]
                    )
                else:
                    cam = Camera(rec.view, rec.model, np.array(rec.rotation), scale=rec.scale, offset=np.array(rec.offset or [0, 0]),
                                 kappa=float(fused.get(f"kappa__{rec.view}", 0.0)))  # fmt: skip
                    centre = X[root_idx].mean(0)
                    uv = (
                        cam.project((X - centre) / scale) * float(cyc["size"][f]) + cyc["centre"][f]
                    )
                for a, b in bones:
                    if np.isfinite(uv[[a, b]]).all():
                        cv2.line(
                            img,
                            tuple(int(v) for v in uv[a]),
                            tuple(int(v) for v in uv[b]),
                            colour,
                            3 if colour == FUSED else 1,
                            cv2.LINE_AA,
                        )
            for j in sel:
                if kp["confidence"][f, j] > 0 and np.isfinite(kp["xy"][f, j]).all():
                    cv2.circle(
                        img, tuple(int(v) for v in kp["xy"][f, j]), 4, DETECTED, -1, cv2.LINE_AA
                    )
            img = cv2.resize(img, TILE, interpolation=cv2.INTER_AREA)
            cv2.rectangle(img, (0, 0), (TILE[0], 24), (20, 20, 20), -1)
            cv2.putText(
                img,
                f"{view.view}  frame {int(f)}  phase {phase % 1.0:.2f}",
                (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(img)
        if cap is not None:
            cap.release()
        rows.append(np.concatenate(tiles, axis=1))
    legend = np.full((30, rows[0].shape[1], 3), 20, np.uint8)
    cv2.putText(legend, "orange dots: detected keypoints   white: fused cycle (step 2)   green: fitted kinematic model (step 3)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)  # fmt: skip
    out = out or project.path("view/contact_sheet.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.concatenate([legend, *rows], axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def main(project_path: str) -> None:
    print(sheet(Project(project_path)))


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
