"""Independent short passes contribute complete cycles to one filmed view."""

import shutil
from pathlib import Path

import numpy as np

from biomimicry import api
from biomimicry.project import Project, io

ROOT = Path(__file__).resolve().parents[1]


def test_pass_cycles_pool_by_side_and_exclude_only_affected_keypoints(tmp_path):
    example = ROOT / "examples/synth_dog"
    truth, _ = io.read_npz(example / "truth/c.npz")
    names = io.read_json(example / "truth/truth.json")["keypoints"]
    xy = truth["side_left__kp2d"]
    media = tmp_path / "example"
    (media / "media/public").mkdir(parents=True)
    (media / "keypoints_in").mkdir()
    (media / "media/sidecars").mkdir()
    io.write_yaml(media / "example.yaml", {"name": "pooling", "detector": "precomputed"})
    io.write_yaml(
        media / "requirements.yaml",
        {
            "schema_version": "1.0",
            "known_dimensions": {
                "shoulder_height_m": {
                    "value": 0.5,
                    "provenance": "measured",
                    "confidence": 1.0,
                }
            },
        },
    )
    sources = []
    for i, start in enumerate((12, 87)):
        stem = f"pass{i}"
        n = 78
        file = f"media/public/{stem}.mp4"
        sidecar = f"media/sidecars/{stem}.json"
        shutil.copyfile(example / "media/c_side_left.mp4", media / file)
        points = xy[start : start + n]
        io.write_npz(
            media / f"keypoints_in/{stem}.npz",
            {
                "xy": points,
                "confidence": np.ones(points.shape[:2]),
                "names": np.array(names),
            },
        )
        # Frame zero is marked as a head turn. Occlusion covers just the rear foot.
        foot = points[7, names.index("hind_paw_r")]
        person = [foot[0] - 1, foot[1] - 1, foot[0] + 1, foot[1] + 1]
        io.write_json(
            media / sidecar,
            {
                "start_frame": start,
                "end_frame": start + n,
                "dog_boxes": [[0, 0, 960, 540]] * n,
                "person_boxes": [[[1, 1, 2, 2]] if j != 7 else [person] for j in range(n)],
                "flagged_frames": {"head_turn": [start], "partial_occlusion": [start + 7]},
                "scores": {"metres_per_pixel": None, "period_s": 0.9},
            },
        )
        sources.append(
            {
                "file": file,
                "sidecar": sidecar,
                "public_safe": True,
                "view": "side_left",
                "origin": "filmed",
                "owner": "fixture",
                "licence": "CC0-1.0",
                "fps": 30,
            }
        )
    io.write_yaml(media / "sources.yaml", {"schema_version": "1.0", "sources": sources})
    target = tmp_path / "project"
    api.init(target, media=media)
    result = api.run(target, until="s2b")
    assert result["steps"]["s2b"]["status"] == "ok"
    project = Project(target)
    capture = project.load("capture")
    assert capture.mode == "C"
    assert len(capture.views) == 1
    assert capture.views[0].provenance == "observed"
    assert len(capture.views[0].passes) == 2
    cycles = project.load_arrays("cycles/side_left.npz")
    assert len(cycles["stack"]) >= 3
    kp = project.load_arrays("keypoints/side_left.npz")
    ids = kp["names"].tolist()
    assert kp["excluded"][7, ids.index("hind_paw_r")]
    assert not kp["excluded"][7, ids.index("fore_paw_l")]
    scale = io.read_json(target / "clip_sidecars/pass0.json")["scores"]["metres_per_pixel"]
    assert scale > 0
