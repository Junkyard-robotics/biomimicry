"""Photo measurements, the measured standing pose, clip fallbacks and the backbone cycle."""

from __future__ import annotations

import numpy as np
import yaml

from biomimicry.capture import backbone_cycle, photo_measure, unseen
from biomimicry.capture.clip_scoring import Pass, Thresholds, rejection
from biomimicry.contracts import Provenance, q
from biomimicry.subjects import load_subject


def landmark_file(tmp_path, ground=(100.0, 900.0, 900.0, 900.0)):
    marks = {
        "image_size": [1000, 1000],
        "scale": {"marks_px": [[500, 800], [500, 400]], "length_m": 0.4, "ground_px": [500, 900]},
        "camera": {"horizon_row_px": {"value": 400, "range": [350, 450]},
                   "focal_px": {"value": 1000, "range": [900, 1100]}, "landmark_error_px": 0},
        "ground_line": ["rear", "front"],
        "landmarks": {"rear": [ground[0], ground[1]], "front": [ground[2], ground[3]], "top": [900, 300], "mid": [900, 600]},
        "segments": {"upper": ["top", "mid"], "lower": ["mid", "front"]},
        "horizontal": {"base": ["rear", "front"]},
        "heights": {"top": "top"},
    }  # fmt: skip
    path = tmp_path / "landmarks.yaml"
    path.write_text(yaml.safe_dump(marks))
    return path


def test_photo_lengths_follow_the_scale_stick(tmp_path):
    # everything at the depth of the stick: 1000 px per metre, whatever the horizon and focal length
    m = photo_measure.measure(landmark_file(tmp_path))["measurements"]
    assert abs(m["upper_length_m"]["value"] - 0.3) < 1e-6
    assert abs(m["lower_length_m"]["value"] - 0.3) < 1e-6
    assert abs(m["top_height_m"]["value"] - 0.6) < 1e-6
    assert abs(m["base_m"]["value"] - 0.8) < 1e-6
    assert m["upper_length_m"]["uncertainty_m"] < 1e-6


def test_photo_corrects_for_a_subject_standing_at_an_angle(tmp_path):
    # the rear paw is higher in the image: farther away, so the same pixels are more metres there
    level = photo_measure.measure(landmark_file(tmp_path))["measurements"]["base_m"]
    angled = photo_measure.measure(landmark_file(tmp_path, (100.0, 850.0, 900.0, 900.0)))[
        "measurements"
    ]["base_m"]
    assert angled["value"] > level["value"]
    assert angled["uncertainty_m"] > 0.005  # and the answer now depends on the assumed camera


def test_standing_pose_gives_both_sides_and_template_widths():
    subject = load_subject("quadruped_landmarks")
    marks = {
        name: q([0.1 * i, 0.05 * i], "m", Provenance.measured, 0.8)
        for i, name in enumerate(subject.landmarks)
    }
    pose = subject.standing_pose(marks)
    assert set(pose) == {k for keys in subject.landmarks.values() for k in keys}
    assert np.allclose(pose["elbow_l"][[0, 2]], pose["elbow_r"][[0, 2]])
    assert pose["elbow_l"][1] == -pose["elbow_r"][1] > 0
    assert subject.standing_pose({}) == {}


def test_a_measured_trunk_point_is_placed_without_fitting():
    names = ["tail_base", "withers", "shoulder_l", "elbow_l", "wrist_l", "fore_paw_l"]
    F = 12
    xy = np.zeros((F, len(names), 2))
    xy[:, 0], xy[:, 1] = [0.0, 100.0], [200.0, 100.0]
    xy[:, 3] = [180.0, 180.0] + 5 * np.sin(np.arange(F))[:, None]
    xy[:, 4], xy[:, 5] = [185.0, 240.0], [190.0, 280.0]
    xy[:, 2] = np.nan
    conf = np.ones((F, len(names)))
    conf[:, 2] = 0
    rules = {
        "frame": ["tail_base", "withers"],
        "joints": {"shoulder_l": {"next": "elbow_l", "then": "wrist_l"}},
    }
    rest = load_subject("quadruped_landmarks").rest
    out, c, placed = unseen.place(
        names, xy, conf, rest, rules, ["fore_paw_l"], {}, {"shoulder_l": (0.9, -0.2)}
    )
    # 0.9 along the back from the tail base, 0.2 of its length towards the paws (image y grows downwards)
    assert np.allclose(out[:, 2], [180.0, 140.0])
    assert placed[0].a == 0.9 and c[0, 2] > 0


def test_fragments_and_reviewed_passes():
    scores = {"full_cycles": 0, "periodicity": 0.0, "period_from": None, "height_change": 0.02,
              "length_change": 0.105, "occlusion": 0.0}  # fmt: skip
    strict = Thresholds(detector_class="dog")
    fragments = Thresholds(detector_class="dog", min_cycles=0)
    assert rejection(Pass(0, 10, "side_left", 0, 10, dict(scores)), strict)
    assert rejection(Pass(0, 10, "side_left", 0, 10, dict(scores)), fragments) == [
        "apparent body-length change at or above 10%"
    ]
    reviewed = dict(scores, straightness_reviewed="looked at")
    assert rejection(Pass(0, 10, "side_left", 0, 10, reviewed), fragments) == []
    hidden = dict(reviewed, occlusion=0.5)  # a review never waives hidden legs
    assert rejection(Pass(0, 10, "side_left", 0, 10, hidden), fragments)


def test_backbone_frames_pool_into_the_cycle_they_came_from():
    subject = load_subject("quadruped_landmarks")
    names = subject.keypoints
    K = 32
    base = np.array([subject.rest[n] for n in names])
    swing = np.zeros((K, len(names), 3))
    j = names.index("fore_paw_l")
    swing[:, j, 0] = 0.2 * np.sin(2 * np.pi * np.arange(K) / K)
    truth = base[None] + swing
    passes = []
    for start in (0.0, 0.37):  # two fragments, each under one cycle, at 2.3 body lengths per unit
        phase = start + np.arange(40) / 60
        X = np.stack([truth[int(round(p * K)) % K] for p in phase]) * 2.3 + 5.0
        passes.append((X, phase))
    out, weight = backbone_cycle.pooled(passes, subject, names, K, 7)
    centre = truth - truth[:, [names.index(k) for k in subject.root.points]].mean(1, keepdims=True)
    assert np.nanmax(np.abs(out - centre)) < 0.03
    assert (weight[:, j] > 0).mean() > 0.9


def test_camera_axes_to_walking_frame():
    T = np.array([[[1.0, 2.0, 3.0]]])  # image right, up, towards the camera
    assert np.allclose(backbone_cycle.to_walking_frame(T, "side_right"), [[[1.0, -3.0, 2.0]]])
    assert np.allclose(backbone_cycle.to_walking_frame(T, "side_left"), [[[-1.0, 3.0, 2.0]]])
