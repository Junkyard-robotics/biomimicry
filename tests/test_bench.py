"""Bake-off scoring: independent of frame, scale and skeleton; and nothing of it in the repository."""

import numpy as np
import pytest

from biomimicry.bench import score, sets
from biomimicry.datasets import restricted
from biomimicry.subjects import load_subject


def _walk(F=40, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(4, 4, 3))
    t = np.linspace(0, 2 * np.pi, F)[:, None, None, None]
    return base[None] + 0.3 * np.sin(t + rng.uniform(0, 6, (4, 4, 1)))


def test_scores_ignore_rigid_frame_and_scale():
    ref = _walk()
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    s = score.clip_score(2.0 * ref @ turn.T + 5.0, ref)
    assert s["angle_error_deg"] < 1e-9 and s["position_error"] < 1e-9 and not s["failed"]


def test_a_constant_marker_offset_leaves_the_movement_error_small():
    ref = _walk()
    est = ref.copy()
    est[:, :, 1] += np.array([0.05, 0.0, 0.0])  # a skin marker off the joint centre
    s = score.clip_score(est, ref)
    assert s["angle_movement_error_deg"] < s["angle_error_deg"]


def test_bone_variation_is_zero_for_rigid_segments_and_seen_otherwise():
    ref = _walk()
    rigid = np.broadcast_to(ref[:1], ref.shape).copy()
    assert np.nanmax(score.bone_variation(rigid)) < 1e-12
    assert np.nanmax(score.bone_variation(ref)) > 0.01


def test_a_method_without_output_fails_the_clip_and_is_counted():
    ref = _walk()
    assert score.clip_score(None, ref)["failed"]
    assert score.clip_score(np.full_like(ref, np.nan), ref)["failed"]
    total = score.summary([score.clip_score(ref, ref), score.clip_score(None, ref)])
    assert total["clips"] == 2 and total["failed"] == 1


def test_layouts_cover_four_legs_of_four_points():
    layouts = load_subject("quadruped").benchmark["chains"]
    assert {"own", "mvsydog", "3ddogs", "backbone"} <= set(layouts)
    for name, layout in layouts.items():
        assert len(layout) == 4 and all(len(leg) == 4 for leg in layout), name
    pts = np.zeros((2, 3, 3))
    out = score.chains(pts, ["Bip01_L_UpperArm", "Bip01_L_Forearm", "x"], layouts["backbone"])
    assert np.isfinite(out[:, 0, :2]).all() and np.isnan(out[:, 0, 2:]).all()
    rig = load_subject("quadruped").benchmark["backbone_rig"]
    assert set(rig) == set(load_subject("quadruped").keypoints)


def test_view_label_from_heading():
    f, left = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    assert sets.nearest_view(f, left, np.array([0, 0, 1.0])) == "side_left"
    assert sets.nearest_view(f, left, np.array([0, 0, -1.0])) == "side_right"
    assert sets.nearest_view(f, left, np.array([1.0, 0, 0])) == "front"


def test_benchmark_work_stays_under_the_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("JY_BIO_DATA", str(tmp_path))
    assert sets.work_root().is_relative_to(restricted.data_root())
    assert (
        list(sets.mvsydog()) == [] and list(sets.dogs3d()) == []
    )  # absent sets give no clips, no error


def test_backbone_adapter_says_when_it_is_not_installed(tmp_path, monkeypatch):
    from biomimicry.adapters import mocapanything

    monkeypatch.setenv("JY_BIO_MOCAPANYTHING", str(tmp_path / "nowhere"))
    with pytest.raises(mocapanything.NotInstalled, match="JY_BIO_MOCAPANYTHING"):
        mocapanything.home()


def test_backbone_adapter_reads_a_cached_run_without_the_model(tmp_path, monkeypatch):
    import json

    from biomimicry.adapters import mocapanything
    from biomimicry.project import io

    monkeypatch.setenv("JY_BIO_MOCAPANYTHING", str(tmp_path / "nowhere"))
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not a real clip")
    key = io.hash_obj(
        [io.sha256_file(video), mocapanything.COMMIT, "Dog", 30.0, None, 0.3,
         io.sha256_file(mocapanything.RUNNER)]
    )[:16]  # fmt: skip
    out = tmp_path / "cache" / key
    out.mkdir(parents=True)
    np.save(out / "pose.npy", np.zeros((2, 3, 3), dtype=np.float32))
    (out / "frames_used.json").write_text("[0, 2]")
    (out / "meta.json").write_text(
        json.dumps({"joint_names": ["a", "b", "c"], "output_fps": 30, "seconds": {"total": 1.5}, "device": "cpu"})
    )  # fmt: skip
    motion = mocapanything.run(video, tmp_path / "cache")
    assert (
        motion.pose.shape == (2, 3, 3)
        and motion.frames == [0, 2]
        and motion.names == ["a", "b", "c"]
    )
