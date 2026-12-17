"""The 3D replay GIFs (`quadrace.replay_3d`): how laps are found in a flight, how the clip is cut, how a gate is drawn, and
that a GIF gets written. The drawing test uses a short made-up flight (no checkpoint needed); a GIF needs no ffmpeg."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from quadrace import replay_3d as r3
from quadrace.race_viz import RaceRollout

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "track_split_s.yaml").read_text(encoding="utf-8"))


def counts(frames: int, passed_at: dict[int, int]) -> np.ndarray:
    """A running count of gate passes: `passed_at` maps a frame to the count from then on."""
    passed = np.zeros(frames, dtype=np.int64)
    for frame, count in sorted(passed_at.items()):
        passed[frame:] = count
    return passed


def fake_flight(track_cfg: dict, frames: int = 12) -> r3.Flight:
    """A drone flying along x, 2 m up, that passes gate 1 at frame 3 and has 'finished' lap 1 at frame 9."""
    t = np.arange(frames)
    pos = np.zeros((frames, 1, 3))
    pos[:, 0, 0] = -3.0 + 0.5 * t
    pos[:, 0, 2] = 2.0
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (frames, 1, 1))
    passed = counts(frames, {3: 1, 9: 8})[:, None]
    rollout = RaceRollout(t / 50.0, pos, quat, np.full((frames, 1), 4.0), np.zeros((frames, 1), dtype=np.int64), passed, np.array([-1]), np.array([0]))
    first, done = r3.lap_frames(passed[:, 0], num_gates=7, laps=1)
    return r3.Flight("test flight", rollout, track_cfg, 0.15, 50.0, first, done, r3.lap_times(first, done, 50.0), frames)


# ---------------------------------------------------------------- laps


def test_lap_n_is_complete_at_pass_number_n_times_the_gate_count_plus_one() -> None:
    passed = counts(100, {10: 1, 30: 7, 40: 8, 70: 14, 80: 15})  # 7 gates: laps end at passes 8 and 15
    first, done = r3.lap_frames(passed, num_gates=7, laps=2)
    assert first == 10 and done == [40, 80]


def test_a_lap_that_was_never_completed_has_no_frame_and_no_time() -> None:
    passed = counts(100, {10: 1, 40: 8})
    first, done = r3.lap_frames(passed, num_gates=7, laps=2)
    assert done == [40, None]
    assert r3.lap_times(first, done, 50.0) == [pytest.approx(0.6), None]  # (40 - 10) / 50


def test_each_lap_is_timed_from_the_end_of_the_one_before() -> None:
    times = r3.lap_times(10, [60, 110], 50.0)
    assert times == [pytest.approx(1.0), pytest.approx(1.0)]


def test_a_flight_that_passed_no_gate_has_no_lap_time() -> None:
    first, done = r3.lap_frames(counts(50, {}), num_gates=7, laps=1)
    assert first is None and done == [None]
    assert r3.lap_times(first, done, 50.0) == [None]


def test_the_clip_ends_one_second_after_the_last_lap_or_at_the_end_of_the_flight() -> None:
    assert r3.clip_length([100, 200], total=1000, policy_hz=50.0) == 251  # frame 200 + 50 frames + the frame itself
    assert r3.clip_length([100], total=120, policy_hz=50.0) == 120  # cut by the end of the flight
    assert r3.clip_length([100, None], total=1000, policy_hz=50.0) == 1000  # the last lap never finished: show it all


# ---------------------------------------------------------------- the picture


def test_a_gate_frame_is_four_panels_in_the_gate_plane_between_the_outer_edge_and_the_opening(track_cfg) -> None:
    gate = track_cfg["gates"][0]
    faces = r3.gate_faces(gate, track_cfg["opening_scale"])
    assert faces.shape == (4, 4, 3)
    # Every corner lies in the gate's plane: its offset from the centre has no component along the pass direction.
    from quadrace import ref_sim

    pass_direction = ref_sim.quat_to_rotation_matrix(np.array(gate["orientation"], dtype=np.float64))[:, 0]
    offsets = faces.reshape(-1, 3) - np.array(gate["position"])
    assert np.abs(offsets @ pass_direction).max() < 1e-9
    # The outer edge (corners 0 and 1 of a panel) is further from the centre than the opening's edge (corners 2 and 3).
    distance = np.linalg.norm(faces - np.array(gate["position"]), axis=2)
    assert (distance[:, :2].mean(axis=1) > distance[:, 2:].mean(axis=1)).all()


def test_the_camera_swings_steadily_from_its_start_angle_by_the_sweep_angle() -> None:
    angles = [r3.camera_azimuth(k, 11) for k in range(11)]
    assert angles[0] == r3.CAMERA_START_DEG and angles[-1] == pytest.approx(r3.CAMERA_START_DEG + r3.CAMERA_SWEEP_DEG)
    assert np.allclose(np.diff(angles), r3.CAMERA_SWEEP_DEG / 10)
    assert r3.camera_azimuth(0, 1) == r3.CAMERA_START_DEG  # a one-frame clip does not divide by zero


def test_the_ground_grid_covers_the_corners_with_lines_every_two_metres() -> None:
    lines = r3.ground_grid(np.array([-3.0, -1.0]), np.array([5.0, 3.0]))
    assert lines.shape[1:] == (2, 3) and (lines[:, :, 2] == 0.0).all()
    xs = sorted({line[0, 0] for line in lines if line[0, 0] == line[1, 0]})
    assert xs[0] <= -3.0 and xs[-1] >= 5.0 - 2.0 and np.allclose(np.diff(xs), 2.0)


def test_the_lap_text_lists_only_the_laps_finished_by_that_frame(track_cfg) -> None:
    flight = fake_flight(track_cfg)
    assert r3.lap_label(flight, 8) == ""
    assert r3.lap_label(flight, 9) == "lap 1: 0.12 s"  # (9 - 3) / 50


def test_a_gif_is_written_with_one_picture_per_step_and_it_loops(track_cfg, tmp_path) -> None:
    flight = fake_flight(track_cfg, frames=12)
    path = r3.render_flight(flight, tmp_path / "clip.gif", step=4, dpi=40)
    assert path.suffix == ".gif" and path.stat().st_size > 0
    with Image.open(path) as image:
        assert image.format == "GIF" and image.n_frames == (12 - 1) // 4 + 1 and image.info.get("loop") == 0


# ---------------------------------------------------------------- the spec


def test_the_results_spec_describes_both_tracks_the_readme_shows() -> None:
    spec = r3.read_replay_spec()
    assert [e["name"] for e in spec["tracks"]] == ["split_s", "figure8"]
    assert all(int(e["laps"]) >= 1 for e in spec["tracks"])


def test_a_track_entry_without_a_checkpoint_is_refused(tmp_path) -> None:
    bad = tmp_path / "spec.yaml"
    bad.write_text("replay_3d:\n  seed: 1\n  seconds: 5\n  tracks:\n    - {name: x, title: X, track: a.yaml, drone: b.yaml, laps: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        r3.read_replay_spec(bad)
