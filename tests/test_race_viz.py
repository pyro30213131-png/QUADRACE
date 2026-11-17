"""Tests for the racing viewer (python/quadrace/race_viz.py): the gate drawing geometry, the rollout
recorder, the Rerun recording, the live view, and the top-down picture. As for the hover viewer, the
pictures are judged by eye; these tests check what can be checked: the lines it draws, what it
records, and the files it produces.
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml
from helpers import CrashPolicy, GateChaser

from quadrace import race_viz, ref_sim
from quadrace.viz import rerun_command

REPO_ROOT = Path(__file__).resolve().parent.parent
ARM = 0.15


@pytest.fixture(scope="module")
def drone_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "drone.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "track_fig8.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def rrd_listing(path: Path) -> str:
    verified = subprocess.run(rerun_command("rrd", "verify", str(path)), capture_output=True, text=True)
    assert verified.returncode == 0, verified.stderr
    return subprocess.run(rerun_command("rrd", "print", str(path)), capture_output=True, text=True).stdout


# --------------------------------------------------------------------------
# How a gate is drawn
# --------------------------------------------------------------------------


def test_a_gate_facing_x_is_drawn_as_two_squares_and_an_arrow_in_its_own_plane() -> None:
    gate = {"position": [1.0, 2.0, 3.0], "orientation": [1.0, 0.0, 0.0, 0.0], "opening": 1.0, "frame_width": 0.15}
    loops = race_viz.gate_loops(gate, opening_scale=1.0)
    # The opening is a 1.0 m square (half 0.5) and the frame's outer edge is 0.15 m further out (0.65).
    np.testing.assert_allclose(loops["opening"][:4], [[1, 2.5, 3.5], [1, 1.5, 3.5], [1, 1.5, 2.5], [1, 2.5, 2.5]], atol=1e-12)
    np.testing.assert_allclose(loops["frame"][:4], [[1, 2.65, 3.65], [1, 1.35, 3.65], [1, 1.35, 2.35], [1, 2.65, 2.35]], atol=1e-12)
    np.testing.assert_array_equal(loops["opening"][0], loops["opening"][4])  # closed loops
    np.testing.assert_array_equal(loops["frame"][0], loops["frame"][4])
    np.testing.assert_allclose(loops["direction"], [[1, 2, 3], [1.8, 2, 3]], atol=1e-12)  # an arrow along +x


def test_the_drawn_opening_follows_the_opening_scale_but_the_frame_width_does_not() -> None:
    gate = {"position": [0.0, 0.0, 2.0], "orientation": [1.0, 0.0, 0.0, 0.0], "opening": 1.0, "frame_width": 0.15}
    loops = race_viz.gate_loops(gate, opening_scale=2.0)
    assert loops["opening"][0, 1] == pytest.approx(1.0)  # half the opening is now 1.0 m
    assert loops["frame"][0, 1] == pytest.approx(1.15)  # the frame is still 0.15 m wide


def test_a_yawed_gate_is_drawn_in_its_own_rotated_plane_with_the_arrow_along_its_pass_direction() -> None:
    half = np.sqrt(0.5)
    gate = {"position": [0.0, 0.0, 2.0], "orientation": [half, 0.0, 0.0, half], "opening": 1.0, "frame_width": 0.15}
    loops = race_viz.gate_loops(gate, opening_scale=1.0)
    np.testing.assert_allclose(loops["direction"][1] - loops["direction"][0], [0.0, 0.8, 0.0], atol=1e-12)
    # The pass direction is the plane's normal: every point of the opening is level with the centre along it.
    normal = loops["direction"][1] - loops["direction"][0]
    for point in loops["opening"]:
        assert abs((point - np.array([0.0, 0.0, 2.0])) @ normal) < 1e-12


# --------------------------------------------------------------------------
# Recording a rollout
# --------------------------------------------------------------------------


def test_a_rollout_has_the_documented_shapes_and_starts_at_the_start_line(drone_cfg: dict, track_cfg: dict) -> None:
    rollout = race_viz.record_race_rollout(GateChaser(drone_cfg), drone_cfg, track_cfg, num_drones=3, seconds=4.0, start_noise=0.0)
    assert rollout.pos_w.shape == (200, 3, 3) and rollout.quat.shape == (200, 3, 4)
    assert rollout.speed.shape == rollout.target_gate.shape == rollout.gates_passed.shape == (200, 3)
    assert rollout.time_s[1] - rollout.time_s[0] == pytest.approx(0.02)
    gate0 = track_cfg["gates"][0]
    rot = ref_sim.quat_to_rotation_matrix(np.array(gate0["orientation"]))
    start = np.array(gate0["position"]) - 3.0 * rot[:, 0]
    np.testing.assert_allclose(rollout.pos_w[0], np.tile(start, (3, 1)), atol=1e-9)
    assert (rollout.speed[0] == 0.0).all()


def test_a_rollout_counts_gates_and_follows_the_target_gate(drone_cfg: dict, track_cfg: dict) -> None:
    rollout = race_viz.record_race_rollout(GateChaser(drone_cfg, speed=6.0), drone_cfg, track_cfg, num_drones=1, seconds=10.0)
    assert rollout.ended_at[0] == -1
    final = int(rollout.gates_passed[-1, 0])
    assert final >= 8  # more than a lap in 10 s at 6 m/s
    assert (np.diff(rollout.gates_passed[:, 0]) >= 0).all()  # never goes down
    # The target gate is the number of gates passed, modulo the track length.
    np.testing.assert_array_equal(rollout.target_gate[1:, 0], rollout.gates_passed[1:, 0] % 8)


def test_a_drone_that_crashes_is_frozen_where_it_ended_and_its_cause_is_recorded(drone_cfg: dict, track_cfg: dict) -> None:
    rollout = race_viz.record_race_rollout(CrashPolicy(), drone_cfg, track_cfg, num_drones=2, seconds=3.0, start_noise=0.0)
    assert (rollout.ended_at > 0).all() and (rollout.cause == 3).all()  # hit the ground
    last = rollout.pos_w[:, 0]
    after = last[rollout.ended_at[0]:]
    assert (after == after[0]).all()  # frozen
    assert last[rollout.ended_at[0] - 1, 2] < 0.1 + 0.2  # it ended near the ground, not at a restarted start


def test_rollouts_are_repeatable_for_the_same_seed(drone_cfg: dict, track_cfg: dict) -> None:
    kwargs = {"num_drones": 2, "seconds": 2.0, "seed": 4}
    a = race_viz.record_race_rollout(GateChaser(drone_cfg), drone_cfg, track_cfg, **kwargs)
    b = race_viz.record_race_rollout(GateChaser(drone_cfg), drone_cfg, track_cfg, **kwargs)
    np.testing.assert_array_equal(a.pos_w, b.pos_w)


# --------------------------------------------------------------------------
# The Rerun recording and the live view
# --------------------------------------------------------------------------


def test_the_rerun_recording_is_a_valid_file_with_the_track_the_drones_and_the_plots(
    drone_cfg: dict, track_cfg: dict, tmp_path: Path
) -> None:
    rollout = race_viz.record_race_rollout(GateChaser(drone_cfg), drone_cfg, track_cfg, num_drones=2, seconds=1.0)
    path = tmp_path / "out" / "race.rrd"  # the folder does not exist yet: the viewer code must create it
    race_viz.log_to_rerun(rollout, track_cfg, ARM, path)
    listing = rrd_listing(path)
    for k in range(8):
        assert f"/world/gates/gate_{k}/frame" in listing and f"/world/gates/gate_{k}/opening" in listing
    for i in (1, 2):
        for part in ("arms", "rotors", "nose", "trail", "target_gate"):
            assert f"/world/drone_{i}/{part}" in listing
        assert f"/speed/drone_{i}" in listing and f"/gates_passed/drone_{i}" in listing


def test_the_live_view_draws_a_rollout_and_then_waits_for_its_interval(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    policy = GateChaser(drone_cfg)
    path = tmp_path / "live.rrd"
    view = race_viz.LiveView(drone_cfg, track_cfg, sink=path, every_seconds=3600.0, num_drones=2, seconds=1.0)
    metrics = {"global_step": 1000, "ep_return_mean": 12.0}
    view(1, metrics, policy)
    view(2, metrics, policy)  # too soon: the interval is an hour
    assert view.draws == 1
    view.close()
    listing = rrd_listing(path)
    assert "/world/drone_1/arms" in listing and "/world/drone_2/arms" in listing and "/training/update" in listing


def test_the_live_view_draws_again_once_the_interval_has_passed_and_continues_the_timeline(
    drone_cfg: dict, track_cfg: dict, tmp_path: Path
) -> None:
    view = race_viz.LiveView(drone_cfg, track_cfg, sink=tmp_path / "live.rrd", every_seconds=0.0, num_drones=1, seconds=0.5)
    metrics = {"global_step": 1, "ep_return_mean": 0.0}
    view(1, metrics, GateChaser(drone_cfg))
    after_first = view._frames_logged
    view(2, metrics, GateChaser(drone_cfg))
    assert view.draws == 2 and after_first == 25 and view._frames_logged == 50  # 0.5 s at 50 Hz, twice, one timeline
    view.close()


def test_the_live_view_flies_one_to_four_drones_never_the_training_environments(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    for bad in (0, 5, 2048):
        with pytest.raises(ValueError, match="1 to 4"):
            race_viz.LiveView(drone_cfg, track_cfg, sink=tmp_path / "x.rrd", num_drones=bad)


# --------------------------------------------------------------------------
# The picture
# --------------------------------------------------------------------------


def test_the_top_down_picture_is_written(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    rollout = race_viz.record_race_rollout(GateChaser(drone_cfg), drone_cfg, track_cfg, num_drones=2, seconds=3.0)
    path = tmp_path / "pictures" / "top.png"
    race_viz.render_top_down(rollout, track_cfg, path)
    assert path.is_file() and path.stat().st_size > 5_000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
