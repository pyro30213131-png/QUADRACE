"""The progress video and lap video (`quadrace.replay_progress`): how a flight is scored, how the snapshots are chosen and
flown, and that the videos and files get written. The animations are drawn from short made-up flights (no checkpoints
needed) as GIFs, which need no ffmpeg."""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from quadrace import replay_progress as rp
from quadrace.race_viz import RaceRollout

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "track_split_s.yaml").read_text(encoding="utf-8"))


def fake_rollout(frames: int = 120, passed_at: dict[int, int] | None = None, ended_at: int = -1, cause: int = 0, target: int = 0) -> RaceRollout:
    """One drone flying along x at 4 m/s, 1.5 m up. `passed_at` maps a frame to the cumulative gates passed from then on."""
    t = np.arange(frames)
    pos = np.zeros((frames, 1, 3))
    pos[:, 0, 0] = -3.0 + 4.0 * t / 50.0
    pos[:, 0, 2] = 1.5
    passed = np.zeros((frames, 1), dtype=np.int64)
    for frame, count in sorted((passed_at or {}).items()):
        passed[frame:, 0] = count
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (frames, 1, 1))
    return RaceRollout(t / 50.0, pos, quat, np.full((frames, 1), 4.0), np.full((frames, 1), target), passed,
                       np.array([ended_at]), np.array([cause]))


# ---------------------------------------------------------------- scoring a flight


def test_a_lap_is_timed_from_the_first_gate_pass_to_the_pass_that_completes_it() -> None:
    rollout = fake_rollout(frames=200, passed_at={10: 1, 30: 3, 60: 8})  # 7 gates: pass number 8 is gate 1 again
    outcome = rp.flight_outcome(rollout, num_gates=7, policy_hz=50.0)
    assert outcome["lap_frame"] == 60 and outcome["lap_time_s"] == pytest.approx(1.0)  # (60 - 10) / 50
    assert outcome["gates_passed"] == 8 and outcome["ended_frame"] == -1 and outcome["cause"] == "none"


def test_a_flight_that_passes_only_seven_gates_has_not_completed_a_lap() -> None:
    outcome = rp.flight_outcome(fake_rollout(passed_at={10: 7}), num_gates=7, policy_hz=50.0)
    assert outcome["lap_time_s"] is None and outcome["lap_frame"] is None and outcome["gates_passed"] == 7


def test_a_crash_records_the_frame_the_cause_and_the_gate_numbered_from_one() -> None:
    outcome = rp.flight_outcome(fake_rollout(passed_at={10: 2}, ended_at=40, cause=1, target=2), num_gates=7, policy_hz=50.0)
    assert outcome["ended_frame"] == 40 and outcome["cause"] == "frame_hit" and outcome["end_gate"] == 3


def test_the_panel_text_shows_the_clock_then_the_lap_time_or_the_crash() -> None:
    lap = {"lap_frame": 100, "lap_time_s": 5.62, "ended_frame": -1, "cause": "none", "end_gate": None}
    assert rp.status_text(lap, 50, 50.0) == ("t = 1.0 s", rp.TEXT)
    assert rp.status_text(lap, 100, 50.0) == ("LAP COMPLETED: 5.62 s", rp.GOOD)
    crash = {"lap_frame": None, "lap_time_s": None, "ended_frame": 40, "cause": "frame_hit", "end_gate": 3}
    assert rp.status_text(crash, 39, 50.0)[1] == rp.TEXT
    assert rp.status_text(crash, 40, 50.0) == ("ENDED: frame hit at gate 3", rp.CRITICAL)


# ---------------------------------------------------------------- the snapshots


def test_the_untrained_network_is_the_same_for_the_same_seed_and_acts_near_zero() -> None:
    obs = np.random.default_rng(0).normal(size=(5, 43)).astype(np.float32)
    first, again = rp.untrained_policy(43, seed=3).act(obs), rp.untrained_policy(43, seed=3).act(obs)
    assert first.shape == (5, 4) and np.array_equal(first, again)
    assert np.abs(first).max() < 0.5  # the last layer starts tiny, so the action is about zero
    assert not np.array_equal(first, rp.untrained_policy(43, seed=4).act(obs))


def test_the_spec_has_eight_snapshots_from_untrained_to_the_final_policy_and_one_baseline() -> None:
    spec = rp.read_progress_spec()
    snapshots = spec["snapshots"]
    assert len(snapshots) == 8
    assert snapshots[0]["checkpoint"] is None and "baseline_speed" in snapshots[-1]
    assert [s for s in snapshots if "checkpoint" in s and s["checkpoint"]][-1]["checkpoint"].startswith("runs/m7w_s1/")


def test_a_snapshot_with_both_a_checkpoint_and_a_baseline_speed_is_refused(tmp_path) -> None:
    bad = {"progress": {"snapshots": [{"label": "x", "checkpoint": None, "baseline_speed": 4.0}]}}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        rp.read_progress_spec(path)


def test_the_snapshots_are_flown_from_the_exact_start_line_and_scored() -> None:
    spec = {"track": "configs/track_split_s.yaml", "drone": "configs/drone_swift.yaml", "seed": 7, "seconds": 3.0,
            "snapshots": [{"label": "untrained", "checkpoint": None}, {"label": "baseline", "baseline_speed": 4.0}]}
    snapshots = rp.record_snapshots(spec, log=lambda _: None)
    assert [s.label for s in snapshots] == ["untrained", "baseline"]
    assert all(s.rollout.pos_w.shape == (150, 1, 3) for s in snapshots)
    assert snapshots[1].outcome["gates_passed"] >= 1  # the 4 m/s baseline reaches gate 1, 3 m ahead of the start, within 3 s
    first = snapshots[1].rollout.pos_w[0, 0]
    again = rp.record_snapshots(spec, log=lambda _: None)[1].rollout.pos_w[0, 0]
    assert np.array_equal(first, again)  # no start noise: the same start every time


def test_the_lap_video_shows_the_last_trained_policy_not_the_baseline_that_comes_after_it() -> None:
    spec = {"snapshots": [{"label": "a", "checkpoint": None}, {"label": "b", "checkpoint": "x.pt"},
                          {"label": "c", "checkpoint": "y.pt"}, {"label": "d", "baseline_speed": 8.0}]}
    snaps = [rp.Snapshot(name, fake_rollout(), {}) for name in "abcd"]
    assert rp.final_policy_snapshot(spec, snaps).label == "c"
    with pytest.raises(ValueError, match="no trained checkpoint"):
        rp.final_policy_snapshot({"snapshots": [{"label": "a", "checkpoint": None}]}, snaps[:1])


def test_the_flights_are_saved_and_can_be_read_back(tmp_path) -> None:
    snap = rp.Snapshot("one", fake_rollout(passed_at={10: 2}), {})
    rp.save_trajectories([snap], tmp_path / "out" / "t.npz")
    data = np.load(tmp_path / "out" / "t.npz")
    assert data["labels"].tolist() == ["one"] and data["pos_w_0"].shape == (120, 3) and data["gates_passed_0"][-1] == 2


def test_cutting_a_rollout_keeps_the_first_frames_and_the_ending() -> None:
    cut = rp.cut_rollout(fake_rollout(frames=120, ended_at=100, cause=3), 30)
    assert cut.pos_w.shape == (30, 1, 3) and cut.time_s[-1] == pytest.approx(29 / 50.0) and cut.ended_at[0] == 100


# ---------------------------------------------------------------- the video format


def test_without_ffmpeg_auto_gives_a_gif_and_mp4_is_an_error(monkeypatch) -> None:
    monkeypatch.setattr(rp, "ffmpeg_available", lambda ffmpeg=None: False)
    assert rp.choose_format("auto") == "gif" and rp.choose_format("gif") == "gif"
    with pytest.raises(RuntimeError, match="ffmpeg"):
        rp.choose_format("mp4")


def test_with_ffmpeg_auto_gives_mp4(monkeypatch) -> None:
    monkeypatch.setattr(rp, "ffmpeg_available", lambda ffmpeg=None: True)
    assert rp.choose_format("auto") == "mp4" and rp.choose_format("gif") == "gif"


def test_an_unknown_format_is_refused() -> None:
    with pytest.raises(ValueError, match="format"):
        rp.choose_format("avi")


# ---------------------------------------------------------------- the animations


def assert_gif(path: Path) -> None:
    assert path.suffix == ".gif" and path.is_file() and path.read_bytes()[:6] in (b"GIF89a", b"GIF87a") and path.stat().st_size > 2000


def test_the_progress_video_is_written_for_a_few_snapshots(track_cfg, tmp_path) -> None:
    lap = rp.flight_outcome(fake_rollout(frames=40, passed_at={5: 1, 30: 8}), 7, 50.0)
    snaps = [rp.Snapshot("a flight that completes a lap", fake_rollout(frames=40, passed_at={5: 1, 30: 8}), lap),
             rp.Snapshot("a crash", fake_rollout(frames=40, ended_at=20, cause=1), rp.flight_outcome(fake_rollout(frames=40, ended_at=20, cause=1), 7, 50.0)),
             rp.Snapshot("still flying", fake_rollout(frames=40), rp.flight_outcome(fake_rollout(frames=40), 7, 50.0))]
    path = rp.render_progress(snaps, copy.deepcopy(track_cfg), tmp_path / "progress", "gif", step=10, dpi=40)
    assert_gif(path)


def test_the_lap_video_is_written_and_stops_shortly_after_the_lap(track_cfg, tmp_path) -> None:
    rollout = fake_rollout(frames=300, passed_at={5: 1, 100: 8})
    snap = rp.Snapshot("final policy", rollout, rp.flight_outcome(rollout, 7, 50.0))
    path = rp.render_lap(snap, copy.deepcopy(track_cfg), tmp_path / "lap", "gif", step=10, dpi=40)
    assert_gif(path)
