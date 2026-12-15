"""Milestone 4: the Python side of the racing task: the training monitor (`quadrace.monitor`), the two
hooks of `ppo.train`, and the race evaluation (`quadrace.evaluate.evaluate_race`).

As for hover, the evaluation is tested with hand-written policies whose result is known in advance:
a controller that really flies gate to gate, one that hovers in place, and one that crashes at once.
That checks the scoring rule itself, independently of any learning.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from helpers import CrashPolicy, GateChaser
from quadrace import ppo
from quadrace.evaluate import RACE_GATES_IN_A_ROW, RACE_PASS_RATE, evaluate_race
from quadrace.monitor import RaceMonitor
from quadrace.train import main as train_main
from quadrace.vec_env import QuadVecEnv

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def drone_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "drone.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "track_fig8.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


class HoverInPlace:
    """Holds hover thrust with level attitude: it never leaves the start line."""

    def __init__(self, drone_cfg: dict) -> None:
        thrust = drone_cfg["body"]["mass"] * drone_cfg["world"]["gravity"]
        self.a0 = 2.0 * thrust / (4.0 * drone_cfg["motors"]["thrust_max"]) - 1.0

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        action = np.zeros((len(obs), 4), np.float32)
        action[:, 0] = self.a0
        return action


# --------------------------------------------------------------------------
# The race evaluation
# --------------------------------------------------------------------------


def test_the_exit_test_is_three_gates_in_a_row_in_90_percent() -> None:
    assert RACE_GATES_IN_A_ROW == 3 and RACE_PASS_RATE == 0.90


def test_a_classical_gate_chaser_flies_laps_so_the_evaluation_can_be_passed(drone_cfg: dict, track_cfg: dict) -> None:
    result = evaluate_race(GateChaser(drone_cfg, speed=4.0), drone_cfg, track_cfg, episodes=12, seed=3)
    assert result["three_gates_rate"] == 1.0 and result["meets_exit_test"]
    assert result["lap_completion_rate"] == 1.0
    # 30 s at 4 m/s: a lap of about 51 m takes about 12.7 s, so two laps fit and a third does not.
    assert 12.0 < result["lap_time_s"]["best"] < 14.0
    assert 17 <= result["gates_passed"]["min"] <= 21
    assert result["ended_by"] == {"time_limit": 12} and result["crashes_by_gate"] == {}
    assert 3.9 < result["peak_speed_m_per_s"]["mean"] < 4.5


def test_a_drone_that_hovers_at_the_start_line_passes_no_gates_and_times_out_after_six_seconds(
    drone_cfg: dict, track_cfg: dict
) -> None:
    result = evaluate_race(HoverInPlace(drone_cfg), drone_cfg, track_cfg, episodes=6, seed=3)
    assert result["three_gates_rate"] == 0.0 and not result["meets_exit_test"]
    assert result["gates_passed"]["max"] == 0
    assert result["ended_by"] == {"no_gate_timeout": 6}
    assert result["lap_completion_rate"] == 0.0 and result["lap_time_s"] is None


def test_a_policy_that_crashes_ends_every_episode_on_the_ground_at_gate_zero(drone_cfg: dict, track_cfg: dict) -> None:
    result = evaluate_race(CrashPolicy(), drone_cfg, track_cfg, episodes=10, seed=3)
    assert result["three_gates_rate"] == 0.0
    assert result["ended_by"] == {"altitude": 10}
    assert result["crashes_by_gate"] == {0: 10}  # the target when it hit the ground was gate 0


def test_the_evaluation_is_repeatable_for_the_same_seed_and_differs_for_another(drone_cfg: dict, track_cfg: dict) -> None:
    policy = GateChaser(drone_cfg, speed=6.0)
    first = evaluate_race(policy, drone_cfg, track_cfg, episodes=8, seed=5)
    again = evaluate_race(policy, drone_cfg, track_cfg, episodes=8, seed=5)
    other = evaluate_race(policy, drone_cfg, track_cfg, episodes=8, seed=6)
    assert first == again
    assert first["peak_speed_m_per_s"] != other["peak_speed_m_per_s"]  # the start noise differs


def test_without_start_noise_every_episode_is_identical(drone_cfg: dict, track_cfg: dict) -> None:
    # The handoff's exact start line is the same every time, so a deterministic policy gives 8 copies of
    # one episode. That is why the evaluation moves the start by 0.1 m by default.
    result = evaluate_race(GateChaser(drone_cfg), drone_cfg, track_cfg, episodes=8, seed=1, start_noise=0.0)
    assert result["gates_passed"]["min"] == result["gates_passed"]["max"]
    assert result["peak_speed_m_per_s"]["mean"] == result["peak_speed_m_per_s"]["max"]


def test_evaluation_from_the_training_starts_has_no_lap_statistics(drone_cfg: dict, track_cfg: dict) -> None:
    result = evaluate_race(GateChaser(drone_cfg), drone_cfg, track_cfg, episodes=10, seed=2, start="random_gate")
    assert result["start"] == "random_gate" and result["start_noise_m"] is None
    assert result["lap_completion_rate"] is None and result["lap_time_s"] is None
    assert result["three_gates_rate"] > 0.8  # a slow chaser from the random starts: mostly fine, not always (8 m/s starts)


def test_random_start_evaluation_ignores_the_training_mix_of_at_rest_starts(drone_cfg: dict, track_cfg: dict) -> None:
    # Training may mix at-rest starts into its random starts (reset.start_line_fraction); the evaluation's
    # random starts must stay the handoff's plain ones, or the number would not be comparable between runs.
    chaser = GateChaser(drone_cfg, speed=4.0)
    plain = evaluate_race(chaser, drone_cfg, track_cfg, episodes=12, seed=4, start="random_gate")
    all_mixed = {**track_cfg, "reset": {**track_cfg["reset"], "start_line_fraction": 1.0}}
    mixed = evaluate_race(chaser, drone_cfg, all_mixed, episodes=12, seed=4, start="random_gate")
    assert mixed == plain
    # ... and the training task itself does use the mix (so the two configs really differ).
    env_plain = QuadVecEnv(12, drone_cfg, track_cfg, seed=4)
    env_mixed = QuadVecEnv(12, drone_cfg, all_mixed, seed=4)
    assert not np.allclose(env_plain.reset(seed=4), env_mixed.reset(seed=4))


def test_the_evaluation_rejects_an_unknown_start(drone_cfg: dict, track_cfg: dict) -> None:
    with pytest.raises(ValueError, match="start"):
        evaluate_race(CrashPolicy(), drone_cfg, track_cfg, episodes=2, start="anywhere")


def test_the_evaluation_uses_the_openings_of_the_config_it_is_given(drone_cfg: dict, track_cfg: dict) -> None:
    # A chaser that aims 0.6 m to the left of every gate's centre passes at 2.0x openings (the passable
    # zone is 0.85 m from the centre line) and hits the frame at 1.0x (0.35 m): the first gate.
    chaser = GateChaser(drone_cfg, aim_left=0.6)
    wide = evaluate_race(chaser, drone_cfg, track_cfg, episodes=8, seed=1)
    narrow = evaluate_race(chaser, drone_cfg, {**track_cfg, "opening_scale": 1.0}, episodes=8, seed=1)
    assert wide["opening_scale"] == 2.0 and wide["three_gates_rate"] == 1.0
    assert narrow["opening_scale"] == 1.0 and narrow["three_gates_rate"] == 0.0
    assert narrow["ended_by"] == {"frame_hit": 8} and narrow["crashes_by_gate"] == {0: 8}


# --------------------------------------------------------------------------
# The monitor
# --------------------------------------------------------------------------


class FakeSim:
    """What `RaceMonitor` reads from the simulator: its task, its gate count and the drone states."""

    task = "race"
    num_gates = 4

    def __init__(self, states: np.ndarray) -> None:
        self.states = states

    def get_state(self) -> np.ndarray:
        return self.states


class FakeEnv:
    def __init__(self, states: np.ndarray) -> None:
        self.num_envs = len(states)
        self.sim = FakeSim(states)


def step_info(n: int, passed=None, cause=None, gate=None) -> dict[str, np.ndarray]:
    return {
        "gates_passed": np.array(passed if passed is not None else [0] * n, dtype=np.uint8),
        "termination_cause": np.array(cause if cause is not None else [0] * n, dtype=np.uint8),
        "gate_index": np.array(gate if gate is not None else [0] * n, dtype=np.uint8),
        "reward_terms": np.zeros((n, 5), np.float32),
    }


def make_states(speeds: list[float], altitudes: list[float]) -> np.ndarray:
    states = np.zeros((len(speeds), 17))
    states[:, 7] = speeds
    states[:, 2] = altitudes
    return states


def test_the_monitor_counts_gates_per_episode_and_the_share_of_full_laps() -> None:
    monitor = RaceMonitor(FakeEnv(make_states([1, 2, 3], [2, 2, 2])))
    none = np.zeros(3, dtype=bool)
    # Env 0 passes 4 gates (a full lap for a 4-gate track) then its episode ends by the time limit;
    # env 1 passes 1 gate then crashes; env 2 is still flying.
    for _ in range(4):
        monitor.observe(step_info(3, passed=[1, 0, 0]), none)
    monitor.observe(step_info(3, passed=[0, 1, 0]), none)
    monitor.observe(step_info(3, cause=[6, 1, 0], gate=[2, 3, 0]), np.array([True, True, False]))
    scalars, _ = monitor.finish_update()
    assert scalars["race/gates_per_episode"] == pytest.approx((4 + 1) / 2)
    assert scalars["race/full_lap_rate"] == pytest.approx(0.5)
    assert scalars["race/crashes_gate_3"] == pytest.approx(0.5)  # one of the two finished episodes crashed at gate 3
    assert scalars["race/crashes_gate_2"] == 0.0  # the time limit at gate 2 is not a crash


def test_the_monitor_counts_every_crash_cause_by_gate_but_not_cut_offs() -> None:
    monitor = RaceMonitor(FakeEnv(make_states([0] * 5, [2] * 5)))
    everyone = np.ones(5, dtype=bool)
    monitor.observe(step_info(5, cause=[1, 2, 3, 4, 5], gate=[0, 1, 2, 3, 0]), everyone)
    scalars, _ = monitor.finish_update()
    assert [scalars[f"race/crashes_gate_{g}"] for g in range(4)] == pytest.approx([0.2, 0.2, 0.2, 0.2])


def test_an_episode_that_spans_two_updates_keeps_its_gate_count() -> None:
    monitor = RaceMonitor(FakeEnv(make_states([0], [2])))
    monitor.observe(step_info(1, passed=[2]), np.array([False]))
    monitor.finish_update()  # the first update ends mid-episode
    monitor.observe(step_info(1, passed=[1], cause=[6]), np.array([True]))
    scalars, _ = monitor.finish_update()
    assert scalars["race/gates_per_episode"] == 3.0


def test_the_monitor_starts_a_fresh_tally_after_each_update() -> None:
    monitor = RaceMonitor(FakeEnv(make_states([0], [2])))
    monitor.observe(step_info(1, passed=[1], cause=[1]), np.array([True]))
    first, _ = monitor.finish_update()
    second, _ = monitor.finish_update()
    assert "race/gates_per_episode" in first and "race/gates_per_episode" not in second  # nothing finished since


def test_the_monitor_reports_speed_and_altitude_of_the_drones() -> None:
    monitor = RaceMonitor(FakeEnv(make_states([3.0, 4.0, 10.0], [1.0, 2.0, 6.0])))
    scalars, histograms = monitor.finish_update()
    assert scalars["race/speed_mean"] == pytest.approx(17.0 / 3)
    assert scalars["race/speed_max"] == 10.0
    assert scalars["race/altitude_mean"] == pytest.approx(3.0)
    assert scalars["race/altitude_min"] == 1.0
    assert histograms["race/speed"].tolist() == [3.0, 4.0, 10.0]
    assert histograms["race/altitude"].tolist() == [1.0, 2.0, 6.0]


def test_the_monitor_refuses_a_hover_environment(drone_cfg: dict) -> None:
    with open(REPO_ROOT / "configs" / "task_hover.yaml", encoding="utf-8") as f:
        hover_cfg = yaml.safe_load(f)
    with pytest.raises(ValueError, match="race task"):
        RaceMonitor(QuadVecEnv(2, drone_cfg, hover_cfg))


def test_the_monitor_works_on_the_real_simulator(drone_cfg: dict, track_cfg: dict) -> None:
    env = QuadVecEnv(32, drone_cfg, track_cfg, seed=1)
    monitor = RaceMonitor(env)
    env.reset(seed=1)
    for _ in range(60):
        _, _, terminated, truncated, _ = env.step(np.random.default_rng(0).uniform(-1, 1, (32, 4)))
        monitor.observe(env.last_info, terminated | truncated)
    scalars, _ = monitor.finish_update()
    assert 0.0 <= scalars["race/full_lap_rate"] <= 1.0
    assert sum(scalars[f"race/crashes_gate_{g}"] for g in range(8)) <= 1.0 + 1e-9


# --------------------------------------------------------------------------
# The hooks of ppo.train and the training script on a race task
# --------------------------------------------------------------------------


class RecordingMonitor:
    def __init__(self) -> None:
        self.steps = 0
        self.updates = 0

    def observe(self, info: dict, done: np.ndarray) -> None:
        self.steps += 1

    def finish_update(self) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        self.updates += 1
        return {"extra/answer": 42.0}, {"extra/histogram": np.arange(5.0)}


def tiny_config(**kwargs) -> ppo.PPOConfig:
    settings = {
        "total_timesteps": 16 * 8 * 3, "rollout_len": 8, "num_minibatches": 2, "update_epochs": 1,
        "hidden_sizes": (8,), "seed": 1, "device": "cpu",
    }
    return ppo.PPOConfig(**{**settings, **kwargs})


def test_train_shows_every_step_to_the_monitor_and_logs_its_numbers(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    monitor = RecordingMonitor()
    result = ppo.train(env, tiny_config(), run_dir=tmp_path, monitor=monitor)
    assert monitor.steps == 8 * 3 and monitor.updates == 3
    assert all(m["extra/answer"] == 42.0 for m in result.history)
    lines = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert lines[-1]["extra/answer"] == 42.0


def test_train_calls_on_update_with_the_current_policy_after_every_update(drone_cfg: dict, track_cfg: dict) -> None:
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    seen: list[tuple[int, float]] = []

    def on_update(update: int, metrics: dict, policy: ppo.Policy) -> None:
        action = policy.act(np.zeros((1, env.obs_dim), np.float32))
        assert action.shape == (1, 4)
        seen.append((update, metrics["global_step"]))

    ppo.train(env, tiny_config(), on_update=on_update)
    assert seen == [(1, 128), (2, 256), (3, 384)]


def test_the_hooks_do_not_change_what_is_learned(drone_cfg: dict, track_cfg: dict) -> None:
    plain = ppo.train(QuadVecEnv(16, drone_cfg, track_cfg, seed=1), tiny_config())
    hooked = ppo.train(
        QuadVecEnv(16, drone_cfg, track_cfg, seed=1), tiny_config(),
        monitor=RaceMonitor(QuadVecEnv(16, drone_cfg, track_cfg, seed=1)), on_update=lambda *args: None,
    )
    # The monitor here watches a different (unused) environment, so it can only change the logs.
    for a, b in zip(plain.history, hooked.history, strict=True):
        assert a["policy_loss"] == b["policy_loss"] and a["value_loss"] == b["value_loss"]


def test_the_training_script_can_stream_a_live_view_to_a_file_and_refuses_it_for_hover(tmp_path: Path, monkeypatch) -> None:
    live = tmp_path / "live.rrd"
    argv = [
        "train", "--task", str(REPO_ROOT / "configs" / "track_fig8.yaml"), "--run-name", "live",
        "--runs-dir", str(tmp_path), "--num-envs", "16", "--total-timesteps", str(16 * 64 * 2), "--device", "cpu",
        "--live-view-file", str(live), "--live-view-every", "3600",
    ]
    monkeypatch.setattr("sys.argv", argv)
    train_main()
    assert live.is_file() and live.stat().st_size > 10_000  # one drawing, in the first update
    hover = [a if a != str(REPO_ROOT / "configs" / "track_fig8.yaml") else str(REPO_ROOT / "configs" / "task_hover.yaml") for a in argv]
    monkeypatch.setattr("sys.argv", hover)
    with pytest.raises(SystemExit, match="race task"):
        train_main()


def test_the_training_script_runs_on_the_race_task_and_saves_what_a_run_needs(tmp_path: Path, monkeypatch) -> None:
    argv = [
        "train", "--task", str(REPO_ROOT / "configs" / "track_fig8.yaml"), "--run-name", "tiny",
        "--runs-dir", str(tmp_path), "--num-envs", "16", "--total-timesteps", str(16 * 64 * 2), "--device", "cpu",
    ]
    monkeypatch.setattr("sys.argv", argv)
    train_main()
    run = tmp_path / "tiny"
    for name in ("meta.json", "metrics.jsonl", "summary.json", "task.yaml", "drone.yaml"):
        assert (run / name).is_file(), name
    saved = yaml.safe_load((run / "task.yaml").read_text(encoding="utf-8"))
    assert saved == yaml.safe_load((REPO_ROOT / "configs" / "track_fig8.yaml").read_text(encoding="utf-8"))
    last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
    assert "reward_terms/gate_bonus" in last and "race/speed_mean" in last
    policy, _ = ppo.load_checkpoint(next(run.glob("checkpoint_*.pt")))
    assert policy.act(np.zeros((1, 43), np.float32)).shape == (1, 4)


def train_and_read_the_evaluate_hint(tmp_path: Path, monkeypatch, capsys, extra: list[str]) -> str:
    argv = [
        "train", "--task", str(REPO_ROOT / "configs" / "track_split_s.yaml"), "--run-name", "tiny",
        "--runs-dir", str(tmp_path), "--num-envs", "16", "--total-timesteps", str(16 * 64), "--device", "cpu", *extra,
    ]
    monkeypatch.setattr("sys.argv", argv)
    train_main()
    hints = [line for line in capsys.readouterr().out.splitlines() if line.startswith("evaluate it with:")]
    assert len(hints) == 1
    return hints[0]


def test_the_evaluate_hint_names_the_drone_when_it_is_not_the_default(tmp_path: Path, monkeypatch, capsys) -> None:
    # evaluate.py defaults to configs/drone.yaml; a Split-S policy scored on it would get the wrong drone.
    swift = REPO_ROOT / "configs" / "drone_swift.yaml"
    hint = train_and_read_the_evaluate_hint(tmp_path, monkeypatch, capsys, ["--drone", str(swift)])
    assert f"--drone {swift}" in hint


def test_the_evaluate_hint_leaves_out_the_drone_when_it_is_the_default(tmp_path: Path, monkeypatch, capsys) -> None:
    hint = train_and_read_the_evaluate_hint(tmp_path, monkeypatch, capsys, [])
    assert "--drone" not in hint
