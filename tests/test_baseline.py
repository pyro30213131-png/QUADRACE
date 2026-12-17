"""The waypoint baseline (`quadrace.baseline`) and the evaluation's breakdown by motor strength (milestone 7 follow-up).

The baseline is the hand-written controller the race tests have always used (`helpers.GateChaser` is the same
class). The quartile breakdown is checked against the simulator's own report of which physics each drone drew.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from helpers import CrashPolicy
from quadrace import baseline
from quadrace.baseline import WaypointBaseline
from quadrace.evaluate import evaluate_race, format_thrust_quartiles, thrust_quartiles, with_overrides
from quadrace.vec_env import QuadVecEnv

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def drone_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "drone_swift.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / "track_split_s.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the quartile grouping


def test_the_four_groups_are_the_four_equal_quarters_of_the_drawn_range_weakest_first() -> None:
    factors = np.array([0.90, 0.9499, 0.95, 0.9999, 1.0, 1.0499, 1.05, 1.0999])
    done = np.array([True, False, True, True, False, False, True, True])
    rows = thrust_quartiles(factors, 0.10, done, done, "start_line")
    assert [round(r["thrust_factor_low"], 6) for r in rows] == [0.90, 0.95, 1.00, 1.05]
    assert [round(r["thrust_factor_high"], 6) for r in rows] == [0.95, 1.00, 1.05, 1.10]
    assert [r["episodes"] for r in rows] == [2, 2, 2, 2]
    assert [r["laps"] for r in rows] == [1, 2, 0, 2]


def test_values_at_or_beyond_the_ends_of_the_range_fall_in_the_first_and_last_group() -> None:
    rows = thrust_quartiles(np.array([0.5, 1.5]), 0.10, np.array([True, True]), np.array([True, True]), "start_line")
    assert [r["episodes"] for r in rows] == [1, 0, 0, 1]
    assert rows[1]["lap_completion_rate"] is None  # an empty group has no rate


def test_without_randomized_thrust_there_are_no_groups() -> None:
    assert thrust_quartiles(np.ones(3), 0.0, np.zeros(3, bool), np.zeros(3, bool), "start_line") is None
    assert format_thrust_quartiles({"by_max_thrust_quartile": None}) == []


def test_random_start_groups_report_three_gates_not_laps() -> None:
    rows = thrust_quartiles(np.array([0.92, 1.08]), 0.10, np.array([False, False]), np.array([True, False]), "random_gate")
    assert rows[0]["laps"] is None and rows[0]["lap_completion_rate"] is None
    assert rows[0]["three_gates_rate"] == 1.0 and rows[3]["three_gates_rate"] == 0.0


def test_the_table_prints_four_lines_weakest_first(drone_cfg, track_cfg) -> None:
    cfg = with_overrides(track_cfg, ["randomization.scale=1.0"])
    lines = format_thrust_quartiles(evaluate_race(CrashPolicy(), drone_cfg, cfg, episodes=8, seed=3))
    assert len(lines) == 5 and "quarter 1 (0.900 to 0.950)" in lines[1] and "quarter 4 (1.050 to 1.100)" in lines[4]


# ---------------------------------------------------------------- the evaluation uses the drawn physics


def test_the_groups_hold_the_episodes_whose_motors_the_simulator_says_it_drew(drone_cfg, track_cfg) -> None:
    cfg = with_overrides(track_cfg, ["randomization.scale=1.0"])
    result = evaluate_race(CrashPolicy(), drone_cfg, cfg, episodes=200, seed=7)
    check = copy.deepcopy(cfg)
    check["reset"].update({"start": "start_line", "start_line_noise": 0.1, "start_line_fraction": 0.0})
    env = QuadVecEnv(200, drone_cfg, check, seed=7)
    env.reset(seed=7)
    drawn = env.sim.episode_physics()[0][:, 2]
    expected = np.histogram(drawn, bins=[0.90, 0.95, 1.00, 1.05, 1.10 + 1e-9])[0]
    assert [r["episodes"] for r in result["by_max_thrust_quartile"]] == expected.tolist()
    assert sum(r["episodes"] for r in result["by_max_thrust_quartile"]) == 200


def test_the_groups_widen_with_the_scale_and_vanish_when_randomization_is_off(drone_cfg, track_cfg) -> None:
    wide = evaluate_race(CrashPolicy(), drone_cfg, with_overrides(track_cfg, ["randomization.scale=1.5"]), episodes=8, seed=3)
    assert wide["by_max_thrust_quartile"][0]["thrust_factor_low"] == pytest.approx(0.85)
    assert wide["by_max_thrust_quartile"][3]["thrust_factor_high"] == pytest.approx(1.15)
    off = evaluate_race(CrashPolicy(), drone_cfg, track_cfg, episodes=8, seed=3)
    assert off["by_max_thrust_quartile"] is None


def test_the_laps_of_the_groups_add_up_to_the_laps_of_the_evaluation(drone_cfg, track_cfg) -> None:
    cfg = with_overrides(track_cfg, ["randomization.scale=1.0"])
    result = evaluate_race(WaypointBaseline(drone_cfg, speed=4.0), drone_cfg, cfg, episodes=48, seed=5)
    laps = sum(r["laps"] for r in result["by_max_thrust_quartile"])
    assert laps == round(result["lap_completion_rate"] * 48)
    assert laps > 0, "a 4 m/s baseline should complete some laps even with randomized physics"


# ---------------------------------------------------------------- the baseline itself


def test_the_baseline_flies_the_nominal_split_s_lap_at_its_fixed_speed(drone_cfg, track_cfg) -> None:
    result = evaluate_race(WaypointBaseline(drone_cfg, speed=4.0), drone_cfg, track_cfg, episodes=6, seed=3)
    assert result["lap_completion_rate"] == 1.0
    assert 3.9 < result["peak_speed_m_per_s"]["mean"] < 5.5  # it flies near the speed it is told to fly


def test_the_baseline_only_reads_the_observation_so_it_cannot_know_the_drawn_drone(drone_cfg) -> None:
    # Same observation in, same action out, whatever physics the episode drew: the nominal action mapping.
    policy = WaypointBaseline(drone_cfg, speed=4.0)
    obs = np.zeros((2, 43), np.float32)
    obs[:, 3:12] = np.eye(3).ravel()
    obs[:, 15:39] = np.tile(np.array([2.0, 0.5, 0.5, 2.0, -0.5, 0.5, 2.0, -0.5, -0.5, 2.0, 0.5, -0.5] * 2), (2, 1))
    action = policy.act(obs)
    assert np.array_equal(action[0], action[1])
    assert np.all(np.abs(action) <= 1.0)


def test_the_baseline_command_line_prints_the_quartile_table(monkeypatch, capsys) -> None:
    argv = ["baseline", "--drone", str(REPO_ROOT / "configs" / "drone_swift.yaml"),
            "--task", str(REPO_ROOT / "configs" / "track_split_s.yaml"),
            "--speed", "4", "--episodes", "8", "--seed", "3", "--set", "randomization.scale=1.0"]
    monkeypatch.setattr(sys, "argv", argv)
    baseline.main()
    out = capsys.readouterr().out
    assert "waypoint baseline at 4 m/s" in out and "randomization scale 1" in out and "quarter 1" in out
