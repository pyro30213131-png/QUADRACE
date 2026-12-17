"""The results script (`quadrace.results`): which policies and tests it runs, and how it builds the README tables.

The trained checkpoints are not in git, so the runs here use the hand-written waypoint baseline as the "policy"
(it has the same `act` method) on a handful of episodes. What is checked is the plumbing: the right track,
opening, physics width and seed for each row, and that the tables and ratios are computed from the measurements.
"""

import copy
from pathlib import Path

import pytest
import yaml

from quadrace import results
from quadrace.baseline import WaypointBaseline

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def spec() -> dict:
    return results.read_spec()


def load(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the spec


def test_every_group_in_the_spec_has_the_training_seeds_1_2_and_3(spec) -> None:
    assert [g["name"] for g in spec["groups"]] == ["figure8", "split_s", "split_s_wide"]
    for group in spec["groups"]:
        assert sorted(group["checkpoints"]) == [1, 2, 3]


def test_the_spec_names_track_and_drone_files_that_exist(spec) -> None:
    for group in spec["groups"]:
        assert (REPO_ROOT / group["track"]).is_file() and (REPO_ROOT / group["drone"]).is_file()


def test_a_spec_with_the_wrong_seeds_is_refused(tmp_path) -> None:
    bad = {"groups": [{"name": "x", "checkpoints": {1: "a", 2: "b"}}]}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly the seeds"):
        results.read_spec(path)


def test_missing_files_are_listed_so_that_nothing_runs_on_a_half_present_spec(spec) -> None:
    broken = copy.deepcopy(spec)
    broken["groups"][0]["checkpoints"][1] = "runs/does_not_exist/checkpoint_000001.pt"
    assert "runs/does_not_exist/checkpoint_000001.pt" in results.missing_files(broken)


def test_the_headline_bars_are_the_handoffs(spec) -> None:
    bars = {(g["name"], c["name"]): c["target"] for g in spec["groups"] for c in g["conditions"]}
    assert bars[("figure8", "nominal physics")] == 0.95
    assert bars[("split_s", "nominal physics")] == 0.90
    assert bars[("split_s", "randomized physics")] == 0.85
    assert bars[("split_s", "held-out physics (1.5x the ranges)")] is None  # reported, no target


# ---------------------------------------------------------------- conditions


def test_the_figure_8_is_evaluated_at_the_real_gate_size_not_the_curriculum_start(spec) -> None:
    track = load("configs/track_fig8.yaml")
    assert track["opening_scale"] == 2.0  # the file's own default is the easy start of the curriculum
    cfg = results.condition_config(track, spec["groups"][0]["conditions"][0])
    assert cfg["opening_scale"] == 1.0


def test_a_condition_sets_the_width_of_the_randomized_physics(spec) -> None:
    track = load("configs/track_split_s.yaml")
    held_out = spec["groups"][1]["conditions"][2]
    assert results.condition_config(track, held_out)["randomization"]["scale"] == 1.5
    assert track["randomization"]["scale"] == 0.0  # the input is not changed


def test_only_a_width_above_zero_counts_as_randomized() -> None:
    assert not results.is_randomized({"name": "n"})
    assert not results.is_randomized({"name": "n", "randomization_scale": 0.0})
    assert results.is_randomized({"name": "r", "randomization_scale": 1.0})


def test_randomized_conditions_get_more_episodes_than_nominal_ones(spec) -> None:
    assert results.episodes_for(spec, {"randomization_scale": 1.0}) == 1000
    assert results.episodes_for(spec, {"randomization_scale": 0.0}) == 200


# ---------------------------------------------------------------- running a row


def tiny_spec(spec: dict) -> dict:
    small = copy.deepcopy(spec)
    small["episodes"] = {"nominal": 4, "randomized": 6, "random_starts": 6}
    small["baseline"]["speeds"] = [4.0]
    small["groups"] = [small["groups"][1]]  # the Split-S group, 4 conditions
    return small


def test_one_condition_reports_start_line_laps_and_random_start_gates(spec) -> None:
    small = tiny_spec(spec)
    drone, track = load("configs/drone_swift.yaml"), load("configs/track_split_s.yaml")
    row = results.evaluate_condition(WaypointBaseline(drone, speed=4.0), drone, track, small["groups"][0]["conditions"][0], small)
    assert row["laps"]["episodes"] == 4 and row["laps"]["start"] == "start_line" and row["laps"]["seed"] == spec["eval_seed"]
    assert row["laps"]["lap_completion_rate"] == 1.0  # the 4 m/s baseline flies the nominal Split-S
    assert row["random_starts"]["episodes"] == 6 and 0.0 <= row["random_starts"]["three_gates_rate"] <= 1.0


def test_run_all_flies_every_seed_and_condition_and_the_baseline(spec, monkeypatch) -> None:
    small = tiny_spec(spec)
    drone = load("configs/drone_swift.yaml")
    monkeypatch.setattr(results.ppo, "load_checkpoint", lambda path, device="cpu": (WaypointBaseline(drone, speed=4.0), {}))
    lines: list[str] = []
    out = results.run_all(small, log=lines.append)
    assert len(out["policies"]) == 4 * 3  # 4 conditions x 3 seeds
    assert {(p["condition"], p["seed"]) for p in out["policies"]} == {(c["name"], s) for c in small["groups"][0]["conditions"] for s in (1, 2, 3)}
    assert len(out["baselines"]) == 4  # 4 conditions x 1 speed
    assert out["policies"][0]["checkpoint"] == "runs/m7_s1_B/checkpoint_000400.pt"
    assert len(lines) == 12 + 4
    text = results.format_markdown(out, small)
    assert "Lap completion from the start line" in text and "Waypoint baseline at fixed speeds" in text


# ---------------------------------------------------------------- tables and ratios


def laps_result(rate: float, episodes: int = 200, lap_time: dict | None = None, peak: float = 20.0) -> dict:
    return {"episodes": episodes, "lap_completion_rate": rate, "lap_time_s": lap_time, "peak_speed_m_per_s": {"mean": peak, "max": peak},
            "ended_by": {"time_limit": episodes}, "crashes_by_gate": {}}   # the two fields every real evaluation returns


def synthetic(policy_lap_s: float, baseline: dict[float, tuple[float, float | None]]) -> dict:
    policies = [{"group": "g", "condition": "c", "seed": s, "checkpoint": "x",
                 "laps": laps_result(0.9, 1000, {"mean": policy_lap_s, "best": policy_lap_s - 0.3}),
                 "random_starts": {"episodes": 1000, "three_gates_rate": 0.95}} for s in (1, 2, 3)]
    baselines = [{"group": "g", "condition": "c", "speed": speed,
                  "laps": laps_result(rate, 200, None if lap is None else {"mean": lap, "best": lap})}
                 for speed, (rate, lap) in baseline.items()]
    return {"policies": policies, "baselines": baselines}


def test_the_ratio_is_the_baseline_lap_time_divided_by_the_policy_lap_time() -> None:
    out = synthetic(5.0, {4.0: (1.0, 20.0), 6.0: (1.0, 15.0)})
    assert results.faster_than_baseline(out, "g", "c", 4.0) == pytest.approx(4.0)
    assert results.faster_than_baseline(out, "g", "c", 6.0) == pytest.approx(3.0)
    assert results.faster_than_baseline(out, "g", "c", 5.0) is None  # no such speed was flown


def test_a_baseline_speed_with_no_completed_lap_has_no_ratio() -> None:
    out = synthetic(5.0, {8.0: (0.0, None)})
    assert results.faster_than_baseline(out, "g", "c", 8.0) is None


def test_the_fastest_reliable_speed_needs_95_percent_of_laps() -> None:
    out = synthetic(5.0, {4.0: (1.0, 20.0), 6.0: (0.96, 15.0), 7.0: (0.94, 13.0), 8.0: (0.2, 11.0)})
    assert results.reliable_speeds(out["baselines"], "g", "c") == [4.0, 6.0]


def test_a_missing_lap_time_in_any_seed_gives_no_mean() -> None:
    out = synthetic(5.0, {})
    out["policies"][1]["laps"]["lap_time_s"] = None
    assert results.mean_policy_lap_time(out, "g", "c") is None


def test_table_cells_show_the_rate_the_count_and_the_lap_time() -> None:
    assert results.lap_cell(laps_result(0.955, 1000)) == "95.5% (955/1000)"
    assert results.lap_time_cell(laps_result(1.0, 200, {"mean": 5.678, "best": 5.1})) == "5.68 (5.10)"
    assert results.lap_time_cell(laps_result(0.0, 200, None)) == "no lap"
    assert results.table(["a", "b"], [["1", "2"]]).splitlines() == ["| a | b |", "| --- | --- |", "| 1 | 2 |"]


def test_the_ratio_table_says_so_when_no_baseline_speed_is_reliable_and_when_one_is() -> None:
    small = {"baseline": {"speeds": [4.0, 8.0], "default_speed": 4.0},
             "groups": [{"name": "g", "title": "G", "baseline": True, "conditions": [{"name": "c", "target": None}, {"name": "d", "target": None}]}]}
    out = synthetic(5.0, {4.0: (0.5, 20.0), 8.0: (0.1, 11.0)})  # condition "c": no speed reaches 95%
    reliable = synthetic(5.0, {4.0: (1.0, 20.0), 8.0: (0.96, 10.0)})
    for entry in reliable["policies"] + reliable["baselines"]:
        entry["condition"] = "d"
    out["policies"] += reliable["policies"]
    out["baselines"] += reliable["baselines"]
    text = results.format_markdown(out, small)
    assert "| G | c | 4.0x (at 4 m/s) | no speed reaches 95% of laps |" in text
    assert "| G | d | 4.0x (at 4 m/s) | 2.0x (at 8 m/s) |" in text


def test_the_tables_can_be_rebuilt_from_a_saved_results_file_without_flying_anything(spec, tmp_path, monkeypatch, capsys) -> None:
    saved = tmp_path / "saved.json"
    saved.write_text(__import__("json").dumps(synthetic(5.0, {4.0: (1.0, 20.0)})), encoding="utf-8")
    small = {"baseline": {"speeds": [4.0], "default_speed": 4.0}, "eval_seed": 1, "episodes": {"nominal": 1, "randomized": 1, "random_starts": 1},
             "groups": [{"name": "g", "title": "G", "baseline": True, "checkpoints": {1: "a", 2: "b", 3: "c"}, "track": "t", "drone": "d",
                         "conditions": [{"name": "c", "target": 0.5}]}]}
    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(yaml.safe_dump(small), encoding="utf-8")
    markdown = tmp_path / "out.md"
    monkeypatch.setattr("sys.argv", ["results", "--spec", str(spec_file), "--from-json", str(saved), "--markdown", str(markdown)])
    results.main()  # would raise on the missing checkpoint files if it tried to fly
    assert "Lap completion from the start line" in markdown.read_text(encoding="utf-8")
    assert "| G | c | 90.0% (900/1000) |" in capsys.readouterr().out


def test_the_endings_are_added_up_over_the_seeds_and_gates_are_numbered_from_one() -> None:
    def entry(seed: int, ended_by: dict, crashes: dict) -> dict:
        return {"group": "g", "condition": "c", "seed": seed,
                "laps": {"episodes": 100, "ended_by": ended_by, "crashes_by_gate": crashes}}

    data = {"policies": [entry(1, {"frame_hit": 10, "altitude": 5, "time_limit": 85}, {"0": 3, "2": 12}),
                            entry(2, {"frame_hit": 20, "missed_gate": 1, "time_limit": 79}, {"2": 20, "6": 1}),
                            {"group": "other", "condition": "c", "seed": 1,
                             "laps": {"episodes": 100, "ended_by": {"frame_hit": 99}, "crashes_by_gate": {"4": 99}}}]}
    ends = results.pooled_endings(data, "g", "c")
    assert ends["episodes"] == 200
    assert ends["causes"] == {"frame_hit": 30, "altitude": 5, "missed_gate": 1, "out_of_bounds": 0}
    assert ends["crashed"] == 36
    assert ends["by_gate"] == {1: 3, 3: 32, 7: 1}   # gate 3 on screen is gate index 2 in the evaluation
    assert ends["worst_gate"] == 3
    row = results.endings_row(data, {"name": "g", "title": "G"}, {"name": "c"})
    assert row == ["G", "c", "200", "18.0%", "30", "5", "1", "0", "gate 3 (32 of 36)"]


def test_a_group_with_no_crashes_has_no_worst_gate() -> None:
    data = {"policies": [{"group": "g", "condition": "c", "seed": 1,
                             "laps": {"episodes": 200, "ended_by": {"time_limit": 200}, "crashes_by_gate": {}}}]}
    ends = results.pooled_endings(data, "g", "c")
    assert ends["crashed"] == 0 and ends["worst_gate"] is None
    assert results.endings_row(data, {"name": "g", "title": "G"}, {"name": "c"})[-1] == "none"
