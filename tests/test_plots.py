"""The README figures (`quadrace.plots`): the data helpers are checked on small made-up inputs, and every figure is
drawn once from made-up measurements to prove that it draws and writes a PNG (what it looks like is checked by eye)."""

import json
from pathlib import Path

import pytest

from quadrace import plots

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def quartiles(laps: list[int], episodes: int = 100) -> list[dict]:
    lows = [0.90, 0.95, 1.00, 1.05]
    return [{"thrust_factor_low": lows[i], "thrust_factor_high": lows[i] + 0.05, "episodes": episodes, "laps": laps[i]} for i in range(4)]


def laps_dict(scale: float, rate: float, lap_s: float | None = 5.5, groups: list[int] | None = None) -> dict:
    return {"randomization_scale": scale, "lap_completion_rate": rate, "episodes": 400,
            "lap_time_s": None if lap_s is None else {"mean": lap_s, "best": lap_s - 0.3},
            "by_max_thrust_quartile": quartiles(groups) if groups else None}


def fake_results() -> dict:
    """3 policy groups x 4 physics widths x 3 seeds, and the baseline at 4, 6, 8 and 10 m/s on both tracks."""
    scales = (0.0, 1.0, 1.5, 2.0)
    policies = []
    for group, base in (("split_s", 0.9), ("split_s_wide", 0.95)):
        for scale in scales:
            for seed in (1, 2, 3):
                rate = max(0.0, base - 0.2 * scale + 0.01 * seed)
                policies.append({"group": group, "condition": f"c{scale}", "seed": seed,
                                 "laps": laps_dict(scale, rate, groups=[50, 80, 90, 95] if scale else None)})
    for seed in (1, 2, 3):
        policies.append({"group": "figure8", "condition": "nominal physics", "seed": seed, "laps": laps_dict(0.0, 1.0, 3.4)})
    for seed in (1, 2, 3):  # a second Split-S row with the name the lap-time figure looks for
        policies.append({"group": "split_s", "condition": "nominal physics", "seed": seed, "laps": laps_dict(0.0, 1.0, 5.6)})
    baselines = []
    for group in ("figure8", "split_s"):
        for speed, rate, lap in ((4.0, 1.0, 20.0), (6.0, 1.0, 14.0), (8.0, 0.97, 11.0), (10.0, 0.0, None)):
            for scale in scales:
                baselines.append({"group": group, "condition": "nominal physics" if scale == 0.0 else f"c{scale}", "speed": speed,
                                  "laps": laps_dict(scale, rate if scale == 0.0 else rate * 0.9, lap, groups=[70, 90, 95, 99] if scale else None)})
    return {"policies": policies, "baselines": baselines}


# ---------------------------------------------------------------- data helpers


def test_seed_rates_come_back_in_seed_order() -> None:
    results = fake_results()
    rates = plots.seed_rates(results, "split_s", 1.0)
    assert rates == pytest.approx([0.9 - 0.2 + 0.01 * s for s in (1, 2, 3)])


def test_seed_rates_refuses_a_group_without_all_three_seeds() -> None:
    results = fake_results()
    results["policies"] = [p for p in results["policies"] if p["seed"] != 2]
    with pytest.raises(KeyError, match="3 seeds"):
        plots.seed_rates(results, "split_s", 1.0)


def test_a_baseline_run_is_found_by_group_width_and_speed() -> None:
    assert plots.baseline_row(fake_results(), "split_s", 1.5, 6.0)["randomization_scale"] == 1.5
    with pytest.raises(KeyError):
        plots.baseline_row(fake_results(), "split_s", 1.5, 5.0)


def test_the_motor_strength_groups_of_the_seeds_are_added_up() -> None:
    a, b = laps_dict(1.0, 0.5, groups=[10, 20, 30, 40]), laps_dict(1.0, 0.5, groups=[1, 2, 3, 4])
    pooled = plots.pooled_quartiles([a, b, laps_dict(0.0, 1.0)])  # the third has no groups and is skipped
    assert [q["laps"] for q in pooled] == [11, 22, 33, 44]
    assert [q["episodes"] for q in pooled] == [200] * 4
    assert pooled[0]["low"] == 0.90 and pooled[3]["high"] == pytest.approx(1.10)
    assert plots.pooled_quartiles([]) == []


def write_run(folder: Path, final_step: int, evals: list[tuple[int, float, float]]) -> None:
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"global_step": final_step}), encoding="utf-8")
    lines = [json.dumps({"global_step": s, "lap_rate": lap, "random_start_3_gates_rate": rnd}) for s, lap, rnd in evals]
    lines.append(json.dumps({"update": 99, "global_step": final_step, "stop": "goal_met", "best": {}, "random_start": {}, "detail": {}}))
    (folder / "evals.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_training_curve_adds_each_runs_steps_to_the_runs_before_it(tmp_path) -> None:
    write_run(tmp_path / "first", 10_000_000, [(5_000_000, 0.1, 0.2), (10_000_000, 0.5, 0.6)])
    write_run(tmp_path / "second", 4_000_000, [(2_000_000, 0.7, 0.8)])
    curve = plots.stitch_training_curve([tmp_path / "first", tmp_path / "second"])
    assert curve["steps_m"] == pytest.approx([5.0, 10.0, 12.0])
    assert curve["lap_rate"] == [0.1, 0.5, 0.7] and curve["random_start_rate"] == [0.2, 0.6, 0.8]  # the "stop" lines are skipped
    assert curve["boundaries_m"] == pytest.approx([10.0])  # the second run begins where the first ended


def write_criterion(root: Path, group: str, kind: str, size: int, nanoseconds: float, elements: int) -> None:
    folder = root / group / kind / str(size) / "new"
    folder.mkdir(parents=True)
    (folder / "estimates.json").write_text(json.dumps({"mean": {"point_estimate": nanoseconds}}), encoding="utf-8")
    (folder / "benchmark.json").write_text(json.dumps({"throughput": {"Elements": elements}}), encoding="utf-8")


def test_throughput_is_elements_per_iteration_over_the_mean_time(tmp_path) -> None:
    write_criterion(tmp_path, "batch_step", "sequential", 16384, 20_000_000.0, 16384)  # 20 ms for 16,384 steps
    write_criterion(tmp_path, "batch_step", "16_threads", 16384, 4_000_000.0, 16384)
    write_criterion(tmp_path, "batch_step", "16_threads", 1024, 1.0, 1024)  # a smaller batch: ignored
    write_criterion(tmp_path, "race_task_step", "1_threads", 2048, 4_000_000.0, 2048)
    bench = plots.read_criterion(tmp_path)
    assert bench["batch_step"] == {1: pytest.approx(16384 / 0.02), 16: pytest.approx(16384 / 0.004)}
    assert bench["race_task_step"] == {1: pytest.approx(2048 / 0.004)}


def test_the_benchmark_headline_is_the_median_of_the_runs_for_each_thread_count() -> None:
    runs = [{"g": {1: 1.0, 2: 10.0}}, {"g": {1: 3.0, 2: 20.0}}, {"g": {1: 2.0, 2: 90.0}}]
    assert plots.median_throughput(runs) == {"g": {1: 2.0, 2: 20.0}}
    assert plots.median_throughput([{"a": {1: 5.0}}, {"b": {1: 7.0}}]) == {"a": {1: 5.0}, "b": {1: 7.0}}  # groups missing from a run are fine


def test_a_saved_benchmark_file_gives_the_medians_with_integer_thread_counts(tmp_path) -> None:
    path = tmp_path / "bench.json"
    path.write_text(json.dumps({"runs": [], "median": {"batch_step": {"1": 6.0e5, "16": 4.8e6}}}), encoding="utf-8")
    assert plots.load_benchmark(path) == {"batch_step": {1: 6.0e5, 16: 4.8e6}}


def test_no_criterion_folder_means_no_benchmark_data(tmp_path) -> None:
    assert plots.read_criterion(tmp_path / "nothing") == {}


# ---------------------------------------------------------------- drawing


def assert_png(path: Path) -> None:
    assert path.is_file() and path.read_bytes()[:8] == PNG_SIGNATURE and path.stat().st_size > 3000


def test_the_laps_figure_is_drawn(tmp_path) -> None:
    assert_png(plots.plot_laps(fake_results(), tmp_path / "laps.png"))


def test_the_lap_time_figure_is_drawn_with_the_reliable_baseline_speeds_only(tmp_path) -> None:
    assert_png(plots.plot_lap_time(fake_results(), [4.0, 6.0, 8.0, 10.0], tmp_path / "time.png"))


def test_the_weak_motor_figure_is_drawn(tmp_path) -> None:
    assert_png(plots.plot_weak_motors(fake_results(), tmp_path / "weak.png"))


def test_the_training_figure_is_drawn(tmp_path) -> None:
    for seed in (1, 2, 3):
        for name, final in (("m6_s{s}_B", 10_000_000), ("m7_s{s}_B", 20_000_000), ("m7w_s{s}", 30_000_000)):
            write_run(tmp_path / "runs" / name.format(s=seed), final, [(final // 2, 0.5, 0.6), (final, 0.9, 0.9)])
    assert_png(plots.plot_training(tmp_path / "runs", tmp_path / "training.png"))


def test_the_benchmark_figure_is_drawn(tmp_path) -> None:
    bench = {"batch_step": {1: 8.5e5, 2: 1.5e6, 16: 4.8e6}, "race_task_step": {1: 6.3e5, 16: 3.6e6}}
    assert_png(plots.plot_benchmark(bench, tmp_path / "bench.png"))
