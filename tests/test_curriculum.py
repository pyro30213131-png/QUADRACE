"""Milestone 5: the tools for training in stages: `with_opening_scale`, starting a run from a checkpoint
(`ppo.train(init_from=...)`), stopping a run from its `on_update` hook, and `StageEvaluator`, which
decides that a stage has reached its goal.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from helpers import CrashPolicy, GateChaser
from quadrace import curriculum, ppo
from quadrace.curriculum import StageEvaluator
from quadrace.evaluate import with_opening_scale, with_overrides
from quadrace.train import main as train_main
from quadrace.vec_env import QuadVecEnv

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACK = REPO_ROOT / "configs" / "track_fig8.yaml"


@pytest.fixture(scope="module")
def drone_cfg() -> dict:
    with open(REPO_ROOT / "configs" / "drone.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def track_cfg() -> dict:
    with open(TRACK, encoding="utf-8") as f:
        return yaml.safe_load(f)


def tiny_config(**kwargs) -> ppo.PPOConfig:
    settings = {
        "total_timesteps": 16 * 8 * 4, "rollout_len": 8, "num_minibatches": 2, "update_epochs": 1,
        "hidden_sizes": (8,), "seed": 1, "device": "cpu", "save_every_updates": 100,
    }
    return ppo.PPOConfig(**{**settings, **kwargs})


# --------------------------------------------------------------------------
# The opening scale
# --------------------------------------------------------------------------


def test_with_opening_scale_changes_only_the_opening_scale_and_leaves_the_original_alone(track_cfg: dict) -> None:
    original = copy.deepcopy(track_cfg)
    scaled = with_opening_scale(track_cfg, 1.5)
    assert scaled["opening_scale"] == 1.5
    assert track_cfg == original  # not changed in place
    scaled["opening_scale"] = original["opening_scale"]
    assert scaled == original  # nothing else differs: gates, frame widths, resets, rewards


def test_with_opening_scale_none_keeps_the_files_value_and_makes_a_copy(track_cfg: dict) -> None:
    same = with_opening_scale(track_cfg, None)
    assert same == track_cfg and same is not track_cfg
    same["gates"][0]["opening"] = 99.0
    assert track_cfg["gates"][0]["opening"] == 1.0  # a real deep copy


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_with_opening_scale_rejects_a_scale_that_is_not_a_positive_number(track_cfg: dict, bad: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        with_opening_scale(track_cfg, bad)


def test_with_overrides_replaces_values_by_path_and_keeps_their_types(track_cfg: dict) -> None:
    changed = with_overrides(track_cfg, ["reset.start_line_fraction=0.15", "reward.crash=7", "reset.start=start_line"])
    assert changed["reset"]["start_line_fraction"] == 0.15 and isinstance(changed["reset"]["start_line_fraction"], float)
    assert changed["reward"]["crash"] == 7 and isinstance(changed["reward"]["crash"], int)
    assert changed["reset"]["start"] == "start_line"
    assert track_cfg["reward"]["crash"] == 5.0 and track_cfg["reset"]["start"] == "random_gate"  # the original is untouched
    assert with_overrides(track_cfg, []) == track_cfg


@pytest.mark.parametrize(
    ("override", "match"),
    [("reset.start_line_fraction", "section.key=value"), ("resets.max_speed=3", "no 'resets'"),
     ("reset.max_spead=3", "no 'max_spead'"), ("opening_scale.x=1", "no 'x'")],
)
def test_with_overrides_refuses_a_typo_instead_of_ignoring_it(track_cfg: dict, override: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        with_overrides(track_cfg, [override])


def test_the_training_script_applies_and_records_overrides(tmp_path: Path, monkeypatch) -> None:
    folder = run_train(monkeypatch, tmp_path, "overridden", "--total-timesteps", str(16 * 64), "--set", "reset.max_speed=3.0",
                       "--set", "reward.gate=4.0")
    saved = yaml.safe_load((folder / "task.yaml").read_text())
    assert saved["reset"]["max_speed"] == 3.0 and saved["reward"]["gate"] == 4.0
    assert saved["reset"]["position_noise"] == 0.5  # what was not overridden is as in the file


# --------------------------------------------------------------------------
# Starting from a checkpoint
# --------------------------------------------------------------------------


def make_checkpoint(drone_cfg: dict, track_cfg: dict, folder: Path, **config) -> Path:
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    ppo.train(env, tiny_config(**config), run_dir=folder, init_from=None)
    return next(folder.glob("checkpoint_*.pt"))


def final_weights(drone_cfg: dict, track_cfg: dict, **kwargs) -> dict:
    """Train a tiny run with a learning rate of 0, so that nothing the optimizer does can change the
    weights, and return the network weights at the end of the first update."""
    seen: dict = {}

    def grab(update: int, metrics: dict, policy: ppo.Policy) -> bool:
        seen.setdefault("weights", {k: v.clone() for k, v in policy.agent.state_dict().items()})
        return True  # one update is enough

    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=2)
    ppo.train(env, tiny_config(learning_rate=0.0, anneal_lr=False), on_update=grab, **kwargs)
    return seen["weights"]


def test_a_run_started_from_a_checkpoint_begins_with_that_checkpoints_weights(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    checkpoint = make_checkpoint(drone_cfg, track_cfg, tmp_path)
    saved, _ = ppo.load_checkpoint(checkpoint)
    warm = final_weights(drone_cfg, track_cfg, init_from=checkpoint)
    for name, value in saved.agent.state_dict().items():
        assert torch.equal(warm[name], value), name
    cold = final_weights(drone_cfg, track_cfg)
    assert any(not torch.equal(cold[name], value) for name, value in saved.agent.state_dict().items())


def test_a_run_started_from_a_checkpoint_carries_over_the_observation_statistics(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    checkpoint = make_checkpoint(drone_cfg, track_cfg, tmp_path)
    saved, _ = ppo.load_checkpoint(checkpoint)
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=3)
    result = ppo.train(env, tiny_config(total_timesteps=16 * 8), init_from=checkpoint)
    carried = result.policy.obs_rms
    assert carried.count > saved.obs_rms.count  # it kept counting from the checkpoint's count, not from zero
    assert np.abs(carried.mean - saved.obs_rms.mean).max() < np.abs(saved.obs_rms.mean).max()  # and did not start over


def test_the_run_records_where_it_started_from(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    checkpoint = make_checkpoint(drone_cfg, track_cfg, tmp_path / "first")
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    ppo.train(env, tiny_config(), run_dir=tmp_path / "second", init_from=checkpoint)
    meta = json.loads((tmp_path / "second" / "meta.json").read_text())
    assert meta["init_from"]["path"] == str(checkpoint) and meta["init_from"]["update"] == 4
    fresh = json.loads((tmp_path / "first" / "meta.json").read_text())
    assert fresh["init_from"] is None


def test_a_checkpoint_with_a_different_network_cannot_be_started_from(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    checkpoint = make_checkpoint(drone_cfg, track_cfg, tmp_path, hidden_sizes=(16,))
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    with pytest.raises(ValueError, match="differs"):
        ppo.train(env, tiny_config(hidden_sizes=(8,)), init_from=checkpoint)


def test_a_checkpoint_from_a_run_with_the_other_observation_normalization_cannot_be_started_from(
    drone_cfg: dict, track_cfg: dict, tmp_path: Path
) -> None:
    checkpoint = make_checkpoint(drone_cfg, track_cfg, tmp_path, normalize_obs=False)
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    with pytest.raises(ValueError, match="normalizes"):
        ppo.train(env, tiny_config(normalize_obs=True), init_from=checkpoint)


def test_a_different_initial_log_std_does_not_block_a_warm_start(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    checkpoint = make_checkpoint(drone_cfg, track_cfg, tmp_path)
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    result = ppo.train(env, tiny_config(init_log_std=-1.5, total_timesteps=16 * 8), init_from=checkpoint)
    saved, _ = ppo.load_checkpoint(checkpoint)
    # The loaded log std wins over this run's starting value (-1.5).
    assert abs(float(result.policy.agent.log_std.mean()) - float(saved.agent.log_std.mean())) < 0.05


# --------------------------------------------------------------------------
# Stopping a run from its hook
# --------------------------------------------------------------------------


def test_a_hook_that_returns_true_stops_training_after_that_update_and_the_policy_is_saved(
    drone_cfg: dict, track_cfg: dict, tmp_path: Path
) -> None:
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    result = ppo.train(env, tiny_config(total_timesteps=16 * 8 * 10), run_dir=tmp_path, on_update=lambda update, m, p: update == 3)
    assert len(result.history) == 3
    assert (tmp_path / "checkpoint_000003.pt").is_file()  # saved although 3 is not a multiple of save_every_updates
    assert not (tmp_path / "checkpoint_000004.pt").exists()
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("answer", [None, False, 0])
def test_a_hook_that_returns_nothing_or_false_never_stops_training(drone_cfg: dict, track_cfg: dict, answer) -> None:
    env = QuadVecEnv(16, drone_cfg, track_cfg, seed=1)
    result = ppo.train(env, tiny_config(), on_update=lambda update, m, p: answer)
    assert len(result.history) == 4


# --------------------------------------------------------------------------
# The stage evaluator
# --------------------------------------------------------------------------


def metrics_at(step: int) -> dict:
    return {"global_step": step}


def test_the_stage_stops_once_the_goal_is_met_on_enough_evaluations_in_a_row(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    stage = StageEvaluator(drone_cfg, track_cfg, tmp_path, every_updates=1, episodes=6, goal=0.9, patience=2, verbose=False)
    chaser = GateChaser(drone_cfg, speed=6.0)  # flies laps at 2.0x
    assert stage(1, metrics_at(1000), chaser) is False  # first good evaluation: streak 1 of 2
    assert not stage.goal_met
    assert stage(2, metrics_at(2000), chaser) is True  # second in a row: the stage is done
    assert stage.goal_met
    stage.close()
    lines = [json.loads(line) for line in (tmp_path / "evals.jsonl").read_text().splitlines()]
    assert [line.get("update") for line in lines] == [1, 2, 2]
    assert lines[0]["lap_rate"] == 1.0 and lines[0]["global_step"] == 1000 and lines[0]["best_lap_s"] > 0
    assert lines[2]["stop"] == "goal_met" and lines[2]["random_start"]["start"] == "random_gate"  # robustness, checked once
    assert stage.stop_reason == "goal_met"
    assert stage.robustness["start"] == "random_gate"
    assert (tmp_path / "tb_eval").is_dir()


def test_the_stage_does_not_stop_for_a_policy_that_never_completes_a_lap(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    stage = StageEvaluator(drone_cfg, track_cfg, tmp_path, every_updates=1, episodes=6, goal=0.9, patience=2, verbose=False)
    for update in range(1, 5):
        assert stage(update, metrics_at(update), CrashPolicy()) is False
    assert not stage.goal_met and stage.robustness is None
    assert [record["lap_rate"] for record in stage.history] == [0.0] * 4
    stage.close()


def test_a_bad_evaluation_in_between_resets_the_streak(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    stage = StageEvaluator(drone_cfg, track_cfg, tmp_path, every_updates=1, episodes=6, goal=0.9, patience=2, verbose=False)
    chaser = GateChaser(drone_cfg, speed=6.0)
    assert stage(1, metrics_at(1), chaser) is False  # good
    assert stage(2, metrics_at(2), CrashPolicy()) is False  # bad: streak back to 0
    assert stage(3, metrics_at(3), chaser) is False  # good again, but only 1 in a row
    assert stage(4, metrics_at(4), chaser) is True
    stage.close()


def test_the_stage_only_evaluates_every_so_many_updates(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    stage = StageEvaluator(drone_cfg, track_cfg, tmp_path, every_updates=5, episodes=4, verbose=False)
    for update in range(1, 11):
        stage(update, metrics_at(update), CrashPolicy())
    assert [record["update"] for record in stage.history] == [5, 10]
    stage.close()


def test_the_stage_judges_at_the_openings_of_the_config_it_is_given(drone_cfg: dict, track_cfg: dict, tmp_path: Path) -> None:
    # A chaser that aims 0.6 m off-centre laps at 2.0x (passable to 0.85 m) and fails at 1.0x (0.35 m).
    chaser = GateChaser(drone_cfg, speed=6.0, aim_left=0.6)
    wide = StageEvaluator(drone_cfg, track_cfg, tmp_path / "wide", every_updates=1, episodes=4, verbose=False)
    narrow = StageEvaluator(drone_cfg, with_opening_scale(track_cfg, 1.0), tmp_path / "narrow", every_updates=1, episodes=4, verbose=False)
    wide(1, metrics_at(1), chaser)
    narrow(1, metrics_at(1), chaser)
    assert wide.history[0]["lap_rate"] == 1.0 and narrow.history[0]["lap_rate"] == 0.0
    assert narrow.history[0]["crashes_by_gate"] == {0: 4}
    wide.close()
    narrow.close()


@pytest.mark.parametrize("bad", [{"every_updates": 0}, {"episodes": 0}, {"patience": 0}, {"goal": 0.0}, {"goal": 1.5}])
def test_the_stage_evaluator_rejects_bad_settings(drone_cfg: dict, track_cfg: dict, tmp_path: Path, bad: dict) -> None:
    with pytest.raises(ValueError):
        StageEvaluator(drone_cfg, track_cfg, tmp_path, **bad)


# --------------------------------------------------------------------------
# The strict rule: random starts too, and noticing a stage that is stuck
# --------------------------------------------------------------------------


def scripted(monkeypatch, laps: list[float], randoms: list[float]) -> None:
    """Make the stage evaluator see these results, one per evaluation: the first start-line evaluation gets
    laps[0] and the first random-start evaluation randoms[0], and so on (the last value repeats)."""
    calls = {"start_line": 0, "random_gate": 0}

    def fake(policy, drone_cfg, track_cfg, episodes, seed, start, start_noise):
        values = laps if start == "start_line" else randoms
        value = values[min(calls[start], len(values) - 1)]
        calls[start] += 1
        result = fake_evaluation(start)
        result["lap_completion_rate"] = value if start == "start_line" else None
        result["three_gates_rate"] = value if start == "random_gate" else 1.0
        return result

    monkeypatch.setattr(curriculum, "evaluate_race", fake)


def run_stage(stage: StageEvaluator, evaluations: int, metrics: dict | None = None) -> list[bool]:
    """What the stage answers to each evaluation in turn, up to the first stop (real training stops there)."""
    answers = []
    for update in range(1, evaluations + 1):
        answers.append(stage(update, {"global_step": update * 1000, **(metrics or {})}, None))
        if answers[-1]:
            break
    return answers


def strict_stage(drone_cfg: dict, track_cfg: dict, tmp_path: Path, **kwargs) -> StageEvaluator:
    settings = {"every_updates": 1, "goal": 0.9, "random_goal": 0.9, "patience": 2, "verbose": False}
    return StageEvaluator(drone_cfg, track_cfg, tmp_path, **{**settings, **kwargs})


def test_with_a_random_goal_the_stage_needs_the_random_starts_too(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.5, 0.93, 0.95])  # laps are fine from the start; random starts catch up later
    stage = strict_stage(drone_cfg, track_cfg, tmp_path)
    assert run_stage(stage, 3) == [False, False, True]  # evaluation 2 is the first good one, evaluation 3 the second
    assert stage.goal_met and stage.stop_reason == "goal_met"
    assert stage.robustness["three_gates_rate"] == 0.95  # the last random-start evaluation, not an extra one
    stage.close()


def test_a_bad_random_start_result_resets_the_streak(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.95, 0.5, 0.95, 0.95])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path)
    assert run_stage(stage, 4) == [False, False, False, True]
    stage.close()


def test_good_random_starts_do_not_count_without_laps_from_the_start_line(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[0.5], randoms=[0.99])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path)
    assert run_stage(stage, 5) == [False] * 5 and stage.stop_reason is None
    stage.close()


def test_a_stage_that_stops_improving_is_stopped_as_stalled_and_remembers_its_best(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.5, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path, stall_evals=3)
    stops = run_stage(stage, 7)
    assert stops == [False] * 4 + [True]  # at evaluation 5 the last 3 (0.6) beat the earlier best (0.6) by nothing
    assert stage.stop_reason == "stalled"
    assert stage.best["update"] == 2 and stage.best["score"] == 0.6
    last = json.loads((tmp_path / "evals.jsonl").read_text().splitlines()[-1])
    assert last["stop"] == "stalled" and last["best"]["update"] == 2
    stage.close()


def test_slow_but_steady_progress_is_not_a_stall(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.40 + 0.02 * i for i in range(12)])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path, stall_evals=3, random_goal=0.99)
    assert run_stage(stage, 12) == [False] * 12 and stage.stop_reason is None  # +2 points per evaluation: 6 per window of 3
    stage.close()


def test_a_stage_whose_score_falls_far_below_its_best_is_stopped_as_collapsed(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.8, 0.3, 0.3, 0.3, 0.3])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path, collapse_evals=3)
    assert run_stage(stage, 5) == [False, False, False, True]  # 0.3 is below half of 0.8 on evaluations 2, 3 and 4
    assert stage.stop_reason == "collapsed" and stage.best["score"] == 0.8
    stage.close()


def test_one_bad_evaluation_is_not_a_collapse(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.8, 0.3, 0.8, 0.3, 0.8])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path, collapse_evals=2)
    assert run_stage(stage, 5) == [False] * 5
    stage.close()


@pytest.mark.parametrize("bad_loss", [float("nan"), float("inf")])
def test_a_loss_that_is_not_a_number_stops_the_stage_before_evaluating(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch, bad_loss: float) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[1.0])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path)
    assert stage(1, {"global_step": 1, "policy_loss": bad_loss, "value_loss": 1.0, "approx_kl": 0.0}, None) is True
    assert stage.stop_reason == "non_finite" and stage.history == []
    stage.close()


def test_the_best_evaluation_is_tracked_with_its_update(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.4, 0.7, 0.5, 0.6])
    stage = strict_stage(drone_cfg, track_cfg, tmp_path, random_goal=0.99)
    run_stage(stage, 4)
    assert stage.best["update"] == 2 and stage.best["score"] == 0.7 and stage.best["lap_rate"] == 1.0
    stage.close()


def test_without_a_random_goal_the_score_is_the_lap_rate(drone_cfg: dict, track_cfg: dict, tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[0.2, 0.9, 0.5], randoms=[0.1])
    stage = StageEvaluator(drone_cfg, track_cfg, tmp_path, every_updates=1, goal=1.0, patience=5, verbose=False)
    run_stage(stage, 3)
    assert stage.best["update"] == 2 and stage.best["score"] == 0.9 and stage.history[0]["random_start_3_gates_rate"] is None
    stage.close()


@pytest.mark.parametrize("bad", [{"random_goal": 0.0}, {"random_goal": 1.2}, {"stall_evals": 0}, {"collapse_evals": 0}])
def test_the_strict_rule_rejects_bad_settings(drone_cfg: dict, track_cfg: dict, tmp_path: Path, bad: dict) -> None:
    with pytest.raises(ValueError):
        StageEvaluator(drone_cfg, track_cfg, tmp_path, **bad)


# --------------------------------------------------------------------------
# The training script with these options
# --------------------------------------------------------------------------


def fake_evaluation(start: str = "start_line") -> dict:
    """What `evaluate_race` returns, for a policy that always completes a lap."""
    return {
        "start": start, "lap_completion_rate": 1.0, "three_gates_rate": 1.0, "gates_passed": {"mean": 70.0},
        "lap_time_s": {"best": 4.0, "mean": 4.1}, "peak_speed_m_per_s": {"mean": 15.0}, "ended_by": {}, "crashes_by_gate": {},
    }


def run_train(monkeypatch, tmp_path: Path, name: str, *extra: str) -> Path:
    argv = ["train", "--task", str(TRACK), "--run-name", name, "--runs-dir", str(tmp_path), "--num-envs", "16",
            "--device", "cpu", *extra]
    monkeypatch.setattr("sys.argv", argv)
    train_main()
    return tmp_path / name


def test_the_training_script_runs_a_stage_from_the_previous_stage_and_stops_when_its_goal_is_met(tmp_path: Path, monkeypatch) -> None:
    first = run_train(monkeypatch, tmp_path, "stage1", "--total-timesteps", str(16 * 64 * 2))
    checkpoint = next(first.glob("checkpoint_*.pt"))
    monkeypatch.setattr(curriculum, "evaluate_race", lambda *args, **kwargs: fake_evaluation(args[5] if len(args) > 5 else "start_line"))
    second = run_train(
        monkeypatch, tmp_path, "stage2", "--total-timesteps", str(16 * 64 * 20), "--opening-scale", "1.5",
        "--init-from", str(checkpoint), "--stage-goal", "0.9", "--eval-every", "1",
    )
    summary = json.loads((second / "summary.json").read_text())
    assert summary["opening_scale"] == 1.5 and summary["stage_goal_met"] is True
    assert summary["updates"] == 2  # two evaluations in a row, then it stopped, long before the 20 updates of the budget
    assert summary["init_from"] == str(checkpoint)
    assert yaml.safe_load((second / "task.yaml").read_text())["opening_scale"] == 1.5
    assert json.loads((second / "meta.json").read_text())["init_from"]["path"] == str(checkpoint)
    assert len((second / "evals.jsonl").read_text().splitlines()) == 3  # two evaluations and the goal record


def test_a_stage_that_never_meets_its_goal_runs_its_whole_budget(tmp_path: Path, monkeypatch) -> None:
    folder = run_train(monkeypatch, tmp_path, "unreachable", "--total-timesteps", str(16 * 64 * 3), "--opening-scale", "1.0",
                       "--stage-goal", "0.95", "--eval-every", "1")
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["updates"] == 3 and summary["stage_goal_met"] is False  # an untrained policy flies no laps


def test_the_opening_scale_and_the_stage_goal_are_refused_for_hover(tmp_path: Path, monkeypatch) -> None:
    hover = str(REPO_ROOT / "configs" / "task_hover.yaml")
    for option in (["--opening-scale", "1.5"], ["--stage-goal", "0.9"]):
        monkeypatch.setattr("sys.argv", ["train", "--task", hover, "--runs-dir", str(tmp_path), "--num-envs", "16", *option])
        with pytest.raises(SystemExit, match="race task"):
            train_main()


def test_the_training_script_stops_a_stuck_stage_and_keeps_every_evaluated_policy(tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.4])  # random starts never improve
    folder = run_train(
        monkeypatch, tmp_path, "stuck", "--total-timesteps", str(16 * 64 * 20), "--opening-scale", "1.0", "--stage-goal", "0.9",
        "--stage-random-goal", "0.9", "--stall-evals", "2", "--eval-every", "1",
    )
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["stage_stop_reason"] == "stalled" and summary["stage_goal_met"] is False
    assert summary["updates"] == 3  # evaluations 1, 2, 3: at the third the window shows nothing new, long before the budget of 20
    assert summary["stage_random_goal"] == 0.9 and summary["stage_best"]["update"] == 1
    # The default checkpoint cadence in a stage is the evaluation cadence, so the best policy exists on disk.
    assert (folder / f"checkpoint_{summary['stage_best']['update']:06d}.pt").is_file()
    assert len(list(folder.glob("checkpoint_*.pt"))) == 3


def test_a_stage_with_a_random_goal_finishes_when_both_goals_hold(tmp_path: Path, monkeypatch) -> None:
    scripted(monkeypatch, laps=[1.0], randoms=[0.5, 0.95, 0.95])
    folder = run_train(
        monkeypatch, tmp_path, "strict", "--total-timesteps", str(16 * 64 * 20), "--opening-scale", "1.0", "--stage-goal", "0.9",
        "--stage-random-goal", "0.9", "--eval-every", "1",
    )
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["stage_goal_met"] is True and summary["stage_stop_reason"] == "goal_met" and summary["updates"] == 3


@pytest.mark.parametrize("option", [["--stage-random-goal", "0.9"], ["--stall-evals", "5"], ["--collapse-evals", "5"]])
def test_the_strict_options_need_a_stage_goal(tmp_path: Path, monkeypatch, option: list[str]) -> None:
    monkeypatch.setattr("sys.argv", ["train", "--task", str(TRACK), "--runs-dir", str(tmp_path), "--num-envs", "16", *option])
    with pytest.raises(SystemExit, match="--stage-goal"):
        train_main()
