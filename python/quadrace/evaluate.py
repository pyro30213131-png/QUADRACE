"""Evaluate a trained policy: the hover evaluation (milestone 3) and the race evaluation (milestone 4).

    python -m quadrace.evaluate --checkpoint runs/hover1/checkpoint_000076.pt
    python -m quadrace.evaluate --checkpoint runs/race1/checkpoint_000152.pt --task configs/track_fig8.yaml

Hover evaluation (handoff section 8): 200 episodes, the policy acting deterministically (no
action noise). An episode passes if the drone survives to the 15 s time limit AND stays within
0.1 m of the target at every policy step of the final 10 s. The milestone-3 exit test is that at
least 95% of the episodes pass.

Race evaluation: 200 episodes, deterministic policy, each starting at rest 3 m before gate 0
(handoff section 8, "Resets"). It reports how many gates each episode passed in a row, the share
of episodes that passed at least 3 (the milestone-4 exit test, needs 90%), and, for milestone 5
on, the share that completed a lap, lap times, peak speed, how the episodes ended and which gate
the crashes happened at. The handoff's start is the same every time, so the evaluation moves it
by up to 0.1 m (`--start-noise`, default 0.1; 0 gives the exact start, which is the same episode
200 times for a deterministic policy), and `--start random_gate` evaluates from the training starts.

Evaluation episodes use a seed that is different from training (default 10,000), so the policy
has not seen these exact episodes.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import yaml

from quadrace import ppo
from quadrace.vec_env import TERMINATION_CAUSE_NAMES, QuadVecEnv

REPO_ROOT = Path(__file__).resolve().parents[2]
HOVER_TOLERANCE_M = 0.1  # the drone must stay this close to the target ...
HOVER_WINDOW_S = 10.0  # ... for this long at the end of the episode
HOVER_PASS_RATE = 0.95  # and at least this share of episodes must pass
RACE_GATES_IN_A_ROW = 3  # milestone 4: pass this many gates in a row ...
RACE_PASS_RATE = 0.90  # ... in at least this share of the evaluation episodes
RACE_START_NOISE_M = 0.1  # the evaluation start line is moved by up to this far (see the module comment)


def evaluate_hover(
    policy: ppo.Policy,
    drone_cfg: dict,
    task_cfg: dict,
    episodes: int = 200,
    seed: int = 10_000,
    tolerance: float = HOVER_TOLERANCE_M,
    window_seconds: float = HOVER_WINDOW_S,
) -> dict:
    """Run `episodes` hover episodes with the deterministic policy and score them.

    All episodes are the same length (the time limit), so one drone per episode runs in lockstep
    for the whole episode. A drone that terminates early (crash, flew away) has failed; what it
    does after its automatic restart is ignored.
    """
    policy_hz = drone_cfg["timing"]["policy_hz"]
    max_steps = round(task_cfg["episode"]["max_seconds"] * policy_hz)
    window_steps = round(window_seconds * policy_hz)
    env = QuadVecEnv(episodes, drone_cfg, task_cfg, seed=seed)
    obs = env.reset(seed=seed)

    terminated_early = np.zeros(episodes, dtype=bool)
    cause = np.zeros(episodes, dtype=np.int64)
    worst_in_window = np.zeros(episodes)  # largest distance from the target during the final window
    for step in range(1, max_steps + 1):
        obs, _, terminated, truncated, final_obs = env.step(policy.act(obs, deterministic=True))
        newly_failed = terminated & ~terminated_early
        cause[newly_failed] = env.last_info["termination_cause"][newly_failed]
        terminated_early |= terminated
        # Distance to the target is the length of the target vector in the observation (indices 15..17).
        # For a drone that just finished, final_obs holds the observation of the step just taken.
        seen = np.where((terminated | truncated)[:, None], final_obs, obs)
        distance = np.linalg.norm(seen[:, 15:18], axis=1)
        if step > max_steps - window_steps:
            worst_in_window = np.maximum(worst_in_window, distance)

    survived = ~terminated_early
    passed = survived & (worst_in_window <= tolerance)
    result = {
        "episodes": episodes,
        "seed": seed,
        "pass_rate": float(passed.mean()),
        "passed": int(passed.sum()),
        "required_pass_rate": HOVER_PASS_RATE,
        "meets_exit_test": bool(passed.mean() >= HOVER_PASS_RATE),
        "terminated_early": int(terminated_early.sum()),
        "terminated_by": {
            name: int((cause == code).sum()) for code, name in TERMINATION_CAUSE_NAMES.items() if (cause == code).any()
        },
        "survivors_outside_tolerance": int((survived & ~passed).sum()),
        "worst_distance_in_final_window_m": {
            "median_of_survivors": float(np.median(worst_in_window[survived])) if survived.any() else float("nan"),
            "max_of_survivors": float(worst_in_window[survived].max()) if survived.any() else float("nan"),
        },
        "tolerance_m": tolerance,
        "window_seconds": window_seconds,
    }
    return result


def with_opening_scale(track_cfg: dict, scale: float | None) -> dict:
    """A copy of a race track config with every gate's opening scaled by `scale` (2.0, 1.5, 1.0 in the
    curriculum). `None` keeps the config's own value. Only the opening changes, not the frame width."""
    cfg = copy.deepcopy(track_cfg)
    if scale is not None:
        if not (np.isfinite(scale) and scale > 0):
            raise ValueError(f"opening scale must be a positive number, got {scale}")
        cfg["opening_scale"] = float(scale)
    return cfg


def with_overrides(task_cfg: dict, overrides: list[str]) -> dict:
    """A copy of a task config with values replaced, each override written `section.key=value` (for example
    `reset.start_line_fraction=0.15`). The value is read as YAML, so numbers stay numbers. The key must already
    exist in the config, so a typo is an error and not a silent no-op."""
    cfg = copy.deepcopy(task_cfg)
    for text in overrides:
        if "=" not in text:
            raise ValueError(f"an override must look like section.key=value, got {text!r}")
        path, value = text.split("=", 1)
        node = cfg
        keys = path.strip().split(".")
        for key in keys[:-1]:
            if not isinstance(node, dict) or key not in node:
                raise ValueError(f"cannot override {path!r}: the config has no {key!r}")
            node = node[key]
        if not isinstance(node, dict) or keys[-1] not in node:
            raise ValueError(f"cannot override {path!r}: the config has no {keys[-1]!r} there")
        node[keys[-1]] = yaml.safe_load(value)
    return cfg


def evaluate_race(
    policy: ppo.Policy,
    drone_cfg: dict,
    track_cfg: dict,
    episodes: int = 200,
    seed: int = 10_000,
    start: str = "start_line",
    start_noise: float = RACE_START_NOISE_M,
) -> dict:
    """Run `episodes` race episodes with the deterministic policy and score them.

    One drone per episode, all stepped together; a drone that finishes (crash, missed gate, or a
    cut-off) is scored at that moment and what it does after its automatic restart is ignored.
    The k-th gate a drone passes from the start line is gate k modulo the number of gates, because
    the target advances in order from gate 0 and wraps round after the last gate.

    `start` is `"start_line"` (at rest 3 m before gate 0, moved by up to `start_noise` metres) or
    `"random_gate"` (the training starts). Lap statistics only make sense from the start line.
    """
    if start not in ("start_line", "random_gate"):
        raise ValueError(f"start must be 'start_line' or 'random_gate', got {start!r}")
    policy_hz = drone_cfg["timing"]["policy_hz"]
    max_steps = round(track_cfg["episode"]["max_seconds"] * policy_hz)
    cfg = copy.deepcopy(track_cfg)
    cfg["reset"]["start"] = start
    cfg["reset"]["start_line_noise"] = start_noise
    # Training may mix at-rest starts into its random-gate starts (reset.start_line_fraction). The
    # evaluation's random starts are always the handoff's plain ones, so the number stays comparable.
    cfg["reset"]["start_line_fraction"] = 0.0
    env = QuadVecEnv(episodes, drone_cfg, cfg, seed=seed)
    num_gates = int(env.sim.num_gates)
    obs = env.reset(seed=seed)

    active = np.ones(episodes, dtype=bool)  # episodes that have not finished yet
    passes = np.zeros(episodes, dtype=np.int64)  # gates passed so far
    pass_steps: list[list[int]] = [[] for _ in range(episodes)]  # the policy step of each pass
    cause = np.zeros(episodes, dtype=np.int64)  # why each episode ended
    end_gate = np.zeros(episodes, dtype=np.int64)  # the gate involved in the ending
    peak_speed = np.zeros(episodes)
    for step in range(1, max_steps + 1):
        obs, _, terminated, truncated, _ = env.step(policy.act(obs, deterministic=True))
        info = env.last_info
        speed = np.linalg.norm(env.sim.get_state()[:, 7:10], axis=1)
        for i in np.flatnonzero(active):
            for _ in range(int(info["gates_passed"][i])):
                passes[i] += 1
                pass_steps[i].append(step)
            peak_speed[i] = max(peak_speed[i], speed[i])
        finished = active & (terminated | truncated)
        cause[finished] = info["termination_cause"][finished]
        end_gate[finished] = info["gate_index"][finished]
        active &= ~finished
        if not active.any():
            break

    three_in_a_row = passes >= RACE_GATES_IN_A_ROW
    lap_times: list[float] = []
    lap_done = np.zeros(episodes, dtype=bool)
    if start == "start_line":
        # A lap is every gate in order and then gate 0 again: pass number num_gates (0-based) is that
        # second pass of gate 0. Lap time is the time between two consecutive passes of gate 0.
        for i in range(episodes):
            if passes[i] > num_gates:
                lap_done[i] = True
                lap_times.append((pass_steps[i][num_gates] - pass_steps[i][0]) / policy_hz)
    crashed = np.isin(cause, (1, 2, 3, 4))
    crashes_by_gate = np.bincount(end_gate[crashed], minlength=num_gates)
    return {
        "episodes": episodes,
        "seed": seed,
        "start": start,
        "start_noise_m": start_noise if start == "start_line" else None,
        "opening_scale": track_cfg["opening_scale"],
        "randomization_scale": track_cfg.get("randomization", {}).get("scale", 0.0),
        "num_gates": num_gates,
        "gates_in_a_row_required": RACE_GATES_IN_A_ROW,
        "three_gates_rate": float(three_in_a_row.mean()),
        "three_gates_count": int(three_in_a_row.sum()),
        "required_pass_rate": RACE_PASS_RATE,
        "meets_exit_test": bool(three_in_a_row.mean() >= RACE_PASS_RATE),
        "gates_passed": {
            "mean": float(passes.mean()),
            "median": float(np.median(passes)),
            "min": int(passes.min()),
            "max": int(passes.max()),
        },
        "lap_completion_rate": float(lap_done.mean()) if start == "start_line" else None,
        "lap_time_s": (
            {"best": float(min(lap_times)), "mean": float(np.mean(lap_times))} if lap_times else None
        ),
        "peak_speed_m_per_s": {"mean": float(peak_speed.mean()), "max": float(peak_speed.max())},
        "ended_by": {
            name: int((cause == code).sum()) for code, name in TERMINATION_CAUSE_NAMES.items() if (cause == code).any()
        },
        "crashes_by_gate": {int(g): int(c) for g, c in enumerate(crashes_by_gate) if c},
    }


def randomization_note(result: dict) -> str:
    """The suffix of a report's first line that says the physics was randomized (milestone 7); empty when it was not."""
    scale = result["randomization_scale"]
    return f", randomized physics at scale {scale:g}" if scale else ""


def report_race(args: argparse.Namespace, policy: ppo.Policy, info: dict, drone_cfg: dict, track_cfg: dict) -> None:
    """Run the race evaluation and print it."""
    result = evaluate_race(policy, drone_cfg, track_cfg, args.episodes, args.seed, args.start, args.start_noise)
    result["checkpoint"] = str(args.checkpoint)
    result["checkpoint_update"] = info["update"]
    result["checkpoint_git"] = info["git"]
    where = "the start line" if result["start"] == "start_line" else "random training starts"
    print(f"race evaluation of {args.checkpoint.name} (update {info['update']}), {result['episodes']} episodes from {where}, "
          f"seed {result['seed']}, openings {result['opening_scale']}x" + randomization_note(result))
    print(f"  {RACE_GATES_IN_A_ROW} gates in a row: {result['three_gates_count']}/{result['episodes']} = {result['three_gates_rate']:.1%} "
          f"(need {RACE_PASS_RATE:.0%}: {'MET' if result['meets_exit_test'] else 'not met'})")
    gates = result["gates_passed"]
    print(f"  gates passed: mean {gates['mean']:.1f}, median {gates['median']:.0f}, min {gates['min']}, max {gates['max']}")
    if result["lap_completion_rate"] is not None:
        laps = f"  laps completed: {result['lap_completion_rate']:.1%}"
        if result["lap_time_s"]:
            laps += f", best lap {result['lap_time_s']['best']:.2f} s, mean {result['lap_time_s']['mean']:.2f} s"
        print(laps)
    print(f"  peak speed: mean {result['peak_speed_m_per_s']['mean']:.1f} m/s, max {result['peak_speed_m_per_s']['max']:.1f} m/s")
    print(f"  episodes ended by: {result['ended_by']}")
    print(f"  crashes by gate: {result['crashes_by_gate']}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"  saved {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained policy (hover or race, from the task file)")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--drone", type=Path, default=REPO_ROOT / "configs" / "drone.yaml")
    parser.add_argument("--task", type=Path, default=REPO_ROOT / "configs" / "task_hover.yaml")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start", choices=("start_line", "random_gate"), default="start_line", help="race only")
    parser.add_argument("--start-noise", type=float, default=RACE_START_NOISE_M, help="race only: metres; 0 is the exact start")
    parser.add_argument("--opening-scale", type=float, default=None, help="race only: scale every gate's opening (default: the task file's)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="race only: replace a value of the task file, e.g. randomization.scale=1.5 (the held-out physics); repeatable")
    parser.add_argument("--out", type=Path, default=None, help="also write the result as JSON here")
    args = parser.parse_args()

    with open(args.drone, encoding="utf-8") as f:
        drone_cfg = yaml.safe_load(f)
    with open(args.task, encoding="utf-8") as f:
        task_cfg = yaml.safe_load(f)
    policy, info = ppo.load_checkpoint(args.checkpoint, device=args.device)
    if task_cfg["task"] == "race":
        report_race(args, policy, info, drone_cfg, with_opening_scale(with_overrides(task_cfg, args.overrides), args.opening_scale))
        return
    if args.opening_scale is not None or args.overrides:
        raise SystemExit("--opening-scale and --set are for the race task")
    result = evaluate_hover(policy, drone_cfg, task_cfg, args.episodes, args.seed)
    result["checkpoint"] = str(args.checkpoint)
    result["checkpoint_update"] = info["update"]
    result["checkpoint_git"] = info["git"]

    print(f"hover evaluation of {args.checkpoint.name} (update {info['update']}), {result['episodes']} episodes, seed {result['seed']}")
    print(f"  pass rate: {result['passed']}/{result['episodes']} = {result['pass_rate']:.1%} "
          f"(need {HOVER_PASS_RATE:.0%}: {'MET' if result['meets_exit_test'] else 'not met'})")
    print(f"  ended early: {result['terminated_early']}  by cause: {result['terminated_by']}")
    print(f"  survived but outside {result['tolerance_m']} m in the final {result['window_seconds']:.0f} s: {result['survivors_outside_tolerance']}")
    spread = result["worst_distance_in_final_window_m"]
    print(f"  worst distance in the final window (survivors): median {spread['median_of_survivors']:.3f} m, max {spread['max_of_survivors']:.3f} m")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
