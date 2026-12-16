"""Train a PPO policy on a task of the Rust simulator: hover (milestone 3) or racing (milestone 4).

    python -m quadrace.train --config configs/ppo.yaml --task configs/task_hover.yaml --run-name hover1
    python -m quadrace.train --task configs/track_fig8.yaml --run-name race1 --total-timesteps 100000000

Everything a run produces goes to `runs/<run-name>/` (not committed): `meta.json` (settings, git
commit, seed), a copy of the task and drone configs, `metrics.jsonl` (one line per update),
TensorBoard logs in `tb/`, and checkpoints. Watch it live with  `tensorboard --logdir runs`.
For a race task the logs also hold gates passed per episode, crashes by gate and speed and
altitude histograms (`quadrace.monitor`).

A run of more than an hour should be agreed with the owner first (CLAUDE.md): the printed speed
and the total-timesteps setting tell you in advance how long it will take.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import yaml

from quadrace import ppo
from quadrace.curriculum import StageEvaluator
from quadrace.evaluate import with_opening_scale, with_overrides
from quadrace.monitor import RaceMonitor
from quadrace.vec_env import QuadVecEnv

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_ppo_config(section: dict, overrides: dict) -> ppo.PPOConfig:
    """A PPOConfig from the `ppo:` section of the YAML, with command-line overrides applied.
    Unknown keys are an error, so a typo in the YAML cannot silently change nothing."""
    settings = {**section, **{k: v for k, v in overrides.items() if v is not None}}
    known = {f.name for f in dataclasses.fields(ppo.PPOConfig)}
    unknown = sorted(set(settings) - known)
    if unknown:
        raise ValueError(f"unknown PPO setting(s) in the config: {unknown}. Known: {sorted(known)}")
    if "hidden_sizes" in settings:
        settings["hidden_sizes"] = tuple(settings["hidden_sizes"])
    return ppo.PPOConfig(**settings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on a task of the Rust simulator")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "ppo.yaml")
    parser.add_argument("--drone", type=Path, default=REPO_ROOT / "configs" / "drone.yaml")
    parser.add_argument("--task", type=Path, default=REPO_ROOT / "configs" / "task_hover.yaml")
    parser.add_argument("--run-name", default=None, help="folder name under runs/ (default: task, seed and time)")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto, cpu or cuda")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--ent-coef", type=float, default=None)
    parser.add_argument("--log-std-max", type=float, default=None,
                        help="upper limit on the log standard deviation of the action noise (e.g. -0.7 for a noise of at most 0.5)")
    parser.add_argument("--save-every", type=int, default=None, help="checkpoint every this many updates")
    parser.add_argument("--live-view", action="store_true",
                        help="race only: open a Rerun viewer and stream the current policy flying, now and then")
    parser.add_argument("--live-view-file", type=Path, default=None,
                        help="race only: like --live-view, but write a .rrd recording instead of opening a window")
    parser.add_argument("--live-view-every", type=float, default=15.0, help="seconds of wall-clock time between drawings")
    parser.add_argument("--opening-scale", type=float, default=None,
                        help="race only: scale every gate's opening (the curriculum: 2.0, 1.5, 1.0); default: the task file's")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a value of the task file, e.g. reset.start_line_fraction=0.15 (repeat for several); "
                             "the run's task.yaml records what was used")
    parser.add_argument("--init-from", type=Path, default=None,
                        help="start from this checkpoint's network and observation statistics (the previous curriculum stage)")
    parser.add_argument("--stage-goal", type=float, default=None,
                        help="race only: evaluate laps from the start line during training and stop once this share of 200 "
                             "episodes complete a lap on --stage-patience evaluations in a row (the handoff's curriculum uses 0.90)")
    parser.add_argument("--stage-patience", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=20, help="with --stage-goal: evaluate every this many updates")
    parser.add_argument("--stage-random-goal", type=float, default=None,
                        help="with --stage-goal: ALSO require this share of 200 random-start episodes to pass 3 gates in a row "
                             "(laps from the start line alone are a weak test: the same lap flown 200 times)")
    parser.add_argument("--stall-evals", type=int, default=None,
                        help="with --stage-goal: stop, saying 'stalled', if the best score of the last N evaluations is not "
                             "--min-gain better than before them")
    parser.add_argument("--min-gain", type=float, default=0.01)
    parser.add_argument("--collapse-evals", type=int, default=None,
                        help="with --stage-goal: stop, saying 'collapsed', if the score stays below half of its best for N evaluations")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    config = build_ppo_config(
        cfg["ppo"],
        {
            "total_timesteps": args.total_timesteps,
            "seed": args.seed,
            "device": args.device,
            "learning_rate": args.learning_rate,
            "ent_coef": args.ent_coef,
            "log_std_max": args.log_std_max,
            # In a curriculum stage every evaluated policy is kept, so the best one can always be found again.
            "save_every_updates": args.save_every if args.save_every is not None or args.stage_goal is None else args.eval_every,
        },
    )
    num_envs = args.num_envs or cfg["env"]["num_envs"]
    drone_cfg, track_cfg = load_yaml(args.drone), load_yaml(args.task)
    track_cfg = with_overrides(track_cfg, args.overrides)
    if track_cfg["task"] == "race":
        track_cfg = with_opening_scale(track_cfg, args.opening_scale)
    elif args.opening_scale is not None or args.stage_goal is not None:
        raise SystemExit("--opening-scale and --stage-goal are for the race task")
    stage_only = (args.stage_random_goal, args.stall_evals, args.collapse_evals)
    if args.stage_goal is None and any(option is not None for option in stage_only):
        raise SystemExit("--stage-random-goal, --stall-evals and --collapse-evals need --stage-goal")

    run_name = args.run_name or f"{track_cfg['task']}-seed{config.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.runs_dir / run_name

    env = QuadVecEnv(num_envs, drone_cfg, track_cfg, seed=config.seed)
    monitor = RaceMonitor(env) if track_cfg["task"] == "race" else None
    batch = num_envs * config.rollout_len
    print(f"task {track_cfg['task']}, {num_envs} environments, batch {batch:,}, "
          f"{config.total_timesteps:,} steps = {config.total_timesteps // batch} updates, device {ppo.resolve_device(config.device)}")
    print(f"run folder: {run_dir}")
    if track_cfg["task"] == "race":
        print(f"gate openings {track_cfg['opening_scale']}x" + (f", starting from {args.init_from}" if args.init_from else ""))

    # Keep the exact settings next to the checkpoints, so the run can be reproduced and evaluated later.
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "task.yaml").write_text(yaml.safe_dump(track_cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "drone.yaml").write_text(yaml.safe_dump(drone_cfg, sort_keys=False), encoding="utf-8")

    # The live view flies the current policy on its own small simulator, never on the training environments.
    live = None
    if args.live_view or args.live_view_file:
        if track_cfg["task"] != "race":
            raise SystemExit("--live-view is for the race task")
        from quadrace.race_viz import LiveView  # imported here: it needs rerun, which training itself does not

        live = LiveView(drone_cfg, track_cfg, sink=args.live_view_file or "spawn", every_seconds=args.live_view_every)

    # A curriculum stage: evaluate laps now and then, and stop the run once the goal is met.
    stage = None
    if args.stage_goal is not None:
        stage = StageEvaluator(drone_cfg, track_cfg, run_dir, every_updates=args.eval_every, goal=args.stage_goal,
                               patience=args.stage_patience, random_goal=args.stage_random_goal,
                               stall_evals=args.stall_evals, min_gain=args.min_gain, collapse_evals=args.collapse_evals)
    hooks = [hook for hook in (live, stage) if hook is not None]

    def on_update(update: int, metrics: dict, policy: ppo.Policy) -> bool:
        stops = [bool(hook(update, metrics, policy)) for hook in hooks]  # every hook runs, whatever the others say
        return any(stops)

    start = time.time()
    result = ppo.train(env, config, run_dir=run_dir, verbose=True, monitor=monitor,
                       on_update=on_update if hooks else None, init_from=args.init_from)
    seconds = time.time() - start
    if live is not None:
        live.close()
    if stage is not None:
        stage.close()

    last = result.history[-1]
    summary = {
        "run_name": run_name,
        "seconds": seconds,
        "updates": len(result.history),
        "global_step": last["global_step"],
        "steps_per_second": last["global_step"] / seconds,
        "final_ep_return_mean": last["ep_return_mean"],
        "final_ep_length_mean": last["ep_length_mean"],
        "opening_scale": track_cfg.get("opening_scale"),
        "init_from": None if args.init_from is None else str(args.init_from),
        "stage_goal": args.stage_goal,
        "stage_random_goal": args.stage_random_goal,
        "stage_goal_met": None if stage is None else stage.goal_met,
        "stage_stop_reason": None if stage is None else stage.stop_reason,
        "stage_best": None if stage is None else stage.best,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    checkpoints = sorted(run_dir.glob("checkpoint_*.pt"))
    print(f"\nfinished in {seconds / 60:.1f} min ({summary['steps_per_second']:.0f} steps/s); "
          f"final mean return {last['ep_return_mean']:.1f}, mean episode length {last['ep_length_mean']:.0f}")
    print(f"last checkpoint: {checkpoints[-1]}")
    if stage is not None:
        wanted = f"{args.stage_goal:.0%} laps" + (f" and {args.stage_random_goal:.0%} of random starts passing 3 gates" if args.stage_random_goal else "")
        print(f"stage goal ({wanted} at {track_cfg['opening_scale']}x): {'MET' if stage.goal_met else 'NOT met'}"
              f" (stop reason: {stage.stop_reason or 'the training budget ran out'})")
        if stage.best is not None:
            best_file = run_dir / f"checkpoint_{stage.best['update']:06d}.pt"
            print(f"best evaluation: update {stage.best['update']}, score {stage.best['score']:.1%}"
                  + (f", checkpoint {best_file}" if best_file.exists() else " (no checkpoint saved at that update)"))
    scale_option = f" --opening-scale {args.opening_scale}" if args.opening_scale is not None else ""
    # evaluate.py defaults to configs/drone.yaml: a run trained on another drone must say so, or the hint
    # would score it on the wrong drone.
    drone_option = f" --drone {args.drone}" if args.drone.resolve() != (REPO_ROOT / "configs" / "drone.yaml").resolve() else ""
    # A run trained with randomized physics is scored with it too (milestone 7); other overrides are not carried over.
    physics_options = "".join(f" --set {text}" for text in args.overrides if text.startswith("randomization."))
    print(f"evaluate it with:  python -m quadrace.evaluate --checkpoint {checkpoints[-1]} --task {args.task}{drone_option}{scale_option}{physics_options}")


if __name__ == "__main__":
    main()
