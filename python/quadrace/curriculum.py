"""Curriculum stages for the racing task (milestone 5): train at wide gates, then tighten them.

Handoff section 8: gate openings start at 2.0 times nominal, then 1.5, then 1.0, and training
advances "when 90% of evaluation episodes complete a lap". Each stage here is its own training run
(`train.py --opening-scale 1.5 --init-from <previous stage's checkpoint>`), so every stage has its
own checkpoints and its own report. `StageEvaluator` is what decides, during a stage, that its goal
is met: every so often it flies 200 deterministic episodes from the start line with the current
policy and asks the run to stop once the share that complete a lap has been at least the goal on a
few evaluations in a row.

Evaluating inside the run (on a separate small simulator, never the training environments) means a
stage does not train for a fixed budget and then get judged afterwards: it stops when it is good
enough, and the curve of lap completion against training steps is in TensorBoard (`tb_eval/`).
"""

from __future__ import annotations

import json
from pathlib import Path

from quadrace import ppo
from quadrace.evaluate import evaluate_race


class StageEvaluator:
    """Passed to `ppo.train` as `on_update`. Every `every_updates` updates it evaluates the policy.

    The evaluation is `evaluate_race` from the start line (moved by `start_noise` metres, handoff
    section 8 plus the choice documented in `docs/milestone-4.md`), `episodes` deterministic episodes,
    always with the same seed so successive evaluations are comparable. It writes `evals.jsonl` and
    TensorBoard scalars (`eval/lap_rate`, ...) into the run folder, prints one line per evaluation,
    and returns `True` (stop training) once the lap rate has been at least `goal` on `patience`
    evaluations in a row. When that happens it also evaluates from the random training starts once,
    so the stage's report shows how robust the policy is beyond the start line.
    """

    def __init__(
        self,
        drone_cfg: dict,
        track_cfg: dict,
        run_dir: Path,
        every_updates: int = 20,
        episodes: int = 200,
        goal: float = 0.90,
        patience: int = 2,
        seed: int = 10_000,
        start_noise: float = 0.1,
        verbose: bool = True,
    ) -> None:
        if every_updates < 1 or episodes < 1 or patience < 1 or not 0.0 < goal <= 1.0:
            raise ValueError("every_updates, episodes and patience must be at least 1, and goal in (0, 1]")
        self.drone_cfg, self.track_cfg = drone_cfg, track_cfg
        self.every_updates, self.episodes, self.goal, self.patience = every_updates, episodes, goal, patience
        self.seed, self.start_noise, self.verbose = seed, start_noise, verbose
        self.run_dir = run_dir
        self.history: list[dict] = []
        self.robustness: dict | None = None  # the random-start evaluation made when the goal was met
        self._streak = 0
        run_dir.mkdir(parents=True, exist_ok=True)
        self._file = open(run_dir / "evals.jsonl", "w", encoding="utf-8")
        from torch.utils.tensorboard import SummaryWriter

        self._writer = SummaryWriter(str(run_dir / "tb_eval"))

    def __call__(self, update: int, metrics: dict, policy: ppo.Policy) -> bool:
        if update % self.every_updates != 0:
            return False
        result = evaluate_race(
            policy, self.drone_cfg, self.track_cfg, self.episodes, self.seed, "start_line", self.start_noise
        )
        lap_rate = result["lap_completion_rate"]
        record = {
            "update": update,
            "global_step": metrics["global_step"],
            "lap_rate": lap_rate,
            "three_gates_rate": result["three_gates_rate"],
            "gates_mean": result["gates_passed"]["mean"],
            "best_lap_s": result["lap_time_s"]["best"] if result["lap_time_s"] else None,
            "mean_lap_s": result["lap_time_s"]["mean"] if result["lap_time_s"] else None,
            "peak_speed_mean": result["peak_speed_m_per_s"]["mean"],
            "ended_by": result["ended_by"],
            "crashes_by_gate": result["crashes_by_gate"],
        }
        self.history.append(record)
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()
        step = metrics["global_step"]
        self._writer.add_scalar("eval/lap_rate", lap_rate, step)
        self._writer.add_scalar("eval/gates_mean", record["gates_mean"], step)
        if record["best_lap_s"] is not None:
            self._writer.add_scalar("eval/best_lap_s", record["best_lap_s"], step)
        self._streak = self._streak + 1 if lap_rate >= self.goal else 0
        if self.verbose:
            lap = f", best lap {record['best_lap_s']:.2f} s" if record["best_lap_s"] else ""
            print(f"  eval at update {update} (step {step:,}): laps {lap_rate:.1%}, gates mean {record['gates_mean']:.1f}{lap}; "
                  f"streak {self._streak}/{self.patience}", flush=True)
        if self._streak >= self.patience:
            self.robustness = evaluate_race(
                policy, self.drone_cfg, self.track_cfg, self.episodes, self.seed, "random_gate", self.start_noise
            )
            self._file.write(json.dumps({"update": update, "goal_met": True, "random_start": self.robustness}) + "\n")
            self._file.flush()
            if self.verbose:
                print(f"  goal met: {self.goal:.0%} laps on {self.patience} evaluations in a row; from random starts "
                      f"{self.robustness['three_gates_rate']:.1%} pass 3 gates", flush=True)
            return True
        return False

    @property
    def goal_met(self) -> bool:
        return self._streak >= self.patience

    def close(self) -> None:
        self._file.close()
        self._writer.close()
