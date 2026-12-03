"""Curriculum stages for the racing task (milestone 5): train at wide gates, then tighten them.

Handoff section 8: gate openings start at 2.0 times nominal, then 1.5, then 1.0, and training
advances "when 90% of evaluation episodes complete a lap". Each stage here is its own training run
(`train.py --opening-scale 1.5 --init-from <previous stage's checkpoint>`), so every stage has its
own checkpoints and its own report. `StageEvaluator` decides, during a stage, what happens next.

Every so often it flies deterministic evaluation episodes with the current policy, on a separate
small simulator (never the training environments), and asks the run to stop in one of four ways:

- **goal met**: the share of start-line episodes that complete a lap is at least `goal` and, if a
  `random_goal` is set, the share of random-start episodes that pass 3 gates in a row is at least
  that too, on `patience` evaluations in a row. The start line alone is a weak test (a deterministic
  policy flies nearly the same lap every time), which is why the random starts can be required too;
- **stalled**: the score has not improved by `min_gain` for `stall_evals` evaluations. The stage is
  stuck, so stop spending time and look at why;
- **collapsed**: the score has stayed below half of its best for `collapse_evals` evaluations, which
  means training has made the policy worse, not better;
- **non-finite**: a loss became NaN or infinite.

The best evaluation so far is recorded, with the update it happened at, so a stalled or collapsed
stage still tells you which checkpoint to keep. The curve of lap and random-start success against
training steps is in TensorBoard (`tb_eval/`) and in `evals.jsonl`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from quadrace import ppo
from quadrace.evaluate import evaluate_race


class StageEvaluator:
    """Passed to `ppo.train` as `on_update`. Every `every_updates` updates it evaluates the policy.

    `goal` is the share of `episodes` start-line episodes (moved by `start_noise` metres) that must
    complete a lap; `random_goal`, if given, is the share of `episodes` random-start episodes that
    must pass 3 gates in a row. Both must hold on `patience` evaluations in a row. All evaluations use
    the same seed, so successive ones are comparable.

    The score used to judge progress is the random-start rate if `random_goal` is set (the harder
    and steadier of the two numbers), otherwise the start-line lap rate. `stall_evals` and
    `collapse_evals` switch the stall and collapse checks on (`None` leaves them off).

    After the run, `stop_reason` is `"goal_met"`, `"stalled"`, `"collapsed"`, `"non_finite"` or `None`
    (the training budget ran out first), and `best` describes the best evaluation seen.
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
        random_goal: float | None = None,
        stall_evals: int | None = None,
        min_gain: float = 0.01,
        collapse_evals: int | None = None,
    ) -> None:
        if every_updates < 1 or episodes < 1 or patience < 1 or not 0.0 < goal <= 1.0:
            raise ValueError("every_updates, episodes and patience must be at least 1, and goal in (0, 1]")
        if random_goal is not None and not 0.0 < random_goal <= 1.0:
            raise ValueError("random_goal must be in (0, 1]")
        if (stall_evals is not None and stall_evals < 1) or (collapse_evals is not None and collapse_evals < 1):
            raise ValueError("stall_evals and collapse_evals must be at least 1")
        self.drone_cfg, self.track_cfg = drone_cfg, track_cfg
        self.every_updates, self.episodes, self.goal, self.patience = every_updates, episodes, goal, patience
        self.random_goal, self.stall_evals, self.min_gain, self.collapse_evals = random_goal, stall_evals, min_gain, collapse_evals
        self.seed, self.start_noise, self.verbose = seed, start_noise, verbose
        self.run_dir = run_dir
        self.history: list[dict] = []
        self.robustness: dict | None = None  # the random-start evaluation made when the goal was met
        self.stop_reason: str | None = None
        self.best: dict | None = None  # the evaluation with the best score so far
        self._streak = 0
        self._since_best = 0  # evaluations since the score last improved by min_gain
        self._below_half = 0  # evaluations in a row with a score below half of the best
        run_dir.mkdir(parents=True, exist_ok=True)
        self._file = open(run_dir / "evals.jsonl", "w", encoding="utf-8")
        from torch.utils.tensorboard import SummaryWriter

        self._writer = SummaryWriter(str(run_dir / "tb_eval"))

    def _log(self, record: dict) -> None:
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def __call__(self, update: int, metrics: dict, policy: ppo.Policy) -> bool:
        if update % self.every_updates != 0:
            return False
        step = metrics["global_step"]
        if any(not math.isfinite(metrics[key]) for key in ("policy_loss", "value_loss", "approx_kl") if key in metrics):
            return self._stop("non_finite", update, step, "a loss is not a finite number")

        result = evaluate_race(
            policy, self.drone_cfg, self.track_cfg, self.episodes, self.seed, "start_line", self.start_noise
        )
        lap_rate = result["lap_completion_rate"]
        random_rate = None
        if self.random_goal is not None:
            self.robustness = evaluate_race(
                policy, self.drone_cfg, self.track_cfg, self.episodes, self.seed, "random_gate", self.start_noise
            )
            random_rate = self.robustness["three_gates_rate"]
        score = random_rate if random_rate is not None else lap_rate
        record = {
            "update": update,
            "global_step": step,
            "lap_rate": lap_rate,
            "random_start_3_gates_rate": random_rate,
            "score": score,
            "three_gates_rate": result["three_gates_rate"],
            "gates_mean": result["gates_passed"]["mean"],
            "best_lap_s": result["lap_time_s"]["best"] if result["lap_time_s"] else None,
            "mean_lap_s": result["lap_time_s"]["mean"] if result["lap_time_s"] else None,
            "peak_speed_mean": result["peak_speed_m_per_s"]["mean"],
            "ended_by": result["ended_by"],
            "crashes_by_gate": result["crashes_by_gate"],
            "training_return": metrics.get("ep_return_mean"),
            "action_std": metrics.get("action_std"),
        }
        self.history.append(record)
        self._log(record)
        self._writer.add_scalar("eval/lap_rate", lap_rate, step)
        self._writer.add_scalar("eval/gates_mean", record["gates_mean"], step)
        if random_rate is not None:
            self._writer.add_scalar("eval/random_start_3_gates_rate", random_rate, step)
        if record["best_lap_s"] is not None:
            self._writer.add_scalar("eval/best_lap_s", record["best_lap_s"], step)

        # Progress bookkeeping: the best score so far, how long ago it was, and whether the score has fallen away.
        if self.best is None or score > self.best["score"]:
            self.best = {"update": update, "global_step": step, "score": score, "lap_rate": lap_rate, "random_start_3_gates_rate": random_rate}
            self._since_best = 0
        else:
            self._since_best += 1
        self._below_half = self._below_half + 1 if score < 0.5 * self.best["score"] else 0

        met = lap_rate >= self.goal and (self.random_goal is None or random_rate >= self.random_goal)
        self._streak = self._streak + 1 if met else 0
        if self.verbose:
            lap = f", best lap {record['best_lap_s']:.2f} s" if record["best_lap_s"] else ""
            rnd = f", random starts {random_rate:.1%}" if random_rate is not None else ""
            print(f"  eval at update {update} (step {step:,}): laps {lap_rate:.1%}{rnd}, gates mean {record['gates_mean']:.1f}{lap}; "
                  f"best score {self.best['score']:.1%} at update {self.best['update']}, {self._since_best} evals since it improved; "
                  f"action std {metrics.get('action_std', float('nan')):.3f}; goal streak {self._streak}/{self.patience}", flush=True)

        if self._streak >= self.patience:
            if self.random_goal is None:  # the random-start check is made once, to show how robust the policy is
                self.robustness = evaluate_race(
                    policy, self.drone_cfg, self.track_cfg, self.episodes, self.seed, "random_gate", self.start_noise
                )
            return self._stop("goal_met", update, step, f"random starts {self.robustness['three_gates_rate']:.1%} pass 3 gates")
        if self.collapse_evals is not None and self._below_half >= self.collapse_evals:
            return self._stop("collapsed", update, step, f"the score has been below half of its best ({self.best['score']:.1%}) for {self._below_half} evaluations")
        if self.stall_evals is not None and len(self.history) > self.stall_evals:
            # Stalled: the best score of the last `stall_evals` evaluations is no better (by min_gain) than the
            # best before them. Judging a window, not the single best, lets slow but steady progress continue.
            scores = [r["score"] for r in self.history]
            earlier, recent = max(scores[: -self.stall_evals]), max(scores[-self.stall_evals:])
            if recent <= earlier + self.min_gain:
                return self._stop("stalled", update, step,
                                  f"the best score of the last {self.stall_evals} evaluations ({recent:.1%}) is not "
                                  f"{self.min_gain:.0%} better than before them ({earlier:.1%})")
        return False

    def _stop(self, reason: str, update: int, step: int, detail: str) -> bool:
        self.stop_reason = reason
        self._log({"update": update, "global_step": step, "stop": reason, "detail": detail, "best": self.best,
                   "random_start": self.robustness if reason == "goal_met" else None})
        if self.verbose:
            print(f"  STOP ({reason}): {detail}" + (f"; best evaluation was at update {self.best['update']}" if self.best else ""), flush=True)
        return True

    @property
    def goal_met(self) -> bool:
        return self.stop_reason == "goal_met"

    def close(self) -> None:
        self._file.close()
        self._writer.close()
