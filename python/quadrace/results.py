"""Every number in the README, from one command (milestone 8).

    python -m quadrace.results --out runs/m8/results.json --markdown runs/m8/results.md

`configs/results.yaml` lists the final policies (3 training seeds each) and the tests: nominal physics,
randomized physics and held-out physics, on the figure-8 and the Split-S. This script flies each policy
on one fresh evaluation seed, with the deterministic policy, and also flies the hand-written waypoint
baseline (`baseline.py`) at a list of fixed speeds on the same episodes. It writes everything it measured
as JSON and the README's tables as Markdown, so no README number is typed by hand.

What is measured per policy and condition (`evaluate.evaluate_race`):

- lap completion from the start line (every gate in order, then gate 1 again, within 30 s), the best and
  mean lap time of the completed laps, the peak speed, how episodes ended and at which gate they crashed;
- the share of episodes that pass 3 gates in a row when they start anywhere on the track.

Baseline against policy: the "times faster" figure is the baseline's mean lap time divided by the
policy's, so a number above 2 meets the handoff's "at least 2 times faster". It is reported twice, against
the baseline's default speed (the handoff's "fixed low speed") and against the fastest speed at which the
baseline still completes at least 95% of its laps, because a faster baseline is a harder one to beat.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from quadrace import ppo
from quadrace.baseline import WaypointBaseline
from quadrace.evaluate import evaluate_race, with_opening_scale, with_overrides

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = REPO_ROOT / "configs" / "results.yaml"
SEEDS = (1, 2, 3)
RELIABLE_LAP_RATE = 0.95  # a baseline speed counts as "reliable" when it completes at least this share of laps


def read_spec(path: Path = SPEC_PATH) -> dict:
    """Read the results spec and check that every group has exactly the training seeds 1, 2 and 3."""
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    for group in spec["groups"]:
        if sorted(group["checkpoints"]) != list(SEEDS):
            raise ValueError(f"group {group['name']!r} must list exactly the seeds {list(SEEDS)}")
    return spec


def missing_files(spec: dict) -> list[str]:
    """The track, drone and checkpoint files of the spec that do not exist (empty when all are there)."""
    wanted = []
    for group in spec["groups"]:
        wanted += [group["track"], group["drone"], *group["checkpoints"].values()]
    return [name for name in wanted if not (REPO_ROOT / name).is_file()]


def is_randomized(condition: dict) -> bool:
    return condition.get("randomization_scale") not in (None, 0, 0.0)


def condition_config(track_cfg: dict, condition: dict) -> dict:
    """The track config for one condition: the gate opening and the width of the randomized physics."""
    cfg = with_opening_scale(track_cfg, condition.get("opening_scale"))
    if condition.get("randomization_scale") is not None:
        cfg = with_overrides(cfg, [f"randomization.scale={condition['randomization_scale']}"])
    return cfg


def episodes_for(spec: dict, condition: dict) -> int:
    return spec["episodes"]["randomized" if is_randomized(condition) else "nominal"]


def evaluate_condition(policy, drone_cfg: dict, track_cfg: dict, condition: dict, spec: dict) -> dict:
    """One policy under one condition: the start-line evaluation and the random-start evaluation."""
    cfg = condition_config(track_cfg, condition)
    seed = spec["eval_seed"]
    laps = evaluate_race(policy, drone_cfg, cfg, episodes_for(spec, condition), seed, "start_line")
    starts = evaluate_race(policy, drone_cfg, cfg, spec["episodes"]["random_starts"], seed, "random_gate")
    random_starts = {"episodes": starts["episodes"], "three_gates_rate": starts["three_gates_rate"]}
    return {"laps": laps, "random_starts": random_starts}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_all(spec: dict, log=print) -> dict:
    """Fly everything in the spec. Returns the measurements; `log` receives one line per finished row."""
    started = time.time()
    policies, baselines = [], []
    for group in spec["groups"]:
        track_cfg = yaml.safe_load((REPO_ROOT / group["track"]).read_text(encoding="utf-8"))
        drone_cfg = yaml.safe_load((REPO_ROOT / group["drone"]).read_text(encoding="utf-8"))
        for condition in group["conditions"]:
            for seed in SEEDS:
                policy, _ = ppo.load_checkpoint(REPO_ROOT / group["checkpoints"][seed], device="cpu")
                row = evaluate_condition(policy, drone_cfg, track_cfg, condition, spec)
                policies.append({"group": group["name"], "condition": condition["name"], "seed": seed,
                                 "checkpoint": group["checkpoints"][seed], **row})
                log(f"[{time.time() - started:6.0f} s] {group['name']} / {condition['name']} / seed {seed}: "
                    f"laps {row['laps']['lap_completion_rate']:.1%}, random starts {row['random_starts']['three_gates_rate']:.1%}")
            if group["baseline"]:
                cfg = condition_config(track_cfg, condition)
                for speed in spec["baseline"]["speeds"]:
                    result = evaluate_race(WaypointBaseline(drone_cfg, speed=speed), drone_cfg, cfg,
                                           episodes_for(spec, condition), spec["eval_seed"], "start_line")
                    baselines.append({"group": group["name"], "condition": condition["name"], "speed": speed, "laps": result})
                    log(f"[{time.time() - started:6.0f} s] baseline {speed:g} m/s / {group['name']} / {condition['name']}: "
                        f"laps {result['lap_completion_rate']:.1%}")
    meta = {"commit": git_commit(), "eval_seed": spec["eval_seed"], "episodes": spec["episodes"], "seconds": time.time() - started}
    return {"meta": meta, "policies": policies, "baselines": baselines}


# --------------------------------------------------------------------------
# The Markdown tables
# --------------------------------------------------------------------------


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def lap_cell(laps: dict) -> str:
    done = round(laps["lap_completion_rate"] * laps["episodes"])
    return f"{laps['lap_completion_rate']:.1%} ({done}/{laps['episodes']})"


def lap_time_cell(laps: dict) -> str:
    time_s = laps["lap_time_s"]
    return "no lap" if time_s is None else f"{time_s['mean']:.2f} ({time_s['best']:.2f})"


def policy_rows(results: dict, spec: dict, cell) -> list[list[str]]:
    """One table row per (group, condition) with one cell per seed, built by `cell(result_of_one_seed)`."""
    rows = []
    for group in spec["groups"]:
        for condition in group["conditions"]:
            found = {r["seed"]: r for r in results["policies"] if r["group"] == group["name"] and r["condition"] == condition["name"]}
            target = condition.get("target")
            rows.append([group["title"], condition["name"], *[cell(found[s]) for s in SEEDS],
                         "reported" if target is None else f"at least {target:.0%}"])
    return rows


def mean_policy_lap_time(results: dict, group: str, condition: str) -> float | None:
    """The mean over the 3 seeds of each seed's mean lap time (None when any seed completed no lap)."""
    times = [r["laps"]["lap_time_s"] for r in results["policies"] if r["group"] == group and r["condition"] == condition]
    if not times or any(t is None for t in times):
        return None
    return float(np.mean([t["mean"] for t in times]))


def reliable_speeds(baselines: list[dict], group: str, condition: str) -> list[float]:
    """The baseline speeds, slowest first, at which at least 95% of laps were completed."""
    rows = [b for b in baselines if b["group"] == group and b["condition"] == condition]
    return sorted(b["speed"] for b in rows if b["laps"]["lap_completion_rate"] >= RELIABLE_LAP_RATE)


def faster_than_baseline(results: dict, group: str, condition: str, speed: float) -> float | None:
    """Baseline mean lap time at `speed` divided by the policies' mean lap time (None if either has no laps)."""
    policy_time = mean_policy_lap_time(results, group, condition)
    row = next((b for b in results["baselines"] if (b["group"], b["condition"], b["speed"]) == (group, condition, speed)), None)
    if policy_time is None or row is None or row["laps"]["lap_time_s"] is None:
        return None
    return row["laps"]["lap_time_s"]["mean"] / policy_time


CRASH_CAUSES = ("frame_hit", "altitude", "missed_gate", "out_of_bounds")


def pooled_endings(results: dict, group: str, condition: str) -> dict:
    """How the 30 s episodes ended, added up over the seeds of one group and condition.

    A policy keeps flying after its first lap, so a crash here may come on lap 3 or 4: this is not the lap
    failure rate. `by_gate` counts crashes by the gate the drone was heading for, numbered from 1 as on screen
    (the evaluation counts from 0)."""
    episodes, crashed, causes, by_gate = 0, 0, {name: 0 for name in CRASH_CAUSES}, {}
    for entry in results["policies"]:
        if entry["group"] != group or entry["condition"] != condition:
            continue
        laps = entry["laps"]
        episodes += laps["episodes"]
        for name in CRASH_CAUSES:
            causes[name] += laps["ended_by"].get(name, 0)
        for gate, count in laps["crashes_by_gate"].items():
            by_gate[int(gate) + 1] = by_gate.get(int(gate) + 1, 0) + count
    crashed = sum(causes.values())
    worst = max(by_gate, key=by_gate.get) if by_gate else None
    return {"episodes": episodes, "crashed": crashed, "causes": causes, "by_gate": by_gate, "worst_gate": worst}


def endings_row(results: dict, group: dict, condition: dict) -> list[str]:
    """One row of the endings table: crashes as a share of all episodes, split by cause, and the worst gate."""
    ends = pooled_endings(results, group["name"], condition["name"])
    total = ends["episodes"]
    worst = ends["worst_gate"]
    return [group["title"], condition["name"], f"{total}",
            f"{ends['crashed'] / total:.1%}" if total else "n/a",
            *[f"{ends['causes'][name]}" for name in CRASH_CAUSES],
            "none" if worst is None else f"gate {worst} ({ends['by_gate'][worst]} of {ends['crashed']})"]


def format_markdown(results: dict, spec: dict) -> str:
    """The README's tables, built from the measurements."""
    seed_header = ["Policies", "Physics", "Seed 1", "Seed 2", "Seed 3", "Bar"]
    parts = [
        "### Lap completion from the start line (deterministic policy)\n",
        table(seed_header, policy_rows(results, spec, lambda r: lap_cell(r["laps"]))),
        "\n### Lap time in seconds: mean (best) of the completed laps\n",
        table(seed_header[:-1], [row[:-1] for row in policy_rows(results, spec, lambda r: lap_time_cell(r["laps"]))]),
        "\n### Peak speed, mean over the episodes (m/s)\n",
        table(seed_header[:-1], [row[:-1] for row in policy_rows(results, spec, lambda r: f"{r['laps']['peak_speed_m_per_s']['mean']:.1f}")]),
        "\n### Passing 3 gates in a row from a random start on the track\n",
        table(seed_header[:-1], [row[:-1] for row in policy_rows(results, spec, lambda r: f"{r['random_starts']['three_gates_rate']:.1%}")]),
    ]
    endings = [endings_row(results, group, condition) for group in spec["groups"] for condition in group["conditions"]]
    parts += [
        "\n### How the 30 s episodes ended, all 3 seeds together (a policy keeps flying laps after its first, so this is not the lap failure rate)\n",
        table(["Policies", "Physics", "Episodes", "Ended in a crash", "Frame hit", "Ground", "Missed gate", "Out of bounds", "Gate with most crashes"], endings),
    ]
    speeds = spec["baseline"]["speeds"]
    default_speed = spec["baseline"]["default_speed"]
    rows, ratio_rows = [], []
    for group in spec["groups"]:
        if not group["baseline"]:
            continue
        for condition in group["conditions"]:
            found = {b["speed"]: b["laps"] for b in results["baselines"] if b["group"] == group["name"] and b["condition"] == condition["name"]}
            rows.append([group["title"], condition["name"],
                         *[f"{found[s]['lap_completion_rate']:.0%}, {found[s]['lap_time_s']['mean']:.1f} s" if found[s]["lap_time_s"] else f"{found[s]['lap_completion_rate']:.0%}, no lap"
                           for s in speeds]])
            fastest = reliable_speeds(results["baselines"], group["name"], condition["name"])
            default_ratio = faster_than_baseline(results, group["name"], condition["name"], default_speed)
            fastest_ratio = faster_than_baseline(results, group["name"], condition["name"], fastest[-1]) if fastest else None
            ratio_rows.append([group["title"], condition["name"],
                               "n/a" if default_ratio is None else f"{default_ratio:.1f}x (at {default_speed:g} m/s)",
                               f"no speed reaches {RELIABLE_LAP_RATE:.0%} of laps" if not fastest
                               else "n/a" if fastest_ratio is None else f"{fastest_ratio:.1f}x (at {fastest[-1]:g} m/s)"])
    parts += [
        "\n### Waypoint baseline at fixed speeds: laps completed, mean lap time\n",
        table(["Track", "Physics", *[f"{s:g} m/s" for s in speeds]], rows),
        "\n### How much faster the policies are than the baseline (mean lap time, mean of the 3 seeds)\n",
        table(["Track", "Physics", "Against the default baseline speed", "Against the fastest reliable baseline speed"], ratio_rows),
    ]
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fly every policy and the baseline, write the results and the README tables.")
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "m8" / "results.json")
    parser.add_argument("--markdown", type=Path, default=None, help="also write the tables as Markdown here")
    parser.add_argument("--from-json", type=Path, default=None, help="do not fly anything: rebuild the tables from this saved results file")
    args = parser.parse_args()

    spec = read_spec(args.spec)
    if args.from_json is not None:
        results = json.loads(args.from_json.read_text(encoding="utf-8"))
    else:
        missing = missing_files(spec)
        if missing:
            raise SystemExit("missing files (nothing was run): " + ", ".join(missing))
        results = run_all(spec)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {args.out} in {results['meta']['seconds']:.0f} s")
    text = format_markdown(results, spec)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
