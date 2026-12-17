"""The README's figures (milestone 8), drawn from the measurements `quadrace.results` wrote.

    python -m quadrace.plots --results runs/m8/results.json --out docs/images

Five figures, each one an answer to one question:

- `results_laps.png`: how many laps are completed under each physics width, for each policy set and the baseline.
- `results_lap_time.png`: how long a lap takes, policy against the waypoint baseline at each fixed speed.
- `results_weak_motors.png`: laps completed by how strong the motors were in that episode (the weak-motor finding).
- `results_training.png`: the Split-S training history of each seed (laps and random-start rate against steps).
- `results_benchmark.png`: simulator throughput against the number of threads (needs `cargo bench` output).

The colours are three slots of a palette that was checked for colour-blind readers (blue, orange, aqua), and every
bar carries its value as text, because orange and aqua are pale on white. matplotlib is imported only when a figure
is drawn. The data helpers (`seed_rates`, `pooled_quartiles`, `stitch_training_curve`, `read_criterion`) are
plain functions with no drawing in them, so they are tested without a screen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from quadrace.results import RELIABLE_LAP_RATE, SEEDS, reliable_speeds

REPO_ROOT = Path(__file__).resolve().parents[2]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1 to 3
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

BASELINE_SPEED = 4.0  # the baseline's default speed, the one shown in the laps and weak-motor figures
POLICY_GROUPS = (
    ("split_s", "Trained at the handoff's ranges", BLUE),
    ("split_s_wide", "Fine-tuned at 1.5x the ranges", ORANGE),
)
PHYSICS_WIDTHS = ((0.0, "nominal\nphysics"), (1.0, "randomized\n(handoff ranges)"), (1.5, "held-out\n1.5x the ranges"), (2.0, "held-out\n2.0x the ranges"))


# --------------------------------------------------------------------------
# Data helpers (no drawing)
# --------------------------------------------------------------------------


def seed_rates(results: dict, group: str, scale: float) -> list[float]:
    """Lap completion of each training seed (1, 2, 3) for one policy group at one physics width."""
    found = {r["seed"]: r["laps"]["lap_completion_rate"] for r in results["policies"]
             if r["group"] == group and r["laps"]["randomization_scale"] == scale}
    if sorted(found) != list(SEEDS):
        raise KeyError(f"no complete set of 3 seeds for group {group!r} at physics width {scale}")
    return [found[s] for s in SEEDS]


def baseline_row(results: dict, group: str, scale: float, speed: float) -> dict:
    for b in results["baselines"]:
        if b["group"] == group and b["laps"]["randomization_scale"] == scale and b["speed"] == speed:
            return b["laps"]
    raise KeyError(f"no baseline run for group {group!r}, physics width {scale}, speed {speed}")


def pooled_quartiles(laps_results: list[dict]) -> list[dict]:
    """Add up the by-motor-strength groups of several evaluations (the 3 seeds): laps and episodes per group,
    weakest motors first. Evaluations without groups (randomization off) are skipped; empty input gives []."""
    pooled: list[dict] = []
    for laps in laps_results:
        groups = laps.get("by_max_thrust_quartile")
        if not groups:
            continue
        if not pooled:
            pooled = [{"low": g["thrust_factor_low"], "high": g["thrust_factor_high"], "laps": 0, "episodes": 0} for g in groups]
        for total, g in zip(pooled, groups, strict=True):
            total["laps"] += g["laps"]
            total["episodes"] += g["episodes"]
    return pooled


def stitch_training_curve(run_dirs: list[Path]) -> dict:
    """Join the evaluations of consecutive training runs into one curve. Each run starts from the previous run's final
    policy, so its step count is added to the steps of the runs before it. Returns the steps (millions), the lap
    rate and the random-start rate of each evaluation, and the step at which each run after the first begins."""
    steps, laps, starts, boundaries = [], [], [], []
    offset = 0
    for index, run in enumerate(run_dirs):
        if index > 0:
            boundaries.append(offset / 1e6)
        for line in (run / "evals.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "lap_rate" not in row:  # the last line of a run is a "stop" record, not an evaluation
                continue
            steps.append((offset + row["global_step"]) / 1e6)
            laps.append(row["lap_rate"])
            starts.append(row["random_start_3_gates_rate"])
        offset += json.loads((run / "summary.json").read_text(encoding="utf-8"))["global_step"]
    return {"steps_m": steps, "lap_rate": laps, "random_start_rate": starts, "boundaries_m": boundaries}


def read_criterion(criterion_dir: Path) -> dict[str, dict[int, float]]:
    """Throughput in env steps per second from criterion's output folder (`target/criterion`), as
    `{group: {threads: steps_per_second}}`. Only the largest batch of each group is used: 16,384 drones for
    `batch_step` (1 thread is its `sequential` run) and 2,048 for `race_task_step`."""
    wanted = {"batch_step": "16384", "race_task_step": "2048"}
    out: dict[str, dict[int, float]] = {name: {} for name in wanted}
    for group, size in wanted.items():
        for folder in sorted((criterion_dir / group).glob(f"*/{size}")):
            new = folder / "new"
            if not (new / "estimates.json").is_file():
                continue
            kind = folder.parent.name  # "sequential" or "<n>_threads"
            threads = 1 if kind == "sequential" else int(kind.split("_")[0])
            seconds = json.loads((new / "estimates.json").read_text(encoding="utf-8"))["mean"]["point_estimate"] * 1e-9
            elements = json.loads((new / "benchmark.json").read_text(encoding="utf-8"))["throughput"]["Elements"]
            out[group][threads] = elements / seconds
    return {group: dict(sorted(values.items())) for group, values in out.items() if values}


def median_throughput(runs: list[dict[str, dict[int, float]]]) -> dict[str, dict[int, float]]:
    """The median over several benchmark runs, per group and thread count (`runs` is a list of `read_criterion` outputs).
    A laptop's throughput moves by 20% or more between runs, so the headline number is the median of three."""
    out: dict[str, dict[int, float]] = {}
    for group in sorted({g for run in runs for g in run}):
        threads = sorted({t for run in runs if group in run for t in run[group]})
        out[group] = {t: float(np.median([run[group][t] for run in runs if t in run.get(group, {})])) for t in threads}
    return out


def load_benchmark(path: Path) -> dict[str, dict[int, float]]:
    """The median throughput saved in a benchmark JSON file (`{"median": {group: {threads: steps_per_second}}}`)."""
    saved = json.loads(path.read_text(encoding="utf-8"))["median"]
    return {group: {int(t): float(v) for t, v in values.items()} for group, values in saved.items()}


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


def new_figure(width: float, height: float, rows: int = 1, cols: int = 1):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    for ax in axes.ravel():
        ax.set_facecolor("white")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, path: Path) -> Path:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def factor(x: float) -> str:
    """A thrust factor as short text: 0.9, 0.925, 1.0, 1.075 (no trailing zeros, at least one decimal)."""
    text = f"{x:.3f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def plot_laps(results: dict, path: Path) -> Path:
    """Laps completed by physics width: a bar per policy set (the mean of 3 seeds, a dot per seed) and the baseline."""
    fig, axes = new_figure(10.5, 4.8)
    ax = axes[0][0]
    width = 0.26
    bars_required = {0.0: 0.90, 1.0: 0.85}  # the handoff's bars (the Split-S, nominal and randomized)
    series = [(group, label, color) for group, label, color in POLICY_GROUPS] + [("baseline", f"Waypoint baseline, {BASELINE_SPEED:g} m/s", AQUA)]
    for k, (group, label, color) in enumerate(series):
        xs = np.arange(len(PHYSICS_WIDTHS)) + (k - 1) * width
        if group == "baseline":
            values = [baseline_row(results, "split_s", scale, BASELINE_SPEED)["lap_completion_rate"] for scale, _ in PHYSICS_WIDTHS]
            ax.bar(xs, values, width * 0.92, color=color, label=label)
        else:
            per_seed = [seed_rates(results, group, scale) for scale, _ in PHYSICS_WIDTHS]
            values = [float(np.mean(s)) for s in per_seed]
            ax.bar(xs, values, width * 0.92, color=color, label=label)
            for x, rates in zip(xs, per_seed, strict=True):
                ax.scatter([x] * len(rates), rates, s=14, color="white", edgecolor=TEXT, linewidth=0.8, zorder=3)
        for x, v in zip(xs, values, strict=True):
            ax.text(x, 1.035, percent(v), ha="center", va="bottom", fontsize=9, color=TEXT)
    for i, (scale, _) in enumerate(PHYSICS_WIDTHS):
        if scale in bars_required:
            ax.plot([i - 0.42, i + 0.42], [bars_required[scale]] * 2, color=TEXT, linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
            ax.text(i + 0.43, bars_required[scale], f"bar {percent(bars_required[scale])}", va="center", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(PHYSICS_WIDTHS)), [label for _, label in PHYSICS_WIDTHS])
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2), [percent(v) for v in np.arange(0, 1.01, 0.2)])
    ax.set_ylabel("laps completed from the start line")
    ax.set_title("Split-S laps completed by physics width (bar = mean of 3 seeds, dot = one seed)", loc="left")
    ax.legend(loc="lower left", frameon=False, ncols=3, bbox_to_anchor=(0, -0.3))
    policy_lap = np.mean([r["laps"]["lap_time_s"]["mean"] for r in results["policies"] if r["group"] == "split_s" and r["condition"] == "nominal physics"])
    baseline_lap = baseline_row(results, "split_s", 0.0, BASELINE_SPEED)["lap_time_s"]["mean"]
    ax.text(0, -0.43, f"The baseline is reliable but slow: its laps take {baseline_lap / policy_lap:.1f}x as long as the policies' ({baseline_lap:.1f} s against {policy_lap:.1f} s, nominal physics).",
            transform=ax.transAxes, fontsize=9, color=MUTED)
    return save(fig, path)


def plot_lap_time(results: dict, spec_speeds: list[float], path: Path) -> Path:
    """Mean lap time, the policies against the baseline at each fixed speed it flies reliably, on both tracks."""
    tracks = (("figure8", "nominal physics", "Figure-8"), ("split_s", "nominal physics", "Split-S"))
    fig, axes = new_figure(10.5, 4.2, cols=2)
    for ax, (group, condition, title) in zip(axes[0], tracks, strict=True):
        policy_times = [r["laps"]["lap_time_s"]["mean"] for r in results["policies"] if r["group"] == group and r["condition"] == condition]
        rows = [("Policy (mean of 3 seeds)", float(np.mean(policy_times)), BLUE)]
        for speed in reliable_speeds(results["baselines"], group, condition):
            b = next(x for x in results["baselines"] if (x["group"], x["condition"], x["speed"]) == (group, condition, speed))
            rows.append((f"Baseline, {speed:g} m/s", b["laps"]["lap_time_s"]["mean"], ORANGE))
        for y, (label, value, color) in enumerate(rows):
            ax.barh(y, value, height=0.62, color=color)
            ax.text(value + 0.3, y, f"{value:.1f} s", va="center", fontsize=9, color=TEXT)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_xlabel("mean lap time (s), completed laps")
        ax.set_xlim(0, max(r[1] for r in rows) * 1.18)
        failing = sorted(b["speed"] for b in results["baselines"]
                         if b["group"] == group and b["condition"] == condition and b["laps"]["lap_completion_rate"] < RELIABLE_LAP_RATE)
        note = f"faster baseline speeds complete under {percent(RELIABLE_LAP_RATE)} of laps (from {failing[0]:g} m/s)" if failing else "every flown baseline speed is reliable"
        ax.set_title(f"{title}, nominal physics", loc="left", pad=20)
        ax.text(0, 1.02, note, transform=ax.transAxes, va="bottom", fontsize=8, color=MUTED)
    return save(fig, path)


def plot_weak_motors(results: dict, path: Path) -> Path:
    """Laps completed by motor strength, weakest quarter first, at the three randomized physics widths."""
    widths = (1.0, 1.5, 2.0)
    fig, axes = new_figure(14.0, 4.6, cols=3)
    for ax, scale in zip(axes[0], widths, strict=True):
        sets = [(label, color, pooled_quartiles([r["laps"] for r in results["policies"] if r["group"] == group and r["laps"]["randomization_scale"] == scale]))
                for group, label, color in POLICY_GROUPS]
        sets.append((f"Baseline, {BASELINE_SPEED:g} m/s", AQUA, pooled_quartiles([baseline_row(results, "split_s", scale, BASELINE_SPEED)])))
        width = 0.26
        for k, (label, color, quarters) in enumerate(sets):
            xs = np.arange(4) + (k - 1) * width
            rates = [q["laps"] / q["episodes"] if q["episodes"] else 0.0 for q in quarters]
            ax.bar(xs, rates, width * 0.92, color=color, label=label)
            for x, r in zip(xs, rates, strict=True):
                ax.text(x, r + 0.015, f"{100 * r:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
        reference = sets[0][2]
        ax.set_xticks(range(4), [f"{factor(q['low'])}\nto {factor(q['high'])}" for q in reference], fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_yticks(np.arange(0, 1.01, 0.2), [percent(v) for v in np.arange(0, 1.01, 0.2)])
        ax.set_title(f"{scale:.1f}x the ranges", loc="left")
    axes[0][0].set_ylabel("laps completed")
    fig.suptitle("Laps completed by motor strength, randomized physics (3 seeds pooled)", x=0.01, y=0.97, ha="left", fontsize=11, fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.075, "each group of bars is a quarter of the motor-strength range: max thrust as a factor on nominal, weakest motors first",
             ha="center", fontsize=9.5, color=TEXT)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.84, bottom=0.30, wspace=0.12)
    return save(fig, path)


def plot_training(runs_dir: Path, path: Path) -> Path:
    """The Split-S training history of each seed: three runs back to back (nominal, randomized, randomized wider)."""
    stages = ("m6_s{s}_B", "m7_s{s}_B", "m7w_s{s}")
    fig, axes = new_figure(10.5, 6.2, rows=2)
    colors = {1: BLUE, 2: ORANGE, 3: AQUA}
    for seed in SEEDS:
        curve = stitch_training_curve([runs_dir / stage.format(s=seed) for stage in stages])
        for ax, key in zip(axes[:, 0], ("lap_rate", "random_start_rate"), strict=True):
            ax.plot(curve["steps_m"], curve[key], color=colors[seed], linewidth=1.8, label=f"seed {seed}")
    boundaries = stitch_training_curve([runs_dir / stage.format(s=1) for stage in stages])["boundaries_m"]
    names = ("nominal physics", "randomized, handoff ranges", "randomized, 1.5x the ranges")
    for ax in axes[:, 0]:
        for b in boundaries:
            ax.axvline(b, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_ylim(0, 1.05)
        ax.set_yticks(np.arange(0, 1.01, 0.2), [percent(v) for v in np.arange(0, 1.01, 0.2)])
    edges = [0.0, *boundaries]
    for edge, name in zip(edges, names, strict=True):
        axes[0][0].text(edge + 0.6, 1.08, name, fontsize=8.5, color=MUTED, va="bottom")
    axes[0][0].set_ylabel("laps from the start line")
    axes[1][0].set_ylabel("3 gates in a row, random starts")
    axes[1][0].set_xlabel("environment steps since the figure-8 policy (millions); each stage is scored under its own training physics")
    axes[0][0].legend(loc="lower right", frameon=False, ncols=3)
    return save(fig, path)


def plot_benchmark(bench: dict[str, dict[int, float]], path: Path) -> Path:
    """Throughput against threads: physics alone and the whole racing task, in millions of env steps per second."""
    fig, axes = new_figure(7.5, 4.4)
    ax = axes[0][0]
    labels = {"batch_step": ("Physics only (16,384 drones)", BLUE), "race_task_step": ("Racing task: gates, observation, reward, resets (2,048 drones)", ORANGE)}
    for group, (label, color) in labels.items():
        if group not in bench:
            continue
        threads = list(bench[group])
        values = [bench[group][t] / 1e6 for t in threads]
        ax.plot(threads, values, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white", label=label)
        for t, v in zip(threads, values, strict=True):
            # at each thread count the higher point's label goes above its point and the lower one's below, so they never meet
            others = [bench[g][t] / 1e6 for g in bench if g != group and t in bench[g]]
            above = all(v >= other for other in others)
            ax.text(t, v + (0.14 if above else -0.14), f"{v:.2f}", ha="center", va="bottom" if above else "top", fontsize=8.5, color=TEXT)
    ax.axhline(1.0, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)))
    ax.text(16.0, 1.06, "handoff target: 1 million", fontsize=8, color=MUTED, va="bottom", ha="right")
    ax.set_xscale("log", base=2)
    all_threads = sorted({t for g in bench.values() for t in g})
    ax.set_xticks(all_threads, [str(t) for t in all_threads])
    ax.minorticks_off()
    ax.set_xlabel("threads")
    ax.set_ylabel("millions of env steps per second\n(1 step = one 50 Hz policy step = 10 physics substeps)")
    ax.set_ylim(0, max(v for g in bench.values() for v in g.values()) / 1e6 * 1.12)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title("Simulator throughput, median of 3 runs (Intel i5-13450HX laptop, release build)", loc="left")
    return save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the README figures from the measurements.")
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "runs" / "m8" / "results.json")
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs", help="folder with the training run folders")
    parser.add_argument("--criterion", type=Path, default=REPO_ROOT / "target" / "criterion")
    parser.add_argument("--benchmark", type=Path, default=REPO_ROOT / "runs" / "m8" / "benchmark.json",
                        help="saved benchmark runs with their medians (used before the criterion folder, which holds only the last run)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "images")
    args = parser.parse_args()

    results = json.loads(args.results.read_text(encoding="utf-8"))
    speeds = sorted({b["speed"] for b in results["baselines"]})
    written = [plot_laps(results, args.out / "results_laps.png"),
               plot_lap_time(results, speeds, args.out / "results_lap_time.png"),
               plot_weak_motors(results, args.out / "results_weak_motors.png"),
               plot_training(args.runs, args.out / "results_training.png")]
    bench = load_benchmark(args.benchmark) if args.benchmark.is_file() else read_criterion(args.criterion)
    if bench:
        written.append(plot_benchmark(bench, args.out / "results_benchmark.png"))
    else:
        print("no criterion output found: run `cargo bench -p quadsim` for the benchmark figure")
    for path in written:
        print("wrote", path)


if __name__ == "__main__":
    main()
