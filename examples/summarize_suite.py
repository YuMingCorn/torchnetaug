"""Summarize the focused suite written by examples/run_colab_suite.sh.

    uv run python examples/summarize_suite.py [--plot docs/figures] [runs/colab/focused_suite.jsonl ...]

Prints three tables:
1. test accuracy, train accuracy and minutes for each arm (mean and standard deviation);
2. paired per-seed differences of test accuracy against two references, with a 95%
   confidence interval (Student t) and the verdict of the rule that the experiment plan
   fixes in advance. The references are the baseline with the same number of epochs and
   the long baselines that use about the same GPU time;
3. the ablation comparisons of the plan (sorting, importance, widened groups, distillation).

``--seeds`` keeps only the given seeds, for example the confirmation seeds 3 to 7.
``--plot`` writes ``focused_suite.png`` to the given directory.
"""

import argparse
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from summarize import mean_ci

ARM_ORDER = [
    "baseline",
    "baseline_long",
    "inner_nosort",
    "inner_l1",
    "inner_gamma",
    "all_nosort",
    "all_l1",
    "distill",
]
ABLATION_PAIRS = [
    ("inner_l1", "inner_nosort"),
    ("inner_gamma", "inner_nosort"),
    ("inner_gamma", "inner_l1"),
    ("all_nosort", "inner_nosort"),
    ("all_l1", "inner_l1"),
    ("distill", "inner_l1"),
]
PRACTICAL_GAIN_POINTS = 0.5
EXTEND_THRESHOLD_POINTS = 0.3
LONG_BASELINE_COLOR = "#104281"
ALL_SCOPE_COLOR = "#b84a39"
DISTILL_COLOR = "#1d8a5c"


def arm_of(record: dict, short_epochs: int) -> str:
    """Name of the suite arm that produced ``record``."""
    if record["method"] == "baseline":
        return "baseline" if record["epochs"] == short_epochs else f"baseline_long({record['epochs']})"
    if record["method"] == "inplace_distill":
        return "distill"
    scope = record.get("widen_scope", "all")
    if not record.get("sort_every"):
        return f"{scope}_nosort"
    metric = "gamma" if record.get("sort_metric") == "bn_gamma" else "l1"
    return f"{scope}_{metric}"


def load_arms(paths: list[str], short_epochs: int, seeds: list[int] | None = None) -> dict[str, dict[int, dict]]:
    """Group records by arm name, then by seed. The first record of a seed wins.

    Records shorter than ``short_epochs`` (for example 1-epoch smoke tests) are skipped, so
    that they do not become references. Only baselines may be longer. With ``seeds``, other
    seeds are skipped.
    """
    arms: dict[str, dict[int, dict]] = defaultdict(dict)
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                too_short = record["epochs"] < short_epochs
                too_long = record["epochs"] > short_epochs and record["method"] != "baseline"
                if too_short or too_long or (seeds is not None and record["seed"] not in seeds):
                    continue
                arms[arm_of(record, short_epochs)].setdefault(record["seed"], record)
    return arms


def arm_rank(arm_name: str) -> tuple[int, str]:
    """Sort key that follows ``ARM_ORDER`` and puts unknown arms last."""
    stem = arm_name.split("(")[0]
    position = ARM_ORDER.index(stem) if stem in ARM_ORDER else len(ARM_ORDER)
    return position, arm_name


def mean_std(values: list[float], scale: float = 1.0) -> str:
    """Mean and standard deviation as text."""
    if len(values) < 2:
        return f"{values[0] * scale:.2f}"
    return f"{statistics.mean(values) * scale:.2f} ± {statistics.stdev(values) * scale:.2f}"


def verdict_of(differences: list[float]) -> str:
    """Verdict of the rule fixed in advance for a list of paired differences (fractions)."""
    if len(differences) < 2:
        return "n/a"
    mean_points, half_width = mean_ci(differences)
    if mean_points - half_width > 0:
        return "gain"
    if mean_points + half_width < PRACTICAL_GAIN_POINTS:
        return "no practical gain"
    if mean_points >= EXTEND_THRESHOLD_POINTS:
        return "undecided, extend seeds"
    return "undecided"


def paired_row(arm_runs: dict[int, dict], reference_runs: dict[int, dict]) -> str:
    """Paired difference of test accuracy against ``reference_runs`` as table cells."""
    seeds = sorted(set(arm_runs) & set(reference_runs))
    differences = [arm_runs[seed]["test_acc"] - reference_runs[seed]["test_acc"] for seed in seeds]
    if len(differences) < 2:
        return "n/a | n/a"
    mean_points, half_width = mean_ci(differences)
    interval = f"{mean_points:+.2f} [{mean_points - half_width:+.2f}, {mean_points + half_width:+.2f}]"
    return f"{interval} | {verdict_of(differences)}"


def arm_style(arm_name: str, alone_color: str, netaug_color: str) -> tuple[str, str]:
    """Return color and marker for one suite arm."""
    if arm_name == "baseline":
        return alone_color, "s"
    if arm_name.startswith("baseline_long"):
        return LONG_BASELINE_COLOR, "*"
    if arm_name == "distill":
        return DISTILL_COLOR, "D"
    if arm_name.startswith("all_"):
        return ALL_SCOPE_COLOR, "^"
    return netaug_color, "o"


def exported_width_means(arm_runs: dict[int, dict], width_key: str) -> float | None:
    """Return mean exported test accuracy in percent for ``width_key``, or None."""
    values: list[float] = []
    for record in arm_runs.values():
        width_map = record.get("width_acc", {})
        if width_key not in width_map:
            continue
        entry = width_map[width_key]
        accuracy = entry["export_test_acc"] if "export_test_acc" in entry else entry["test_acc"]
        values.append(accuracy * 100.0)
    if not values:
        return None
    return statistics.mean(values)


def plot_suite(arms: dict[str, dict[int, dict]], out_dir: Path) -> Path | None:
    """Plot base accuracy vs GPU time and exported width accuracy to ``focused_suite.png``."""
    import matplotlib.pyplot as plt
    from plot_results import ALONE, INK, MUTED, NETAUG, save, spread_label_positions

    arm_names = sorted(arms, key=arm_rank)
    if not arm_names:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    figure, (time_axis, width_axis) = plt.subplots(
        1,
        2,
        figsize=(10.6, 4.3),
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    seed_counts = {len(arms[name]) for name in arm_names}
    seed_label = "1 seed" if seed_counts == {1} else f"{min(seed_counts)}-{max(seed_counts)} seeds"
    if len(seed_counts) == 1 and next(iter(seed_counts)) > 1:
        seed_label = f"{next(iter(seed_counts))} seeds"

    baseline_acc = (
        statistics.mean(run["test_acc"] for run in arms["baseline"].values()) * 100.0 if "baseline" in arms else None
    )
    long_names = [name for name in arm_names if name.startswith("baseline_long")]
    long_acc = (
        statistics.mean(run["test_acc"] for run in arms[long_names[0]].values()) * 100.0 if long_names else None
    )

    if baseline_acc is not None:
        time_axis.axhline(baseline_acc, color=ALONE, linestyle=":", linewidth=1.1, alpha=0.8)
    if long_acc is not None:
        time_axis.axhline(long_acc, color=LONG_BASELINE_COLOR, linestyle="--", linewidth=1.2, alpha=0.85)

    points: list[tuple[str, float, float, float, str, str]] = []
    all_acc_values: list[float] = []
    for arm_name in arm_names:
        runs = [arms[arm_name][seed] for seed in sorted(arms[arm_name])]
        mean_minutes = statistics.mean(run["minutes"] for run in runs)
        mean_acc, half_width = mean_ci([run["test_acc"] for run in runs])
        color, marker = arm_style(arm_name, ALONE, NETAUG)
        marker_size = 9.0 if marker == "*" else 6.5
        error_bar = None if math.isnan(half_width) else half_width
        time_axis.errorbar(
            mean_minutes,
            mean_acc,
            yerr=error_bar,
            fmt=marker,
            color=color,
            markersize=marker_size,
            elinewidth=1.4,
            zorder=4,
        )
        points.append((arm_name, mean_minutes, mean_acc, 0.0 if math.isnan(half_width) else half_width, color, marker))
        all_acc_values.append(mean_acc)

    max_minutes = max(item[1] for item in points)
    acc_span = max(all_acc_values) - min(all_acc_values) if len(all_acc_values) > 1 else 2.0
    min_label_gap = max(0.32, acc_span * 0.12)

    clustered = [item for item in points if 15.0 <= item[1] <= 23.0 and not item[0].startswith("baseline")]
    separate = [item for item in points if item not in clustered]

    for arm_name, mean_minutes, mean_acc, _half, color, _marker in separate:
        if arm_name == "distill":
            x_offset, y_offset, alignment = (0, 10, "center")
        elif arm_name.startswith("baseline_long"):
            x_offset, y_offset, alignment = (8, 7, "left")
        else:
            x_offset, y_offset, alignment = (6, 7, "left")
        time_axis.annotate(
            f"{arm_name} ({mean_acc:.2f}%)",
            (mean_minutes, mean_acc),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha=alignment,
            va="center",
            fontsize=8,
            color=color,
        )

    if clustered:
        placed_y = spread_label_positions([item[2] for item in clustered], min_label_gap)
        label_x = max(item[1] for item in clustered) + max_minutes * 0.06
        for (arm_name, mean_minutes, mean_acc, _half, color, _marker), target_y in zip(clustered, placed_y):
            time_axis.annotate(
                f"{arm_name} ({mean_acc:.2f}%)",
                xy=(mean_minutes, mean_acc),
                xytext=(label_x, target_y),
                ha="left",
                va="center",
                fontsize=8,
                color=color,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.7, "shrinkA": 2, "shrinkB": 4},
            )

    time_axis.set_xlim(0, max_minutes * 1.24)
    y_pad = max(0.45, acc_span * 0.22)
    time_axis.set_ylim(min(all_acc_values) - y_pad, max(all_acc_values) + y_pad)
    time_axis.set_xlabel("GPU time (minutes)")
    time_axis.set_ylabel("Base test accuracy (%)")
    time_axis.set_title(f"Base accuracy vs GPU time ({seed_label})", pad=16)

    y_positions = list(range(len(arm_names)))[::-1]
    width_values: list[float] = []
    if baseline_acc is not None:
        width_axis.axvline(baseline_acc, color=ALONE, linestyle=":", linewidth=1.1, alpha=0.8)
    if long_acc is not None:
        width_axis.axvline(long_acc, color=LONG_BASELINE_COLOR, linestyle="--", linewidth=1.2, alpha=0.85)

    for y_pos, arm_name in zip(y_positions, arm_names):
        runs = arms[arm_name]
        base_acc = statistics.mean(run["test_acc"] for run in runs.values()) * 100.0
        width2_acc = exported_width_means(runs, "2")
        width3_acc = exported_width_means(runs, "3")
        color, _marker = arm_style(arm_name, ALONE, NETAUG)
        row_values = [val for val in (base_acc, width2_acc, width3_acc) if val is not None]
        width_values.extend(row_values)
        if len(row_values) > 1:
            width_axis.plot([min(row_values), max(row_values)], [y_pos, y_pos], color=MUTED, linewidth=1.3, zorder=2)

        width_axis.scatter([base_acc], [y_pos], color=color, marker="o", s=44, zorder=4)
        if width2_acc is not None:
            width_axis.scatter(
                [width2_acc],
                [y_pos],
                facecolor="white",
                edgecolor=color,
                linewidth=1.5,
                marker="^",
                s=46,
                zorder=4,
            )
        if width3_acc is not None:
            width_axis.scatter(
                [width3_acc],
                [y_pos],
                facecolor="white",
                edgecolor=color,
                linewidth=1.5,
                marker="s",
                s=42,
                zorder=4,
            )

    legend_handles = [
        plt.Line2D([], [], color="none", marker="o", markerfacecolor=INK, markeredgecolor=INK, markersize=6, label="×1 base"),
        plt.Line2D([], [], color="none", marker="^", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.4, markersize=6.5, label="×2 export"),
        plt.Line2D([], [], color="none", marker="s", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.4, markersize=6, label="×3 export"),
    ]

    x_span = max(width_values) - min(width_values) if len(width_values) > 1 else 2.0
    width_axis.set_xlim(min(width_values) - max(0.45, x_span * 0.14), max(width_values) + max(0.45, x_span * 0.12))
    width_axis.set_ylim(-0.6, len(arm_names) - 0.25)
    width_axis.set_yticks(y_positions, arm_names)
    width_axis.set_xlabel("Test accuracy (%)")
    width_axis.set_title("Base and exported widths", pad=16)
    width_axis.legend(
        handles=legend_handles,
        loc="upper left",
        fontsize=8,
        frameon=True,
        facecolor="#fcfcfb",
        edgecolor="#e6e5e0",
    )

    top_y = len(arm_names) - 0.18
    if baseline_acc is not None:
        width_axis.text(baseline_acc, top_y, "40 ep", ha="center", va="bottom", fontsize=7.5, color=ALONE)
    if long_acc is not None:
        width_axis.text(long_acc, top_y, "110 ep", ha="center", va="bottom", fontsize=7.5, color=LONG_BASELINE_COLOR)

    figure.suptitle(
        f"Focused suite: stride-8 MobileNetV2 0.35 on CIFAR-100 ({seed_label})",
        fontsize=11,
        color=INK,
        y=1.02,
    )
    figure.tight_layout()
    save(figure, out_dir, "focused_suite.png")
    return out_dir / "focused_suite.png"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["runs/colab/focused_suite.jsonl"])
    parser.add_argument("--epochs", type=int, default=40, help="epochs of the short runs")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="keep only these seeds")
    parser.add_argument("--plot", type=Path, default=None, help="write focused_suite.png to this directory")
    parsed_args = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    arms = load_arms(parsed_args.paths, parsed_args.epochs, parsed_args.seeds)
    arm_names = sorted(arms, key=arm_rank)

    print("| arm | seeds | test acc (%) | train acc (%) | minutes |")
    print("|---|---|---|---|---|")
    for arm_name in arm_names:
        runs = [arms[arm_name][seed] for seed in sorted(arms[arm_name])]
        print(
            f"| {arm_name} | {len(runs)} "
            f"| {mean_std([run['test_acc'] for run in runs], 100.0)} "
            f"| {mean_std([run['train_acc'] for run in runs], 100.0)} "
            f"| {mean_std([run['minutes'] for run in runs])} |"
        )

    long_names = [arm_name for arm_name in arm_names if arm_name.startswith("baseline_long")]
    references = ["baseline", *long_names]
    print()
    header = " | ".join(f"vs {reference} (points) | verdict" for reference in references)
    print(f"| arm | {header} |")
    print("|---|" + "---|---|" * len(references))
    for arm_name in arm_names:
        if arm_name == "baseline":
            continue
        cells = [
            "n/a | n/a" if reference == arm_name else paired_row(arms[arm_name], arms.get(reference, {}))
            for reference in references
        ]
        print(f"| {arm_name} | " + " | ".join(cells) + " |")

    print()
    print("| ablation | difference (points) | verdict |")
    print("|---|---|---|")
    for arm_name, reference in ABLATION_PAIRS:
        if arm_name in arms and reference in arms:
            print(f"| {arm_name} vs {reference} | {paired_row(arms[arm_name], arms[reference])} |")

    if parsed_args.plot is not None:
        plot_suite(arms, parsed_args.plot)


if __name__ == "__main__":
    main()
