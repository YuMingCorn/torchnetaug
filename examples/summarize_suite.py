"""Summarize the focused suite written by examples/run_colab_suite.sh.

    uv run python examples/summarize_suite.py [runs/colab/focused_suite.jsonl ...]

Prints three tables:
1. test accuracy, train accuracy and minutes for each arm (mean and standard deviation);
2. paired per-seed differences of test accuracy against two references, with a 95%
   confidence interval (Student t) and the verdict of the rule that the experiment plan
   fixes in advance. The references are the baseline with the same number of epochs and
   the long baselines that use about the same GPU time;
3. the ablation comparisons of the plan (sorting, importance, widened groups, distillation).

``--seeds`` keeps only the given seeds, for example the confirmation seeds 3 to 7.
"""

import argparse
import io
import json
import statistics
import sys
from collections import defaultdict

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["runs/colab/focused_suite.jsonl"])
    parser.add_argument("--epochs", type=int, default=40, help="epochs of the short runs")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="keep only these seeds")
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


if __name__ == "__main__":
    main()
