"""Report the channel-sorting ablation written by examples/sort_ablation.py.

    uv run python examples/sort_report.py [--lang {zh,en}] [--plot DIR] [results.jsonl ...]

Prints one Markdown table to stdout, one row per (model, setting): test accuracy, the
difference against ``all`` and against ``none`` (paired by seed, percentage points, with the
95% confidence interval when there is more than one seed), the
accuracy of each exported wider model, and what the sort log recorded (number of sorts,
groups whose order changed, groups that differ from the default sort, channels moved into
the base model, and the largest change of the max-width output). With more than one seed,
values are means and the table has a column n.

``--plot DIR`` also writes DIR/sort_ablation.png: one panel per model, the test accuracy
difference against ``all`` for each setting.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sort_ablation import SETTINGS
from summarize import is_width, mean_ci

DEFAULTS = {"sort_every": 0, "sort_scope": "all", "sort_agg": "sum", "sort_opt": "permute"}
FLAGS = {"--sort-every": "sort_every", "--sort-scope": "sort_scope", "--sort-agg": "sort_agg", "--sort-opt": "sort_opt"}
REF, NONE = "all", "none"

HEADERS = {
    "zh": {
        "model": "模型",
        "setting": "設定",
        "n": "n",
        "test": "test acc (%)",
        "vs_ref": "對 all（百分點）",
        "vs_none": "對 none（百分點）",
        "export": "匯出 ×{w}",
        "sorts": "排序次數",
        "changed": "每次排序改變順序的群組",
        "diff": "每次排序與預設排序不同的群組",
        "moved": "移入 base 的通道（全部排序合計）",
        "out": "最大寬度輸出的最大變化",
        "minutes": "分鐘",
        "caption": "{ds}，{ep} epoch，seed {seeds}。",
        "mean": "數值是 {n} 個 seed 的平均；差異是同 seed 配對相減後的平均與 95% 信賴區間（t 分布）。",
    },
    "en": {
        "model": "model",
        "setting": "setting",
        "n": "n",
        "test": "test acc (%)",
        "vs_ref": "vs all (points)",
        "vs_none": "vs none (points)",
        "export": "exported ×{w}",
        "sorts": "sorts",
        "changed": "groups reordered per sort",
        "diff": "groups different from the default sort, per sort",
        "moved": "channels moved into base (all sorts)",
        "out": "max change of the max-width output",
        "minutes": "minutes",
        "caption": "{ds}, {ep} epochs, seed {seeds}.",
        "mean": "Values are means over {n} seeds; differences are means of the per-seed paired differences, with the 95% confidence interval (t distribution).",
    },
}
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}


def flags_of(args: list[str]) -> tuple:
    """(sort_every > 0, scope, agg, opt) for a list of cifar_netaug.py sort flags."""
    values = dict(DEFAULTS)
    for flag, value in zip(args[::2], args[1::2]):
        values[FLAGS[flag]] = int(value) if flag == "--sort-every" else value
    if not values["sort_every"]:
        return (False, "all", "sum", "permute")
    return (True, values["sort_scope"], values["sort_agg"], values["sort_opt"])


NAMES = {flags_of(args): name for name, args in SETTINGS.items()}
ORDER = list(SETTINGS)


def setting_of(record: dict) -> str | None:
    """Return the sort_ablation.py setting name of a record, or None outside the ablation."""
    if record.get("method") != "netaug" or record.get("sort_every", 0) not in (0, 1):
        return None
    if not record.get("sort_every"):
        return NONE
    key = (True, record.get("sort_scope", "all"), record.get("sort_agg", "sum"), record.get("sort_opt", "permute"))
    return NAMES.get(key)


def load(paths) -> dict:
    """Group records by (dataset, model, epochs) and then setting; keep one record per seed."""
    groups: dict = defaultdict(lambda: defaultdict(list))
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                setting = setting_of(record)
                if setting is None:
                    print(f"skipped a record outside the ablation ({path})", file=sys.stderr)
                    continue
                rows = groups[(record["dataset"], record["model"], record["epochs"])][setting]
                if any(existing["seed"] == record["seed"] for existing in rows):
                    print(
                        f"skipped a second run of seed {record['seed']} for {record['model']} {setting} ({path})",
                        file=sys.stderr,
                    )
                    continue
                rows.append(record)
    return groups


def paired_diff(records: list[dict], refs: list[dict]) -> tuple[float, float] | None:
    """Return mean and 95% half-width of the per-seed test accuracy difference (points), or None."""
    ref_by_seed = {ref["seed"]: ref["test_acc"] for ref in refs}
    diffs = [record["test_acc"] - ref_by_seed[record["seed"]] for record in records if record["seed"] in ref_by_seed]
    return mean_ci(diffs) if diffs else None


def signed(x: float) -> str:
    return f"{x:+.2f}".replace("-", "−")


def short(x: float) -> str:
    """Format one decimal place without a trailing .0."""
    return f"{x:.1f}".removesuffix(".0")


def per_sort(records: list[dict], field: str) -> float | None:
    values = [entry[field] for record in records for entry in record.get("sort_log", []) if field in entry]
    return statistics.mean(values) if values else None


def table(groups: dict, lang: str) -> str:
    header = HEADERS[lang]
    facets = sorted(groups)
    seeds = sorted({record["seed"] for facet in facets for records in groups[facet].values() for record in records})
    many = any(len(records) > 1 for facet in facets for records in groups[facet].values())
    widths = sorted(
        {
            width_key
            for facet in facets
            for records in groups[facet].values()
            for record in records
            for width_key in record.get("width_acc", {})
            if is_width(width_key) and float(width_key) > 1
        },
        key=float,
    )
    one_facet = len({(dataset, epochs) for dataset, _, epochs in facets}) == 1

    head = [header["model"], header["setting"]] + ([header["n"]] if many else [])
    head += [header["test"], header["vs_ref"], header["vs_none"]]
    head += [header["export"].format(w=f"{float(width_key):g}") for width_key in widths]
    head += [header["sorts"], header["changed"], header["diff"], header["moved"], header["out"], header["minutes"]]
    lines = []
    if one_facet and facets:
        dataset, _, epochs = facets[0]
        lines.append(header["caption"].format(ds=DATASETS.get(dataset, dataset), ep=epochs, seeds=", ".join(map(str, seeds))))
        if many:
            lines.append(header["mean"].format(n=len(seeds)))
        lines.append("")
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for facet in facets:
        dataset, model, epochs = facet
        name = model if one_facet else f"{model} ({DATASETS.get(dataset, dataset)}, {epochs} ep)"
        by_setting = groups[facet]
        for setting in [item for item in ORDER if item in by_setting]:
            records = sorted(by_setting[setting], key=lambda item: item["seed"])
            cells = [name, f"`{setting}`"] + ([str(len(records))] if many else [])
            cells.append(f"{statistics.mean(record['test_acc'] for record in records) * 100:.2f}")
            for ref in (REF, NONE):
                diff_stats = None if setting == ref else paired_diff(records, by_setting.get(ref, []))
                if diff_stats is None:
                    cells.append("—")
                elif many and not math.isnan(diff_stats[1]):
                    cells.append(
                        f"{signed(diff_stats[0])} [{signed(diff_stats[0] - diff_stats[1])}, {signed(diff_stats[0] + diff_stats[1])}]"
                    )
                else:
                    cells.append(signed(diff_stats[0]))
            for width_key in widths:
                vals = [
                    record["width_acc"][width_key].get("export_test_acc", record["width_acc"][width_key]["test_acc"])
                    for record in records
                    if width_key in record.get("width_acc", {})
                ]
                cells.append(f"{statistics.mean(vals) * 100:.2f}" if vals else "—")
            sorts = [len(record.get("sort_log", [])) for record in records]
            cells.append(f"{statistics.mean(sorts):g}")
            changed, groups_in, diff = (per_sort(records, field) for field in ("sorted_groups", "groups", "diff_from_default"))
            cells.append("—" if changed is None or groups_in is None else f"{short(changed)} / {short(groups_in)}")
            cells.append("—" if diff is None else short(diff))
            logged = [record for record in records if record.get("sort_log")]
            moved = [
                sum(entry["moved_into_base"] for entry in record["sort_log"])
                for record in logged
                if all("moved_into_base" in entry for entry in record["sort_log"])
            ]
            cells.append(short(statistics.mean(moved)) if moved else "—")
            outs = [entry["max_abs_diff"] for record in logged for entry in record["sort_log"] if "max_abs_diff" in entry]
            cells.append(f"{max(outs):.1e}" if outs else "—")
            cells.append(f"{statistics.mean(record['minutes'] for record in records):.1f}")
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(groups: dict, out: Path) -> Path | None:
    """Plot one panel per model showing test accuracy difference against ``all`` for each setting."""
    from plot_results import ALONE, INK2, MUTED, NETAUG, THRESHOLD, panels, save

    facets = [facet for facet in sorted(groups) if REF in groups[facet]]
    if not facets:
        print(f"no figure: no model has the reference setting {REF!r}", file=sys.stderr)
        return None
    rows = max(len(groups[facet]) for facet in facets)
    fig, axes = panels(len(facets), panel_width=4.8, panel_height=max(2.4, 0.36 * rows + 1.2))
    one_facet = len({(dataset, epochs) for dataset, _, epochs in facets}) == 1
    for axis, facet in zip(axes, facets):
        dataset, model, epochs = facet
        by_setting = groups[facet]
        settings = [item for item in ORDER if item in by_setting]
        y_positions = list(range(len(settings)))[::-1]
        min_bound = -THRESHOLD * 2
        max_bound = THRESHOLD * 2
        for y, setting in zip(y_positions, settings):
            if setting == REF:
                axis.annotate(
                    "reference",
                    (THRESHOLD, y),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=INK2,
                )
                continue
            diff_stats = paired_diff(by_setting[setting], by_setting[REF])
            if diff_stats is None:
                continue
            mean_val, half_width = diff_stats
            half_width = 0.0 if math.isnan(half_width) else half_width
            min_bound = min(min_bound, mean_val - half_width)
            max_bound = max(max_bound, mean_val + half_width)
            color = ALONE if setting == NONE else NETAUG
            axis.barh(y, mean_val, height=0.6, color=color, xerr=half_width or None, ecolor=INK2)
            label_x = mean_val + half_width if mean_val >= 0 else mean_val - half_width
            axis.annotate(
                signed(mean_val),
                (label_x, y),
                xytext=(4 if mean_val >= 0 else -4, 0),
                textcoords="offset points",
                ha="left" if mean_val >= 0 else "right",
                va="center",
                fontsize=8,
                color=INK2,
            )
        axis.axvline(0, color=MUTED, linewidth=1)
        for threshold_x in (-THRESHOLD, THRESHOLD):
            axis.axvline(threshold_x, color=MUTED, linewidth=1, linestyle="--")
        data_span = max(max_bound - min_bound, THRESHOLD * 4)
        axis.set_xlim(min_bound - 0.30 * data_span, max_bound + 0.34 * data_span)
        axis.set_yticks(y_positions, settings)
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("test accuracy difference against all (points)")
        seed_count = len({record["seed"] for records in by_setting.values() for record in records})
        where = "" if one_facet else f", {DATASETS.get(dataset, dataset)}, {epochs} epochs"
        axis.set_title(f"{model}{where} (n={seed_count})")
    dataset, _, epochs = facets[0]
    head = f"{DATASETS.get(dataset, dataset)}, {epochs} epochs: " if one_facet else ""
    many = any(len(records) > 1 for facet in facets for records in groups[facet].values())
    stat = "paired by seed, mean and 95% CI; " if many else ""
    fig.suptitle(
        f"{head}channel-sorting ablation ({stat}blue: no sorting; dashed lines at ±{THRESHOLD:g} points)", y=1.02
    )
    fig.subplots_adjust(wspace=0.45)
    out.mkdir(parents=True, exist_ok=True)
    save(fig, out, "sort_ablation.png")
    return out / "sort_ablation.png"


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["runs/sort_ablation.jsonl"])
    parser.add_argument("--lang", default="zh", choices=list(HEADERS), help="language of the header row")
    parser.add_argument("--plot", metavar="DIR", default=None, help="also write DIR/sort_ablation.png")
    args = parser.parse_args()
    groups = load(args.paths)
    if not groups:
        sys.exit("no ablation records in " + ", ".join(args.paths))
    print(table(groups, args.lang))
    if args.plot:
        saved_stdout, sys.stdout = sys.stdout, sys.stderr
        try:
            plot(groups, Path(args.plot))
        finally:
            sys.stdout = saved_stdout


if __name__ == "__main__":
    main()
