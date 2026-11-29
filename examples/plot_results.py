"""Plot CIFAR results written by cifar_netaug.py (the same grouping as summarize.py).

    uv run python examples/plot_results.py [--out runs/plots] [--variant LABEL] [--ref-epochs N] results.jsonl ...

Writes PNG files to --out:
- acc_vs_params.png      test accuracy against parameter count: plain models trained alone
                         at several widths, NetAug base models, and the wider models
                         exported from NetAug (one panel per dataset and epoch count;
                         the NetAug configuration is --variant, default "netaug");
- acc_vs_width_mult.png  test accuracy against width multiplier, for each NetAug base width:
                         the exported NetAug model next to the same architecture trained alone;
- paired_diff.png        per-seed difference against the reference baseline (test and train
                         accuracy), mean and 95% confidence interval; the dashed line at +0.5
                         points is the "material effect" threshold;
- gradient.png           cosine and norm ratio of the augmented-network gradient against the
                         base gradient on the base weights, per epoch (runs with --grad-log-every).
A figure is skipped when the files hold no data for it.
"""

import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import is_width, load, mean_ci, paired

ALONE, NETAUG = "#2a78d6", "#eb6834"
ORDINAL = ["#86b6ef", "#2a78d6", "#104281"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
THRESHOLD = 0.5

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK2,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "font.size": 9,
        "axes.titlesize": 10,
        "legend.frameon": False,
        "errorbar.capsize": 0,
    }
)


def acc(records, key="test_acc"):
    return mean_ci([record[key] for record in records])


def exported(records, width_key):
    """(params, mean, ci, count) of the model exported at width multiplier width_key, or None."""
    matched = [record for record in records if width_key in record.get("width_acc", {})]
    if not matched:
        return None
    metric_key = (
        "export_test_acc"
        if all("export_test_acc" in record["width_acc"][width_key] for record in matched)
        else "test_acc"
    )
    mean_val, half_width = mean_ci([record["width_acc"][width_key][metric_key] for record in matched])
    return matched[0]["width_acc"][width_key]["params"], mean_val, half_width, len(matched)


def bar(axis, x, mean_val, half_width, color, **kwargs):
    """Draw a point with a 95% confidence bar (no bar for a single seed)."""
    axis.errorbar(
        x,
        mean_val,
        yerr=None if math.isnan(half_width) else half_width,
        color=color,
        fmt="o",
        elinewidth=1.5,
        **kwargs,
    )


def label_end(axis, x, y, text, color=INK2):
    axis.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=color)


def spread_label_positions(values: list[float], min_gap: float) -> list[float]:
    """Return y-positions separated by at least min_gap while preserving order."""
    if len(values) <= 1:
        return list(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    placed = [pair[1] for pair in indexed]
    for idx in range(1, len(placed)):
        if placed[idx] - placed[idx - 1] < min_gap:
            placed[idx] = placed[idx - 1] + min_gap
    shift = (sum(pair[1] for pair in indexed) - sum(placed)) / len(placed)
    placed = [pos + shift for pos in placed]
    result = [0.0] * len(values)
    for (orig_idx, _), pos in zip(indexed, placed):
        result[orig_idx] = pos
    return result


def log_ticks(axis, values):
    """Set ticks at 1, 2, and 5 times powers of ten inside the data range, labelled 20k, 1M, ..."""
    low_bound, high_bound = min(values) / 1.15, max(values) * 1.15
    ticks = [
        mult * 10**exp
        for exp in range(2, 9)
        for mult in (1, 2, 5)
        if low_bound <= mult * 10**exp <= high_bound
    ]
    axis.set_xlim(low_bound, high_bound)
    axis.set_xticks(ticks, [f"{tick / 1e6:g}M" if tick >= 1e6 else f"{tick / 1e3:g}k" for tick in ticks])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_minor_formatter(NullFormatter())


def save(fig, out_dir, name):
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def panels(count, panel_width=4.2, panel_height=3.4):
    cols = min(count, 3)
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(panel_width * cols, panel_height * rows), squeeze=False)
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    return fig, list(axes.flat[:count])


def plot_acc_vs_params(groups, out_dir, variant):
    facets = sorted(
        {(dataset, model, epochs) for (dataset, model, epochs, _bw, label) in groups if label == variant}
        | {
            (dataset, model, epochs)
            for (dataset, model, epochs, _bw, label) in groups
            if label == "baseline"
            and sum(key[:3] == (dataset, model, epochs) and key[4] == "baseline" for key in groups) > 1
        }
    )
    if not facets:
        return
    fig, axes = panels(len(facets))
    for axis, (dataset, model, epochs) in zip(axes, facets):
        alone = sorted(
            (records[0]["params"], *acc(records))
            for (rec_ds, rec_model, rec_ep, _bw, rec_label), records in groups.items()
            if (rec_ds, rec_model, rec_ep, rec_label) == (dataset, model, epochs, "baseline")
        )
        if alone:
            axis.plot([pt[0] for pt in alone], [pt[1] for pt in alone], color=ALONE, label="trained alone")
            for params, mean_val, half_width in alone:
                bar(axis, params, mean_val, half_width, ALONE)
        bases = sorted(
            base_width
            for (rec_ds, rec_model, rec_ep, base_width, rec_label) in groups
            if (rec_ds, rec_model, rec_ep, rec_label) == (dataset, model, epochs, variant)
        )
        base_pts = []
        for i, base_width in enumerate(bases):
            records = groups[(dataset, model, epochs, base_width, variant)]
            mean_val, half_width = acc(records)
            base_pts.append((records[0]["params"], mean_val))
            widths = sorted(
                {
                    width_key
                    for record in records
                    for width_key in record.get("width_acc", {})
                    if is_width(width_key) and float(width_key) > 1
                },
                key=float,
            )
            exported_pts = [exported(records, width_key) for width_key in widths]
            exported_pts = [point for point in exported_pts if point is not None]
            if exported_pts:
                axis.plot(
                    [records[0]["params"]] + [point[0] for point in exported_pts],
                    [mean_val] + [point[1] for point in exported_pts],
                    color=NETAUG,
                    linestyle="--",
                    linewidth=1.5,
                    label="wider models exported from NetAug" if i == 0 else None,
                )
                for params, point_mean, point_half, _count in exported_pts:
                    bar(axis, params, point_mean, point_half, NETAUG, mfc=SURFACE, mew=1.5)
            bar(axis, records[0]["params"], mean_val, half_width, NETAUG, zorder=3)
        if base_pts:
            axis.plot(*zip(*base_pts), color=NETAUG, label=f"{variant} base model", zorder=3)
        axis.set_xscale("log")
        log_ticks(axis, [val for line in axis.get_lines() for val in line.get_xdata()])
        axis.set_xlabel("parameters (log scale)")
        axis.set_ylabel("test accuracy (%)")
        axis.set_title(f"{dataset}, {model}, {epochs} epochs")
        axis.legend(loc="lower right", fontsize=8)
    fig.suptitle("Test accuracy against model size (mean, 95% confidence interval over seeds)", y=1.01)
    save(fig, out_dir, "acc_vs_params.png")


def plot_acc_vs_width_mult(groups, out_dir, variant):
    facets = sorted(
        key
        for key, records in groups.items()
        if key[4] == variant and any(is_width(width_key) for record in records for width_key in record.get("width_acc", {}))
    )
    if not facets:
        return
    fig, axes = panels(len(facets), panel_width=3.8, panel_height=3.4)
    for axis, (dataset, model, epochs, base_width, label) in zip(axes, facets):
        records = groups[(dataset, model, epochs, base_width, label)]
        widths = sorted(
            {width_key for record in records for width_key in record.get("width_acc", {}) if is_width(width_key)},
            key=float,
        )
        net_points = [(float(width_key), exported(records, width_key)) for width_key in widths]
        net_points = [(x, point) for x, point in net_points if point is not None]
        axis.plot(
            [x for x, _ in net_points],
            [point[1] for _, point in net_points],
            color=NETAUG,
            label=f"{variant} (n={net_points[-1][1][3]})",
        )
        for x, (_params, mean_val, half_width, _count) in net_points:
            bar(axis, x, mean_val, half_width, NETAUG)
        alone_groups = [
            (float(width_key), groups.get((dataset, model, epochs, round(base_width * float(width_key), 4), "baseline")))
            for width_key in widths
        ]
        alone_points = [(x, acc(alone_recs), len(alone_recs)) for x, alone_recs in alone_groups if alone_recs]
        if alone_points:
            axis.plot(
                [x for x, _, _ in alone_points],
                [mean_val for _, (mean_val, _), _ in alone_points],
                color=ALONE,
                label=f"trained alone (n={alone_points[-1][2]})",
            )
            for x, (mean_val, half_width), _count in alone_points:
                bar(axis, x, mean_val, half_width, ALONE)
        axis.set_xticks([x for x, _ in net_points], [f"x{x:g}" for x, _ in net_points])
        axis.set_xlim(min(x for x, _ in net_points) - 0.25, max(x for x, _ in net_points) + 0.25)
        axis.set_xlabel(f"width multiplier (x1 = base width {base_width:g})")
        axis.set_ylabel("test accuracy (%)")
        axis.set_title(f"{dataset}, base width {base_width:g}, {epochs} epochs")
        axis.legend(loc="lower right", fontsize=8)
    fig.subplots_adjust(wspace=0.32)
    fig.suptitle("Wider models exported from NetAug against the same models trained alone", y=1.01)
    save(fig, out_dir, "acc_vs_width_mult.png")


def verdict(mean_val, half_width):
    if math.isnan(half_width):
        return "one seed"
    if mean_val - half_width > 0:
        return "gain"
    if mean_val + half_width < THRESHOLD:
        return "no material gain"
    return "inconclusive"


def plot_paired(groups, out_dir, ref_epochs):
    rows = []
    for key in sorted(groups):
        pairs = paired(groups, key, ref_epochs)
        if pairs:
            test_stats = mean_ci([rec["test_acc"] - base["test_acc"] for rec, base in pairs])
            train_stats = mean_ci([rec["train_acc"] - base["train_acc"] for rec, base in pairs])
            dataset, _model, epochs, base_width, label = key
            rows.append((f"{dataset} x{base_width:g} {epochs}ep  {label}  (n={len(pairs)})", test_stats, train_stats))
    if not rows:
        return
    fig, (ax_test, ax_train) = plt.subplots(
        1, 2, figsize=(10, max(2.6, 0.42 * len(rows) + 1.4)), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]}
    )
    y_positions = list(range(len(rows)))[::-1]
    for y, (_name, (test_mean, test_half), (train_mean, train_half)) in zip(y_positions, rows):
        ax_test.errorbar(test_mean, y, xerr=None if math.isnan(test_half) else test_half, fmt="o", color=NETAUG, elinewidth=1.5)
        ax_train.errorbar(
            train_mean, y, xerr=None if math.isnan(train_half) else train_half, fmt="o", color=NETAUG, elinewidth=1.5
        )
        ax_test.annotate(
            verdict(test_mean, test_half),
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK2,
        )
    for axis in (ax_test, ax_train):
        axis.axvline(0, color=MUTED, linewidth=1)
        axis.grid(axis="y", visible=False)
    ax_test.axvline(THRESHOLD, color=MUTED, linewidth=1, linestyle="--")
    ax_test.annotate(
        f"+{THRESHOLD:g}: material gain",
        (THRESHOLD, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(3, 2),
        textcoords="offset points",
        fontsize=8,
        color=INK2,
    )
    ax_test.set_yticks(y_positions, [row[0] for row in rows])
    ax_test.set_xlabel("test accuracy difference (points)")
    ax_train.set_xlabel("train accuracy difference (points)")
    ref_label = f"{ref_epochs}-epoch baseline" if ref_epochs else "baseline with the same epochs"
    fig.suptitle(f"Difference against the {ref_label}, paired by seed (mean, 95% CI)", y=1.02)
    fig.subplots_adjust(wspace=0.45)
    save(fig, out_dir, "paired_diff.png")


def plot_gradient(groups, out_dir):
    series = [
        (key, records)
        for key, records in sorted(groups.items())
        if any("cos" in entry for record in records for entry in record.get("grad_log", []))
    ]
    if not series:
        return
    fig, (ax_cos, ax_ratio) = plt.subplots(1, 2, figsize=(10.2, 3.6))
    colors = {1: [ORDINAL[1]], 2: [ORDINAL[0], ORDINAL[2]], 3: ORDINAL}.get(len(series), [None] * len(series))
    end_labels: dict[str, list[tuple[float, float, str, str | None]]] = {"cos": [], "ratio": []}
    for color, ((dataset, _model, _epochs, base_width, label), records) in zip(colors, series):
        by_epoch = defaultdict(list)
        for record in records:
            for entry in record.get("grad_log", []):
                if "cos" in entry:
                    by_epoch[entry["epoch"]].append(entry)
        epochs = sorted(by_epoch)
        series_name = f"{dataset} x{base_width:g} {label}"
        for axis, field in ((ax_cos, "cos"), (ax_ratio, "ratio")):
            y_values = [statistics.mean(entry[field] for entry in by_epoch[epoch]) for epoch in epochs]
            axis.plot([epoch + 1 for epoch in epochs], y_values, color=color, label=series_name)
            end_labels[field].append((epochs[-1] + 1, y_values[-1], f"x{base_width:g}", color))
    ax_cos.set_ylabel("cosine (aug gradient, base gradient)")
    ax_ratio.set_ylabel("|aug gradient| / |base gradient|")
    for axis in (ax_cos, ax_ratio):
        axis.set_xlabel("epoch")
    ax_cos.axhline(0, color=MUTED, linewidth=1)
    ax_ratio.axhline(1, color=MUTED, linewidth=1)
    for axis, field in ((ax_cos, "cos"), (ax_ratio, "ratio")):
        axis.set_xlim(right=axis.get_xlim()[1] + 5)
        y_min, y_max = axis.get_ylim()
        min_gap = 0.065 * (y_max - y_min)
        raw_ys = [item[1] for item in end_labels[field]]
        spread_ys = spread_label_positions(raw_ys, min_gap)
        for (x_end, _raw_y, text, _color), placed_y in zip(end_labels[field], spread_ys):
            label_end(axis, x_end, placed_y, text)
    ax_cos.legend(fontsize=8, loc="lower left")
    fig.subplots_adjust(wspace=0.28)
    fig.suptitle("Gradient of the augmented network on the base weights (mean over seeds and logged steps)", y=1.02)
    save(fig, out_dir, "gradient.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", default="runs/plots")
    parser.add_argument(
        "--variant",
        default="netaug",
        help="NetAug configuration (a label from summarize.py, e.g. 'netaug init-max') "
        "drawn in the accuracy figures; paired_diff.png shows every configuration",
    )
    parser.add_argument(
        "--ref-epochs", type=int, default=None, help="pair every configuration with the baseline of this many epochs"
    )
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = load(args.paths)
    plot_acc_vs_params(groups, out_dir, args.variant)
    plot_acc_vs_width_mult(groups, out_dir, args.variant)
    plot_paired(groups, out_dir, args.ref_epochs)
    plot_gradient(groups, out_dir)


if __name__ == "__main__":
    main()
