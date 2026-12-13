"""Tests for the focused-suite example scripts (``examples/colab_experiments.py`` and ``examples/summarize_suite.py``)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

pytest.importorskip("torchvision")


def load_example(module_name: str):
    """Import ``examples/<module_name>.py`` as a module."""
    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    spec = importlib.util.spec_from_file_location(module_name, EXAMPLES / f"{module_name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return load_example("colab_experiments")


@pytest.fixture(scope="module")
def suite_summary():
    return load_example("summarize_suite")


def test_augment_batch_returns_contiguous_tensor_of_same_shape(runner):
    batch = torch.randn(8, 3, 32, 32)
    generator = torch.Generator().manual_seed(0)
    augmented = runner.augment_batch(batch, generator)
    assert augmented.shape == batch.shape
    assert augmented.is_contiguous()


@pytest.mark.parametrize("module_name", ["colab_experiments", "diagnose_sorting"])
def test_cifar_mobilenet_has_total_stride_8(module_name):
    model = load_example(module_name).build_mobilenet_v2_cifar()
    feature_map = model.features(torch.randn(2, 3, 32, 32))
    assert feature_map.shape[-2:] == (4, 4)


def test_arm_of_names_every_suite_arm(suite_summary):
    netaug = {"method": "netaug", "epochs": 40, "sort_metric": "l1"}
    records = {
        "baseline": {"method": "baseline", "epochs": 40},
        "baseline_long(90)": {"method": "baseline", "epochs": 90},
        "inner_nosort": {**netaug, "widen_scope": "inner", "sort_every": 0},
        "inner_l1": {**netaug, "widen_scope": "inner", "sort_every": 5},
        "inner_gamma": {**netaug, "widen_scope": "inner", "sort_every": 5, "sort_metric": "bn_gamma"},
        "all_nosort": {**netaug, "widen_scope": "all", "sort_every": 0},
        "all_l1": {**netaug, "widen_scope": "all", "sort_every": 5},
        "distill": {"method": "inplace_distill", "epochs": 40, "widen_scope": "inner", "sort_every": 5},
    }
    for expected_name, record in records.items():
        assert suite_summary.arm_of(record, short_epochs=40) == expected_name


def test_verdict_of_follows_the_fixed_rule(suite_summary):
    assert suite_summary.verdict_of([0.010, 0.012, 0.011]) == "gain"
    assert suite_summary.verdict_of([-0.010, -0.012, -0.011]) == "no practical gain"
    assert suite_summary.verdict_of([0.000, 0.010, 0.005]) == "undecided, extend seeds"
    assert suite_summary.verdict_of([-0.004, 0.008, 0.001]) == "undecided"
    assert suite_summary.verdict_of([0.010]) == "n/a"


def test_load_arms_skips_smoke_test_baselines(suite_summary, tmp_path):
    results = tmp_path / "suite.jsonl"
    lines = [
        {"method": "baseline", "epochs": epochs, "seed": 0, "test_acc": 0.5, "train_acc": 0.5, "minutes": 1.0}
        for epochs in (1, 40, 90)
    ]
    results.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    arms = suite_summary.load_arms([str(results)], short_epochs=40)
    assert sorted(arms) == ["baseline", "baseline_long(90)"]
    assert suite_summary.load_arms([str(results)], short_epochs=40, seeds=[3]) == {}


def test_main_prints_ablation_table(suite_summary, tmp_path, monkeypatch, capsys):
    results = tmp_path / "suite.jsonl"
    netaug = {"method": "netaug", "epochs": 40, "widen_scope": "inner", "sort_metric": "l1", "train_acc": 0.5}
    lines = []
    for seed in range(3):
        lines.append({**netaug, "sort_every": 0, "seed": seed, "test_acc": 0.50 + seed * 0.001, "minutes": 1.0})
        lines.append({**netaug, "sort_every": 5, "seed": seed, "test_acc": 0.52 + seed * 0.002, "minutes": 1.0})
    results.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["summarize_suite.py", str(results)])
    suite_summary.main()
    output = capsys.readouterr().out
    assert "| inner_l1 vs inner_nosort | +2.10" in output
    assert "| gain |" in output


def test_plot_suite_writes_png_with_exported_widths(suite_summary, tmp_path, monkeypatch):
    results = tmp_path / "suite.jsonl"
    records = [
        {"method": "baseline", "epochs": 40, "seed": 0, "test_acc": 0.7041, "train_acc": 0.8601, "minutes": 6.83},
        {"method": "baseline", "epochs": 110, "seed": 0, "test_acc": 0.7187, "train_acc": 0.9639, "minutes": 18.80},
        {
            "method": "netaug",
            "epochs": 40,
            "seed": 0,
            "widen_scope": "inner",
            "sort_every": 0,
            "sort_metric": "l1",
            "test_acc": 0.7068,
            "train_acc": 0.8660,
            "minutes": 19.98,
            "width_acc": {
                "1": {"params": 524228, "export_test_acc": 0.7068},
                "2": {"params": 772580, "export_test_acc": 0.7105},
                "3": {"params": 1020932, "export_test_acc": 0.7096},
            },
        },
        {
            "method": "inplace_distill",
            "epochs": 40,
            "seed": 0,
            "widen_scope": "inner",
            "sort_every": 5,
            "sort_metric": "l1",
            "test_acc": 0.7102,
            "train_acc": 0.8539,
            "minutes": 29.14,
            "width_acc": {
                "1": {"params": 524228, "export_test_acc": 0.7102},
                "2": {"params": 772580, "export_test_acc": 0.7171},
                "3": {"params": 1020932, "export_test_acc": 0.7252},
            },
        },
    ]
    results.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    plot_dir = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["summarize_suite.py", str(results), "--plot", str(plot_dir)])
    suite_summary.main()
    output_path = plot_dir / "focused_suite.png"
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert suite_summary.plot_suite({}, plot_dir) is None
