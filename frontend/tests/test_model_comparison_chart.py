"""Tests for the dynamic 7-metric summary chart on the model comparison page."""
from __future__ import annotations

import json
from pathlib import Path

from frontend.pages.model_comparison import _render_model_comparison, compute_top_7_metrics_summary


def test_hpg_top_7_metrics_summary_matches_independent_calculation():
    eval_path = Path(__file__).resolve().parents[2] / "artifacts" / "dnse_models" / "HPG" / "evaluation.json"
    models = json.loads(eval_path.read_text(encoding="utf-8"))["models"]

    summary = compute_top_7_metrics_summary(models)
    by_key = {item["key"]: item for item in summary["items"]}

    expected_ratios = {
        "accuracy": 0.6441,
        "balanced_accuracy": 0.5673,
        "macro_f1": 0.5538,
        "selective_accuracy": 0.75,
        "selective_coverage": 0.7345,
        "precision": 0.6667,
        "recall": 0.5143,
    }
    for key, exp_ratio in expected_ratios.items():
        assert abs(by_key[key]["ratio"] - exp_ratio) < 1e-9
        assert abs(by_key[key]["pct"] - exp_ratio * 100.0) < 1e-9

    expected_avg_pct = sum(v * 100.0 for v in expected_ratios.values()) / 7.0
    assert summary["valid_count"] == 7
    assert abs(summary["avg_pct"] - expected_avg_pct) < 1e-9


def test_compute_top_7_metrics_ignores_missing_without_zero_fill():
    models = [
        {
            "model": "A",
            "accuracy": 0.60,
            "balanced_accuracy": 0.55,
            "macro_f1": 0.52,
            "selective_accuracy": None,
            "selective_coverage": None,
            "precision": 0.62,
            "recall": 0.40,
        },
        {
            "model": "B",
            "accuracy": 0.58,
            "balanced_accuracy": None,
            "macro_f1": 0.54,
            "selective_accuracy": None,
            "selective_coverage": None,
            "precision": 0.59,
            "recall": 0.48,
        },
    ]
    summary = compute_top_7_metrics_summary(models)
    # Only 5 metrics have valid values; selective_accuracy and selective_coverage are None
    assert summary["valid_count"] == 5
    expected_avg_pct = (60.0 + 55.0 + 54.0 + 62.0 + 48.0) / 5.0
    assert abs(summary["avg_pct"] - expected_avg_pct) < 1e-9


def test_compute_top_7_metrics_all_missing_returns_none():
    models = [{"model": "Empty", "accuracy": None}]
    summary = compute_top_7_metrics_summary(models)
    assert summary["valid_count"] == 0
    assert summary["avg_pct"] is None
    assert summary["avg_ratio"] is None


def test_render_model_comparison_updates_chart_by_ticker():
    _, top_hpg, _, _, _ = _render_model_comparison("tab-eval", "HPG", "balanced_accuracy", "1d", "dark", [])
    _, top_vcb, _, _, _ = _render_model_comparison("tab-eval", "VCB", "balanced_accuracy", "1d", "dark", [])

    # Serialize component trees to inspect rendered bar text / average badge without hardcoding
    hpg_str = repr(top_hpg)
    vcb_str = repr(top_vcb)
    assert "Tổng hợp chỉ số cao nhất" in hpg_str
    assert "63,3%" in hpg_str  # HPG 7-metric mean = 63.2957% -> 63,3%
    assert "Tỷ lệ mục tiêu AI" not in hpg_str
    assert hpg_str != vcb_str
