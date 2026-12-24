"""Unit tests for E1 Walk-Forward Model Selection Upgrade."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from asm_ml.core.errors import ContractError  # noqa: E402
from asm_ml.forecasting._d2_upgrade import (  # noqa: E402
    _e1_wf_score,
    _select_e1_threshold_on_val,
    select_features_train_only,
    train_e1_candidate_models,
)
from asm_ml.forecasting.dnse_real_training import _evaluate_predictions  # noqa: E402


def test_e1_blocks_production_directories(tmp_path: Path) -> None:
    for prod_name in ("dnse_models", "dnse_models_5d", "dnse_models_20d"):
        with pytest.raises(ContractError) as exc:
            train_e1_candidate_models(
                data_dir=tmp_path,
                config_dir=tmp_path,
                artifacts_dir=tmp_path / prod_name,
                horizon_sessions=1,
            )
        assert exc.value.code == "PRODUCTION_ARTIFACT_PROTECTED"


def test_e1_wf_score_penalizes_collapse_and_instability() -> None:
    stable = [
        {"accuracy": 0.58, "balanced_accuracy": 0.57, "log_loss": 0.67},
        {"accuracy": 0.57, "balanced_accuracy": 0.56, "log_loss": 0.68},
    ]
    unstable = [
        {"accuracy": 0.72, "balanced_accuracy": 0.70, "log_loss": 0.60},
        {"accuracy": 0.42, "balanced_accuracy": 0.43, "log_loss": 0.80},
    ]
    collapsed = [
        {"accuracy": 0.70, "balanced_accuracy": 0.50, "log_loss": 0.65},
        {"accuracy": 0.70, "balanced_accuracy": 0.50, "log_loss": 0.65},
    ]
    s_stable = _e1_wf_score(stable, [0.45, 0.50])
    s_unstable = _e1_wf_score(unstable, [0.45, 0.50])
    s_collapsed = _e1_wf_score(collapsed, [0.00, 0.02])
    assert s_stable > s_collapsed
    assert s_stable > s_unstable


def test_e1_threshold_prevents_single_class_collapse() -> None:
    rng = np.random.RandomState(42)
    y = rng.randint(0, 2, size=100)
    probs = np.clip(0.35 + 0.30 * y + rng.normal(0, 0.08, size=100), 0.05, 0.95)
    thr, ev = _select_e1_threshold_on_val(y, probs, majority_class=0, eval_fn=_evaluate_predictions)
    pred_pos = float(np.mean(probs >= thr))
    assert 0.15 <= pred_pos <= 0.85
    assert ev["balanced_accuracy"] > 0.55


def test_e1_train_only_feature_selection_reproducible() -> None:
    rng = np.random.RandomState(7)
    base = rng.randn(120, 6)
    # Add 2 collinear duplicates + 1 constant column
    x = np.column_stack([base, base[:, 0] * 1.0001, base[:, 1] * -1.0001, np.ones(120)])
    s1 = select_features_train_only(x, corr_threshold=0.92)
    s2 = select_features_train_only(x, corr_threshold=0.92)
    assert s1 == s2
    assert len(s1) == 6
