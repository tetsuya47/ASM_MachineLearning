"""Unit tests for E3 Fast Track Candidate pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from asm_ml.core.errors import ContractError  # noqa: E402
from asm_ml.forecasting._e3_upgrade import (  # noqa: E402
    _e3_horizon_config,
    _fit_with_balanced_weights,
    select_e3_features_train_only,
    train_e3_candidate_models,
)
from asm_ml.registry._daily_artifact_codec import decode_pipeline, encode_pipeline  # noqa: E402


def test_e3_blocks_production_directories(tmp_path: Path) -> None:
    for prod_name in ("dnse_models", "dnse_models_5d", "dnse_models_20d"):
        with pytest.raises(ContractError) as exc:
            train_e3_candidate_models(
                data_dir=tmp_path,
                config_dir=tmp_path,
                artifacts_dir=tmp_path / prod_name,
                horizon_sessions=1,
            )
        assert exc.value.code == "PRODUCTION_ARTIFACT_PROTECTED"


def test_e3_horizon_configs_are_distinct() -> None:
    c1 = _e3_horizon_config(1)
    c5 = _e3_horizon_config(5)
    c20 = _e3_horizon_config(20)
    assert c1["top_k"] < c5["top_k"] < c20["top_k"]
    assert c1["groups"] != c5["groups"] != c20["groups"]


def test_e3_balanced_weights_and_top_k_codec_roundtrip() -> None:
    rng = np.random.RandomState(42)
    x = rng.randn(140, 30)
    y = (rng.rand(140) > 0.7).astype(np.int64)
    idx = select_e3_features_train_only(x, y, top_k=12, seed=42)
    assert len(idx) == 12

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", HistGradientBoostingClassifier(max_iter=16, max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0, early_stopping=False, random_state=42)),
    ])
    _fit_with_balanced_weights(pipe, x[:, idx], y)
    restored = decode_pipeline(encode_pipeline(pipe))
    diff = float(np.max(np.abs(pipe.predict_proba(x[:, idx]) - restored.predict_proba(x[:, idx]))))
    assert diff <= 1e-12
