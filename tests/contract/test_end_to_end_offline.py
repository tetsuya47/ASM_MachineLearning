"""One complete synthetic research-to-interface workflow, with real sklearn/ASGI.

Fixtures extend the existing strict-validation templates and their explicit
synthetic calendar. No provider, credential, artifact or market dataset is used.
The meta-model is evaluated separately: the current registry supports only
Base Model candidate metadata and never approves any production model.
"""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from statistics import median

import pytest

from asm_ml.application import ApplicationServices
from asm_ml.config import load_config
from asm_ml.core.errors import ContractError
from asm_ml.dashboard import load_dashboard_page, load_dashboard_view
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.validation import validate_security_records
from asm_ml.features import ContextStatus, MarketContextConfig, build_daily_features
from asm_ml.forecasting import (
    ModelKind, TrainingConfig, build_temporal_dataset, evaluate_meta_prediction_batch,
    evaluate_prediction_batch, fit_asm_candidates, fit_meta_candidate,
    generate_daily_labels, generate_daily_oof,
)
from asm_ml.forecasting.datasets import TemporalSplitConfig
from asm_ml.mcp import MCPToolDispatcher
from asm_ml.registry import CandidateRegistry
from asm_ml.research import summarize_daily_panel
from interface_test_helpers import run_async
from unit.test_daily_features import _config as feature_config
from unit.test_daily_oof import configuration as oof_configuration
from unit.test_strict_daily import _bundle, _policy


def _clock(session, minute=5):
    return datetime(session.year, session.month, session.day, 9, minute, tzinfo=timezone.utc)


def _validated_panel():
    templates, metadata_templates = _bundle()
    # These arbitrary consecutive dates are the caller's synthetic scope,
    # not an inferred exchange calendar or evidence of provider coverage.
    sessions = tuple(date(2025, 1, 1) + timedelta(days=index) for index in range(64))
    originals, metadata = [], []
    for raw, sidecar in zip(templates[::3], metadata_templates[::3]):
        for index, session in enumerate(sessions):
            close = Decimal(100) + Decimal(index % 5) + Decimal(index) / 10
            provenance = replace(
                raw.provenance, source_record_id=f"synthetic-e2e:{sidecar.symbol}:{session}",
                retrieved_at=_clock(session), available_at=_clock(session, 0),
            )
            originals.append(RawMarketRecord(provenance.source_record_id, {
                **raw.fields, "trading_date": session, "open": close,
                "high": close + 1, "low": close - 1, "close": close,
            }, provenance))
            metadata.append(replace(sidecar, finalized_at=_clock(session, 0) - timedelta(minutes=5)))
    symbols = tuple(sidecar.symbol for sidecar in metadata_templates[::3])
    policy = _policy(
        expected_sessions={symbol: sessions for symbol in symbols},
        as_of=_clock(sessions[-1], 10), as_of_market_date=sessions[-1],
        latest_completed_sessions={symbol: sessions[-1] for symbol in symbols},
    )
    validated = validate_security_records(
        originals, metadata=metadata, policy=policy, provider_status=ProviderStatus.AVAILABLE,
    )
    assert validated.is_valid and not validated.quarantine
    assert len(validated.accepted) == len(symbols) * len(sessions)
    assert all(actual is original for actual, original in zip(validated.records, originals))
    assert validated.real_readiness_eligible is False
    return DailyPanel(validated.accepted, policy.universe, policy.expected_sessions,
                      EvidenceClass.SYNTHETIC, "synthetic-e2e-strict-daily"), sessions


@pytest.mark.parametrize("with_market_context", [False, True])
def test_strict_records_to_oof_registry_and_three_interfaces_keep_governance_blocked(with_market_context):
    pytest.importorskip("fastapi", reason="This workflow executes real optional ASGI response schemas.")
    httpx = pytest.importorskip("httpx", reason="This workflow requires real in-process ASGITransport.")
    from asm_ml.api import create_app

    panel, sessions = _validated_panel()
    labels = generate_daily_labels(panel)
    config = feature_config(market_context=MarketContextConfig() if with_market_context else None)
    decisions = ({(row.symbol, row.trading_date): _clock(row.trading_date, 10)
                  for row in panel.records if row.symbol in panel.universe.stock_tickers}
                 if with_market_context else None)
    features = build_daily_features(panel, config, prediction_as_of=decisions)
    eda = summarize_daily_panel(panel)
    assert labels.panel_digest == features.panel_digest == eda.panel_digest == panel.content_digest
    assert len(labels.rows) == 10 * len(sessions) and len(labels.unlabeled) == 10
    assert all(row.trading_date == sessions[-1] and row.target is None for row in labels.unlabeled)
    assert len(features.rows) == len(panel.records)
    assert panel.lineage.completeness == features.lineage_status == "COMPLETE"
    assert features.lineage.content_digest == panel.lineage.content_digest
    assert len(eda.series) == 16 and all(series.missing_count == 0 for series in eda.series)

    boundaries = sessions[32], sessions[48]
    dataset = build_temporal_dataset(panel, features, TemporalSplitConfig(
        tuple(_clock(session) for session in boundaries), cutoff_dates=boundaries,
        warmup_policy="retain",
    ))
    assert dataset.label_digest == labels.content_digest
    assert dataset.feature_digest == features.content_digest
    assert any(value is None for sample in dataset.train.samples for value in sample.values)
    for partition in dataset.partitions.values():
        assert partition.lineage_status == "COMPLETE"
        expected_symbols = set(panel.universe.stock_tickers)
        if with_market_context:
            expected_symbols.update(panel.universe.market_indices)
            assert partition.feature_names[-6:] == tuple(
                f"context_{symbol}_return_1" for symbol in panel.universe.market_indices)
            for sample in partition.samples:
                assert len(sample.context_dependencies) == 6
                assert all(dependency.available_at <= sample.prediction_as_of
                           and dependency.latest_retrieved_at <= sample.prediction_as_of
                           for dependency in sample.context_dependencies if dependency.status is ContextStatus.READY)
        assert {symbol for symbol, _ in partition.lineage.entries} == expected_symbols
        assert all(len(source.series_identity) == 17 for source in partition.lineage.source_catalog.values())
    for partition, boundary, instant in zip(
            (dataset.train, dataset.validation), boundaries, dataset.split_config.boundary_instants):
        assert all(sample.target_end_session < boundary and sample.known_through < instant
                   for sample in partition.samples)

    config = TrainingConfig(forest_estimators=4)
    models = fit_asm_candidates(dataset.train, run_id="synthetic-e2e-base", config=config)
    assert set(models) == set(ModelKind)
    assert all(model.manifest.lineage.content_digest == dataset.train.lineage.content_digest
               for model in models.values())
    expected_medians = tuple(median(sample.values[index] for sample in dataset.train.samples
                                    if sample.values[index] is not None)
                             for index in range(len(dataset.train.feature_names)))
    before = {kind: dict(candidate.preprocessing_statistics) for kind, candidate in models.items()}
    assert all(stats["median"] == pytest.approx(expected_medians) for stats in before.values())

    oof = generate_daily_oof(dataset.train, oof_configuration(dataset.train),
                             run_id="synthetic-e2e-oof", training_config=config)
    source_samples = {sample.key: sample for sample in dataset.train.samples}
    assert all(not set(fold.train_keys).intersection(fold.heldout_keys) for fold in oof.folds)
    assert all(source_samples[key].target_end_session < fold.validation_start
               and source_samples[key].known_through < fold.cutoff
               for fold in oof.folds for key in fold.train_keys)
    meta = fit_meta_candidate(oof, run_id="synthetic-e2e-meta")
    expected_oof_means = tuple(sum(row.probabilities[index] for row in oof.rows) / len(oof.rows)
                               for index in range(len(ModelKind)))
    assert meta.preprocessing_statistics["mean"] == pytest.approx(expected_oof_means)

    batches = {kind: model.predict(dataset.validation) for kind, model in models.items()}
    meta_predictions = meta.predict(batches)
    meta_report = evaluate_meta_prediction_batch(meta_predictions)
    assert meta.manifest.oof_digest == oof.content_digest
    assert meta_predictions.partition_digest == dataset.validation.content_digest
    assert meta_report.overall.sample_count == len(dataset.validation.samples)
    assert meta_report.model_manifest_digest == meta.manifest.content_digest
    assert meta_report.training_lineage.content_digest == dataset.train.lineage.content_digest
    assert meta_report.evaluation_lineage.content_digest == dataset.validation.lineage.content_digest
    assert {kind: dict(candidate.preprocessing_statistics) for kind, candidate in models.items()} == before

    registry = CandidateRegistry()
    for kind, candidate in models.items():
        report = evaluate_prediction_batch(batches[kind])
        entry = registry.register(candidate, report, registration_id="e2e-" + kind.value,
                                  registered_at=_clock(sessions[-1], 10))
        assert entry.acceptance_status == "OFFLINE_CANDIDATE"
        assert entry.real_readiness_eligible is False
    assert len(registry.audit_events) == 4
    with pytest.raises(ContractError) as error:
        registry.register(meta, meta_report, registration_id="e2e-meta",
                          registered_at=_clock(sessions[-1], 10))
    assert error.value.code == "UNTRUSTED_REGISTRY_CANDIDATE"

    services = ApplicationServices(load_config(Path(__file__).parents[2] / "configs"), registry)
    before_status = services.project_status()
    dispatcher = MCPToolDispatcher(services)
    payload = {"ticker": "VIC", "model_id": models[ModelKind.LOGISTIC_REGRESSION].manifest.model_id,
               "model_version": "1.0.0", "run_id": "synthetic-e2e-base", "horizon": "1d",
               "prediction_as_of": _clock(sessions[-1], 10).isoformat(),
               "dataset_ref": "synthetic-e2e-dataset", "snapshot_ref": "synthetic-e2e-snapshot",
               "lineage_ref": "synthetic-e2e-lineage"}

    async def exchange():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(services)),
                                     base_url="http://synthetic.test", trust_env=False) as client:
            catalog = await client.get("/api/v1/models")
            evaluations = await client.get("/api/v1/evaluations")
            blocked = await client.post("/api/v1/predictions", json=payload)
            assert catalog.status_code == evaluations.status_code == 200
            assert catalog.json() == (await dispatcher.call("model_registry"))["data"]
            assert evaluations.json() == (await dispatcher.call("evaluation_reports"))["data"]
            assert all(item["training_lineage"] == dataset.train.lineage.summary()
                       for item in catalog.json()["items"])
            assert all(item["evaluation_lineage"] == dataset.validation.lineage.summary()
                       for item in evaluations.json()["items"])
            assert blocked.status_code == 503
            result = blocked.json()
            assert result["error"]["code"] == "RUNTIME_GATE_BLOCKED"
            assert result["probability_up"] is result["prediction"] is None
            assert result["real_readiness_eligible"] is False
            assert result["lineage_verification"] == "UNVERIFIED"
            assert result["executed_lineage_ref"] is result["input_snapshot_id"] is None
            assert all(result[name] == payload[name] for name in ("dataset_ref", "snapshot_ref", "lineage_ref"))
            detail = await dispatcher.call("prediction_metadata", {"prediction_id": result["prediction_id"]})
            # The ASGI error correlation ID is response-only metadata.
            assert detail["data"]["prediction_id"] == result["prediction_id"]
            assert detail["data"]["status"] == "blocked"
            history = await client.get("/api/v1/predictions/history")
            history_data = history.json()
            for item in history_data["items"]:
                assert item["error"].pop("request_id") == history.headers["x-request-id"]
            shared_history = (await dispatcher.call("prediction_history"))["data"]
            assert all("request_id" not in item["error"] for item in shared_history["items"])
            assert history_data == shared_history
            return result

    result = run_async(exchange())
    view = load_dashboard_view(services)
    assert {row["Run"] for row in view.models.records()} == {"synthetic-e2e-base"}
    assert len(view.models.rows) == len(view.evaluations.rows) == 4
    history_page = load_dashboard_page(services, "history")
    assert history_page.total == 1
    assert history_page.table.records()[0]["Request ID"] == result["prediction_id"]
    assert view.runtime_gate == "BLOCKED" and view.data_readiness == "NOT_READY"
    assert services.project_status() == before_status
    assert (before_status["phase_1"], before_status["phase_2"], before_status["selected_provider_id"],
            before_status["real_readiness_eligible"]) == ("PARTIAL", "NO", None, False)
    assert services.provider_status()["permission_status"] == "NEEDS_PROVIDER_CONFIRMATION"
    assert all(not item.real_readiness_eligible for item in (panel, features, labels, dataset, eda, oof,
                                                           meta_predictions, meta_report))
