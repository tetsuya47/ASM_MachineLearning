"""Daily modeling orchestration on actual synthetic Phase 2 panel output."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from statistics import median

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.pipeline import PipelineStatus
from asm_ml.features import FeatureConfig, MarketContextConfig, build_daily_features
from asm_ml.forecasting.datasets import TemporalSplitConfig
from asm_ml.forecasting.labels import generate_daily_labels
from asm_ml.forecasting.modeling import DailyModelingWorkflow, ModelingStatus
from asm_ml.forecasting.training import ModelKind
from unit.modeling_fixtures import make_source, modeling_request


@pytest.fixture(scope="module")
def source():
    return make_source()


@pytest.fixture(scope="module")
def model_request(source):
    return modeling_request(source)


@pytest.fixture(scope="module")
def workflow():
    return DailyModelingWorkflow()


@pytest.fixture(scope="module")
def modeled(source, model_request, workflow):
    return workflow.execute(source, model_request)


def test_modeling_accepts_successful_phase2_output_and_fits_all_five_fixed_candidates(source, model_request, modeled):
    assert source.status is PipelineStatus.SUCCEEDED
    assert modeled.status is ModelingStatus.SUCCEEDED
    assert modeled.error_codes == ()
    expected = {"asm_daily_" + kind.value for kind in ModelKind} | {"asm_daily_gradient_boosting"}
    assert len(ModelKind) == 4
    assert set(modeled.candidates) == expected
    assert set(modeled.predictions) == set(modeled.evaluations) == set(modeled.metadata) == expected
    for model_id, candidate in modeled.candidates.items():
        assert candidate.manifest.model_id == model_id
        assert candidate.manifest.train_digest == modeled.dataset.train.content_digest
        assert candidate.manifest.panel_digest == source.panel.content_digest
        assert candidate.manifest.schema_digest == modeled.dataset.schema_digest
        assert candidate.manifest.run_id == model_request.run_id
        assert candidate.manifest.acceptance_status == "OFFLINE_CANDIDATE"


def test_labels_use_exact_same_symbol_next_session_and_exclude_context_indices(source, modeled):
    panel = source.panel
    observed = {(row.symbol, row.trading_date): row for row in panel.records}
    assert {row.symbol for row in modeled.labels.rows} == set(panel.universe.stock_tickers)
    assert len(modeled.labels.unlabeled) == len(panel.universe.stock_tickers)
    for label in modeled.labels.rows:
        sessions = panel.sessions[label.symbol]
        position = sessions.index(label.trading_date)
        if position == len(sessions) - 1:
            assert label.target is None
            assert label.target_end_session is None
            continue
        successor = observed[label.symbol, sessions[position + 1]]
        current = observed[label.symbol, label.trading_date]
        assert label.target_end_session == successor.trading_date
        assert label.target == int(successor.close > current.close)
    assert {row.target for row in modeled.labels.labeled} == {0, 1}


def test_features_reuse_causal_builder_and_retain_exact_panel_lineage(source, model_request, modeled):
    assert modeled.features == build_daily_features(source.panel, model_request.feature_config)
    assert modeled.features.panel_digest == source.panel.content_digest
    assert modeled.labels.panel_digest == source.panel.content_digest
    assert modeled.features.lineage_status == "COMPLETE"
    for feature in modeled.features.rows:
        assert feature.input_end_session == feature.trading_date
        assert all(session <= feature.trading_date for session in feature.source_sessions)
        expected = tuple(row for row in source.panel.records_for(feature.symbol)
                         if row.trading_date <= feature.trading_date)
        assert feature.source_record_ids == tuple(row.provenance.source_record_id for row in expected)
        assert feature.available_at == max(row.available_at for row in expected)
        assert feature.latest_retrieved_at == max(row.retrieved_at for row in expected)


def test_future_append_preserves_prior_features_and_completed_next_session_labels(source, model_request):
    panel = source.panel
    sessions = panel.sessions[panel.universe.stock_tickers[0]]
    cutoff = sessions[len(sessions) // 2]
    prefix = replace(panel, records=tuple(row for row in panel.records if row.trading_date <= cutoff))
    earlier = build_daily_features(prefix, model_request.feature_config)
    later = build_daily_features(panel, model_request.feature_config)
    by_key = later.by_key
    assert all(row == by_key[row.key] for row in earlier.rows)
    later_labels = {row.key: row for row in generate_daily_labels(panel).rows}
    for label in generate_daily_labels(prefix).labeled:
        assert label == later_labels[label.key]


def test_global_date_partitions_remain_disjoint_and_purge_outcome_and_knowledge_overlap(modeled, model_request):
    dataset = modeled.dataset
    keys = [{sample.key for sample in partition.samples} for partition in dataset.partitions.values()]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
    assert dataset.split_dates == model_request.split_config.cutoff_dates
    for role, partition in dataset.partitions.items():
        for sample in partition.samples:
            assert sample.origin_partition is role
            assert sample.feature_decision_at < sample.target_available_at
            assert sample.source_sessions[-1] == sample.trading_date
    for partition, boundary, instant in zip(
        (dataset.train, dataset.validation), dataset.split_dates, model_request.split_config.boundary_instants,
    ):
        assert all(sample.target_end_session < boundary for sample in partition.samples)
        assert all(sample.known_through < instant for sample in partition.samples)
    assert all(sample.symbol in dataset.train.series_identities for sample in dataset.test.samples)
    assert all(symbol not in dataset.train.series_identities for symbol in (
        "VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX",
    ))


def test_every_model_uses_the_same_untuned_holdouts_and_fixed_evaluation_policy(modeled, model_request):
    for model_id in modeled.candidates:
        assert set(modeled.predictions[model_id]) == set(modeled.evaluations[model_id]) == {"validation", "test"}
        for role in ("validation", "test"):
            partition = getattr(modeled.dataset, role)
            batch = modeled.predictions[model_id][role]
            report = modeled.evaluations[model_id][role]
            assert batch.partition_digest == partition.content_digest
            assert tuple(row.key for row in batch.rows) == tuple(sample.key for sample in partition.samples)
            assert report.partition_digest == partition.content_digest
            assert report.overall.sample_count == len(partition.samples)
            assert report.overall.threshold == model_request.evaluation_policy.threshold
            assert report.policy == model_request.evaluation_policy
    assert modeled.summary["selected_model_id"] is None


def test_imputer_statistics_are_train_only_and_holdout_prediction_never_refits(modeled):
    expected = tuple(median(sample.values[index] for sample in modeled.dataset.train.samples)
                     for index in range(len(modeled.dataset.train.feature_names)))
    for candidate in modeled.candidates.values():
        before = dict(candidate.preprocessing_statistics)
        assert before["median"] == pytest.approx(expected)
        candidate.predict(modeled.dataset.validation)
        candidate.predict(modeled.dataset.test)
        assert dict(candidate.preprocessing_statistics) == before


def test_class_counts_report_observed_labels_without_resampling_or_policy_adaptation(modeled, model_request):
    assert model_request.imbalance_policy == "report_only"
    assert set(modeled.class_counts) == {"train", "validation", "test"}
    for role, counts in modeled.class_counts.items():
        partition = getattr(modeled.dataset, role)
        assert dict(counts) == {str(target): sum(sample.target == target for sample in partition.samples)
                                for target in (0, 1)}
        assert sum(counts.values()) == len(partition.samples)
    assert set(modeled.class_counts["train"]) == {"0", "1"}


@pytest.mark.parametrize("case", ["one_class", "flat"])
def test_single_class_training_is_blocked_honestly_without_fabricated_candidates(case):
    supplied = make_source(case=case)
    result = DailyModelingWorkflow().execute(supplied, modeling_request(supplied))
    assert result.status is ModelingStatus.BLOCKED
    assert "INSUFFICIENT_DATA" in result.error_codes
    assert "TRAIN_REQUIRES_TWO_CLASSES" in result.error_codes
    assert not result.candidates and not result.predictions and not result.evaluations


def test_default_feature_warmup_can_leave_insufficient_training_without_adaptive_windows():
    supplied = make_source(count=40)
    model_request = modeling_request(supplied, feature_config=FeatureConfig())
    result = DailyModelingWorkflow().execute(supplied, model_request)
    assert result.status is ModelingStatus.BLOCKED
    assert "INSUFFICIENT_DATA" in result.error_codes
    assert "EMPTY_DATASET_PARTITION" in result.error_codes
    assert not result.candidates
    assert model_request.feature_config == FeatureConfig()


def test_too_few_supplied_dates_are_blocked_without_manufacturing_split_sessions():
    supplied = make_source(count=2)
    sessions = tuple(sorted({row.trading_date for row in supplied.panel.records}))
    instants = tuple(datetime.combine(day, datetime.min.time(), timezone.utc) + timedelta(hours=8, minutes=10)
                     for day in sessions)
    split = TemporalSplitConfig(instants, ratios=(0.5, 0.25, 0.25))
    model_request = modeling_request(supplied, split_config=split)
    result = DailyModelingWorkflow().execute(supplied, model_request)
    assert result.status is ModelingStatus.BLOCKED
    assert "INSUFFICIENT_DATA" in result.error_codes
    assert "INSUFFICIENT_SPLIT_DATES" in result.error_codes
    assert not result.candidates


def test_declared_knn_neighbor_bound_is_not_silently_reduced_to_fit_small_train(source, model_request):
    configured = replace(model_request, training_config=replace(model_request.training_config, knn_neighbors=1000))
    result = DailyModelingWorkflow().execute(source, configured)
    assert result.status is ModelingStatus.BLOCKED
    assert "INSUFFICIENT_DATA" in result.error_codes
    assert "INSUFFICIENT_KNN_TRAINING_ROWS" in result.error_codes
    assert configured.training_config.knn_neighbors == 1000


def test_all_missing_training_column_is_blocked_without_filling_from_holdouts(source, model_request):
    configured = replace(
        model_request,
        feature_config=replace(model_request.feature_config, sma_windows=(1000,)),
        split_config=replace(model_request.split_config, warmup_policy="retain"),
    )
    result = DailyModelingWorkflow().execute(source, configured)
    assert result.status is ModelingStatus.BLOCKED
    assert "INSUFFICIENT_DATA" in result.error_codes
    assert "ALL_MISSING_TRAIN_FEATURE" in result.error_codes
    assert not result.candidates
    assert configured.feature_config.sma_windows == (1000,)


@pytest.mark.parametrize("name", ["training_recorded_at", "evaluation_as_of"])
def test_request_requires_explicit_aware_clocks_instead_of_inventing_them(model_request, name):
    with pytest.raises(ContractError) as rejected:
        replace(model_request, **{name: getattr(model_request, name).replace(tzinfo=None)})
    assert rejected.value.code == "INVALID_MODELING_CLOCK"


def test_failed_pipeline_source_is_blocked_before_modeling(source, model_request):
    rejected_source = replace(source, status=PipelineStatus.REJECTED, panel=None,
                              error_codes=("SYNTHETIC_PIPELINE_REJECTED",))
    result = DailyModelingWorkflow().execute(rejected_source, model_request)
    assert result.status is ModelingStatus.BLOCKED
    assert "PIPELINE_NOT_SUCCESSFUL" in result.error_codes
    assert not result.candidates


def test_history_cannot_overwrite_a_completed_modeling_run(source, model_request, workflow, modeled):
    assert workflow.history == (modeled,)
    with pytest.raises(ContractError) as duplicate:
        workflow.execute(source, model_request)
    assert duplicate.value.code == "DUPLICATE_MODELING_RUN"
    assert workflow.history == (modeled,)


def test_outputs_are_immutable_and_cannot_promote_real_data_or_model_selection(modeled):
    with pytest.raises(FrozenInstanceError):
        modeled.status = ModelingStatus.FAILED
    with pytest.raises(TypeError):
        modeled.candidates["new-model"] = None
    with pytest.raises(TypeError):
        modeled.class_counts["train"]["1"] = 0
    with pytest.raises(TypeError):
        modeled.evaluations[next(iter(modeled.evaluations))]["test"] = None
    assert modeled.summary["data_readiness"] == "NOT_READY"
    assert modeled.summary["real_readiness_eligible"] is False
    assert modeled.summary["selected_provider_id"] is None
    assert modeled.summary["selected_model_id"] is None


def test_optional_six_index_context_executes_with_explicit_causal_stock_cutoffs(source, model_request):
    cutoffs = tuple((row.symbol, row.trading_date, row.retrieved_at)
                    for row in source.panel.records
                    if row.symbol in source.panel.universe.stock_tickers)
    configured = replace(
        model_request,
        feature_config=replace(model_request.feature_config, market_context=MarketContextConfig()),
        context_cutoffs=cutoffs,
    )
    result = DailyModelingWorkflow().execute(source, configured)
    assert result.status is ModelingStatus.SUCCEEDED, result.error_codes
    context_columns = tuple(name for name in result.features.names if name.startswith("context_"))
    assert context_columns == tuple("context_" + symbol + "_return_1"
                                    for symbol in source.panel.universe.market_indices)
    assert len(context_columns) == 6
    assert result.features.feature_version.endswith("+market-context-v1")
    for partition in result.dataset.partitions.values():
        assert all(sample.symbol in source.panel.universe.stock_tickers for sample in partition.samples)
        assert partition.feature_names == result.features.names
    for model_id, metadata in result.metadata.items():
        assert metadata.feature_version == result.features.feature_version
        assert metadata.schema_digest == result.dataset.schema_digest
        assert metadata.train_partition_digest == result.dataset.train.content_digest
        assert result.candidates[model_id].manifest.content_digest == metadata.manifest_digest


@pytest.mark.parametrize("field", [
    "feature_config", "split_config", "training_config", "gradient_boosting_config", "pipeline_input_digest",
])
def test_public_result_reconstruction_rejects_changed_execution_policy_or_source_binding(
    modeled, model_request, field,
):
    changes = {
        "feature_config": replace(model_request.feature_config, bollinger_std=3.0),
        "split_config": replace(model_request.split_config, warmup_policy="retain"),
        "training_config": replace(model_request.training_config, forest_estimators=5),
        "gradient_boosting_config": replace(model_request.gradient_boosting_config, learning_rate=0.2),
    }
    with pytest.raises(ContractError) as rejected:
        if field == "pipeline_input_digest":
            replace(modeled, pipeline_input_digest="0" * 64)
        else:
            replace(modeled, request=replace(model_request, **{field: changes[field]}))
    assert rejected.value.code == "INVALID_MODELING_RESULT"
