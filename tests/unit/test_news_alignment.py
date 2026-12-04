"""Synthetic article metadata only; no remote news or filesystem fixtures."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.news import (
    NewsDataStatus, NewsProcessingStatus, NewsRevision, NewsSourceSnapshot,
    NewsSourceStatus, align_news,
)


_T0 = datetime(2026, 1, 1, 9, tzinfo=timezone.utc)
_CUTOFF = _T0 + timedelta(minutes=10)


def _revision(number=1, *, minute=1, **changes):
    values = dict(news_id="synthetic-article", source_id="synthetic-news", source_name="Synthetic news",
                  canonical_url="https://news.invalid/article", revision_id=f"r{number}", revision_number=number,
                  title=f"Synthetic title revision {number}", content_hash="a" * 64, related_tickers=("VIC",),
                  published_at=_T0 - timedelta(hours=1), first_seen_at=_T0,
                  retrieved_at=_T0 + timedelta(minutes=minute), available_at=_T0 + timedelta(minutes=minute + 1),
                  processing_status=NewsProcessingStatus.READY,
                  processing_status_at=_T0 + timedelta(minutes=minute + 1),
                  availability_basis="synthetic:processing-completed", availability_evidence="synthetic:revision-evidence")
    values.update(changes)
    return NewsRevision(**values)


def _source(*, status=NewsSourceStatus.AVAILABLE, observed_at=_CUTOFF, source_id="synthetic-news"):
    return NewsSourceSnapshot(source_id, status, observed_at)


def _align(rows=(), states=None, **kwargs):
    return align_news(rows, (_source(),) if states is None else states, prediction_as_of=_CUTOFF, **kwargs)


def _reason(report, revision_id):
    return next(item.reason for item in report.decisions if item.revision_id == revision_id)


def test_known_availability_boundary_and_unknown_publication_are_preserved():
    row = _revision(available_at=_CUTOFF, published_at=None)
    report = _align((row,))
    assert report.status is NewsDataStatus.READY_WITH_NEWS
    assert report.selected_revisions == (row,)
    assert report.selected_revisions[0].published_at is None
    assert report.selected_revisions[0].first_seen_at == _T0
    assert report.selected_revisions[0].retrieved_at != row.available_at
    assert _reason(report, "r1") == "SELECTED"
    assert report.real_readiness_eligible is False


def test_future_availability_is_excluded_despite_early_publication_and_retrieval():
    row = _revision(available_at=_CUTOFF + timedelta(microseconds=1))
    report = _align((row,))
    assert report.selected_revisions == ()
    assert report.status is NewsDataStatus.PROCESSING_PENDING
    assert _reason(report, "r1") == "NOT_AVAILABLE_AS_OF"


def test_unknown_availability_never_uses_retrieval_or_publication_as_fallback():
    row = _revision(available_at=None, availability_basis=None, availability_evidence=None)
    report = _align((row,))
    assert report.selected_revisions == ()
    assert _reason(report, "r1") == "UNKNOWN_AVAILABILITY"
    assert report.status is NewsDataStatus.PROCESSING_PENDING


def test_latest_eligible_revision_is_retained_without_dropping_older_lineage_decision():
    first, second = _revision(1), _revision(2, minute=3)
    report = _align((second, first))
    assert report.selected_revisions == (second,)
    assert _reason(report, "r1") == "SUPERSEDED_AS_OF"
    assert _reason(report, "r2") == "SELECTED"
    assert len(report.decisions) == 2


@pytest.mark.parametrize("future_kind", ["retrieved", "available", "pending", "failed"])
def test_future_or_unfinished_revision_does_not_suppress_earlier_eligible_revision(future_kind):
    old = _revision(1)
    if future_kind == "retrieved":
        new = _revision(2, minute=11)
    elif future_kind == "available":
        new = _revision(2, minute=3, available_at=_CUTOFF + timedelta(minutes=1))
    else:
        status = NewsProcessingStatus.PENDING if future_kind == "pending" else NewsProcessingStatus.FAILED
        new = _revision(2, minute=3, processing_status=status, available_at=None,
                        availability_basis=None, availability_evidence=None)
    report = _align((old, new))
    assert report.selected_revisions == (old,)
    assert _reason(report, "r1") == "SELECTED"
    if future_kind == "retrieved":
        assert report.status is NewsDataStatus.READY_WITH_NEWS
        assert _reason(report, "r2") == "NOT_OBSERVED_AS_OF"
    elif future_kind == "failed":
        assert report.status is NewsDataStatus.PROCESSING_FAILED
        assert report.failed_article_keys == (old.article_key,)
    else:
        assert report.status is NewsDataStatus.PROCESSING_PENDING
        assert report.pending_article_keys == (old.article_key,)


def test_processed_later_revision_clears_earlier_pending_state():
    pending = _revision(1, available_at=None, processing_status=NewsProcessingStatus.PENDING,
                        availability_basis=None, availability_evidence=None)
    ready = _revision(2, minute=3)
    report = _align((pending, ready))
    assert report.status is NewsDataStatus.READY_WITH_NEWS
    assert report.pending_article_keys == ()
    assert report.selected_revisions == (ready,)


@pytest.mark.parametrize("status", [NewsProcessingStatus.PENDING, NewsProcessingStatus.FAILED])
def test_future_processing_state_is_not_leaked_through_early_retrieval_clock(status):
    old = _revision(1)
    newer = _revision(2, minute=3, processing_status=status, processing_status_at=_CUTOFF + timedelta(minutes=1),
                      available_at=None, availability_basis=None, availability_evidence=None)
    report = _align((old, newer))
    assert report.selected_revisions == (old,)
    assert report.status is NewsDataStatus.PROCESSING_PENDING
    assert report.failed_article_keys == ()
    assert _reason(report, "r2") == "PROCESSING_STATE_NOT_OBSERVED_AS_OF"


def test_exact_duplicate_is_counted_without_double_counting_article():
    row = _revision()
    report = _align((row, row, row))
    assert report.selected_revisions == (row,)
    assert report.duplicate_copy_count == 2
    assert len(report.decisions) == 1


@pytest.mark.parametrize("changes,code", [
    ({"title": "Different payload"}, "CONFLICTING_NEWS_REVISION"),
    ({"revision_number": 2}, "CONFLICTING_NEWS_REVISION"),
    ({"revision_id": "other-id"}, "CONFLICTING_NEWS_REVISION"),
    ({"news_id": "other-article-id"}, "CONFLICTING_NEWS_ARTICLE_ID"),
])
def test_conflicting_revision_identity_or_ordinal_is_rejected(changes, code):
    row = _revision()
    with pytest.raises(ContractError) as error:
        _align((row, replace(row, **changes)))
    assert error.value.code == code


def test_content_duplicate_from_different_source_is_not_silently_merged():
    first = _revision()
    second = _revision(source_id="another-synthetic-source", source_name="Another synthetic source")
    report = _align((first, second), states=(_source(), _source(source_id=second.source_id)))
    assert len(report.selected_revisions) == 2
    assert {row.source_id for row in report.selected_revisions} == {first.source_id, second.source_id}


def test_ticker_and_availability_window_filtering_are_explicit():
    old = _revision(1)
    current = _revision(2, minute=4)
    report = _align((old, current), related_ticker="VIC", window_start=_T0 + timedelta(minutes=4))
    assert report.selected_revisions == (current,)
    irrelevant = _align((current,), related_ticker="HPG")
    assert irrelevant.selected_revisions == () and irrelevant.status is NewsDataStatus.READY_NO_NEWS
    assert _reason(irrelevant, "r2") == "IRRELEVANT_TICKER"
    outside = _align((current,), window_start=_T0 + timedelta(minutes=6))
    assert outside.selected_revisions == ()
    assert _reason(outside, "r2") == "OUTSIDE_WINDOW"


def test_latest_revision_removing_ticker_does_not_resurrect_prior_ticker_metadata():
    old, current = _revision(1), _revision(2, minute=4, related_tickers=("HPG",))
    report = _align((old, current), related_ticker="VIC")
    assert report.selected_revisions == ()
    assert _reason(report, "r1") == "SUPERSEDED_AS_OF"
    assert _reason(report, "r2") == "IRRELEVANT_TICKER"


@pytest.mark.parametrize("source_status,expected", [
    (NewsSourceStatus.AVAILABLE, NewsDataStatus.READY_NO_NEWS),
    (NewsSourceStatus.UNAVAILABLE, NewsDataStatus.SOURCE_UNAVAILABLE),
    (NewsSourceStatus.PROCESSING_PENDING, NewsDataStatus.PROCESSING_PENDING),
])
def test_empty_news_is_not_conflated_with_source_failure_or_pending(source_status, expected):
    assert _align(states=(_source(status=source_status),)).status is expected


def test_missing_source_state_and_future_only_source_state_are_unavailable():
    assert _align(states=()).status is NewsDataStatus.SOURCE_UNAVAILABLE
    report = _align(states=(_source(observed_at=_CUTOFF + timedelta(seconds=1)),))
    assert report.status is NewsDataStatus.SOURCE_UNAVAILABLE
    assert report.unavailable_source_ids == ("synthetic-news",)
    assert report.source_snapshots == ()


def test_future_source_failure_does_not_leak_into_historical_alignment():
    ready = _source(observed_at=_T0)
    future = _source(status=NewsSourceStatus.UNAVAILABLE, observed_at=_CUTOFF + timedelta(minutes=1))
    report = _align((_revision(),), states=(future, ready))
    assert report.status is NewsDataStatus.READY_WITH_NEWS
    assert report.source_snapshots == (ready,)


def test_unavailable_source_status_does_not_erase_known_eligible_article():
    row = _revision()
    report = _align((row,), states=(_source(status=NewsSourceStatus.UNAVAILABLE),))
    assert report.status is NewsDataStatus.SOURCE_UNAVAILABLE
    assert report.selected_revisions == (row,)
    assert report.unavailable_source_ids == (row.source_id,)


def test_source_snapshot_conflicts_and_undeclared_sources_are_rejected():
    with pytest.raises(ContractError) as conflict:
        _align(states=(_source(), _source(status=NewsSourceStatus.UNAVAILABLE)))
    assert conflict.value.code == "CONFLICTING_NEWS_SOURCE_STATE"
    with pytest.raises(ContractError) as missing:
        _align((_revision(),), states=())
    assert missing.value.code == "NEWS_SOURCE_STATE_REQUIRED"


def test_input_order_and_timezone_offsets_do_not_change_selection():
    rows = (_revision(1), _revision(2, minute=4))
    expected = _align(rows)
    assert _align(tuple(reversed(rows))) == expected
    local_cutoff = _CUTOFF.astimezone(timezone(timedelta(hours=7)))
    observed = align_news(rows, (_source(),), prediction_as_of=local_cutoff)
    assert observed.selected_revisions == expected.selected_revisions


def test_contract_and_alignment_outputs_are_immutable():
    row = _revision(related_tickers=["VNINDEX", "VIC"])
    assert row.related_tickers == ("VIC", "VNINDEX")
    with pytest.raises(FrozenInstanceError):
        row.published_at = row.retrieved_at
    report = _align((row,))
    with pytest.raises(FrozenInstanceError):
        report.status = NewsDataStatus.READY_NO_NEWS
    assert len(report.content_digest) == 64


@pytest.mark.parametrize("field,invalid,code", [
    ("news_id", "", "INVALID_NEWS_TEXT"),
    ("source_id", "x" * 129, "INVALID_NEWS_TEXT"),
    ("source_name", "name\nwith-control", "INVALID_NEWS_TEXT"),
    ("title", "x" * 513, "INVALID_NEWS_TEXT"),
    ("canonical_url", "javascript:alert(1)", "INVALID_NEWS_URL"),
    ("canonical_url", "https://user:password@news.invalid/article", "INVALID_NEWS_URL"),
    ("canonical_url", "https://news.invalid/article#fragment", "INVALID_NEWS_URL"),
    ("canonical_url", "https://news.invalid:bad-port/article", "INVALID_NEWS_URL"),
    ("canonical_url", "relative/article", "INVALID_NEWS_URL"),
    ("revision_number", True, "INVALID_NEWS_REVISION"),
    ("revision_number", 0, "INVALID_NEWS_REVISION"),
    ("revision_number", 1_000_000_001, "INVALID_NEWS_REVISION"),
    ("content_hash", "not-a-content-hash", "INVALID_NEWS_CONTENT_HASH"),
    ("related_tickers", ("UNKNOWN",), "INVALID_NEWS_TICKERS"),
    ("related_tickers", ("VIC", "VIC"), "INVALID_NEWS_TICKERS"),
    ("processing_status", "READY", "INVALID_NEWS_PROCESSING_STATUS"),
    ("published_at", datetime(2026, 1, 1), "INVALID_NEWS_TIMESTAMP"),
    ("retrieved_at", None, "INVALID_NEWS_TIMESTAMP"),
    ("processing_status_at", None, "INVALID_NEWS_TIMESTAMP"),
    ("processing_status_at", _T0, "NEWS_TIMESTAMP_ORDER"),
    ("first_seen_at", _T0 + timedelta(days=1), "NEWS_TIMESTAMP_ORDER"),
    ("published_at", _T0 + timedelta(days=1), "NEWS_TIMESTAMP_ORDER"),
    ("available_at", _T0, "NEWS_TIMESTAMP_ORDER"),
    ("availability_evidence", None, "NEWS_AVAILABILITY_EVIDENCE_REQUIRED"),
    ("schema_version", "2.0.0", "UNSUPPORTED_NEWS_SCHEMA"),
])
def test_revision_validation_is_bounded_and_typed(field, invalid, code):
    with pytest.raises(ContractError) as error:
        _revision(**{field: invalid})
    assert error.value.code == code


@pytest.mark.parametrize("status", [NewsProcessingStatus.PENDING, NewsProcessingStatus.FAILED])
def test_unprocessed_revision_cannot_claim_availability(status):
    with pytest.raises(ContractError) as error:
        _revision(processing_status=status)
    assert error.value.code == "NEWS_AVAILABILITY_STATUS_MISMATCH"


@pytest.mark.parametrize("kwargs,code", [
    ({"prediction_as_of": None}, "INVALID_NEWS_TIMESTAMP"),
    ({"prediction_as_of": datetime(2026, 1, 1)}, "INVALID_NEWS_TIMESTAMP"),
    ({"related_ticker": "UNKNOWN"}, "INVALID_NEWS_TICKER"),
    ({"window_start": _CUTOFF + timedelta(seconds=1)}, "INVALID_NEWS_WINDOW"),
])
def test_alignment_query_validation(kwargs, code):
    values = dict(prediction_as_of=_CUTOFF)
    values.update(kwargs)
    with pytest.raises(ContractError) as error:
        align_news((), (_source(),), **values)
    assert error.value.code == code


@pytest.mark.parametrize("revisions,sources,code", [
    (None, (), "INVALID_NEWS_REVISIONS"), ("rows", (), "INVALID_NEWS_REVISIONS"),
    (({},), (), "INVALID_NEWS_REVISIONS"), ((), None, "INVALID_NEWS_SOURCES"),
    ((), ({},), "INVALID_NEWS_SOURCES"),
])
def test_alignment_requires_explicit_typed_sequences(revisions, sources, code):
    with pytest.raises(ContractError) as error:
        align_news(revisions, sources, prediction_as_of=_CUTOFF)
    assert error.value.code == code


@pytest.mark.parametrize("changes", [
    {"minute": 11},
    {"available_at": _CUTOFF + timedelta(microseconds=1)},
    {"available_at": None, "availability_basis": None, "availability_evidence": None},
    {"processing_status": NewsProcessingStatus.PENDING, "available_at": None,
     "availability_basis": None, "availability_evidence": None},
])
def test_alignment_reconstruction_rejects_future_unknown_or_unready_selected_revision(changes):
    report = _align((_revision(),))
    with pytest.raises(ContractError) as error:
        replace(report, selected_revisions=(_revision(**changes),))
    assert error.value.code == "INVALID_NEWS_ALIGNMENT"


def test_alignment_reconstruction_freezes_all_sequence_inputs_and_nested_keys():
    report = _align((_revision(),))
    revisions, decisions, sources = list(report.selected_revisions), list(report.decisions), list(report.source_snapshots)
    frozen = replace(report, selected_revisions=revisions, decisions=decisions, source_snapshots=sources,
                     unavailable_source_ids=[], pending_article_keys=[], failed_article_keys=[])
    revisions.clear()
    decisions.clear()
    sources.clear()
    assert frozen.selected_revisions == report.selected_revisions
    assert frozen.decisions == report.decisions and frozen.source_snapshots == report.source_snapshots
    assert frozen.content_digest == report.content_digest
    assert isinstance(frozen.unavailable_source_ids, tuple)
    pending_row = _revision(available_at=None, processing_status=NewsProcessingStatus.PENDING,
                            availability_basis=None, availability_evidence=None)
    pending = _align((pending_row,))
    keys = [list(pending.pending_article_keys[0])]
    frozen_pending = replace(pending, pending_article_keys=keys)
    keys[0][1] = "https://news.invalid/mutated"
    keys.append(["other-source", "https://news.invalid/other"])
    assert frozen_pending.pending_article_keys == pending.pending_article_keys
    assert isinstance(frozen_pending.pending_article_keys[0], tuple)


@pytest.mark.parametrize("changes", [
    {"selected_revisions": None}, {"decisions": "decisions"}, {"source_snapshots": ({},)},
    {"status": "READY_WITH_NEWS"}, {"status": NewsDataStatus.READY_NO_NEWS},
    {"duplicate_copy_count": True}, {"duplicate_copy_count": -1}, {"duplicate_copy_count": 10_000},
    {"related_ticker": "HPG"}, {"window_start": _CUTOFF},
    {"pending_article_keys": (("unknown-source", "https://news.invalid/unknown"),)},
    {"unavailable_source_ids": ("synthetic-news", "synthetic-news")},
])
def test_alignment_reconstruction_enforces_types_counts_relevance_and_status(changes):
    report = _align((_revision(),))
    with pytest.raises(ContractError) as error:
        replace(report, **changes)
    assert error.value.code == "INVALID_NEWS_ALIGNMENT"


def test_alignment_reconstruction_requires_selected_decisions_and_article_uniqueness():
    row = _revision()
    report = _align((row,))
    malformed = (
        {"decisions": ()},
        {"decisions": (replace(report.decisions[0], reason="SUPERSEDED_AS_OF"),)},
        {"decisions": (replace(report.decisions[0], news_id="another-news-id"),)},
        {"decisions": (*report.decisions, *report.decisions)},
        {"selected_revisions": (row, row)},
        {"selected_revisions": (row, _revision(2, minute=3))},
    )
    for changes in malformed:
        with pytest.raises(ContractError) as error:
            replace(report, **changes)
        assert error.value.code == "INVALID_NEWS_ALIGNMENT"


def test_alignment_reconstruction_rejects_future_duplicate_or_inconsistent_source_state():
    report = _align((_revision(),))
    malformed = (
        {"source_snapshots": (_source(observed_at=_CUTOFF + timedelta(seconds=1)),)},
        {"source_snapshots": (*report.source_snapshots, *report.source_snapshots)},
        {"source_snapshots": (_source(status=NewsSourceStatus.UNAVAILABLE),)},
        {"decisions": (replace(report.decisions[0], source_id="unknown-source"),)},
    )
    for changes in malformed:
        with pytest.raises(ContractError) as error:
            replace(report, **changes)
        assert error.value.code == "INVALID_NEWS_ALIGNMENT"
