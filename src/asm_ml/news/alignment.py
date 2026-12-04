"""Causal news revision selection on supplied metadata, with no I/O.

The optional window is defined by known available_at, never a manufactured
publication time. Unknown availability is excluded. A future revision cannot
replace an earlier eligible revision. Source status describes completeness
separately: retained eligible news can coexist with an unavailable source or
unfinished newer revision. No sentiment or score is filled for absent news.

READY_NO_NEWS describes these supplied revision and source-state snapshots;
it does not attest external source coverage or prove that no article exists.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from urllib.parse import urlsplit

from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.news.contracts import (
    NewsProcessingStatus, NewsRevision, NewsSourceSnapshot, NewsSourceStatus, _SYMBOLS, _aware, _text,
)


_PENDING_REASONS = frozenset({"PROCESSING_PENDING", "UNKNOWN_AVAILABILITY", "NOT_AVAILABLE_AS_OF",
                              "PROCESSING_STATE_NOT_OBSERVED_AS_OF"})
_DECISION_REASONS = _PENDING_REASONS | {
    "PROCESSING_FAILED", "NOT_OBSERVED_AS_OF", "SELECTED", "SUPERSEDED_AS_OF",
    "IRRELEVANT_TICKER", "OUTSIDE_WINDOW",
}


def _invalid_alignment() -> None:
    raise ContractError("INVALID_NEWS_ALIGNMENT", "News alignment identities, causal eligibility and status must agree.")


def _article_key(value: object) -> tuple[str, str]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        _invalid_alignment()
    source_id, canonical_url = value
    _text(source_id, "source_id", 128)
    _text(canonical_url, "canonical_url", 2048)
    try:
        parts = urlsplit(canonical_url)
        valid = (parts.scheme in ("https", "http") and parts.hostname is not None
                 and parts.username is None and parts.password is None and not parts.fragment
                 and not any(character.isspace() for character in canonical_url))
        parts.port
    except ValueError:
        valid = False
    if not valid:
        _invalid_alignment()
    return source_id, canonical_url


class NewsDataStatus(str, Enum):
    READY_WITH_NEWS = "READY_WITH_NEWS"
    READY_NO_NEWS = "READY_NO_NEWS"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    PROCESSING_PENDING = "PROCESSING_PENDING"
    PROCESSING_FAILED = "PROCESSING_FAILED"


@dataclass(frozen=True, slots=True)
class NewsRevisionDecision:
    source_id: str
    canonical_url: str
    news_id: str
    revision_id: str
    reason: str

    def __post_init__(self) -> None:
        _article_key((self.source_id, self.canonical_url))
        _text(self.news_id, "news_id", 128)
        _text(self.revision_id, "revision_id", 128)
        if not isinstance(self.reason, str) or self.reason not in _DECISION_REASONS:
            _invalid_alignment()


@dataclass(frozen=True, slots=True)
class NewsAlignment:
    prediction_as_of: datetime
    window_start: datetime | None
    related_ticker: str | None
    status: NewsDataStatus
    selected_revisions: tuple[NewsRevision, ...]
    decisions: tuple[NewsRevisionDecision, ...]
    source_snapshots: tuple[NewsSourceSnapshot, ...]
    unavailable_source_ids: tuple[str, ...]
    pending_article_keys: tuple[tuple[str, str], ...]
    failed_article_keys: tuple[tuple[str, str], ...]
    duplicate_copy_count: int
    schema_version: str = field(default="1.0.0", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        _aware(self.prediction_as_of, "prediction_as_of")
        _aware(self.window_start, "window_start", nullable=True)
        if (not isinstance(self.status, NewsDataStatus)
                or self.window_start is not None and self.window_start > self.prediction_as_of
                or self.related_ticker is not None and (not isinstance(self.related_ticker, str)
                                                       or self.related_ticker not in _SYMBOLS)):
            _invalid_alignment()
        for name, item_type, limit in (("selected_revisions", NewsRevision, 10_000),
                                       ("decisions", NewsRevisionDecision, 10_000),
                                       ("source_snapshots", NewsSourceSnapshot, 1000)):
            supplied = getattr(self, name)
            if (not isinstance(supplied, (tuple, list)) or len(supplied) > limit
                    or any(not isinstance(item, item_type) for item in supplied)):
                _invalid_alignment()
            object.__setattr__(self, name, tuple(supplied))
        if (not isinstance(self.unavailable_source_ids, (tuple, list)) or len(self.unavailable_source_ids) > 1000
                or type(self.duplicate_copy_count) is not int or self.duplicate_copy_count < 0
                or self.duplicate_copy_count + len(self.decisions) > 10_000
                or self.duplicate_copy_count > 0 and not self.decisions):
            _invalid_alignment()
        for source in self.unavailable_source_ids:
            _text(source, "source_id", 128)
        if len(set(self.unavailable_source_ids)) != len(self.unavailable_source_ids):
            _invalid_alignment()
        object.__setattr__(self, "unavailable_source_ids", tuple(self.unavailable_source_ids))
        for name in ("pending_article_keys", "failed_article_keys"):
            supplied = getattr(self, name)
            if not isinstance(supplied, (tuple, list)) or len(supplied) > 10_000:
                _invalid_alignment()
            keys = tuple(_article_key(key) for key in supplied)
            if len(set(keys)) != len(keys):
                _invalid_alignment()
            object.__setattr__(self, name, keys)
        if set(self.pending_article_keys).intersection(self.failed_article_keys):
            _invalid_alignment()
        states = {state.source_id: state for state in self.source_snapshots}
        if (len(states) != len(self.source_snapshots)
                or any(state.observed_at > self.prediction_as_of for state in self.source_snapshots)
                or any((state.status is NewsSourceStatus.UNAVAILABLE) != (source in self.unavailable_source_ids)
                       for source, state in states.items())):
            _invalid_alignment()
        known_sources = set(states).union(self.unavailable_source_ids)
        decision_map, article_ids, article_reasons = {}, {}, {}
        for decision in self.decisions:
            key = decision.source_id, decision.canonical_url, decision.revision_id
            article = key[:2]
            if (key in decision_map or decision.source_id not in known_sources
                    or article in article_ids and article_ids[article] != decision.news_id):
                _invalid_alignment()
            decision_map[key] = decision
            article_ids[article] = decision.news_id
            article_reasons.setdefault(article, set()).add(decision.reason)
        selected_keys, selected_articles = set(), set()
        for row in self.selected_revisions:
            decision = decision_map.get(row.revision_key)
            if (row.article_key in selected_articles or row.processing_status is not NewsProcessingStatus.READY
                    or row.available_at is None or row.available_at > self.prediction_as_of
                    or row.first_seen_at > self.prediction_as_of or row.retrieved_at > self.prediction_as_of
                    or row.processing_status_at > self.prediction_as_of
                    or self.window_start is not None and row.available_at < self.window_start
                    or self.related_ticker is not None and self.related_ticker not in row.related_tickers
                    or decision is None or decision.reason != "SELECTED" or decision.news_id != row.news_id):
                _invalid_alignment()
            selected_keys.add(row.revision_key)
            selected_articles.add(row.article_key)
        if selected_keys != {key for key, decision in decision_map.items() if decision.reason == "SELECTED"}:
            _invalid_alignment()
        for keys, reasons in ((self.pending_article_keys, _PENDING_REASONS),
                              (self.failed_article_keys, {"PROCESSING_FAILED"})):
            if any(not article_reasons.get(key, set()).intersection(reasons) for key in keys):
                _invalid_alignment()
        if not known_sources or self.unavailable_source_ids:
            expected_status = NewsDataStatus.SOURCE_UNAVAILABLE
        elif self.failed_article_keys:
            expected_status = NewsDataStatus.PROCESSING_FAILED
        elif self.pending_article_keys or any(state.status is NewsSourceStatus.PROCESSING_PENDING for state in states.values()):
            expected_status = NewsDataStatus.PROCESSING_PENDING
        else:
            expected_status = NewsDataStatus.READY_WITH_NEWS if self.selected_revisions else NewsDataStatus.READY_NO_NEWS
        if self.status is not expected_status:
            _invalid_alignment()
        object.__setattr__(self, "content_digest", canonical_digest({
            "prediction_as_of": self.prediction_as_of, "window_start": self.window_start,
            "related_ticker": self.related_ticker, "status": self.status,
            "selected_revisions": self.selected_revisions, "decisions": self.decisions,
            "source_snapshots": self.source_snapshots,
            "unavailable_source_ids": self.unavailable_source_ids,
            "pending_article_keys": self.pending_article_keys, "failed_article_keys": self.failed_article_keys,
            "duplicate_copy_count": self.duplicate_copy_count, "schema_version": self.schema_version,
        }))

    @property
    def real_readiness_eligible(self) -> bool:
        return False


def align_news(
    revisions: Sequence[NewsRevision],
    source_snapshots: Sequence[NewsSourceSnapshot],
    *,
    prediction_as_of: datetime,
    related_ticker: str | None = None,
    window_start: datetime | None = None,
) -> NewsAlignment:
    """Select the latest eligible revision per source/canonical URL as of cutoff."""
    _aware(prediction_as_of, "prediction_as_of")
    _aware(window_start, "window_start", nullable=True)
    if window_start is not None and window_start > prediction_as_of:
        raise ContractError("INVALID_NEWS_WINDOW", "Window start must not follow the prediction cutoff.")
    if related_ticker is not None and (not isinstance(related_ticker, str) or related_ticker not in _SYMBOLS):
        raise ContractError("INVALID_NEWS_TICKER", "The optional ticker must belong to the approved universe.")
    if (not isinstance(revisions, Sequence) or isinstance(revisions, (str, bytes)) or len(revisions) > 10_000
            or any(not isinstance(row, NewsRevision) for row in revisions)):
        raise ContractError("INVALID_NEWS_REVISIONS", "A bounded sequence of typed news revisions is required.")
    if (not isinstance(source_snapshots, Sequence) or isinstance(source_snapshots, (str, bytes))
            or len(source_snapshots) > 1000 or any(not isinstance(row, NewsSourceSnapshot) for row in source_snapshots)):
        raise ContractError("INVALID_NEWS_SOURCES", "A bounded sequence of explicit typed source snapshots is required.")
    states, declared_sources = {}, {row.source_id for row in source_snapshots}
    snapshot_keys = {}
    for state in source_snapshots:
        key = state.source_id, state.observed_at
        if key in snapshot_keys and snapshot_keys[key] != state:
            raise ContractError("CONFLICTING_NEWS_SOURCE_STATE", "A source has conflicting state at the same observation time.")
        snapshot_keys[key] = state
        if state.observed_at <= prediction_as_of:
            previous = states.get(state.source_id)
            if previous is None or state.observed_at > previous.observed_at:
                states[state.source_id] = state
    unique, revision_ordinals, article_ids, duplicates = {}, {}, {}, 0
    for row in revisions:
        if row.source_id not in declared_sources:
            raise ContractError("NEWS_SOURCE_STATE_REQUIRED", "Each revision source requires an explicit source snapshot.")
        if row.article_key in article_ids and article_ids[row.article_key] != row.news_id:
            raise ContractError("CONFLICTING_NEWS_ARTICLE_ID", "Revisions of one source article must preserve its news identity.")
        article_ids[row.article_key] = row.news_id
        ordinal_key = (*row.article_key, row.revision_number)
        if ordinal_key in revision_ordinals and revision_ordinals[ordinal_key] != row.revision_id:
            raise ContractError("CONFLICTING_NEWS_REVISION", "A revision ordinal cannot identify different source revisions.")
        revision_ordinals[ordinal_key] = row.revision_id
        if row.revision_key in unique:
            if unique[row.revision_key] != row:
                raise ContractError("CONFLICTING_NEWS_REVISION", "One source revision identity cannot carry conflicting payloads.")
            duplicates += 1
        else:
            unique[row.revision_key] = row
    ordered = tuple(sorted(unique.values(), key=lambda row: (*row.article_key, row.revision_number, row.revision_id)))
    reasons, candidates, latest_observed = {}, {}, {}
    for row in ordered:
        if row.first_seen_at > prediction_as_of or row.retrieved_at > prediction_as_of:
            reason = "NOT_OBSERVED_AS_OF"
        else:
            latest_observed[row.article_key] = row
            if row.processing_status_at > prediction_as_of:
                reason = "PROCESSING_STATE_NOT_OBSERVED_AS_OF"
            elif row.processing_status is NewsProcessingStatus.PENDING:
                reason = "PROCESSING_PENDING"
            elif row.processing_status is NewsProcessingStatus.FAILED:
                reason = "PROCESSING_FAILED"
            elif row.available_at is None:
                reason = "UNKNOWN_AVAILABILITY"
            elif row.available_at > prediction_as_of:
                reason = "NOT_AVAILABLE_AS_OF"
            else:
                reason = "SELECTED"
                prior = candidates.get(row.article_key)
                if prior is not None:
                    reasons[prior.revision_key] = "SUPERSEDED_AS_OF"
                candidates[row.article_key] = row
        reasons[row.revision_key] = reason
    # Filter after revision selection: an older revision must not reappear
    # simply because the latest eligible revision changes ticker relevance.
    for key, row in tuple(candidates.items()):
        if related_ticker is not None and related_ticker not in row.related_tickers:
            reasons[row.revision_key] = "IRRELEVANT_TICKER"
            del candidates[key]
        elif window_start is not None and row.available_at < window_start:
            reasons[row.revision_key] = "OUTSIDE_WINDOW"
            del candidates[key]
    unavailable = tuple(sorted(source for source in declared_sources
                               if source not in states or states[source].status is NewsSourceStatus.UNAVAILABLE))
    relevant_latest = {key: row for key, row in latest_observed.items()
                       if related_ticker is None or related_ticker in row.related_tickers or key in candidates}
    pending = tuple(sorted(key for key, row in relevant_latest.items()
                           if reasons[row.revision_key] in ("PROCESSING_PENDING", "UNKNOWN_AVAILABILITY", "NOT_AVAILABLE_AS_OF",
                                                           "PROCESSING_STATE_NOT_OBSERVED_AS_OF")))
    failed = tuple(sorted(key for key, row in relevant_latest.items() if reasons[row.revision_key] == "PROCESSING_FAILED"))
    if not declared_sources or unavailable:
        status = NewsDataStatus.SOURCE_UNAVAILABLE
    elif failed:
        status = NewsDataStatus.PROCESSING_FAILED
    elif pending or any(state.status is NewsSourceStatus.PROCESSING_PENDING for state in states.values()):
        status = NewsDataStatus.PROCESSING_PENDING
    else:
        status = NewsDataStatus.READY_WITH_NEWS if candidates else NewsDataStatus.READY_NO_NEWS
    decisions = tuple(NewsRevisionDecision(row.source_id, row.canonical_url, row.news_id,
                                         row.revision_id, reasons[row.revision_key]) for row in ordered)
    return NewsAlignment(prediction_as_of, window_start, related_ticker, status,
                         tuple(candidates[key] for key in sorted(candidates)), decisions,
                         tuple(states[source] for source in sorted(states)), unavailable, pending, failed, duplicates)


__all__ = ["NewsAlignment", "NewsDataStatus", "NewsRevisionDecision", "align_news"]
