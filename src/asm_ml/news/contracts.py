"""Bounded immutable news revision metadata supplied explicitly by callers.

No URL is fetched or canonicalized here. Canonical identity and content hash
are caller assertions, not proof of source permission or reliability. Dates
without a trustworthy publication time must use published_at=None. Observed
and availability clocks are never copied or inferred from one another.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from urllib.parse import urlsplit

from asm_ml.core.errors import ContractError
from asm_ml.data.validation.strict_daily import _APPROVED_INDICES, _APPROVED_STOCKS


_SYMBOLS = frozenset(_APPROVED_STOCKS + _APPROVED_INDICES)


def _text(value: object, name: str, maximum: int) -> None:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(ord(character) < 32 for character in value)):
        raise ContractError("INVALID_NEWS_TEXT", "Bounded nonempty text without control characters is required.", field=name)


def _aware(value: object, name: str, *, nullable: bool = False) -> None:
    if nullable and value is None:
        return
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ContractError("INVALID_NEWS_TIMESTAMP", "An explicit timezone-aware timestamp is required.", field=name)


class NewsProcessingStatus(str, Enum):
    PENDING = "PENDING"
    READY = "READY"
    FAILED = "FAILED"


class NewsSourceStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    PROCESSING_PENDING = "PROCESSING_PENDING"


@dataclass(frozen=True, slots=True)
class NewsRevision:
    news_id: str
    source_id: str
    source_name: str
    canonical_url: str
    revision_id: str
    revision_number: int
    title: str
    content_hash: str
    related_tickers: tuple[str, ...]
    published_at: datetime | None
    first_seen_at: datetime
    retrieved_at: datetime
    available_at: datetime | None
    processing_status: NewsProcessingStatus
    processing_status_at: datetime
    availability_basis: str | None = None
    availability_evidence: str | None = None
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.schema_version != "1.0.0":
            raise ContractError("UNSUPPORTED_NEWS_SCHEMA", "Unsupported news revision schema.")
        for name, maximum in (("news_id", 128), ("source_id", 128), ("source_name", 200),
                              ("canonical_url", 2048), ("revision_id", 128), ("title", 512)):
            _text(getattr(self, name), name, maximum)
        try:
            parts = urlsplit(self.canonical_url)
            valid_url = (parts.scheme in ("https", "http") and parts.hostname is not None
                         and parts.username is None and parts.password is None and not parts.fragment
                         and not any(character.isspace() for character in self.canonical_url))
            parts.port  # Validate a supplied port without connecting to the URL.
        except ValueError:
            valid_url = False
        if not valid_url:
            raise ContractError("INVALID_NEWS_URL", "An absolute HTTP(S) canonical URL without credentials or fragment is required.")
        if type(self.revision_number) is not int or not 1 <= self.revision_number <= 1_000_000_000:
            raise ContractError("INVALID_NEWS_REVISION", "A bounded positive plain integer revision number is required.")
        if (not isinstance(self.content_hash, str) or len(self.content_hash) != 64
                or any(character not in "0123456789abcdef" for character in self.content_hash)):
            raise ContractError("INVALID_NEWS_CONTENT_HASH", "An explicit lowercase SHA-256 content fingerprint is required.")
        tickers = self.related_tickers
        if (not isinstance(tickers, (tuple, list)) or len(tickers) > len(_SYMBOLS)
                or any(not isinstance(ticker, str) or ticker not in _SYMBOLS for ticker in tickers)
                or len(set(tickers)) != len(tickers)):
            raise ContractError("INVALID_NEWS_TICKERS", "Distinct approved stock/context symbols are required.")
        object.__setattr__(self, "related_tickers", tuple(sorted(tickers)))
        if not isinstance(self.processing_status, NewsProcessingStatus):
            raise ContractError("INVALID_NEWS_PROCESSING_STATUS", "An explicit typed processing status is required.")
        for name in ("published_at", "first_seen_at", "retrieved_at", "available_at", "processing_status_at"):
            _aware(getattr(self, name), name, nullable=name in ("published_at", "available_at"))
        if (self.first_seen_at > self.retrieved_at
                or self.published_at is not None and self.published_at > self.retrieved_at
                or self.processing_status_at < self.retrieved_at
                or self.available_at is not None and self.available_at < self.processing_status_at):
            raise ContractError("NEWS_TIMESTAMP_ORDER", "Observed, retrieved and processed clocks must preserve their causal order.")
        for name in ("availability_basis", "availability_evidence"):
            value = getattr(self, name)
            if value is not None:
                _text(value, name, 1024)
        if self.available_at is not None:
            if self.processing_status is not NewsProcessingStatus.READY:
                raise ContractError("NEWS_AVAILABILITY_STATUS_MISMATCH", "Only a READY revision may declare availability.")
            if not self.availability_basis or not self.availability_evidence:
                raise ContractError("NEWS_AVAILABILITY_EVIDENCE_REQUIRED", "Availability requires an explicit basis and evidence.")

    @property
    def article_key(self) -> tuple[str, str]:
        return self.source_id, self.canonical_url

    @property
    def revision_key(self) -> tuple[str, str, str]:
        return self.source_id, self.canonical_url, self.revision_id


@dataclass(frozen=True, slots=True)
class NewsSourceSnapshot:
    """Explicit source state observed at a stated time, never a permission gate."""

    source_id: str
    status: NewsSourceStatus
    observed_at: datetime
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        _text(self.source_id, "source_id", 128)
        _aware(self.observed_at, "observed_at")
        if self.schema_version != "1.0.0":
            raise ContractError("UNSUPPORTED_NEWS_SCHEMA", "Unsupported news source snapshot schema.")
        if not isinstance(self.status, NewsSourceStatus):
            raise ContractError("INVALID_NEWS_SOURCE_STATUS", "An explicit typed source status is required.")


__all__ = ["NewsProcessingStatus", "NewsRevision", "NewsSourceSnapshot", "NewsSourceStatus"]
