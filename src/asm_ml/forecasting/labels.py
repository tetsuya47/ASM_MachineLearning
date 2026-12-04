"""Next-supplied-session Daily outcomes, separate from causal feature inputs.

Labels intentionally use a future outcome. Its end session and availability
are explicit so dataset/OOF consumers can purge overlaps before fitting. No
calendar, publication time, provider permission or readiness is inferred.
"""

from dataclasses import dataclass, field
from datetime import date, datetime

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.lineage import RecordLineage, SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.data.validation.strict_daily import _APPROVED_STOCKS


_TARGET_RULE = "next_session_close_gt_current_close"


def _availability(current: ProviderProvenance, successor: ProviderProvenance) -> datetime | None:
    if current.available_at is None or successor.available_at is None:
        return None
    return max(current.available_at, successor.available_at)


@dataclass(frozen=True, slots=True)
class LabelRow:
    symbol: str
    trading_date: date
    target: int | None
    target_end_session: date | None
    target_available_at: datetime | None
    current_provenance: ProviderProvenance
    successor_provenance: ProviderProvenance | None
    latest_retrieved_at: datetime
    unlabeled_reason: str | None
    current_lineage: RecordLineage | None = None
    successor_lineage: RecordLineage | None = None

    def __post_init__(self) -> None:
        if self.symbol not in _APPROVED_STOCKS or type(self.trading_date) is not date:
            raise ContractError("INVALID_LABEL_KEY", "A stock symbol and Daily trading date are required.")
        if not isinstance(self.current_provenance, ProviderProvenance):
            raise ContractError("INVALID_LABEL_PROVENANCE", "Current observation provenance is required.")
        for lineage, session, provenance in ((self.current_lineage, self.trading_date, self.current_provenance),
                                             (self.successor_lineage, self.target_end_session, self.successor_provenance)):
            if lineage is not None and (not isinstance(lineage, RecordLineage)
                    or lineage.identity.symbol != self.symbol or lineage.trading_date != session
                    or lineage.provenance != provenance):
                raise ContractError("INVALID_LABEL_PROVENANCE", "Label source lineage must match its key and provenance.")
        if self.target_end_session is not None and (
                type(self.target_end_session) is not date or self.target_end_session <= self.trading_date):
            raise ContractError("INVALID_LABEL_END_SESSION", "The outcome session must follow the input session.")
        if self.target is None:
            if (self.successor_provenance is not None or self.target_available_at is not None
                    or self.unlabeled_reason not in {"NO_NEXT_SESSION_IN_SCOPE", "NEXT_SESSION_UNOBSERVED"}
                    or self.latest_retrieved_at != self.current_provenance.retrieved_at):
                raise ContractError("INVALID_UNLABELED_ROW", "An unlabeled row cannot claim successor evidence.")
            if ((self.target_end_session is None) != (self.unlabeled_reason == "NO_NEXT_SESSION_IN_SCOPE")):
                raise ContractError("INVALID_UNLABELED_ROW", "The missing-outcome reason must match the supplied scope.")
        else:
            if type(self.target) is not int or self.target not in (0, 1):
                raise ContractError("INVALID_LABEL_TARGET", "The binary target must be integer zero or one.")
            successor = self.successor_provenance
            if (not isinstance(successor, ProviderProvenance) or self.target_end_session is None
                    or self.unlabeled_reason is not None
                    or successor.provider_id != self.current_provenance.provider_id):
                raise ContractError("INVALID_LABEL_PROVENANCE", "A labeled outcome needs matching successor provenance.")
            if (self.target_available_at != _availability(self.current_provenance, successor)
                    or self.latest_retrieved_at != max(self.current_provenance.retrieved_at, successor.retrieved_at)):
                raise ContractError("INVALID_LABEL_TIMESTAMPS", "Label timestamps must retain source semantics.")

    @property
    def key(self) -> tuple[str, date]:
        return self.symbol, self.trading_date


@dataclass(frozen=True, slots=True)
class LabelSet:
    rows: tuple[LabelRow, ...]
    dataset_id: str
    panel_digest: str
    evidence_class: EvidenceClass
    schema_version: str = "1.0.0"
    horizon: str = field(default="1d", init=False)
    target_rule: str = field(default=_TARGET_RULE, init=False)
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if (self.schema_version != "1.0.0" or not isinstance(self.dataset_id, str)
                or not self.dataset_id.strip() or not isinstance(self.panel_digest, str)
                or len(self.panel_digest) != 64 or any(char not in "0123456789abcdef" for char in self.panel_digest)
                or not isinstance(self.evidence_class, EvidenceClass)):
            raise ContractError("INVALID_LABEL_SET", "Versioned panel identity and evidence class are required.")
        if not isinstance(self.rows, (tuple, list)) or any(not isinstance(row, LabelRow) for row in self.rows):
            raise ContractError("INVALID_LABEL_SET", "An explicit sequence of LabelRow values is required.")
        rows = tuple(self.rows)
        keys = tuple(row.key for row in rows)
        if len(set(keys)) != len(keys) or keys != tuple(sorted(keys)):
            raise ContractError("INVALID_LABEL_ORDER", "Label keys must be unique and in canonical order.")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "dataset_id": self.dataset_id,
            "panel_digest": self.panel_digest, "evidence_class": self.evidence_class,
            "horizon": self.horizon, "target_rule": self.target_rule, "rows": rows,
        }))

    @property
    def labeled(self) -> tuple[LabelRow, ...]:
        return tuple(row for row in self.rows if row.target is not None)

    @property
    def unlabeled(self) -> tuple[LabelRow, ...]:
        return tuple(row for row in self.rows if row.target is None)

    @property
    def real_readiness_eligible(self) -> bool:
        return False

    @property
    def lineage(self):
        entries = {row.key: row.current_lineage for row in self.rows}
        entries.update({(row.symbol, row.target_end_session): row.successor_lineage for row in self.rows
                        if row.successor_provenance is not None})
        return SourceLineageCatalog(entries)

    @property
    def lineage_status(self):
        return self.lineage.completeness


def generate_daily_labels(panel: DailyPanel) -> LabelSet:
    """Compare only the exact next supplied session; never bridge missing data.

    Context indices have no prediction labels. Missing successor observations
    and the end of the supplied session scope remain explicitly unlabeled.
    target_available_at is unknown if either source availability is unknown;
    retrieval time is retained separately and is never used as availability.
    """
    if not isinstance(panel, DailyPanel):
        raise ContractError("INVALID_LABEL_INPUT", "An explicit DailyPanel is required.")
    observations = {(row.symbol, row.trading_date): row for row in panel.records}
    next_sessions = {symbol: {session: scope[index + 1] if index + 1 < len(scope) else None
                              for index, session in enumerate(scope)}
                     for symbol, scope in panel.sessions.items()}
    labels = []
    for current in panel.records:
        if current.instrument_type.value != "STOCK":
            continue
        following = next_sessions[current.symbol][current.trading_date]
        successor = observations.get((current.symbol, following))
        labels.append(LabelRow(
            symbol=current.symbol, trading_date=current.trading_date,
            target=int(successor.close > current.close) if successor is not None else None,
            target_end_session=following,
            target_available_at=_availability(current.provenance, successor.provenance) if successor is not None else None,
            current_provenance=current.provenance,
            successor_provenance=successor.provenance if successor is not None else None,
            latest_retrieved_at=max(current.retrieved_at, successor.retrieved_at) if successor is not None else current.retrieved_at,
            unlabeled_reason=None if successor is not None else (
                "NO_NEXT_SESSION_IN_SCOPE" if following is None else "NEXT_SESSION_UNOBSERVED"),
            current_lineage=current.lineage,
            successor_lineage=successor.lineage if successor is not None else None,
        ))
    return LabelSet(tuple(labels), panel.dataset_id, panel.content_digest, panel.evidence_class)


__all__ = ["LabelRow", "LabelSet", "generate_daily_labels"]
