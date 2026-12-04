"""Pure synthetic quality summaries of existing strict-validation outcomes.

No check here fetches data, revalidates OHLC, resolves external evidence, or
approves a dataset. Caller assertions and unresolved warnings remain visible.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import date, datetime, timezone
from decimal import Decimal
from math import isfinite

from asm_ml.config.loader import UniverseConfig
from asm_ml.data.contracts import NormalizedDailySecurityRecord, RawMarketRecord
from asm_ml.data.validation import PriceScaleConversionTrace, SecurityValidationResult
from asm_ml.data.validation.daily import _parse_date
from asm_ml.data.validation.strict_daily import _known as _strict_known


_EVIDENCE_CODES = frozenset({
    "OWNER_DECISION_REQUIRED", "METADATA_REQUIRED", "METADATA_UNVERIFIED",
    "CALENDAR_NOT_SUPPLIED", "CALENDAR_UNVERIFIED", "AVAILABILITY_UNKNOWN",
    "FINALITY_UNKNOWN", "TIMEZONE_UNRESOLVED", "ADJUSTMENT_UNKNOWN",
    "BLOCKED_UNVERIFIED_CONVERSION",
    "AVAILABILITY_EVIDENCE_UNKNOWN", "VOLUME_FIDELITY_UNKNOWN",
})
_DATA_CODES = frozenset({
    "INVALID_UNIVERSE", "METADATA_COUNT_MISMATCH", "EMPTY_BATCH",
    "INVALID_TIMESTAMP", "INVALID_TIMEZONE", "MARKET_DATE_MISMATCH",
    "CALENDAR_SCOPE_MISMATCH", "INVALID_EXPECTED_SESSIONS", "LATEST_SESSION_MISMATCH",
    "FUTURE_EXPECTED_SESSION", "UNEXPECTED_INSTRUMENT", "INSTRUMENT_ROLE_MISMATCH",
    "SYMBOL_MAPPING_MISMATCH", "CANONICAL_SYMBOL_MISMATCH", "INSTRUMENT_TYPE_MISMATCH",
    "INVALID_PROVENANCE", "SERIES_METADATA_MISMATCH", "SOURCE_PROVENANCE_MISMATCH",
    "TIMESTAMP_PROVENANCE_MISMATCH", "INVALID_PRICE_SCALE", "BLOCKED_UNSUPPORTED_CONVERSION",
    "INVALID_CURRENCY", "INVALID_PRICE_UNIT", "MIXED_OHLC_BASIS", "INVALID_DATA_STATUS",
    "INVALID_DATE", "OUT_OF_ORDER", "EXTRA_TRADING_SESSION", "FUTURE_TRADING_DATE",
    "MISSING_OHLC", "MISSING_VOLUME", "NON_NUMERIC_PRICE", "NON_NUMERIC_VOLUME",
    "NEGATIVE_VOLUME", "NON_POSITIVE_PRICE", "INVALID_OHLC_RELATIONSHIP",
    "INCOMPLETE_CANDLE", "FINALITY_BEFORE_SESSION", "RETRIEVAL_AFTER_CUTOFF",
    "AVAILABILITY_AFTER_CUTOFF", "AVAILABILITY_BEFORE_FINALITY", "MULTIPLE_SOURCES",
    "DUPLICATE_SYMBOL_DATE", "DUPLICATE_TICKER_DATE", "SERIES_INCONSISTENT",
    "MISSING_INSTRUMENT", "MISSING_TRADING_SESSION", "NORMALIZATION_CONTRACT_INVALID",
    "MISSING_ACCEPTED_SESSION", "STALE_SERIES", "PROVIDER_UNAVAILABLE",
    "PROVIDER_UNVERIFIED", "PROVIDER_BLOCKED", "MISSING_REQUIRED_FIELD",
    "INVALID_TICKER", "INVALID_ADJUSTMENT_POLICY",
    "BLOCKED_AMBIGUOUS_CONVERSION", "CONVERSION_SCOPE_MISMATCH",
    "CONVERSION_FACTOR_MISMATCH", "CONVERSION_ARITHMETIC_FAILED",
    "INTERVAL_MISMATCH", "SOURCE_RESOLUTION_MISMATCH", "INVALID_VOLUME_STATE",
    "MISSING_VOLUME_OBSERVATION", "UPSTREAM_IMPUTED_VOLUME", "VOLUME_STATE_MISMATCH",
})

# These are the fixed report requirements, not provider mappings or aliases.
_STOCKS = ("VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS")
_INDICES = ("VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX")
_MAX_DECIMAL_DISPLAY_CHARS = 4096


def _known(value: object) -> bool:
    return _strict_known(value)


def _json_safe(value: object) -> object:
    """Copy supported values to JSON primitives without implicit type coercion."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Report metadata must not contain nonfinite values.")
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Report metadata must not contain nonfinite values.")
        # Fixed-point formatting expands the exponent. Compute its output
        # length first so a cheap, huge exponent cannot allocate a huge string.
        parts = value.as_tuple()
        digits, exponent = len(parts.digits), parts.exponent
        if exponent >= 0:
            size = parts.sign + (1 if value.is_zero() else digits + exponent)
        else:
            size = parts.sign + max(1, digits + exponent) + 1 - exponent
        if size > _MAX_DECIMAL_DISPLAY_CHARS:
            raise ValueError("Report Decimal metadata exceeds its display limit.")
        return format(value, "f")
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return value.isoformat()
        return value.astimezone(timezone.utc).isoformat()
    if type(value) is date:
        return value.isoformat()
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Report metadata keys must be strings.")
        return {key: _json_safe(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    raise TypeError("Unsupported report metadata type.")


def _counts(values) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadinessException:
    """Caller-declared disposition; completeness never waives coverage or quality.

    Supply affected_sessions or an inclusive scope_start/scope_end interval.
    Evidence references and reviewer declarations are never independently checked.
    """

    exception_id: str | None = None
    symbol: str | None = None
    affected_sessions: tuple[date, ...] | None = None
    scope_start: date | None = None
    scope_end: date | None = None
    exception_type: str | None = None
    evidence_ref: str | None = None
    rule_id: str | None = None
    rule_version: str | None = None
    reviewer: str | None = None
    disposition: str | None = None
    acceptance_impact: str | None = None
    resolved: bool | None = None

    def __post_init__(self):
        if isinstance(self.affected_sessions, (tuple, list)):
            object.__setattr__(self, "affected_sessions", tuple(self.affected_sessions))


def _exception_assessment(exceptions, validation, inventory, *, window=None):
    """One shared exception schema/lineage checker for D1, D2 and D3."""
    missing, failures, rows, seen = [], [], [], set()
    if exceptions is None:
        return [], ["EXCEPTIONS_NOT_REVIEWED"], []
    if isinstance(exceptions, (str, bytes)) or not isinstance(exceptions, Sequence):
        raise TypeError("exceptions must be an explicit sequence of mappings or ReadinessException values")
    for position, declaration in enumerate(exceptions):
        local_missing, local_failed = [], []
        if isinstance(declaration, ReadinessException):
            item = {field.name: getattr(declaration, field.name) for field in fields(declaration)}
        elif isinstance(declaration, Mapping):
            item = declaration
        else:
            item = {}
            local_failed.append("EXCEPTION_SCHEMA_INVALID")
        try:
            copied = _json_safe(item)
        except (TypeError, ValueError):
            copied = {"unsupported_declaration_values": True}
            local_failed.append("EXCEPTION_SCHEMA_INVALID")
        for name in ("exception_id", "symbol", "exception_type", "evidence_ref", "rule_id",
                     "rule_version", "reviewer", "disposition", "acceptance_impact"):
            value = item.get(name)
            if value is not None and not isinstance(value, str):
                local_failed.append("EXCEPTION_FIELD_TYPE_INVALID:" + name)
            if not _known(value):
                local_missing.append("EXCEPTION_REQUIRED_FIELD:" + name)
        exception_id, symbol = item.get("exception_id"), item.get("symbol")
        if _known(exception_id):
            if exception_id in seen:
                local_failed.append("EXCEPTION_ID_DUPLICATE")
            seen.add(exception_id)
        if _known(symbol) and symbol not in inventory["symbols"]:
            local_failed.append("EXCEPTION_SYMBOL_SCOPE_MISMATCH")
        declared_sessions = item.get("affected_sessions")
        sessions, start, end = (), None, None
        if declared_sessions is not None:
            if (not isinstance(declared_sessions, (tuple, list)) or not declared_sessions
                    or any(_parse_date(value) is None for value in declared_sessions)):
                local_failed.append("EXCEPTION_SESSION_SCOPE_INVALID")
            else:
                sessions = tuple(_parse_date(value) for value in declared_sessions)
                if len(set(sessions)) != len(sessions):
                    local_failed.append("EXCEPTION_SESSION_SCOPE_INVALID")
        if item.get("scope_start") is not None or item.get("scope_end") is not None:
            start, end = _parse_date(item.get("scope_start")), _parse_date(item.get("scope_end"))
            if start is None or end is None or start > end:
                local_failed.append("EXCEPTION_DATE_SCOPE_INVALID")
            elif sessions and any(session < start or session > end for session in sessions):
                local_failed.append("EXCEPTION_DATE_SCOPE_MISMATCH")
        if not sessions and start is None and end is None:
            local_missing.append("EXCEPTION_AFFECTED_SCOPE_REQUIRED")
        if window is not None:
            if type(window.start_date) is not date or type(window.end_date) is not date:
                local_missing.append("EXCEPTION_WINDOW_SCOPE_UNKNOWN")
            elif (any(not window.start_date <= session <= window.end_date for session in sessions)
                  or start is not None and start < window.start_date
                  or end is not None and end > window.end_date):
                local_failed.append("EXCEPTION_WINDOW_SCOPE_MISMATCH")
        impact = item.get("acceptance_impact")
        if _known(impact) and impact not in {"documentation_only", "blocks_acceptance"}:
            local_failed.append("EXCEPTION_ACCEPTANCE_IMPACT_INVALID")
        if (isinstance(impact, str) and "waiv" in impact.lower()
                or any(item.get(name) is True for name in (
                    "waive_five_year_requirement", "waive_coverage", "coverage_requirement_waived"))):
            local_failed.append("EXCEPTION_WAIVER_FORBIDDEN")
        if impact == "blocks_acceptance":
            local_missing.append("EXCEPTION_ACCEPTANCE_BLOCKED")
        disposition = item.get("disposition")
        if isinstance(disposition, str) and disposition.strip().lower() in {"denied", "rejected", "unresolved"}:
            local_failed.append("EXCEPTION_DISPOSITION_UNRESOLVED")
        if type(item.get("resolved")) is not bool:
            local_missing.append("EXCEPTION_RESOLUTION_REQUIRED")
            if item.get("resolved") is not None:
                local_failed.append("EXCEPTION_RESOLUTION_INVALID")
        declared_resolved = item.get("resolved") is True and not local_missing and not local_failed
        if not declared_resolved:
            local_missing.append("EXCEPTION_UNRESOLVED")
        raw_indices, issue_links = [], []

        def affected(session):
            return (session in sessions if sessions else
                    start is not None and end is not None and session is not None and start <= session <= end)

        for index in inventory["raw_by_symbol"].get(symbol, ()) if isinstance(symbol, str) else ():
            if affected(_parse_date(validation.records[index].fields.get("trading_date"))):
                raw_indices.append(index)
        for issue in validation.issues:
            if (issue.record_index in raw_indices
                    or issue.ticker == symbol and (issue.trading_date is None or affected(issue.trading_date))):
                issue_links.append({"code": issue.code, "record_index": issue.record_index,
                                    "record_id": issue.record_id, "trading_date": _json_safe(issue.trading_date)})
        rows.append({
            "index": position, "exception_id": exception_id if isinstance(exception_id, str) else None,
            "symbol": symbol if isinstance(symbol, str) else None, "details": copied,
            "affected_sessions": _json_safe(sessions), "scope_start": _json_safe(start), "scope_end": _json_safe(end),
            "caller_declared_resolved": declared_resolved, "independently_verified": False,
            "quality_links": {"report_type": "daily_quality", "symbol": symbol if isinstance(symbol, str) else None,
                              "raw_indices": raw_indices,
                              "record_ids": [validation.records[index].record_id for index in raw_indices],
                              "issues": issue_links},
            "does_not_waive_five_year_requirement": True,
            "missing_evidence": sorted(set(local_missing)), "validation_failures": sorted(set(local_failed)),
        })
        missing.extend(local_missing)
        failures.extend(local_failed)
    return rows, sorted(set(missing)), sorted(set(failures))


def _conversion_value(value):
    """Bounded Decimal representation for conversion lineage, never expansion."""
    if isinstance(value, Decimal):
        parts = value.as_tuple()
        return {"decimal_sign": parts.sign, "decimal_digits": "".join(map(str, parts.digits)),
                "decimal_exponent": parts.exponent}
    if isinstance(value, (tuple, list)):
        return [_conversion_value(item) for item in value]
    return _json_safe(value)


def _category(code: str, field: str | None) -> str:
    text = code + " " + (field or "")
    if code.startswith("DUPLICATE") or code == "MULTIPLE_SOURCES":
        return "duplicates"
    if code == "OUT_OF_ORDER":
        return "ordering"
    if any(word in text.upper() for word in ("CURRENCY", "UNIT", "SCALE", "CONVERSION")):
        return "units"
    if any(word in text.upper() for word in ("ADJUSTMENT", "BASIS", "VINTAGE", "CORPORATE")):
        return "adjustment_vintage"
    if any(word in text.upper() for word in ("AVAILABILITY", "RETRIEVAL", "FINALITY", "CUTOFF", "TIMEZONE", "MARKET_DATE", "STALE", "FUTURE", "INCOMPLETE_CANDLE", "GRACE")):
        return "temporal"
    if any(word in text.upper() for word in ("CALENDAR", "SESSION", "EMPTY_BATCH", "MISSING_INSTRUMENT")):
        return "calendar_coverage"
    if any(word in text.upper() for word in ("OHLC", "VOLUME", "PRICE", "NUMERIC")):
        return "numeric"
    if code in {"INTERVAL_MISMATCH", "SOURCE_RESOLUTION_MISMATCH"}:
        return "identity"
    if any(word in text.upper() for word in ("PROVENANCE", "SOURCE")):
        return "provenance"
    if any(word in text.upper() for word in ("SYMBOL", "TICKER", "INSTRUMENT", "UNIVERSE", "MAPPING", "EXCHANGE", "ROLE", "INTERVAL", "RESOLUTION")):
        return "identity"
    if "PROVIDER_" in code:
        return "provider_status"
    return "other"


def _issue_kind(code: str, severity: str) -> str:
    if code in _EVIDENCE_CODES:
        return "MISSING_EVIDENCE"
    if code not in _DATA_CODES:
        return "UNCLASSIFIED_ISSUE"
    if severity == "warning":
        return "UNRESOLVED_WARNING"
    return "VALIDATION_FAILURE" if severity == "error" else "INFORMATION"


def _inventory(validation: SecurityValidationResult, universe: UniverseConfig) -> dict:
    """Internal lineage accounting reused by coverage, not a second validator."""
    if not isinstance(validation, SecurityValidationResult) or not isinstance(universe, UniverseConfig):
        raise TypeError("Explicit strict-validation result and UniverseConfig are required.")
    if any(not isinstance(raw, RawMarketRecord) for raw in validation.records):
        raise TypeError("Strict-validation records must remain typed raw records.")
    symbols = _STOCKS + _INDICES
    roles = {symbol: "prediction_target" for symbol in _STOCKS}
    roles.update({symbol: "market_context" for symbol in _INDICES})
    raw_by_symbol = {symbol: [] for symbol in symbols}
    accepted_by_symbol = {symbol: [] for symbol in symbols}
    quarantine_by_symbol = {symbol: [] for symbol in symbols}
    identities, reconciliation = {}, []

    def problem(code, index=None):
        reconciliation.append({"code": code, "record_index": index})

    if (len(universe.stock_tickers) != 10 or len(universe.market_indices) != 6
            or set(universe.stock_tickers) != set(_STOCKS)
            or set(universe.market_indices) != set(_INDICES)):
        problem("INVALID_REPORT_UNIVERSE")
    if len(validation.metadata) != len(validation.records):
        problem("RESULT_METADATA_COUNT_MISMATCH")
    for index, raw in enumerate(validation.records):
        item = validation.metadata[index] if index < len(validation.metadata) else None
        claimed = getattr(item, "symbol", None)
        if isinstance(claimed, str) and claimed in roles:
            symbol, basis = claimed, "metadata"
        elif item is None or not isinstance(claimed, str):
            candidates = {raw.fields.get(key) for key in ("ticker", "symbol", "canonical_symbol")
                          if isinstance(raw.fields.get(key), str) and raw.fields.get(key) in roles}
            symbol, basis = (next(iter(candidates)), "raw_unverified") if len(candidates) == 1 else (None, "unattributed")
        else:
            symbol, basis = None, "unattributed"
        identities[index] = {
            "raw_index": index, "record_id": raw.record_id,
            "provider_id": raw.provenance.provider_id,
            "source_record_id": raw.provenance.source_record_id,
            "provenance": {name: _json_safe(getattr(raw.provenance, name))
                           for name in raw.provenance.__dataclass_fields__},
            "symbol": symbol, "attribution_basis": basis,
            "interval": getattr(item, "interval", None),
            "source_resolution": getattr(item, "source_resolution", None),
            "resolution_evidence": getattr(item, "resolution_evidence", None),
            "volume_state": _json_safe(getattr(item, "volume_state", None)),
            "volume_evidence": _json_safe(getattr(item, "volume_evidence", None)),
        }
        if symbol is not None:
            raw_by_symbol[symbol].append(index)
    if len(validation.accepted_raw_indices) != len(validation.accepted):
        problem("RESULT_ACCEPTED_COUNT_MISMATCH")
    accepted_indices, accepted_entries = set(), []
    for index, row in zip(validation.accepted_raw_indices, validation.accepted):
        if type(index) is not int or not 0 <= index < len(validation.records):
            problem("RESULT_ACCEPTED_INDEX_INVALID")
            continue
        if index in accepted_indices:
            problem("RESULT_ACCEPTED_INDEX_DUPLICATE", index)
        accepted_indices.add(index)
        if not isinstance(row, NormalizedDailySecurityRecord):
            problem("RESULT_ACCEPTED_RECORD_INVALID", index)
            continue
        raw = validation.records[index]
        if (row.symbol != identities[index]["symbol"] or row.source != raw.provenance.provider_id
                or row.provenance.source_record_id != raw.provenance.source_record_id):
            problem("RESULT_LINEAGE_MISMATCH", index)
        if row.symbol in accepted_by_symbol:
            accepted_by_symbol[row.symbol].append(index)
        else:
            problem("RESULT_ACCEPTED_SYMBOL_UNATTRIBUTED", index)
        accepted_entries.append((index, row))
    quarantined_indices = set()
    for item in validation.quarantine:
        matches = [index for index, raw in enumerate(validation.records) if raw is item.raw_record]
        if not matches:
            problem("RESULT_QUARANTINE_REFERENCE_INVALID")
        if not any(issue.severity.value == "error" for issue in item.issues):
            problem("RESULT_QUARANTINE_WITHOUT_ERROR")
        for issue in item.issues:
            if issue not in validation.issues:
                problem("RESULT_QUARANTINE_ISSUE_MISSING", issue.record_index)
            if issue.record_index not in matches or issue.record_id != item.raw_record.record_id:
                problem("RESULT_QUARANTINE_ISSUE_IDENTITY_MISMATCH", issue.record_index)
        quarantined_indices.update(matches)
    if len(quarantined_indices) != len(validation.quarantine):
        problem("RESULT_QUARANTINE_COUNT_MISMATCH")
    for index in sorted(quarantined_indices):
        symbol = identities[index]["symbol"]
        if symbol is not None:
            quarantine_by_symbol[symbol].append(index)
    for index in sorted(accepted_indices & quarantined_indices):
        problem("RESULT_ACCEPTED_QUARANTINE_OVERLAP", index)
    unclassified = sorted(set(range(len(validation.records))) - accepted_indices - quarantined_indices)
    for index in unclassified:
        problem("RESULT_RAW_UNCLASSIFIED", index)
    for index, identity in identities.items():
        if identity["symbol"] is None:
            problem("RESULT_UNATTRIBUTED_RAW", index)
    for issue in validation.issues:
        if issue.record_index is not None:
            index = issue.record_index
            if type(index) is not int or not 0 <= index < len(validation.records):
                problem("RESULT_ISSUE_INDEX_INVALID", index)
            elif issue.record_id != validation.records[index].record_id:
                problem("RESULT_ISSUE_IDENTITY_MISMATCH", index)
            elif index in accepted_indices and issue.severity.value == "error":
                problem("RESULT_ACCEPTED_HAS_ERROR", index)
    converted_indices = set()
    conversion_rows = []
    for trace in validation.conversions:
        if not isinstance(trace, PriceScaleConversionTrace):
            problem("RESULT_CONVERSION_TRACE_INVALID")
            continue
        index = trace.raw_index
        if type(index) is not int or index not in accepted_indices:
            problem("RESULT_CONVERSION_INDEX_INVALID")
            continue
        if index in converted_indices:
            problem("RESULT_CONVERSION_INDEX_DUPLICATE", index)
        converted_indices.add(index)
        raw = validation.records[index]
        if trace.record_id != raw.record_id or trace.source_record_id != raw.provenance.source_record_id:
            problem("RESULT_CONVERSION_IDENTITY_MISMATCH", index)
        conversion_rows.append({
            "raw_index": index, "record_id": trace.record_id, "source_record_id": trace.source_record_id,
            "policy": {name: _conversion_value(getattr(trace.policy, name)) for name in trace.policy.__dataclass_fields__},
            "independently_verified": False,
        })
    return {
        "symbols": symbols, "roles": roles, "identities": identities,
        "raw_by_symbol": raw_by_symbol, "accepted_by_symbol": accepted_by_symbol,
        "quarantine_by_symbol": quarantine_by_symbol, "accepted_entries": accepted_entries,
        "accepted_indices": accepted_indices, "quarantined_indices": quarantined_indices,
        "unclassified_indices": unclassified, "reconciliation_issues": reconciliation,
        "conversions": conversion_rows,
    }


def build_quality_report(
    validation: SecurityValidationResult, *, universe: UniverseConfig,
    exceptions: Sequence[Mapping | ReadinessException] | None = None,
) -> dict[str, object]:
    """Summarize existing outcomes; None exceptions means review was not supplied."""
    inventory = _inventory(validation, universe)
    symbols, identities = inventory["symbols"], inventory["identities"]
    serialized, per_symbol, batch, unattributed = [], {symbol: [] for symbol in symbols}, [], []
    for issue in validation.issues:
        item = {
            "record_index": issue.record_index, "record_id": issue.record_id,
            "code": issue.code, "severity": issue.severity.value,
            "field": issue.field, "symbol": issue.ticker,
            "trading_date": issue.trading_date.isoformat() if issue.trading_date else None,
            "category": _category(issue.code, issue.field),
            "kind": _issue_kind(issue.code, issue.severity.value),
        }
        serialized.append(item)
        index = issue.record_index
        symbol = identities.get(index, {}).get("symbol") if index is not None else issue.ticker
        if isinstance(symbol, str) and symbol in per_symbol:
            per_symbol[symbol].append(item)
        elif index is None and issue.ticker is None:
            batch.append(item)
        else:
            unattributed.append(item)
    missing = sorted({item["code"] for item in serialized if item["kind"] in {"MISSING_EVIDENCE", "UNRESOLVED_WARNING", "UNCLASSIFIED_ISSUE"}})
    failures = sorted({item["code"] for item in serialized if item["kind"] == "VALIDATION_FAILURE"})
    exception_rows, exception_missing, exception_failed = _exception_assessment(exceptions, validation, inventory)
    missing.extend(exception_missing)
    failures.extend(exception_failed)
    reconciliation = inventory["reconciliation_issues"]
    failures.extend(item["code"] for item in reconciliation)
    global_blocked = bool(any(item["kind"] != "INFORMATION" for item in batch + unattributed)
                          or reconciliation or exceptions is None
                          or any(not item["caller_declared_resolved"] for item in exception_rows))
    rows = []
    for symbol in symbols:
        local = per_symbol[symbol]
        rows.append({
            "symbol": symbol, "role": inventory["roles"][symbol],
            "raw_count": len(inventory["raw_by_symbol"][symbol]),
            "accepted_count": len(inventory["accepted_by_symbol"][symbol]),
            "quarantined_count": len(inventory["quarantine_by_symbol"][symbol]),
            "raw_indices": inventory["raw_by_symbol"][symbol],
            "accepted_raw_indices": inventory["accepted_by_symbol"][symbol],
            "quarantined_raw_indices": inventory["quarantine_by_symbol"][symbol],
            "raw_identities": [identities[index] for index in inventory["raw_by_symbol"][symbol]],
            "issue_count": len(local), "by_severity": _counts(item["severity"] for item in local),
            "by_code": _counts(item["code"] for item in local),
            "by_category": _counts(item["category"] for item in local), "issues": local,
            "batch_blockers_apply": global_blocked,
            "exceptions": [item for item in exception_rows if item["symbol"] == symbol],
        })
    return {
        "schema_version": "1.0.0", "report_type": "daily_quality",
        "evidence_class": "synthetic", "real_readiness_eligible": False,
        "actual_market_quality_status": "NOT_VERIFIABLE",
        "software_quality_status": "FAIL" if failures else "NOT_VERIFIABLE" if missing else "PASS",
        "instruments": rows, "issues": serialized, "batch_issues": batch,
        "unattributed_issues": unattributed, "exceptions": exception_rows,
        "exceptions_review_status": "NOT_VERIFIABLE" if exception_missing or exception_failed else "CALLER_DECLARED",
        "missing_evidence": sorted(set(missing)), "validation_failures": sorted(set(failures)),
        "reconciliation_issues": reconciliation,
        "conversions": inventory["conversions"],
        "totals": {
            "instrument_count": len(rows), "raw_count": len(validation.records),
            "accepted_count": len(validation.accepted), "quarantined_count": len(inventory["quarantined_indices"]),
            "classified_accepted_raw_count": len(inventory["accepted_indices"]),
            "unclassified_raw_count": len(inventory["unclassified_indices"]),
            "unattributed_raw_count": sum(item["symbol"] is None for item in identities.values()),
            "issue_count": len(serialized), "batch_issue_count": len(batch),
            "by_severity": _counts(item["severity"] for item in serialized),
            "by_code": _counts(item["code"] for item in serialized),
            "by_category": _counts(item["category"] for item in serialized),
        },
    }


__all__ = ["ReadinessException", "build_quality_report"]
