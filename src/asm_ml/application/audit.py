"""Bounded request-audit values, without persistence or identity assertions."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from re import fullmatch

from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.evidence import canonical_digest
from .errors import ERRORS


@dataclass(frozen=True, slots=True)
class PredictionAuditEvent:
    sequence_number: int
    audit_id: str
    recorded_at: datetime
    operation: str
    outcome: str
    error_code: str
    request_digest: str | None
    prediction_ids: tuple[str, ...]
    policy_version: str = "1.0.0"
    schema_version: str = field(default="1.0.0", init=False)
    runtime_gate: str = field(default="BLOCKED", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        try:
            aware = isinstance(self.recorded_at, datetime) and self.recorded_at.utcoffset() is not None
            instant = self.recorded_at.astimezone(timezone.utc) if aware else None
        except (TypeError, ValueError, OverflowError):
            aware = False
        if (type(self.sequence_number) is not int or self.sequence_number < 1
                or not isinstance(self.audit_id, str) or fullmatch(r"audit_[0-9a-f]{32}", self.audit_id) is None
                or not aware or self.operation not in ("predict_daily", "predict_batch")
                or self.outcome not in ("BLOCKED", "REJECTED")
                or not isinstance(self.error_code, str) or self.error_code not in ERRORS
                or self.policy_version != "1.0.0"
                or not isinstance(self.prediction_ids, (tuple, list)) or len(self.prediction_ids) > 10
                or any(not isinstance(value, str) or fullmatch(r"pred_[0-9a-f]{32}", value) is None
                       for value in self.prediction_ids)):
            raise ContractError("INVALID_AUDIT_EVENT", "A bounded typed prediction audit event is required.")
        if self.request_digest is not None and (not isinstance(self.request_digest, str)
                or fullmatch(r"[0-9a-f]{64}", self.request_digest) is None):
            raise ContractError("INVALID_AUDIT_EVENT", "A request binding must be a digest or unknown.")
        if (self.outcome == "BLOCKED" and (not self.prediction_ids or self.request_digest is None
                                           or self.error_code != "RUNTIME_GATE_BLOCKED")
                or self.outcome == "REJECTED" and (self.prediction_ids or self.request_digest is not None)):
            raise ContractError("INVALID_AUDIT_EVENT", "Audit outcomes must match the recorded side effects.")
        object.__setattr__(self, "recorded_at", instant)
        object.__setattr__(self, "prediction_ids", tuple(self.prediction_ids))
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))

    def to_dict(self):
        return {**{name: getattr(self, name) for name in self.__dataclass_fields__},
                "recorded_at": self.recorded_at.isoformat(), "prediction_ids": list(self.prediction_ids)}


__all__ = ["PredictionAuditEvent"]
