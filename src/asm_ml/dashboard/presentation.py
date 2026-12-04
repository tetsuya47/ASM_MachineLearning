"""Pure bounded presentation of the central application's safe JSON envelopes.

These helpers do not load files, inspect registries, call models or fetch data.
Empty tables remain empty. Missing probability/metric values are displayed as
unavailable, never as zero, 0.5 or a market observation. All numerical metrics
shown by this console describe synthetic software evidence only.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from re import fullmatch
from typing import TYPE_CHECKING

from asm_ml.core.errors import ContractError

if TYPE_CHECKING:
    from asm_ml.application import ApplicationServices


_MAX_ROWS = 100


def _invalid() -> None:
    raise ContractError("INVALID_DASHBOARD_INPUT", "Dashboard metadata must match its bounded presentation contract.")


def _display(value: object) -> str:
    if value is None:
        return "Unavailable"
    if type(value) is bool:
        return "Yes" if value else "No"
    if type(value) is int:
        if value.bit_length() > 64:
            _invalid()
        return str(value)
    if type(value) is float:
        if not isfinite(value):
            _invalid()
        return f"{value:.6g}"
    if isinstance(value, str) and len(value) <= 2048:
        return value
    _invalid()


def _mapping(value: object) -> Mapping:
    if not isinstance(value, Mapping):
        _invalid()
    return value


def _items(envelope: Mapping) -> tuple[Mapping, ...]:
    supplied = _mapping(envelope).get("items")
    if (not isinstance(supplied, (tuple, list)) or len(supplied) > _MAX_ROWS
            or any(not isinstance(item, Mapping) for item in supplied)):
        _invalid()
    return tuple(supplied)


def _options(value: object, *, maximum: int = 16) -> tuple[str, ...]:
    if (not isinstance(value, (tuple, list)) or len(value) > maximum
            or any(not isinstance(item, str) or fullmatch(r"[A-Za-z0-9_-]{1,64}", item) is None for item in value)
            or len(set(value)) != len(value)):
        _invalid()
    return tuple(value)


@dataclass(frozen=True, slots=True)
class TableView:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    empty_message: str

    def __post_init__(self) -> None:
        if (not isinstance(self.columns, (tuple, list)) or not self.columns or len(self.columns) > 16
                or any(not isinstance(value, str) or not value or len(value) > 128 for value in self.columns)
                or len(set(self.columns)) != len(self.columns)
                or not isinstance(self.rows, (tuple, list)) or len(self.rows) > _MAX_ROWS
                or any(not isinstance(row, (tuple, list)) or len(row) != len(self.columns)
                       or any(not isinstance(value, str) or len(value) > 2048 for value in row) for row in self.rows)
                or not isinstance(self.empty_message, str) or not self.empty_message or len(self.empty_message) > 512):
            _invalid()
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "rows", tuple(tuple(row) for row in self.rows))

    def records(self) -> list[dict[str, str]]:
        """Return fresh UI-owned records without exposing mutable view state."""
        return [dict(zip(self.columns, row)) for row in self.rows]


@dataclass(frozen=True, slots=True)
class MetadataPage:
    """A validated service page; counts describe retained metadata only."""

    table: TableView
    total: int
    limit: int
    offset: int

    def __post_init__(self) -> None:
        if (not isinstance(self.table, TableView)
                or type(self.total) is not int or not 0 <= self.total <= 1_000_000
                or type(self.limit) is not int or not 1 <= self.limit <= _MAX_ROWS
                or type(self.offset) is not int or not 0 <= self.offset <= 1_000_000
                or self.offset % self.limit != 0
                or len(self.table.rows) != min(self.limit, max(0, self.total - self.offset))):
            _invalid()

    @property
    def page_number(self) -> int:
        return self.offset // self.limit + 1

    @property
    def page_count(self) -> int:
        return max(1, (self.total + self.limit - 1) // self.limit)

    @property
    def first_row(self) -> int:
        return self.offset + 1 if self.table.rows else 0

    @property
    def last_row(self) -> int:
        return self.offset + len(self.table.rows) if self.table.rows else 0


def _table(items: Sequence[Mapping], columns: tuple[tuple[str, str], ...], empty: str) -> TableView:
    if (not isinstance(items, (tuple, list)) or len(items) > _MAX_ROWS
            or any(not isinstance(item, Mapping) for item in items)):
        _invalid()
    return TableView(tuple(label for _, label in columns),
                     tuple(tuple(_display(item.get(key)) for key, _ in columns) for item in items), empty)


def _facts(rows: tuple[tuple[str, object], ...]) -> TableView:
    return TableView(("Control", "Current state"), tuple((label, _display(value)) for label, value in rows),
                     "No status metadata is available.")


@dataclass(frozen=True, slots=True)
class DashboardView:
    runtime_gate: str
    data_readiness: str
    phase_1: str
    selected_provider: str
    stocks: tuple[str, ...]
    supported_model_ids: tuple[str, ...]
    supported_horizons: tuple[str, ...]
    governance: TableView
    readiness: TableView
    universe: TableView
    providers: TableView
    models: TableView
    evaluations: TableView
    history: TableView

    def __post_init__(self) -> None:
        for name in ("runtime_gate", "data_readiness", "phase_1", "selected_provider"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or len(value) > 128:
                _invalid()
        for name in ("stocks", "supported_model_ids", "supported_horizons"):
            object.__setattr__(self, name, _options(getattr(self, name)))
        if self.supported_horizons != ("1d",):
            _invalid()
        if any(not isinstance(getattr(self, name), TableView)
               for name in ("governance", "readiness", "universe", "providers", "models", "evaluations", "history")):
            _invalid()


def history_table(envelope: Mapping) -> TableView:
    return _table(_items(envelope), (
        ("prediction_id", "Request ID"), ("ticker", "Stock"), ("model_id", "Model"),
        ("model_version", "Version"), ("run_id", "Run"), ("prediction_as_of", "Cutoff"),
        ("status", "Request status"), ("runtime_gate", "Runtime"), ("evidence_class", "Evidence"),
    ), "No Daily requests have been recorded in this session.")


def model_table(envelope: Mapping) -> TableView:
    return _table(_items(envelope), (
        ("model_id", "Model"), ("model_version", "Version"), ("run_id", "Run"),
        ("acceptance_status", "Acceptance"), ("feature_version", "Features"),
        ("registered_at", "Registered at"), ("evidence_class", "Evidence"),
    ), "No offline candidate has been registered in this application session.")


def evaluation_table(envelope: Mapping) -> TableView:
    return _table(_items(envelope), (
        ("model_id", "Model"), ("run_id", "Run"), ("partition_role", "Partition"),
        ("sample_count", "Samples"), ("accuracy", "Accuracy"), ("precision", "Precision"),
        ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC"),
        ("roc_auc_reason", "ROC-AUC reason"), ("balanced_accuracy", "Balanced accuracy"),
        ("brier_score", "Brier"), ("evidence_class", "Evidence"),
    ), "No synthetic evaluation report has been registered in this application session.")


def health_table(envelope: Mapping) -> TableView:
    """Display application liveness without inferring provider/model readiness."""
    value = _mapping(envelope)
    return _facts((("Application liveness", value.get("status")), ("Service", value.get("service")),
                   ("Schema version", value.get("schema_version"))))


def load_dashboard_page(
    services: "ApplicationServices", section: str, *, page_number: int = 1, page_size: int = 50,
) -> MetadataPage:
    """Read one allowlisted metadata page through the shared application only."""
    operations = {"models": ("model_registry", model_table), "evaluations": ("evaluation_reports", evaluation_table),
                  "history": ("prediction_history", history_table)}
    if (not isinstance(section, str) or section not in operations
            or type(page_number) is not int or not 1 <= page_number <= 1_000_001
            or type(page_size) is not int or not 1 <= page_size <= _MAX_ROWS
            or (page_number - 1) * page_size > 1_000_000):
        _invalid()
    operation, project = operations[section]
    offset = (page_number - 1) * page_size
    envelope = _mapping(getattr(services, operation)(limit=page_size, offset=offset))
    if envelope.get("limit") != page_size or envelope.get("offset") != offset:
        _invalid()
    return MetadataPage(project(envelope), envelope.get("total"), envelope.get("limit"), envelope.get("offset"))


def prediction_result_table(response: Mapping) -> TableView:
    result = _mapping(response)
    error = result.get("error")
    if error is not None and not isinstance(error, Mapping):
        _invalid()
    return _facts((
        ("Request ID", result.get("prediction_id")), ("Stock", result.get("ticker")),
        ("Model", result.get("model_id")), ("Model version", result.get("model_version")), ("Run", result.get("run_id")),
        ("Horizon", result.get("horizon")), ("Cutoff", result.get("prediction_as_of")),
        ("Request status", result.get("status")), ("Runtime", result.get("runtime_gate")),
        ("Error code", error.get("code") if error else result.get("error_code")),
        ("Reason", error.get("message") if error else result.get("error_message")),
        ("Prediction", result.get("prediction")), ("Probability up", result.get("probability_up")),
        ("Evidence", result.get("evidence_class")),
    ))


def parse_prediction_as_of(value: object) -> datetime:
    """Parse an explicitly supplied aware clock; never manufacture 'now'."""
    from asm_ml.application import parse_prediction_as_of as parse_service_clock

    return parse_service_clock(value)


def build_dashboard_view(
    *, status: Mapping, readiness: Mapping, universe: Mapping, providers: Mapping,
    models: Mapping, evaluations: Mapping, history: Mapping,
) -> DashboardView:
    """Project only known safe fields, retaining source service state verbatim."""
    status, readiness, universe, providers = map(_mapping, (status, readiness, universe, providers))
    stock_options = _options(universe.get("stocks"))
    model_options = _options(status.get("supported_model_ids"), maximum=4)
    horizons = _options(status.get("supported_horizons"), maximum=1)
    instruments = universe.get("instruments")
    provider_rows = providers.get("providers")
    governance = _facts((
        ("Data readiness", status.get("data_readiness")), ("Phase 1", status.get("phase_1")),
        ("Phase 2", status.get("phase_2")), ("Provider selection", status.get("selected_provider_id")),
        ("Provider permission", status.get("provider_permission")), ("Runtime gate", status.get("runtime_gate")),
        ("Real readiness eligible", status.get("real_readiness_eligible")), ("Evidence", status.get("evidence_class")),
    ))
    readiness_rows = (
        ("Data readiness", readiness.get("data_readiness", readiness.get("status"))),
        ("Dataset acceptance", readiness.get("real_dataset_acceptance")),
        ("Real readiness eligible", readiness.get("real_readiness_eligible")),
        ("Provider permission", readiness.get("provider_permission", readiness.get("permission_status"))),
        ("Runtime gate", readiness.get("runtime_gate")), ("Evidence", readiness.get("evidence_class")),
    )
    blockers = _options(readiness.get("blockers", ()), maximum=32)
    readiness_rows += tuple((f"Blocker {index}", code) for index, code in enumerate(blockers, start=1))
    readiness_view = _facts(readiness_rows)
    return DashboardView(
        _display(status.get("runtime_gate")), _display(status.get("data_readiness")),
        _display(status.get("phase_1")), "None selected" if status.get("selected_provider_id") is None
        else _display(status.get("selected_provider_id")), stock_options, model_options, horizons,
        governance, readiness_view,
        _table(instruments, (("symbol", "Instrument"), ("role", "Role")), "No instrument metadata is available."),
        _table(provider_rows, (
            ("provider_id", "Provider"), ("provider_name", "Name"), ("permission_status", "Permission"),
            ("verification_status", "Verification"), ("integration_status", "Integration"),
            ("availability_status", "Availability"), ("access_status", "Access"), ("selected", "Selected"),
        ), "No provider metadata is available."),
        model_table(models), evaluation_table(evaluations),
        history_table(history),
    )


def load_dashboard_view(services: "ApplicationServices") -> DashboardView:
    """Read exclusively through the central application service boundary."""
    return build_dashboard_view(
        status=services.project_status(), readiness=services.data_readiness(), universe=services.universe(),
        providers=services.provider_status(), models=services.model_registry(limit=50, offset=0),
        evaluations=services.evaluation_reports(limit=50, offset=0), history=services.prediction_history(limit=50, offset=0),
    )


__all__ = [
    "DashboardView", "MetadataPage", "TableView", "build_dashboard_view", "evaluation_table", "health_table",
    "history_table", "load_dashboard_page", "load_dashboard_view", "model_table", "parse_prediction_as_of",
    "prediction_result_table",
]
