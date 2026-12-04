"""One safe error vocabulary shared by REST, Dashboard and MCP adapters."""

from asm_ml.core.errors import AsmMlError


ERRORS = {
    "INVALID_REQUEST": (422, "The request does not satisfy the supported contract."),
    "ROUTE_NOT_FOUND": (404, "The requested API route is not available."),
    "METHOD_NOT_ALLOWED": (405, "The HTTP method is not allowed for this API route."),
    "INVALID_BATCH_REQUEST": (422, "Supply one to ten valid Daily requests."),
    "INVALID_PAGINATION": (422, "Pagination requires limit 1–100 and a nonnegative bounded offset."),
    "INVALID_PREDICTION_STOCK": (422, "The stock is outside the approved Daily target universe."),
    "INVALID_PREDICTION_MODEL": (422, "The model identifier is outside the supported Daily model set."),
    "INVALID_PREDICTION_IDENTITY": (422, "Model version and run identifiers must be bounded and path-free."),
    "INVALID_PREDICTION_AS_OF": (422, "An explicit timezone-aware prediction cutoff is required."),
    "UNSUPPORTED_PREDICTION_CONTRACT": (422, "Only the Daily 1d prediction contract is supported."),
    "PREDICTION_NOT_FOUND": (404, "The prediction request metadata is not retained in this process."),
    "STOCK_NOT_FOUND": (404, "The stock is outside the configured Daily target universe."),
    "MODEL_NOT_REGISTERED": (404, "The requested candidate metadata is not registered."),
    "MODEL_NOT_APPROVED": (503, "The requested model is not approved for production inference."),
    "MODEL_UNAVAILABLE": (503, "The requested model is unavailable."),
    "MODEL_FEATURE_VERSION_MISMATCH": (409, "The model and feature versions are incompatible."),
    "STALE_MARKET_DATA": (503, "Eligible market data is stale."),
    "MISSING_FEATURES": (503, "Required feature inputs are unavailable."),
    "SOURCE_UNAVAILABLE": (503, "The required source is unavailable."),
    "PROVIDER_UNAVAILABLE": (503, "The required provider is unavailable."),
    "PROVIDER_TIMEOUT": (504, "The provider operation exceeded its time limit."),
    "MODEL_TIMEOUT": (504, "The model operation exceeded its time limit."),
    "REQUEST_TIMEOUT": (504, "The application operation exceeded its time limit."),
    "RUNTIME_GATE_BLOCKED": (503, "Daily production inference is blocked pending data and model acceptance."),
    "AUDIT_UNAVAILABLE": (503, "The request could not be recorded safely; no prediction was executed."),
    "GOVERNANCE_CONFIGURATION_MISMATCH": (503, "Configuration is incompatible with the current offline governance boundary."),
    "DEPENDENCY_UNAVAILABLE": (503, "The requested optional framework runtime is not installed or is incompatible."),
    "PAYLOAD_TOO_LARGE": (413, "The request exceeds the permitted size."),
    "UNSUPPORTED_TOOL": (422, "The requested tool is not exposed."),
    "INVALID_TOOL_ARGUMENTS": (422, "Tool arguments do not satisfy the supported contract."),
    "TOOL_OUTPUT_TOO_LARGE": (503, "The tool result exceeds the permitted size."),
    "TOOL_TIMEOUT": (504, "The tool operation exceeded its time limit."),
    "INTERNAL_ERROR": (500, "The operation could not be completed."),
}


def public_error(error: BaseException) -> dict:
    code = getattr(error, "code", None) if isinstance(error, AsmMlError) else None
    code = code if isinstance(code, str) and code in ERRORS else "INTERNAL_ERROR"
    return {"error": {"code": code, "message": ERRORS[code][1]}}


def http_status(error: BaseException) -> int:
    return ERRORS[public_error(error)["error"]["code"]][0]


__all__ = ["public_error", "http_status"]
