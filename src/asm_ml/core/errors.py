"""Explicit errors without provider payloads, credentials or filesystem access."""


class AsmMlError(Exception):
    """Base error with a stable machine-readable code and safe message."""

    def __init__(self, code: str, message: str, *, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field


class ContractError(AsmMlError, ValueError):
    """A value cannot satisfy an in-memory data contract."""


class ProviderError(AsmMlError):
    """A provider operation failed; do not put raw responses in the message."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        provider_id: str | None = None,
    ):
        super().__init__(code, message)
        self.provider_id = provider_id


class ProviderUnavailableError(ProviderError):
    """Provider data is explicitly unavailable, rather than an empty success."""

    def __init__(self, *, provider_id: str | None = None):
        super().__init__(
            "PROVIDER_UNAVAILABLE", "Market data provider is unavailable.",
            provider_id=provider_id,
        )


class ProviderTimeoutError(ProviderError):
    """A future provider adapter exceeded its configured time limit."""

    def __init__(self, *, provider_id: str | None = None):
        super().__init__(
            "PROVIDER_TIMEOUT", "Market data provider request timed out.",
            provider_id=provider_id,
        )
