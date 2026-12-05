"""Independent Intraday provider port; no source adapters or registration."""

from abc import ABC, abstractmethod

from asm_ml.data.panel import EvidenceClass
from .schema import IntradayBatch, IntradayProviderStatus, IntradayRequest


class IntradayProvider(ABC):
    """A trusted injected synthetic dependency, not permission to call a source.

    Implementations must honor the bounded request and return IntradayBatch or
    raise an existing typed ProviderError. This module supplies no implementation.
    """

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Explicit source identity matching returned raw provenance."""

    @property
    @abstractmethod
    def status(self) -> IntradayProviderStatus:
        """Declared provider availability; never a freshness claim."""

    @property
    @abstractmethod
    def evidence_class(self) -> EvidenceClass:
        """Synthetic fixture origin; this does not authenticate an external source."""

    @abstractmethod
    def fetch_intraday(self, request: IntradayRequest) -> IntradayBatch:
        """Return a bounded supplied synthetic batch or raise typed ProviderError."""


__all__ = ["IntradayProvider"]
