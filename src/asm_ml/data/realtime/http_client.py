"""HTTP request tracking for realtime DNSE polling."""

from dataclasses import dataclass

from asm_ml.data.providers.dnse_http import DNSEHttpClient


DEFAULT_INDEX_SYMBOLS = frozenset({
    "VNINDEX",
    "VN30",
    "VN100",
    "HNXINDEX",
    "HNX30",
    "HNXUPCOMINDEX",
})

DNSE_INDEX_ALIASES = {
    "HNXINDEX": "HNX",
    "HNXUPCOMINDEX": "UPCOM",
}


@dataclass
class HttpRequestCounters:
    succeeded: int = 0
    failed: int = 0

    def snapshot(self) -> tuple[int, int]:
        return self.succeeded, self.failed


class TrackedDNSEHttpClient(DNSEHttpClient):
    """DNSE HTTP client that counts successful and failed JSON requests."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counters = HttpRequestCounters()

    def get_json(self, *args, **kwargs):
        try:
            result = super().get_json(*args, **kwargs)
        except Exception:
            self.counters.failed += 1
            raise
        self.counters.succeeded += 1
        return result
