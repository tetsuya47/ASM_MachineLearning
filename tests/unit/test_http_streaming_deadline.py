"""Synthetic absolute-deadline contracts; no sockets, sleeps or real providers."""

import pytest

from asm_ml.data.providers.vn_market_data.http import (
    ResponseTooLargeError,
    TransportCancelledError,
    TransportDeadlineUnsupportedError,
    TransportError,
    TransportTimeoutError,
    get_capped,
    post_capped,
    request_capped,
)


class Clock:
    def __init__(self):
        self.value = 0.0
        self.cancelled = False

    def now(self):
        return self.value


class Stream:
    """Declared deadline reader; tests also simulate broken/late implementations."""

    status_code = 200
    headers = {}

    def __init__(self, clock, reads=(), *, enter=None, close=None, suppress=False):
        self.clock = clock
        self.reads = iter(reads)
        self.read_calls = []
        self.enter = enter
        self.close = close
        self.suppress = suppress
        self.entered = self.closed = False
        self.close_error = None

    def __enter__(self):
        self.entered = True
        if self.enter is not None:
            self.enter()
        return self

    def __exit__(self, kind, error, traceback):
        self.closed = True
        self.close_error = error
        if self.close is not None:
            self.close()
        return self.suppress

    def read_chunk(self, size, *, timeout, deadline, monotonic_fn):
        self.read_calls.append((size, timeout, deadline, monotonic_fn))
        duration, chunk = next(self.reads, (0.0, b""))
        self.clock.value += duration
        if isinstance(chunk, Exception):
            raise chunk
        if callable(chunk):
            return chunk()
        return chunk


class Transport:
    def __init__(self, stream, *, on_open=None):
        self.stream = stream
        self.on_open = on_open
        self.calls = []

    def open_with_deadline(self, method, url, headers, body, timeout, *, deadline, monotonic_fn):
        self.calls.append((method, url, headers, body, timeout, deadline, monotonic_fn))
        if self.on_open is not None:
            self.on_open()
        return self.stream


def fetch(clock, transport, **changes):
    kwargs = dict(deadline=1.0, monotonic_fn=clock.now, timeout=0.75,
                  transport=transport, is_cancelled=lambda: clock.cancelled)
    kwargs.update(changes)
    return request_capped("GET", "https://synthetic.test/bars", **kwargs)


@pytest.mark.parametrize("transport", [None, lambda *args: pytest.fail("must not dispatch")])
def test_default_and_legacy_transport_fail_closed_before_deadline_dispatch(transport):
    clock = Clock()
    with pytest.raises(TransportDeadlineUnsupportedError):
        fetch(clock, transport)


def test_deadline_aware_open_and_every_read_receive_remaining_budget_including_eof():
    clock = Clock()
    stream = Stream(clock, [(0.2, b"ab"), (0.2, b"c"), (0.1, b"")])
    transport = Transport(stream)
    result = fetch(clock, transport, chunk_size=4)
    assert result.body == b"abc" and result.response_bytes == 3
    assert transport.calls[0][4] == 0.75
    assert [call[1] for call in stream.read_calls] == pytest.approx([0.75, 0.75, 0.6])
    assert all(call[0] == 4 and call[2] == 1.0 and call[3] == clock.now for call in stream.read_calls)
    assert stream.closed


def test_slow_trickle_total_deadline_cannot_reset_with_each_chunk():
    clock = Clock()
    stream = Stream(clock, [(0.4, b"a")] * 10)
    with pytest.raises(TransportTimeoutError):
        fetch(clock, Transport(stream))
    assert len(stream.read_calls) == 3
    assert [call[1] for call in stream.read_calls] == pytest.approx([0.75, 0.6, 0.2])
    assert stream.closed


@pytest.mark.parametrize("chunk", [b"late", b""])
def test_expiration_after_chunk_or_final_eof_never_returns_success(chunk):
    clock = Clock()
    stream = Stream(clock, [(1.0, chunk)])
    with pytest.raises(TransportTimeoutError):
        fetch(clock, Transport(stream))
    assert len(stream.read_calls) == 1 and stream.closed


@pytest.mark.parametrize("phase", ["before_open", "after_open", "after_enter", "after_close"])
def test_deadline_checked_across_open_entry_and_cleanup(phase):
    clock = Clock()

    def expire():
        clock.value = 1.0

    stream = Stream(clock, enter=expire if phase == "after_enter" else None,
                    close=expire if phase == "after_close" else None)
    transport = Transport(stream, on_open=expire if phase == "after_open" else None)
    if phase == "before_open":
        expire()
    with pytest.raises(TransportTimeoutError):
        fetch(clock, transport)
    assert len(transport.calls) == (0 if phase == "before_open" else 1)
    if phase != "before_open":
        assert stream.closed
    if phase in ("after_open", "after_enter"):
        assert stream.read_calls == []


@pytest.mark.parametrize("phase", ["before_open", "after_open", "after_enter", "after_chunk", "after_eof"])
def test_cooperative_cancellation_stops_without_reading_another_chunk(phase):
    clock = Clock()

    def cancel():
        clock.cancelled = True

    def cancelled_read():
        cancel()
        return b"" if phase == "after_eof" else b"a"

    reads = [(0.0, cancelled_read)] if phase in ("after_chunk", "after_eof") else []
    stream = Stream(clock, reads, enter=cancel if phase == "after_enter" else None)
    transport = Transport(stream, on_open=cancel if phase == "after_open" else None)
    if phase == "before_open":
        cancel()
    with pytest.raises(TransportCancelledError):
        fetch(clock, transport)
    assert len(transport.calls) == (0 if phase == "before_open" else 1)
    assert len(stream.read_calls) == (1 if phase in ("after_chunk", "after_eof") else 0)
    if phase != "before_open":
        assert stream.closed


def test_deadline_reader_capability_missing_closes_stream_without_reading():
    clock = Clock()
    stream = Stream(clock)
    stream.read_chunk = None
    with pytest.raises(TransportDeadlineUnsupportedError):
        fetch(clock, Transport(stream))
    assert stream.closed


@pytest.mark.parametrize("error", [TimeoutError("private upstream detail"), OSError("private path"),
                                   RuntimeError("private provider payload")])
def test_open_failures_map_to_sanitized_transport_errors(error):
    clock = Clock()

    def fail():
        raise error

    with pytest.raises(TransportError) as caught:
        fetch(clock, Transport(Stream(clock), on_open=fail))
    assert "private" not in str(caught.value)
    assert isinstance(caught.value, TransportTimeoutError) == isinstance(error, TimeoutError)


@pytest.mark.parametrize("error", [TimeoutError("private upstream detail"), OSError("private path"),
                                   RuntimeError("private provider payload")])
def test_read_failures_close_and_preserve_safe_error_class(error):
    clock = Clock()
    stream = Stream(clock, [(0.0, error)])
    with pytest.raises(TransportError) as caught:
        fetch(clock, Transport(stream))
    assert stream.closed and "private" not in str(caught.value)
    assert isinstance(caught.value, TransportTimeoutError) == isinstance(error, TimeoutError)


@pytest.mark.parametrize("cleanup", ["suppress", "raise"])
def test_cleanup_cannot_swallow_or_replace_primary_deadline_failure(cleanup):
    clock = Clock()

    def failed_cleanup():
        raise RuntimeError("private cleanup detail")

    stream = Stream(clock, [(1.0, b"late")], suppress=True,
                    close=failed_cleanup if cleanup == "raise" else None)
    with pytest.raises(TransportTimeoutError):
        fetch(clock, Transport(stream))
    assert stream.closed and isinstance(stream.close_error, TransportTimeoutError)


def test_cleanup_failure_on_otherwise_successful_response_is_not_success():
    clock = Clock()

    def fail():
        raise RuntimeError("private cleanup detail")

    stream = Stream(clock, close=fail)
    with pytest.raises(TransportError, match="cleanup failed"):
        fetch(clock, Transport(stream))
    assert stream.closed


def test_failed_context_entry_is_sanitized_and_cleanup_attempted():
    clock = Clock()

    def fail():
        raise OSError("private enter detail")

    stream = Stream(clock, enter=fail)
    with pytest.raises(TransportError) as caught:
        fetch(clock, Transport(stream))
    assert stream.closed and "private" not in str(caught.value)


def test_non_200_response_is_not_read_and_still_requires_deadline():
    clock = Clock()
    stream = Stream(clock, [(0.0, b"do not read")])
    stream.status_code = 429
    stream.headers = {"Retry-After": "0.5"}
    response = fetch(clock, Transport(stream))
    assert response.status_code == 429 and response.retry_after_seconds == 0.5
    assert response.body == b"" and stream.read_calls == [] and stream.closed


def test_byte_limit_checks_before_buffering_and_closes_without_an_extra_read():
    clock = Clock()
    stream = Stream(clock, [(0.0, b"abc"), (0.0, b"def"), (0.0, b"unused")])
    with pytest.raises(ResponseTooLargeError):
        fetch(clock, Transport(stream), max_bytes=4)
    assert len(stream.read_calls) == 2 and stream.closed


@pytest.mark.parametrize("chunk", [None, "text", 12])
def test_non_bytes_deadline_read_fails_safely(chunk):
    clock = Clock()
    stream = Stream(clock, [(0.0, chunk)])
    with pytest.raises(TransportError):
        fetch(clock, Transport(stream))
    assert stream.closed


@pytest.mark.parametrize("deadline", [True, "1", float("nan"), float("inf"),
                                       pytest.param(10 ** 10000, id="unrepresentable_integer")])
def test_invalid_absolute_deadline_rejected_before_dispatch(deadline):
    clock = Clock()
    transport = Transport(Stream(clock))
    with pytest.raises(ValueError):
        fetch(clock, transport, deadline=deadline)
    assert transport.calls == []


@pytest.mark.parametrize("instant", [True, float("nan"), float("inf"), "clock"])
def test_invalid_monotonic_clock_fails_before_dispatch(instant):
    clock = Clock()
    transport = Transport(Stream(clock))
    with pytest.raises(TransportError):
        fetch(clock, transport, monotonic_fn=lambda: instant)
    assert transport.calls == []


@pytest.mark.parametrize("wrapper,method", [(get_capped, "GET"), (post_capped, "POST")])
def test_public_wrappers_forward_absolute_deadline_and_clock(wrapper, method):
    clock = Clock()
    stream = Stream(clock, [(0.0, b"body")])
    transport = Transport(stream)
    assert wrapper("https://synthetic.test", transport=transport, deadline=1.0,
                   monotonic_fn=clock.now) == (200, b"body")
    assert transport.calls[0][0] == method and transport.calls[0][5:] == (1.0, clock.now)


def test_legacy_iterator_eof_cancellation_is_checked_and_cleaned_up():
    clock = Clock()

    class LegacyStream(Stream):
        def iter_bytes(self, size):
            yield b"first"
            clock.cancelled = True

    stream = LegacyStream(clock)
    with pytest.raises(TransportCancelledError):
        request_capped("GET", "https://synthetic.test", transport=lambda *args: stream,
                       is_cancelled=lambda: clock.cancelled)
    assert stream.closed


def test_legacy_callable_iterator_still_works_without_claiming_a_total_deadline():
    clock = Clock()

    class LegacyStream(Stream):
        def iter_bytes(self, size):
            yield b"a"
            yield b"b"

    stream = LegacyStream(clock)
    assert get_capped("https://synthetic.test", transport=lambda *args: stream) == (200, b"ab")
    assert stream.closed
