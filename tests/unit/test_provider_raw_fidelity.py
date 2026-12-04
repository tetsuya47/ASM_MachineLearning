"""Synthetic wire bodies only: parsers preserve evidence before validation.

No credentials, external API, source dataset, filesystem fixture or clock is used.
"""

from base64 import b64decode
from datetime import date, datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from asm_ml.data.providers.vn_market_data import dnse, vietcap


_DAY = date(2026, 12, 1)
_TIME = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())


def _body(provider, **changes):
    series = {"t": [_TIME], "o": [25], "h": [26], "l": [24], "c": [25], "v": [10]}
    series.update(changes)
    payload = series if provider == "dnse" else [{"symbol": "HPG", **series}]
    return json.dumps(payload).encode("utf-8")


def _parse(provider, body, *, is_index=False):
    if provider == "dnse":
        return dnse._parse_dnse_ohlcv_body(body, is_index=is_index, symbol="HPG")
    return vietcap._parse_vietcap_ohlcv_body(
        body, d0=_DAY, d1=_DAY, is_index=is_index, symbol="HPG"
    )


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
@pytest.mark.parametrize("is_index", [False, True])
def test_native_ohlc_units_remain_unchanged_for_stocks_and_indices(provider, is_index):
    body = _body(provider)
    row, = _parse(provider, body, is_index=is_index)
    assert (row["open"], row["high"], row["low"], row["close"]) == (25, 26, 24, 25)
    assert row["volume"] == 10
    assert row["_raw_evidence"]["record_kind"] == "BAR_OBSERVATION"
    assert row["_raw_evidence"]["parse_issues"] == ()
    assert b64decode(row["_raw_evidence"]["original_body_base64"]) == body
    assert row["_raw_evidence"]["response_body_sha256"] == sha256(body).hexdigest()


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
@pytest.mark.parametrize("volume,state", [
    (None, "NULL"), (False, "INVALID"), (True, "INVALID"),
    ("bad", "INVALID"), ({"unexpected": 1}, "INVALID"),
    (0, "PRESENT"), (-1, "PRESENT"), (100, "PRESENT"),
])
def test_volume_null_invalid_zero_and_negative_are_distinct_original_values(provider, volume, state):
    row, = _parse(provider, _body(provider, v=[volume]))
    assert row["volume"] == volume
    assert type(row["volume"]) is type(volume)
    assert row["_raw_evidence"]["field_states"]["v"] == state
    assert row["_raw_evidence"]["source_values"]["v"] == volume


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
def test_missing_volume_cell_is_not_a_null_or_an_observed_zero(provider):
    rows = _parse(provider, _body(provider, t=[_TIME, _TIME + 86400], v=[None]))
    assert len(rows) == 2
    assert rows[0]["volume"] is None
    assert rows[0]["_raw_evidence"]["field_presence"]["v"] == "NULL"
    assert rows[1]["volume"] is None
    assert rows[1]["_raw_evidence"]["field_presence"]["v"] == "MISSING"
    assert "v" not in rows[1]["_raw_evidence"]["source_values"]
    assert "ARRAY_LENGTH_MISMATCH" in rows[1]["_raw_evidence"]["parse_issues"]


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_wire_volume_is_retained_and_flagged(provider, token):
    body = _body(provider).replace(b'"v": [10]', ('"v": [' + token + ']').encode())
    row, = _parse(provider, body)
    assert isinstance(row["volume"], Decimal)
    assert not row["volume"].is_finite()
    assert row["_raw_evidence"]["field_states"]["v"] == "INVALID"
    assert "INVALID_SOURCE_VALUE:v" in row["_raw_evidence"]["parse_issues"]
    assert b64decode(row["_raw_evidence"]["original_body_base64"]) == body


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
def test_decimal_projection_does_not_lose_original_precision_or_numeric_token(provider):
    body = _body(provider).replace(b'"c": [25]', b'"c": [25.000000000000000000000001]')
    row, = _parse(provider, body)
    assert row["close"] == Decimal("25.000000000000000000000001")
    assert b"25.000000000000000000000001" in b64decode(row["_raw_evidence"]["original_body_base64"])


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
def test_bad_prices_timestamps_duplicate_and_original_order_are_not_repaired(provider):
    timestamps = [_TIME + 86400, "malformed", _TIME, _TIME]
    rows = _parse(provider, _body(
        provider, t=timestamps, o=[25, None, False, -3], h=[26] * 4,
        l=[24] * 4, c=[25, "bad", 25, 1], v=[10] * 4,
    ))
    assert len(rows) == 4
    assert [row["_raw_evidence"]["source_timestamp"] for row in rows] == timestamps
    assert [row["_raw_evidence"]["source_bar_index"] for row in rows] == [0, 1, 2, 3]
    assert [row["open"] for row in rows] == [25, None, False, -3]
    assert rows[1]["date"] is None
    assert rows[1]["close"] == "bad"
    assert "INVALID_OR_MISSING_TIMESTAMP" in rows[1]["_raw_evidence"]["parse_issues"]
    assert rows[2]["date"] == rows[3]["date"] == _DAY.isoformat()
    assert rows[0]["_raw_evidence"]["original_body_base64"] is rows[3]["_raw_evidence"]["original_body_base64"]


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
def test_orphan_values_past_the_timestamp_array_remain_inspectable(provider):
    rows = _parse(provider, _body(provider, c=[25, 26, 27]))
    assert len(rows) == 3
    assert [row["close"] for row in rows] == [25, 26, 27]
    assert rows[2]["date"] is None
    assert rows[2]["_raw_evidence"]["field_presence"]["t"] == "MISSING"


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
@pytest.mark.parametrize("body", [b"not-json", b"\xff", b"null", b"{}", b'{"t":{}}'])
def test_malformed_payload_is_explicit_evidence_instead_of_an_empty_success(provider, body):
    row, = _parse(provider, body)
    assert row["date"] is None
    assert row["_raw_evidence"]["parse_issues"]
    assert b64decode(row["_raw_evidence"]["original_body_base64"]) == body


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
def test_duplicate_json_keys_are_diagnosed_with_original_bytes(provider):
    series = b'{"t": [1], "t": [2], "o": [], "h": [], "l": [], "c": [], "v": []}'
    body = series if provider == "dnse" else b"[" + series + b"]"
    row, = _parse(provider, body)
    assert row["_raw_evidence"]["parse_issues"] == ("DUPLICATE_JSON_KEYS",)
    assert b64decode(row["_raw_evidence"]["original_body_base64"]) == body


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
def test_decimal_exponent_outside_runtime_representation_retains_original_diagnostic(provider):
    body = _body(provider).replace(b'"v": [10]', b'"v": [1e999999999999999999999999999999]')
    row, = _parse(provider, body)
    assert row["_raw_evidence"]["parse_issues"] == ("MALFORMED_JSON",)
    assert b64decode(row["_raw_evidence"]["original_body_base64"]) == body


@pytest.mark.parametrize("provider", ["dnse", "vietcap"])
def test_explicitly_empty_arrays_retain_response_diagnostic_without_fabricating_a_bar(provider):
    body = _body(provider, **{key: [] for key in "tohlcv"})
    row, = _parse(provider, body)
    assert row["date"] is None
    assert not set(("open", "high", "low", "close", "volume")) & row.keys()
    evidence = row["_raw_evidence"]
    assert evidence["record_kind"] == "RESPONSE_DIAGNOSTIC"
    assert evidence["source_values"] == {}
    assert evidence["source_bar_index"] is None
    assert evidence["parse_issues"] == (("EMPTY_SOURCE_RESPONSE",) if provider == "dnse" else ("EMPTY_SOURCE_SERIES",))
    assert b64decode(evidence["original_body_base64"]) == body


def test_vietcap_empty_series_list_retains_response_evidence_without_a_market_observation():
    row, = _parse("vietcap", b"[]")
    assert set(row) == {"date", "_raw_evidence"}
    assert row["date"] is None
    evidence = row["_raw_evidence"]
    assert evidence["record_kind"] == "RESPONSE_DIAGNOSTIC"
    assert evidence["source_series_index"] is None
    assert evidence["source_bar_index"] is None
    assert evidence["source_values"] == {}
    assert evidence["parse_issues"] == ("EMPTY_SOURCE_RESPONSE",)
    assert b64decode(evidence["original_body_base64"]) == b"[]"


def test_vietcap_preserves_each_series_including_mismatched_symbol_and_outside_window():
    series = {"t": [str(_TIME - 86400)], "o": [25], "h": [26], "l": [24], "c": [25], "v": [0]}
    rows = _parse("vietcap", json.dumps([
        {"symbol": "WRONG", **series}, "invalid-series", {"symbol": "HPG", **series},
    ]).encode())
    assert len(rows) == 3
    assert [row["_raw_evidence"]["source_series_index"] for row in rows] == [0, 1, 2]
    assert rows[0]["_raw_evidence"]["source_symbol"] == "WRONG"
    assert "SOURCE_SYMBOL_MISMATCH" in rows[0]["_raw_evidence"]["parse_issues"]
    assert "SOURCE_DATE_OUTSIDE_REQUEST" in rows[0]["_raw_evidence"]["parse_issues"]
    assert rows[1]["_raw_evidence"]["parse_issues"] == ("INVALID_SERIES_SHAPE",)
    assert rows[2]["date"] == "2026-11-30"
    assert rows[2]["_raw_evidence"]["symbol_mapping_verified"] is False


@pytest.mark.parametrize("module,source", [(dnse, dnse.DNSESource), (vietcap, vietcap.VietcapSource)])
def test_explicit_bounds_and_deadline_are_forwarded_without_a_live_transport(monkeypatch, module, source):
    calls = []
    provider = "dnse" if module is dnse else "vietcap"

    def request(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status_code=200, body=_body(provider), response_bytes=1, retry_after_seconds=None)

    monkeypatch.setattr(module, "request_capped", request)
    clock = lambda: 5.0
    result = source().fetch_ohlcv_window(
        "HPG", "2026-12-01", "2026-12-01", deadline=6.0, monotonic_fn=clock,
    )
    assert result[0] == 200
    assert calls[0]["deadline"] == 6.0
    assert calls[0]["monotonic_fn"] is clock


@pytest.mark.parametrize("source", [dnse.DNSESource, vietcap.VietcapSource])
@pytest.mark.parametrize("start,end", [("bad", "2026-12-01"), ("2026-12-02", "2026-12-01")])
def test_invalid_explicit_dates_never_fall_back_to_the_current_clock_or_send_a_request(source, start, end):
    def forbidden_transport(*args):
        pytest.fail("invalid dates must fail before transport")

    with pytest.raises(ValueError):
        source(transport=forbidden_transport).fetch_ohlcv_window("HPG", start, end)
