"""Raw HTTP observations through controlled retrieval, rejection and conversion.

Every payload, permission assertion, clock and transport is synthetic. No real
provider, credentials, network, data directory or persistent artifact is used.
"""

import base64
from dataclasses import replace
from decimal import Decimal
import json

import pytest

from asm_ml.core.errors import ProviderError
from asm_ml.data.providers import (
    DailyMarketRequest, DailyRequestScope, ProviderStatus,
    create_controlled_daily_provider, create_vn_market_data_provider,
)
from asm_ml.data.validation import ValidationPolicy, validate_records, validate_security_records
from unit.test_http_streaming_deadline import Clock, Stream, Transport
from unit.test_price_scale_conversion import _fixture
from unit.test_vendored_vn_market_data import (
    _AT, _DAY, _TS_DEC_1, _authorized_config, _limits,
)


def body(provider, **changes):
    series = {"t": [_TS_DEC_1], "o": [25.0], "h": [26.0], "l": [24.0],
              "c": [25.5], "v": [0]}
    series.update(changes)
    return json.dumps(series if provider.startswith("dnse") else [{"symbol": "HPG", **series}]).encode()


def workflow(provider, stream, clock, *, limits=None, on_open=None, now=None):
    transport = Transport(stream, on_open=on_open)
    config = _authorized_config(provider)
    service = create_controlled_daily_provider(
        config, limits=limits or _limits(), scope=DailyRequestScope(("HPG",), _DAY, _DAY),
        monotonic_fn=clock.now, sleep_fn=lambda duration: setattr(clock, "value", clock.value + duration),
        http_transport=transport, now_fn=lambda: now or _AT,
        is_cancelled=lambda: clock.cancelled,
    )
    return service, config, transport


def fetch(service, config):
    return service.fetch_daily(DailyMarketRequest(("HPG",), _DAY, _DAY, 100), current_config=config)


def legacy_validate(records):
    return validate_records(records, policy=ValidationPolicy(
        allowed_tickers=frozenset({"HPG"}),
        allowed_provider_ids=frozenset({record.provenance.provider_id for record in records}),
    ), provider_status=ProviderStatus.AVAILABLE)


@pytest.mark.parametrize("provider", ["dnse_vn_market_data", "vietcap_vn_market_data"])
@pytest.mark.parametrize("volume,reason", [([], "MISSING_VOLUME"), ([None], "MISSING_VOLUME"),
                                          ([True], "NON_NUMERIC_VOLUME"), (["bad"], "NON_NUMERIC_VOLUME"),
                                          ([-1], "NEGATIVE_VOLUME"), ([0], None)])
def test_missing_null_invalid_and_zero_survive_adapter_until_validator(provider, volume, reason):
    payload = body(provider, v=volume)
    clock = Clock()
    stream = Stream(clock, [(0.0, payload)])
    service, config, _ = workflow(provider, stream, clock)
    raw, = fetch(service, config).batch.records
    assert base64.b64decode(raw.fields["_raw_evidence"]["original_body_base64"]) == payload
    assert raw.fields["close"] == Decimal("25.5")  # No DNSE unit conversion.
    if not volume:
        assert "volume" not in raw.fields
    else:
        assert raw.fields["volume"] == volume[0]
    result = legacy_validate((raw,))
    assert result.records[0] is raw
    codes = set(result.quarantine[0].reason_codes)
    if reason:
        assert reason in codes
    else:
        assert not {"MISSING_VOLUME", "NON_NUMERIC_VOLUME", "NEGATIVE_VOLUME"} & codes
        assert raw.fields["volume"] == 0
    assert stream.closed


@pytest.mark.parametrize("provider", ["dnse_vn_market_data", "vietcap_vn_market_data"])
def test_original_order_bad_bars_and_duplicates_are_retained_with_quarantine(provider):
    payload = body(provider, t=[_TS_DEC_1, "invalid", _TS_DEC_1 - 86400, _TS_DEC_1],
                   o=[25, "bad", 25, 25], h=[26] * 4, l=[24] * 4, c=[25.5] * 4, v=[10] * 4)
    clock = Clock()
    service, config, _ = workflow(provider, Stream(clock, [(0.0, payload)]), clock)
    records = fetch(service, config).batch.records
    assert len(records) == 4 and len({raw.record_id for raw in records}) == 4
    assert [raw.fields["_raw_evidence"]["source_bar_index"] for raw in records] == list(range(4))
    assert records[1].fields["open"] == "bad" and records[1].fields["trading_date"] is None
    result = legacy_validate(records)
    assert len(result.quarantine) == 4
    assert "SOURCE_PARSE_REJECTED" in result.quarantine[1].reason_codes
    assert "SOURCE_SCOPE_REJECTED" in result.quarantine[2].reason_codes
    assert "DUPLICATE_TICKER_DATE" in result.quarantine[0].reason_codes


@pytest.mark.parametrize("provider", ["dnse_vn_market_data", "vietcap_vn_market_data"])
def test_explicit_conversion_is_later_lineage_bound_and_never_mutates_raw(provider):
    fixture, metadata, policy, rule = _fixture()
    payload = body(provider, v=[10])
    clock = Clock()
    service, config, _ = workflow(provider, Stream(clock, [(0.0, payload)]), clock,
                                   now=fixture.provenance.retrieved_at)
    raw, = fetch(service, config).batch.records
    # Supplied facts are fixture-only assertions, not provider permissions/units.
    metadata = replace(metadata, provider_id=provider)
    rule = replace(rule, source_series_identity=metadata.series_identity)
    policy = replace(policy, allowed_provider_ids=frozenset({provider}), price_scale_conversions=(rule,))
    supplied = replace(raw, provenance=replace(fixture.provenance, provider_id=provider,
                                               source_record_id=raw.provenance.source_record_id))
    result = validate_security_records((supplied,), metadata=(metadata,), policy=policy,
                                      provider_status=ProviderStatus.AVAILABLE)
    normalized, = result.accepted
    trace, = result.conversions
    assert normalized.close == Decimal("25500") and normalized.volume == Decimal("10")
    assert normalized.lineage.raw_record_id == raw.record_id
    assert trace.record_id == raw.record_id and trace.policy is rule
    assert supplied.fields["close"] == raw.fields["close"] == Decimal("25.5")
    assert base64.b64decode(supplied.fields["_raw_evidence"]["original_body_base64"]) == payload
    with pytest.raises(TypeError):
        supplied.fields["_raw_evidence"]["source_values"]["c"] = 0
    assert not result.real_readiness_eligible


@pytest.mark.parametrize("provider", ["dnse_vn_market_data", "vietcap_vn_market_data"])
def test_malformed_or_empty_response_is_diagnostic_evidence_not_missing_success(provider):
    clock = Clock()
    service, config, _ = workflow(provider, Stream(clock, [(0.0, b"not JSON")]), clock)
    raw, = fetch(service, config).batch.records
    result = legacy_validate((raw,))
    assert not result.accepted and "SOURCE_PARSE_REJECTED" in result.quarantine[0].reason_codes
    assert raw.fields["_raw_evidence"]["record_kind"] == "RESPONSE_DIAGNOSTIC"
    assert base64.b64decode(raw.fields["_raw_evidence"]["original_body_base64"]) == b"not JSON"


def test_unsupported_transport_and_default_legacy_factory_fail_before_dispatch():
    config = _authorized_config("dnse_vn_market_data")
    with pytest.raises(ProviderError) as error:
        create_controlled_daily_provider(
            config, limits=_limits(), scope=DailyRequestScope(("HPG",), _DAY, _DAY),
            monotonic_fn=lambda: 0.0, sleep_fn=lambda seconds: None,
            http_transport=lambda *args: pytest.fail("must fail before dispatch"),
        )
    assert error.value.code == "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED"
    with pytest.raises(ProviderError) as legacy:
        create_vn_market_data_provider(config)
    assert legacy.value.code == "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED"


@pytest.mark.parametrize("read_time", [0.5, 0.6])
def test_total_deadline_during_stream_discards_output_closes_and_never_retries(read_time):
    clock = Clock()
    stream = Stream(clock, [(read_time, body("dnse_vn_market_data"))])
    service, config, transport = workflow("dnse_vn_market_data", stream, clock,
                                          limits=_limits(total_duration_seconds=0.5))
    with pytest.raises(ProviderError):
        fetch(service, config)
    assert len(transport.calls) == len(stream.read_calls) == 1 and stream.closed
    assert transport.calls[0][5] == stream.read_calls[0][2] == 0.5


def test_retry_wait_exhausting_total_deadline_never_dispatches_second_attempt():
    clock = Clock()
    stream = Stream(clock)
    stream.status_code, stream.headers = 429, {"Retry-After": "1"}
    service, config, transport = workflow("dnse_vn_market_data", stream, clock,
                                          limits=_limits(total_duration_seconds=1.0))
    with pytest.raises(ProviderError) as error:
        fetch(service, config)
    assert error.value.code == "PROVIDER_DURATION_EXCEEDED"
    assert len(transport.calls) == 1 and stream.closed and not stream.read_calls


def test_cancellation_while_reading_is_not_retried_or_converted_to_data():
    clock = Clock()
    def cancel():
        clock.cancelled = True
        return body("dnse_vn_market_data")
    stream = Stream(clock, [(0.0, cancel)])
    service, config, transport = workflow("dnse_vn_market_data", stream, clock)
    with pytest.raises(ProviderError) as error:
        fetch(service, config)
    assert error.value.code == "PROVIDER_CANCELLED"
    assert len(transport.calls) == 1 and stream.closed
