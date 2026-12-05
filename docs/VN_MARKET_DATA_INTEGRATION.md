# vn-market-data integration — ASM_MachineLearning

**Package:** `vn-market-data`  
**Pinned release:** `v0.4.1`  
**Pinned source commit:** `89c8d55054613509b1fd9db7226bcea0b7817c03`  
**Integration state:** code present; no provider selected or permission verified; no live API request made.

## Adapter boundary

The supported application entry point is
`asm_ml.data.providers.create_vn_market_data_provider(config)`, which returns
the existing `MarketDataProvider` interface. The implementation class is
private and requires the factory's internal construction token. The legacy
`DNSEDailyMarketProvider` is no longer re-exported from the provider package;
its existing direct module interface is outside this supported workflow.

The factory chooses `dnse` or `vietcap` from the explicitly selected registry
ID and derives the symbol-to-instrument mapping from `config.universe`: all
10 configured stock tickers map to `STOCK` and all six market indices map to
`INDEX`. The source identity is read-only. The adapter calls that package
source's `get_ohlcv(symbol, start, end, is_index=...)`
method with ISO start/end dates. It does not invoke `vn_market_data.get_ohlcv`,
the SQLite cache, or the package fallback chain. A request therefore remains
bound to one provider, and package cache files are not created by this adapter.

The adapter returns raw schema `1.0.0` records with provider-specific IDs
`dnse_vn_market_data` or `vietcap_vn_market_data`, source record IDs, and one
timezone-aware `retrieved_at` value for the retrieval. It leaves
`available_at=None`, `exchange=None`, `currency=None`, and
`adjustment_policy="unknown"`. It does not convert records into normalized or
accepted data.

Unknown request symbols are rejected before any source call. Rows outside the
explicit requested date range, duplicate symbol/date rows, malformed response
shapes, missing or null required OHLC fields, non-numeric/non-finite values,
invalid OHLC relationships, negative volume, and results beyond
`DailyMarketRequest.max_records` fail with stable errors. Missing volume is
retained as `None`; the adapter does not fill values. Empty responses are
represented as an `AVAILABLE` batch with no rows; package source unavailability becomes
`PROVIDER_UNAVAILABLE` with no raw exception details.

## Provider selection and permission gate

The factory checks authorization before loading a source. The adapter checks
the same immutable in-memory configuration again before retrieval during each
`fetch_daily` call. The selected ID must be exactly one registry entry and must be
`dnse_vn_market_data` or `vietcap_vn_market_data`. The gate requires:

- `availability_status="available"`, `verification_status="verified"`, and
  `capabilities_verified=True`;
- `access_status="approved"` and `permission_status="approved"`;
- an explicit permitted-use collection containing the exact `ml_research`
  scope, plus a nonblank `permission_evidence_ref`;
- declared support for the required historical market data type, both `STOCK`
  and `INDEX`, and the daily `1D` interval;
- the five-year history policy in both project and selection configuration;
- `credential_mode="none"`, no required environment variables, and nonblank
  credential-configuration evidence.

No selection, an unsupported or unverified provider, unapproved access/use,
or missing/ambiguous ML permission fails closed. Credentialed modes are not
implemented and are rejected without reading credential environment values.
Changing a policy flag cannot disable these checks. The committed registry
keeps `selected_provider_id=null`, all providers unapproved/unverified, and the
16-symbol universe unchanged. No provider is approved by these code changes.

This is a process-local gate over trusted configuration, not a sandbox or an
independent verifier of permission documents. Evidence references are required
metadata; the code does not authenticate their contents or confirm provider
terms. A caller able to forge approved configuration, import internal modules,
or mutate private Python state is outside this boundary. Configuration is not
automatically reloaded, so later permission revocation requires replacing
existing provider instances with newly validated configuration. Passing the
gate does not establish five-year coverage or Data Readiness `READY`.

## Package capability reviewed

| Configured source | Package source capability in v0.4.1 | ASM daily OHLCV adapter |
|---|---|---|
| DNSE | `DNSESource.get_ohlcv`, stocks and indices | Implemented, unverified |
| Vietcap | `VietcapSource.get_ohlcv`, stocks and indices | Implemented, unverified |
| VNDirect | Market turnover and foreign-trading archive | Not implemented |
| CafeF | Foreign-trading history | Not implemented |
| KBS | Current/last-session trade tape | Not implemented |

The package's source-code capabilities do not prove any instrument's live
availability, terms, use/storage permission, five-year coverage, calendar
completeness, or adjustment policy. All configured providers remain
`unverified`, unselected, and not permitted. The five-year target is recorded in
`configs/project.yaml` and `configs/data_sources.yaml`; coverage must be
measured later under an approved retrieval plan.

## Data limitations

The package normalizes stock prices to full VND and leaves index levels
unscaled, but the ASM adapter deliberately does not infer a currency, exchange,
or index unit from that behavior. The package sources may filter malformed or
incomplete source candles before returning rows; therefore adapter output
cannot prove that no provider sessions were omitted. The package also
normalizes some missing volume values to zero. Such values require source-level
review before any data-quality acceptance. Adjustment behavior and historical
revision/vintage remain unknown.

## Cache and installation

No SQLite database path is configured because the adapter bypasses the package
cache API entirely. It does not read `VN_MARKET_DATA_DB` or create a database in
the working directory or repository. Synthetic tests inject an in-memory fake
source and fail if SQLite is opened.

The package is an optional, immutable VCS dependency so the standard foundation
install stays independent of it. Installation is documented for a later
environment setup; it was not run as part of this integration:

```powershell
Set-Location E:\ASM_MachineLearning
py -3.12 -m pip install -e ".[market-data,test]"
```

Technical validation uses injected fake sources only and does not exercise
the installed optional package or a live endpoint. A later controlled live
smoke test requires the pinned dependency in the intended environment,
provider verification, documented access and ML-research permission, an
approved provider selection, and an approved bounded retrieval plan. Create
the provider through `create_vn_market_data_provider(config)` and call
`fetch_daily` with an explicit `DailyMarketRequest` only after those gates are
satisfied. That call performs real network retrieval. No live request or
dependency installation is part of this completion task. Do not set an ASM
repository cache path; this adapter does not use the package cache.

## Synthetic test command

From PowerShell, run only the adapter, config, and provider contract tests:

```powershell
Set-Location E:\ASM_MachineLearning\tests
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$phaseTemp = Join-Path 'E:\' ('codex-vnmd-pytest-' + [guid]::NewGuid().ToString('N'))
py -3.12 -X utf8 -B -m pytest -c ..\pyproject.toml --rootdir=. --confcutdir=. --basetemp=$phaseTemp --import-mode=importlib --capture=sys -p no:cacheprovider -p no:logging --tb=short -q .\unit\test_vn_market_data_adapter.py .\unit\test_config.py .\contract\test_providers.py
```

## Attribution

The package is distributed under the MIT License. The license notice is
preserved at [`licenses/vn-market-data-LICENSE.txt`](../licenses/vn-market-data-LICENSE.txt).
ASM_MachineLearning uses the package as an optional dependency and does not
copy its source tree, virtual environment, cache, database, or test artifacts.
