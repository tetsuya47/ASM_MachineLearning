# Phase 1 Data Readiness Audit — ASM_MachineLearning

**Audit timestamp:** 2026-12-02 13:11:29 +07:00  
**Provider under review:** DNSE Lightspeed OpenAPI  
**Requested universe:** 16 symbols (10 stocks, 6 indices)  
**Requested history target:** 5 years ending at the latest provider trading date  
**Audit outcome:** BLOCKED before live requests; coverage was not verified.

## A. Execution summary

This audit applied the five-year target and 16-symbol universe specified for
this task. It did not send a live request. DNSE's published Lightspeed API
terms state that information received through the service is for the customer's
securities trading purpose and may not be used for another purpose. The project
has no written DNSE evidence establishing that ML research/readiness checking
is permitted. The existing Phase 1.4 live-smoke launcher also says its `.env`
loading path is run by the Owner, never by Codex, and the integration test
requires permission to be verified before making a request. The request gate
therefore remained closed.

| Measure | Result |
|---|---|
| Authentication in this audit | NOT TESTED; no request sent |
| HTTP/API requests successful | 0 |
| HTTP/API requests failed | 0 |
| Symbols in requested scope | 16 |
| Symbols attempted in this audit | 0 |
| Data rows received in this audit | 0 |
| Live audit duration | Not applicable; the live run did not start |

The existing completion report records a separate earlier bounded smoke: one
HPG/STOCK/1D request returned HTTP 200 and five records for 2026-11-21 through
2026-11-30, with a 10-record cap. That proves authentication and response
handling for that request at that time. It is not evidence for the 16-symbol
universe, five-year history, current credentials, permission, or data
acceptance.

## B. Coverage matrix

`NOT REQUESTED` means no HTTP request was made. Empty date/row values do not
mean the provider returned an empty series. Duplicate, continuity, and OHLC
checks could not be performed without authorized responses.

| Symbol | Type | HTTP/API | First Date | Last Date | Rows | 5Y Coverage | Duplicates | Missing Sessions | OHLC Validation |
|---|---|---|---|---|---:|---|---|---|---|
| VIC | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| VHM | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| VCB | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| BID | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| CTG | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| TCB | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| VPB | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| MBB | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| HPG | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| GAS | STOCK | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| VNINDEX | INDEX | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| VN30 | INDEX | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| VN100 | INDEX | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| HNXINDEX | INDEX | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| HNX30 | INDEX | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |
| HNXUPCOMINDEX | INDEX | BLOCKED — NOT REQUESTED | — | — | — | BLOCKED | NOT CHECKED | NOT CHECKED | NOT CHECKED |

## C. Provider capability

| Capability | Evidence and status |
|---|---|
| Authentication | The existing adapter uses `DNSE_API_KEY` and `DNSE_API_SECRET` from the process environment, generates per-request HMAC-SHA256 signatures, and uses the endpoint-specific `X-Aux-Date` header. The prior HPG smoke returned HTTP 200. Current authentication was not rechecked. |
| Historical endpoint | Official documentation describes `GET /price/ohlc` for historical OHLCV candles for stocks, derivatives, and market indices. It lists no maximum history span or guaranteed earliest date. Account-specific coverage remains unverified. |
| Response schema | The project adapter expects parallel `t/o/h/l/c/v` arrays and `nextTime`. It validates numeric values, timestamp bounds, equal array lengths, and OHLC relationships. No response was obtained in this audit. |
| Pagination | The adapter follows `nextTime`, rejects non-advancing cursors and repeated timestamps, and caps a request at 100 pages by default. The published endpoint page reviewed here does not establish page size or a complete five-year response guarantee. |
| STOCK support | The documented endpoint covers stock candles. No request established support for each of the 10 requested symbols. |
| INDEX support | The documented endpoint covers market-index candles. Official enum names include VNINDEX, VN30, VN100, HNX30, HNX, and UPCOM. `HNXINDEX` → `HNX` and `HNXUPCOMINDEX` → `UPCOM` remain candidate aliases; this audit did not validate those mappings or index availability. |
| Rate limits | DNSE documentation lists OHLC at 50,000 requests/hour and 100,000/day per API key/endpoint, with HTTP 429 on excess. The adapter has a one-second local minimum interval and at most two retries by default, with bounded 429 handling. Account-specific limits and actual response headers were not checked. |
| Permission evidence | DNSE's Lightspeed API terms restrict received data to the customer's securities-trading purpose and state that use for another purpose is not allowed. They require written notice and DNSE approval for third-party service/distribution. There is no project-specific written permission in the reviewed repository. ML research use and retention permission are therefore not established. |

Official sources reviewed:

- [DNSE Lightspeed API terms](https://hdsd.dnse.com.vn/die-u-khoa-n-di-ch-vu-dnse/dieu-khoan-san-pham-dich-vu/dieu-khoan-san-pham-lightspeed-api)
- [DNSE historical OHLC documentation](https://developers.dnse.com.vn/docs/dnse/get-ohlc-history/)
- [DNSE authentication guide](https://developers.dnse.com.vn/docs/guide/intro/authentication/)
- [DNSE rate limits](https://developers.dnse.com.vn/docs/guide/ratelimits/)
- [DNSE market-data enums](https://developers.dnse.com.vn/docs/guide/enum/market_data/)

## D. Data quality

| Check | Status | Evidence / limitation |
|---|---|---|
| Schema validation | UNVERIFIED for this universe | The adapter has response-schema checks. No current response was received. The prior HPG smoke report says its five returned rows passed adapter/schema validation. |
| OHLC consistency | UNVERIFIED for this universe | Adapter code checks `low <= open/close <= high`. No current rows were checked. |
| Volume | UNVERIFIED for this universe | Adapter code requires finite, non-negative volume. No current rows were checked. |
| Duplicate records | UNVERIFIED | Adapter rejects repeated timestamps within pagination. No series was retrieved. |
| Missing sessions | UNVERIFIED | No authoritative trading calendar was supplied or checked. Weekdays were not used to infer expected sessions. |
| Timezone | PARTIAL | Adapter converts Unix timestamps to `Asia/Ho_Chi_Minh` trading dates and records a timezone-aware `retrieved_at`. No timestamp values were observed in this audit. |
| Provenance | PARTIAL / UNVERIFIED | Adapter records provider ID/name, source record ID, and `retrieved_at`. `available_at` is not supplied by the OHLC response, and no record-level provenance was checked now. |
| Adjustment policy | UNVERIFIED | The raw adapter preserves `adjustment_policy="unknown"`; the reviewed OHLC response contract does not establish raw versus adjusted prices, corporate-action adjustment, factor availability, or historical vintage consistency. |
| Stock/index separation | UNVERIFIED | The adapter requires an explicit STOCK/INDEX mapping, but no requested symbols were fetched. Index alias mappings have not been proven. |

The five HPG records from the earlier bounded smoke passed the checks reported
at that time. They do not establish universe-wide quality or five-year
continuity.

## E. Failed or blocked cases

No DNSE request was attempted, so this audit observed no HTTP or provider
errors. All 16 requested symbol checks were blocked before request construction
by the unresolved permission gate. This is not a finding that any symbol is
invalid, unavailable, or denied by DNSE.

The exact item needed to resume is written DNSE confirmation or a license
covering this project's ML research/readiness use, five-year historical API
retrieval, and the intended temporary processing/retention. If that evidence
does not permit the requested purpose, a different provider with appropriate
rights must be approved before live checking. Credentials need not be sent in
chat.

## F. Final acceptance

| Criterion | Status | Basis |
|---|---|---|
| API authentication | UNVERIFIED for this audit | Prior bounded HPG smoke authenticated successfully; no current request was permitted. |
| 10-stock coverage | BLOCKED | No stock requests sent. |
| 6-index coverage | BLOCKED | No index requests sent; two ASM index names need mapping evidence. |
| 5-year historical coverage | BLOCKED | No authorized responses; provider/account date range is unknown. |
| Data quality | UNVERIFIED | Current symbol responses were not available for inspection. |
| Trading-session continuity | UNVERIFIED | No series or authoritative calendar was checked. |
| Provenance | UNVERIFIED | Adapter fields are present, but no current records were retrieved; `available_at` remains unsupported by the observed OHLC contract. |
| Adjustment policy | UNVERIFIED | Neither official endpoint documentation nor prior smoke evidence establishes adjustment behavior. |
| Provider data usage permission | BLOCKED | Published terms restrict use to customer securities trading; no project-specific permission was found. |

The owner-specified five-year target is used in this audit. At the time it was
written, the runtime configuration still encoded a two-to-three-year target.
The later vn-market-data integration updated the current runtime target to five
years and recorded that change in current policy docs. Earlier Phase 1 reports
retain the historical two-to-three-year decision. This configuration update
does not supply coverage evidence or change the blocked acceptance result.

```text
PHASE_1_DATA_READINESS=NOT_READY
PHASE_1_FINAL_STATUS=PARTIAL
PHASE_2_READY=NO
```

### Owner summary

1. Downloaded in this audit: **0/16 symbols**. The separate prior smoke covered
   HPG only, with five rows.
2. Symbols verified for five years: **0/16**.
3. Rows downloaded in this audit: **0**.
4. Abnormal missing sessions: **not assessed**; no calendar-backed series was
   available.
5. Adjustment policy: **UNVERIFIED**.
6. Data-use permission: **not verified; live checks are blocked pending
   project-specific authorization**.
7. Phase 1 closure: **not ready; overall status remains PARTIAL**.
8. Current blockers: no written evidence permitting the project's ML use and
   temporary processing/retention; no 16-symbol or five-year responses; index
   aliases unverified; adjustment policy and trading-session continuity
   unknown. Older phase reports describe the prior two-to-three-year target.

## Scope and safety record

- No API request was sent; no authentication attempt was made.
- `.env` was not opened and credential values were not read or emitted.
- No tests, training, inference, EDA, or pipeline were run.
- `data/processed/`, `data/raw/`, `data/forecast/`, `data/news/`, and `results/`
  were not accessed or modified.
- No provider data was saved; no dependency or runtime configuration was
  changed; nothing was staged, committed, or pushed.
