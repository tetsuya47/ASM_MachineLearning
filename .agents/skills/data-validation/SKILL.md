---
name: data-validation
description: Validate market, news, feature, and prediction data contracts in ASM_MachineLearning, including schema, provenance, freshness, OHLC consistency, duplicates, timestamps, and temporal alignment. Use for ingestion and feature-boundary validation.
---

# Data Validation Skill

## Purpose

Ensure that only traceable, structurally valid and temporally available data enters feature generation and inference.

## Non-negotiable constraints

- `data/processed/` is Test Firewall protected. Never list, read, search, hash, copy, transform, validate or otherwise access it.
- During Phase 0, do not run crawlers, pipelines, training, inference or evaluation. Audit only permitted source/config/docs.
- Never overwrite raw data or historical run outputs.
- Do not assume provider capability or data lineage from a filename alone.

## Validation layers

Apply validation at clear boundaries:

1. **Source validation:** provider identity, retrieval status, permission/terms, request metadata.
2. **Raw payload validation:** parseability, expected content type, required source fields.
3. **Schema validation:** required columns/keys, dtypes, nullability, version.
4. **Semantic validation:** allowed ticker, positive/valid prices, OHLC relationships, volume rules, domain-specific ranges.
5. **Temporal validation:** timezone, ordering, duplicates, future timestamps, availability.
6. **Freshness validation:** age against configured threshold and market/session context.
7. **Feature validation:** feature schema, finite values, expected window and no future leakage.
8. **Snapshot validation:** coherent ticker/horizon/as-of identity and complete required inputs.

## Provenance requirements

For each dataset/record where applicable, preserve:
- source/provider identifier;
- source record or canonical URL;
- retrieval timestamp;
- event/publication timestamp supplied by source;
- first-seen timestamp;
- availability timestamp;
- schema/feature version;
- collection/run identifier;
- quality status and validation outcome.

Do not invent missing source timestamps. If source provides only a date, do not manufacture an hour/minute. Do not infer `published_at` from `retrieved_at`.

## Market data checks

For OHLCV records, validate as appropriate:
- ticker and instrument identity;
- timezone-aware event time;
- duplicate ticker/timeframe/candle keys;
- monotonic ordering within a series;
- numeric and finite OHLCV values;
- non-negative volume where applicable;
- `low <= open/close <= high`;
- candle interval and session calendar alignment;
- missing intervals and unexpected gaps;
- provider freshness and response completeness.

Do not automatically “repair” invalid values without a documented policy. Quarantine/reject with a reason code rather than silently altering raw data.

## Intraday-specific rules

- Polling every 1–5 minutes is a design target, not a verified provider guarantee.
- Use 1m/5m candles only after confirming provider support, latency, rate limits, access rights and terms.
- Normalize market timestamps consistently to `Asia/Ho_Chi_Minh` or a documented canonical storage timezone.
- Distinguish open/in-progress candles from closed candles.
- Do not treat an in-progress candle's close as a final close.
- Use trading calendar/session rules; do not assume every clock interval is a valid trading candle.
- Mark stale snapshots explicitly; never label stale data realtime.

## News validation and temporal alignment

Maintain distinct timestamps:
- `published_at`: source publication time if trustworthy;
- `first_seen_at`: first time the system detected the item;
- `retrieved_at`: retrieval time;
- `available_at`: time item became eligible for inference after processing/validation;
- `prediction_as_of`: cutoff for the prediction;
- `event_time`: market event time where applicable.

The key inclusion rule is:

`available_at <= prediction_as_of`

Additional rules:
- Deduplicate by canonical URL and/or content/title fingerprint under a documented policy.
- Track revisions rather than silently replacing history.
- Distinguish “no relevant news” from “news provider failed” and “news processing pending”.
- Record source reliability, relevance and processing status as metadata, not as guaranteed market impact.
- Do not use information discovered or processed after prediction cutoff in backtests.

## Daily vs Intraday isolation

- Daily target is next-session direction (`1d`) for the ASM core.
- Intraday target/horizon must be separately defined and validated.
- Never merge labels or feature windows across horizons.

## Daily lineage and context boundaries

- Preserve the named 17-field strict identity using `RecordLineage` and
  `SourceLineageCatalog`; retain original source units separately from explicit
  conversion outputs. Missing legacy lineage remains `None`, never fabricated.
- Carry validation/transformation evidence and separate Train/evaluation
  dependency catalogs through features, datasets and candidate metadata. A
  digest reference does not replace the inspectable in-memory lineage catalog.
- Use opt-in `MarketContextConfig` for Daily stock/index joins. Require exact
  instrument sessions and an explicit cutoff for every observed stock/date;
  check the complete index prefix's availability and retrieval against cutoff.
- Use `Asia/Ho_Chi_Minh` to validate the decision's market date and UTC for
  derived clocks. Do not infer calendars or source timestamps from weekdays.
- Keep unavailable context statuses and `None` distinct from observed zero;
  never forward-fill, backfill or select another provider implicitly.
- Requested dataset/snapshot/lineage references stay unverified while the
  production gate is blocked; never describe them as executed source evidence.
- Each horizon requires its own schema, cutoff logic, model version and evaluation.

## Failure policy

Validation outcomes should be explicit, for example:
- `PASS`;
- `WARN`;
- `REJECTED`;
- `STALE`;
- `MISSING`;
- `SOURCE_UNAVAILABLE`;
- `PENDING`.

Use the project's existing vocabulary if one exists. Include machine-readable reason codes. Do not coerce rejected records into apparently valid values.

## Safe testing

Use generated synthetic market/news examples with known timestamps. Include edge cases:
- invalid OHLC relationship;
- duplicate candle;
- out-of-order timestamps;
- timezone-naive timestamp;
- future event time;
- stale snapshot;
- missing ticker/field;
- news available after prediction cutoff;
- duplicate/revised news;
- no-news vs provider-error distinction.

All test fixtures must be independent of `data/processed/`.

## Review checklist

- [ ] Source and provenance are retained.
- [ ] Schema and semantic checks are explicit.
- [ ] Timestamp fields are not conflated.
- [ ] Availability cutoff is enforced.
- [ ] Stale and missing are distinct.
- [ ] Raw data is not modified in place.
- [ ] Daily and Intraday are isolated.
- [ ] Tests cannot access Test Firewall.
