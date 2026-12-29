# KiberLabs — E-Commerce Price Intelligence & Margin Sieve

[![CI](https://github.com/Kiberlabs/ecommerce-price-monitor-sieve/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiberlabs/ecommerce-price-monitor-sieve/actions/workflows/ci.yml)
[![Run on Apify Store](https://img.shields.io/badge/Run%20on-Apify%20Store-00C27A)](https://apify.com/amagalhaes/ecommerce-price-tukey-margin-sieve)
[![MCP Server](https://img.shields.io/badge/MCP-Deterministic%20Gates-1F6FEB)](https://github.com/Kiberlabs/mcp-deterministic-gates)

> **Cloud Pay-Per-Event API & MCP:** Run this gate directly on [Apify Store (`amagalhaes/ecommerce-price-tukey-margin-sieve`)](https://apify.com/amagalhaes/ecommerce-price-tukey-margin-sieve) or connect it to Claude Desktop / Cursor via [`Kiberlabs/mcp-deterministic-gates`](https://github.com/Kiberlabs/mcp-deterministic-gates).

![KiberLabs Price Intelligence & Margin Sieve](assets/cover_01_price_sieve.jpg)

A deterministic, **zero-token Python price monitoring and unit-economics filtering engine** built for B2B e-commerce teams, wholesale distributors, and marketplace operators.

Instead of burning LLM tokens on noisy supplier feeds, `sieve-monitor` enforces strict operational gates, net-margin thresholds (after marketplace fees, shipping, and return reserves), offline SSRF ingestion hygiene, and historical price-drop detection backed by **SQLite (`WAL`)** storage.


> **Public Evaluation Sandbox & Scope Note:** This repository contains the open reference core and deterministic `pytest` harness operating on synthetic fixtures (`data/sample_*`) under the [MIT License](LICENSE). Production connectors (live anti-bot scrapers, WhatsApp/Telegram cloud webhooks, ERP/SAP & VIES adapters, and multi-tenant deployment manifests) are maintained in **KiberLabs Private Enterprise Repositories** and delivered under client SOW.
---

## Architecture

```mermaid
flowchart LR
    Feed["Supplier JSON / Feed"] --> Guard["Pydantic + SSRF Guard"]
    Guard --> Gate1["Stage 1: Operational Hard Gate\n(Stock · EU Dispatch · SLA · Rating)"]
    Gate1 --> Gate2["Stage 2: Net Margin Sieve\n(Fees · Shipping · Return Reserve)"]
    Gate2 --> Drop["Stage 3: Price-Drop Detector\n& Priority Scoring (0–100)"]
    Drop <--> DB[("SQLite WAL\nSnapshot & Alert Store")]
    Drop --> Out["JSON API Payload / Ranked CSV"]
```

## Key Engineering Highlights

- **Zero-Token Deterministic Speed (In-Memory vs Persisted):** Pure in-memory SKU evaluation (`evaluate_product()`, `trim_outliers_iqr()`, `compute_market_valuation()`) runs locally with zero external LLM API cost or latency. End-to-end persisted throughput is bounded by SQLite write transactions (`run_sieve_batch()` batches a feed inside one `BEGIN IMMEDIATE` transaction, whereas direct `save_observation()` calls commit per SKU).
- **True Net-Margin Math (`Decimal`):** Stage 2 unit economics deduct supplier cost, outbound shipping, marketplace commission (`12%` default), and return/refund reserve (`4%` default) using exact `Decimal` arithmetic (`ROUND_HALF_UP`) before approving any SKU. (Comparable market valuation/percentiles use binary float `round()`.)
- **SQLite WAL Persistence & Nested Savepoints:** `SnapshotStore` configures `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `busy_timeout=5000` (bounded by a single `5.0s` monotonic retry deadline) with `BEGIN IMMEDIATE` transactions and SQLite `SAVEPOINT` nesting for safe partial rollback. WAL enables concurrent readers across separate OS processes; in-process operations targeting the same DB path serialize through a weakref-evicting per-path re-entrant lock over the store's connection.
- **Offline SSRF Ingestion Hygiene:** `ProductSnapshot.supplier_url` (`validate_public_http_url()`) enforces **offline, syntactic** URL validation at ingestion time—rejecting non-HTTP(S) schemes, credentials, control characters, obfuscated IPv4 literals (octal, hex, integer, shorthand, and malformed leading-zero numeric labels), loopback/private/CGNAT/transition IPv4 & IPv6 ranges (`127.0.0.0/8`, `169.254.169.254`, `100.64.0.0/10`, RFC1918, `64:ff9b::/96`), and `.internal`/`.local` suffixes. Because ingestion validation does **not** perform DNS resolution, any live HTTP fetcher must enforce connect-time DNS resolution, IP pinning, and redirect re-validation independently.
- **IQR Outlier Trimming & Liquidity Scoring (`0–100`):** `trim_outliers_iqr()` and `compute_market_valuation()` strip noisy lowball/inflated listings using Tukey's `1.5x IQR` rule—with an automatic **`±50%` median band fallback when `IQR <= 0`** so flat-price clusters still trim extreme outliers instead of collapsing the fence—and compute `P40` competitive fast-sell targets (with optional positive `anchor_cap_ratio` capping). Dispersion stability requires at least two comparable listings: **`n < 2` (`trimmed_count < 2`) receives `0` stability points** (`liquidity_score = 8`, `low_liquidity = True` under default `min_liquidity_score = 20`) so single-listing markets fail closed on the liquidity gate.

---

## Quickstart

```bash
# 1. Run the automated test suite
python -m pytest -v

# 2. Evaluate the sample B2B supplier catalog and export ranked CSV (add --json for JSON stdout)
PYTHONPATH=src python -m sieve_monitor run \
  --input data/sample_catalog.json \
  --db data/monitor.db \
  --csv-out data/output_ranked.csv
```

### Sample Output

```text
[KiberLabs Sieve] Processed=7 | Approved=3 | Blocked=1 | Alerts=0
  + KB-DOCK-TB4  score= 73.9  profit= 44.16 EUR (27.8%) — Thunderbolt 4 Dual-4K Aluminum Docking Station
  + KB-MON-27QHD score= 70.5  profit= 48.46 EUR (22.1%) — 27-inch QHD Ergonomic IPS Office Monitor
  + KB-SCAN-PRO  score= 58.2  profit= 50.16 EUR (20.1%) — High-Speed Duplex Document Scanner Wi-Fi
```

---

## Project Layout

```text
ecommerce-price-monitor-sieve/
├── data/
│   └── sample_catalog.json       # Synthetic B2B catalog (valid, low-margin, OOS & SSRF cases)
├── src/sieve_monitor/
│   ├── models.py                 # Pydantic schemas & SSRF URL validator
│   ├── storage.py                # Concurrent SQLite WAL snapshot & alert store
│   ├── filter_engine.py          # 3-stage deterministic sieve & price-drop detector
│   └── cli.py                    # CLI runner (JSON stdout + CSV export)
└── tests/
    └── test_sieve_monitor.py     # Unit, security (SSRF), SQLite WAL & CLI integration tests
```

---

## License

[MIT](LICENSE) — Built by **KiberLabs Engineering** (*AI & Python Automation Studio*).
