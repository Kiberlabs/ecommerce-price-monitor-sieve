from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from .models import FilterVerdict, MarketValuation, PriceAlert, ProductSnapshot, SieveConfig, _normalize_utc
from .storage import SnapshotStore

_INF = math.inf
_NINF = -math.inf
_CENT = Decimal("0.01")
_BP4 = Decimal("0.0001")


def _round_decimal(value: Decimal, quantum: Decimal, err_msg: str) -> float:
    try:
        rounded = float(value.quantize(quantum, rounding=ROUND_HALF_UP))
    except (InvalidOperation, OverflowError):
        rounded = float(value)
    if not math.isfinite(rounded):
        raise ValueError(err_msg)
    return 0.0 if rounded == 0.0 else rounded


def _validate_finite_prices(prices: list[float]) -> list[float]:
    if not prices:
        return []
    positive: list[float] = []
    append = positive.append
    inf = _INF
    ninf = _NINF
    isfinite = math.isfinite
    for raw in prices:
        if type(raw) is float:
            if 0.0 < raw < inf:
                append(raw)
            elif ninf < raw <= 0.0:
                continue
            else:
                raise ValueError(f"Non-finite price value: {raw!r}")
        elif isinstance(raw, bool):
            raise ValueError(f"Boolean value is not valid for price: {raw!r}")
        else:
            val = float(raw)
            if not isfinite(val):
                raise ValueError(f"Non-finite price value: {raw!r}")
            if val > 0.0:
                append(val)
    return positive


def _percentile(sorted_vals: list[float], p: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    nm1 = n - 1
    idx = nm1 * p
    lo = int(idx)
    hi = lo + 1 if lo < nm1 else nm1
    v_lo = sorted_vals[lo]
    return v_lo + (sorted_vals[hi] - v_lo) * (idx - lo)


def _tukey_slice_bounds(clean: list[float], n: int) -> tuple[int, int]:
    if n < 4:
        return 0, n
    nm1 = n - 1
    idx1 = nm1 * 0.25
    lo1 = int(idx1)
    v_lo1 = clean[lo1]
    q1 = v_lo1 + (clean[lo1 + 1] - v_lo1) * (idx1 - lo1)

    idx3 = nm1 * 0.75
    lo3 = int(idx3)
    v_lo3 = clean[lo3]
    q3 = v_lo3 + (clean[lo3 + 1] - v_lo3) * (idx3 - lo3)

    iqr = q3 - q1
    if iqr <= 0.0:
        idx_m = nm1 * 0.50
        lo_m = int(idx_m)
        v_lom = clean[lo_m]
        med = v_lom + (clean[lo_m + 1] - v_lom) * (idx_m - lo_m)
        half_med = 0.5 * med
        start = bisect_left(clean, med - half_med)
        while start > 0 and abs(clean[start - 1] - med) <= half_med:
            start -= 1
        while start < n and abs(clean[start] - med) > half_med:
            start += 1
        end = bisect_right(clean, med + half_med, start, n)
        while end < n and abs(clean[end] - med) <= half_med:
            end += 1
        while end > start and abs(clean[end - 1] - med) > half_med:
            end -= 1
        return (start, end) if end > start else (0, n)

    fence = 1.5 * iqr
    start = bisect_left(clean, q1 - fence)
    end = bisect_right(clean, q3 + fence, start, n)
    return (start, end) if end > start else (0, n)


def trim_outliers_iqr(prices: list[float]) -> list[float]:
    """Remove extreme low/high noisy listings using Tukey's 1.5x interquartile range rule."""
    clean = _validate_finite_prices(prices)
    n = len(clean)
    if n <= 1:
        return clean
    clean.sort()
    if n < 4:
        return clean
    start, end = _tukey_slice_bounds(clean, n)
    return clean if (start == 0 and end == n) else clean[start:end]


def compute_market_valuation(
    comp_prices: list[float],
    *,
    min_liquidity_score: int = 20,
    anchor_cap_eur: float | None = None,
    anchor_cap_ratio: float = 0.78,
) -> MarketValuation:
    """Compute IQR-trimmed median, P40 fast-sell target, and 0-100 market liquidity score."""
    if isinstance(min_liquidity_score, bool):
        raise ValueError(f"Boolean value is not valid for min_liquidity_score: {min_liquidity_score!r}")
    if isinstance(anchor_cap_ratio, bool) or not math.isfinite(anchor_cap_ratio) or anchor_cap_ratio <= 0.0:
        raise ValueError(f"anchor_cap_ratio must be a finite positive number: {anchor_cap_ratio!r}")
    if anchor_cap_eur is not None and (isinstance(anchor_cap_eur, bool) or not math.isfinite(anchor_cap_eur)):
        raise ValueError(f"Non-finite anchor_cap_eur: {anchor_cap_eur!r}")

    clean = _validate_finite_prices(comp_prices)
    sample_count = len(clean)
    if sample_count == 0:
        return MarketValuation(
            sample_count=0,
            trimmed_count=0,
            liquidity_score=0,
            low_liquidity=True,
        )

    if sample_count > 1:
        clean.sort()

    start, end = _tukey_slice_bounds(clean, sample_count)
    trimmed_count = end - start

    if trimmed_count == 1:
        median = round(clean[start], 2)
        fast_p40 = median
        spread_ratio = 0.0
    else:
        mm1 = trimmed_count - 1
        idx = mm1 * 0.50
        lo = int(idx)
        v_lo = clean[start + lo]
        raw_median = v_lo + (clean[start + lo + 1] - v_lo) * (idx - lo)
        median = round(raw_median, 2)

        idx = mm1 * 0.40
        lo = int(idx)
        v_lo = clean[start + lo]
        fast_p40 = round(v_lo + (clean[start + lo + 1] - v_lo) * (idx - lo), 2)

        idx = mm1 * 0.25
        lo = int(idx)
        v_lo = clean[start + lo]
        q1 = v_lo + (clean[start + lo + 1] - v_lo) * (idx - lo)

        idx = mm1 * 0.75
        lo = int(idx)
        v_lo = clean[start + lo]
        q3 = v_lo + (clean[start + lo + 1] - v_lo) * (idx - lo)

        raw_spread = (q3 - q1) / raw_median if raw_median > 0.0 else 1.0
        spread_ratio = round(raw_spread, 4) if math.isfinite(raw_spread) else 1.0

    if anchor_cap_eur is not None and anchor_cap_eur > 0.0:
        fast_p40 = round(min(fast_p40, anchor_cap_eur * anchor_cap_ratio), 2)

    # Density rewards active comparable depth; dispersion stability requires >= 2 comparable listings
    density_pts = min(65.0, trimmed_count * 8.0)
    stability_pts = 0.0 if trimmed_count < 2 else max(0.0, 35.0 * (1.0 - min(1.0, spread_ratio)))
    liquidity = int(round(min(100.0, density_pts + stability_pts)))
    return MarketValuation(
        sample_count=sample_count,
        trimmed_count=trimmed_count,
        median_eur=median,
        fast_sell_p40_eur=fast_p40,
        spread_ratio=spread_ratio,
        liquidity_score=liquidity,
        low_liquidity=liquidity < min_liquidity_score,
    )


def _compute_net_economics_decimal(item: ProductSnapshot, cfg: SieveConfig) -> tuple[Decimal, Decimal]:
    vals = (
        item.supplier_price_eur,
        item.target_resale_eur,
        item.shipping_cost_eur,
        cfg.marketplace_fee_pct,
        cfg.return_reserve_pct,
    )
    if any(isinstance(v, bool) or not math.isfinite(v) for v in vals) or item.target_resale_eur <= 0:
        raise ValueError("Economic inputs must be finite non-boolean numbers with positive target_resale_eur.")
    fee_pct = Decimal(str(cfg.marketplace_fee_pct))
    reserve_pct = Decimal(str(cfg.return_reserve_pct))
    if fee_pct + reserve_pct >= Decimal("1"):
        raise ValueError("Combined marketplace_fee_pct and return_reserve_pct must be < 1.0.")
    supplier = Decimal(str(item.supplier_price_eur))
    resale = Decimal(str(item.target_resale_eur))
    shipping = Decimal(str(item.shipping_cost_eur))
    fees = resale * (fee_pct + reserve_pct)
    total_cost = supplier + shipping + fees
    net_profit = resale - total_cost
    net_margin = net_profit / resale
    if not all(math.isfinite(float(x)) for x in (fees, total_cost, net_profit, net_margin)):
        raise ValueError("Computed economic metrics overflowed to non-finite values.")
    return net_profit, net_margin


def compute_net_economics(item: ProductSnapshot, cfg: SieveConfig) -> tuple[float, float]:
    """Calculate net unit profit (EUR) and net margin ratio after all selling costs.

    Deducts supplier price, outbound shipping, marketplace commission, and return reserve
    from target_resale_eur. Returns (rounded_profit_eur, rounded_margin_ratio).
    """
    net_profit_d, net_margin_d = _compute_net_economics_decimal(item, cfg)
    err_msg = "Computed economic metrics overflowed to non-finite values."
    return _round_decimal(net_profit_d, _CENT, err_msg), _round_decimal(net_margin_d, _BP4, err_msg)


def detect_price_drop(
    item: ProductSnapshot,
    previous_price: float | None,
    min_drop_pct: float,
    previous_recorded_at: datetime | None = None,
) -> PriceAlert | None:
    """Compare current supplier price against the last stored observation.

    Returns a PriceAlert if the relative drop meets or exceeds min_drop_pct; otherwise None.
    """
    if (
        isinstance(item.supplier_price_eur, bool)
        or isinstance(min_drop_pct, bool)
        or not (math.isfinite(item.supplier_price_eur) and math.isfinite(min_drop_pct))
    ):
        raise ValueError("Price drop inputs must be finite non-boolean numbers.")
    if previous_price is not None and (isinstance(previous_price, bool) or not math.isfinite(previous_price)):
        raise ValueError("previous_price must be a finite non-boolean number.")
    if previous_recorded_at is not None and _normalize_utc(item.recorded_at) < _normalize_utc(previous_recorded_at):
        return None
    if previous_price is None or previous_price <= 0 or item.supplier_price_eur >= previous_price:
        return None
    prev_d = Decimal(str(previous_price))
    curr_d = Decimal(str(item.supplier_price_eur))
    min_d = Decimal(str(min_drop_pct))
    diff_d = prev_d - curr_d
    raw_drop_d = diff_d / prev_d
    err_msg = "Computed price drop overflowed to a non-finite value."
    if not math.isfinite(float(raw_drop_d)):
        raise ValueError(err_msg)
    # Cross-multiply so exact thresholds avoid division rounding drift.
    if diff_d < prev_d * min_d:
        return None
    drop_pct = _round_decimal(raw_drop_d, _BP4, err_msg)
    return PriceAlert(
        sku=item.sku,
        title=item.title,
        previous_price_eur=round(previous_price, 2),
        current_price_eur=round(item.supplier_price_eur, 2),
        drop_pct=drop_pct,
        recorded_at=item.recorded_at,
    )


def evaluate_product(
    item: ProductSnapshot,
    cfg: SieveConfig,
    previous_price: float | None = None,
    previous_recorded_at: datetime | None = None,
) -> FilterVerdict:
    """Run a single SKU through the deterministic 3-stage B2B sieve pipeline.

    Flow: (1) Operational hard gate (stock, EU dispatch, SLA, rating) ->
    (2) Net profit & margin floor check -> (3) Weighted 0-100 priority score
    combining margin, rating, delivery speed, and active price-drop bonus.
    """
    net_profit_d, net_margin_d = _compute_net_economics_decimal(item, cfg)
    err_msg = "Computed economic metrics overflowed to non-finite values."
    net_profit = _round_decimal(net_profit_d, _CENT, err_msg)
    net_margin = _round_decimal(net_margin_d, _BP4, err_msg)
    alert = detect_price_drop(
        item,
        previous_price,
        cfg.price_drop_alert_pct,
        previous_recorded_at=previous_recorded_at,
    )
    reasons: list[str] = []

    # Stage 1: Hard operational gate
    if not item.in_stock:
        reasons.append("out_of_stock")
    if cfg.require_eu_dispatch and not item.ships_from_eu:
        reasons.append("non_eu_dispatch")
    if item.delivery_days > cfg.max_delivery_days:
        reasons.append(f"delivery_days>{cfg.max_delivery_days}")
    if item.rating < cfg.min_rating:
        reasons.append(f"rating<{cfg.min_rating}")

    if reasons:
        return FilterVerdict(
            sku=item.sku,
            title=item.title,
            approved=False,
            stage_reached="hard_gate",
            reasons=reasons,
            net_profit_eur=net_profit,
            net_margin_pct=net_margin,
            score=0.0,
            price_alert=alert,
        )

    # Stage 2: Unit economics & margin floor (compare unrounded Decimals)
    if net_profit_d < Decimal(str(cfg.min_net_profit_eur)):
        reasons.append(f"net_profit<{cfg.min_net_profit_eur:.2f}")
    if net_margin_d < Decimal(str(cfg.min_net_margin_pct)):
        reasons.append(f"net_margin<{cfg.min_net_margin_pct:.2%}")

    if reasons:
        return FilterVerdict(
            sku=item.sku,
            title=item.title,
            approved=False,
            stage_reached="margin_sieve",
            reasons=reasons,
            net_profit_eur=net_profit,
            net_margin_pct=net_margin,
            score=round(max(0.0, net_margin * 100), 1),
            price_alert=alert,
        )

    # Stage 3: Priority ranking score (0-100) for survivors
    margin_component = min(55.0, net_margin * 140.0)
    rating_component = (item.rating / 5.0) * 25.0
    speed_component = max(0.0, (cfg.max_delivery_days - item.delivery_days + 1) * 4.0)
    drop_bonus = 10.0 if alert is not None else 0.0
    score = round(min(100.0, margin_component + rating_component + speed_component + drop_bonus), 1)

    return FilterVerdict(
        sku=item.sku,
        title=item.title,
        approved=True,
        stage_reached="approved",
        reasons=["passed_all_gates"],
        net_profit_eur=net_profit,
        net_margin_pct=net_margin,
        score=score,
        price_alert=alert,
    )


def run_sieve_batch(
    snapshots: list[ProductSnapshot],
    store: SnapshotStore,
    cfg: SieveConfig | None = None,
) -> list[FilterVerdict]:
    """Evaluate a catalog batch end-to-end against SQLite history and persist each snapshot.

    Looks up prior SKU price before writing the new observation, collects all verdicts,
    and returns them sorted by (approved, score, net_profit_eur) descending.
    """
    active_cfg = cfg or SieveConfig()
    verdicts: list[FilterVerdict] = []
    with store.transaction():
        for item in sorted(snapshots, key=lambda s: _normalize_utc(s.recorded_at)):
            latest = store.get_latest_snapshot(item.sku)
            prev_price, prev_ts = latest if latest is not None else (None, None)
            verdict = evaluate_product(
                item,
                active_cfg,
                previous_price=prev_price,
                previous_recorded_at=prev_ts,
            )
            store.save_observation(item, verdict.price_alert)
            verdicts.append(verdict)
    verdicts.sort(key=lambda v: (v.approved, v.score, v.net_profit_eur), reverse=True)
    return verdicts
