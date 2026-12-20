"""Fixed-income bond pricing, YTM, Macaulay/Modified Duration, Convexity, DV01, Z-Spread, and Key-Rate Durations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

KEY_RATE_TENORS: Tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 20.0, 30.0)


@dataclass(frozen=True)
class BondSpec:
    id: str
    name: str
    maturity_years: float
    coupon_rate: float      # annual decimal, e.g. 0.0425 for 4.25%
    face_value: float = 100.0
    freq: int = 2           # coupon payments per year (2 = semi-annual, 1 = annual)
    notional: float = 1_000_000.0


def cashflows(bond: BondSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Return cashflow times (years) and cashflow amounts per face_value."""
    n_periods = max(1, int(round(bond.maturity_years * bond.freq)))
    times = np.arange(1, n_periods + 1, dtype=float) / bond.freq
    cfs = np.full(n_periods, bond.face_value * bond.coupon_rate / bond.freq, dtype=float)
    cfs[-1] += bond.face_value
    return times, cfs


def price_from_ytm(bond: BondSpec, ytm: float) -> float:
    """Clean/dirty price per face_value using discrete compounding at frequency bond.freq."""
    times, cfs = cashflows(bond)
    periods = times * bond.freq
    disc = (1.0 + ytm / bond.freq) ** (-periods)
    return float(np.sum(cfs * disc))


def solve_ytm(bond: BondSpec, target_price: float) -> float:
    """Solve yield-to-maturity (annualized decimal) via Brent root-finding."""
    return float(brentq(lambda y: price_from_ytm(bond, y) - target_price, -0.15, 1.50, xtol=1e-10))


def price_from_zero_curve(
    bond: BondSpec,
    zero_yield_fn: Callable[[np.ndarray], np.ndarray],
    z_spread: float = 0.0,
) -> float:
    """
    Price bond by discounting each cashflow at continuously compounded zero curve y(t) + z_spread.
    zero_yield_fn returns yield in PERCENT (e.g., 4.25 for 4.25%).
    """
    times, cfs = cashflows(bond)
    y_dec = np.asarray(zero_yield_fn(times), dtype=float) / 100.0 + z_spread
    disc = np.exp(-y_dec * times)
    return float(np.sum(cfs * disc))


def solve_z_spread(
    bond: BondSpec,
    market_price: float,
    zero_yield_fn: Callable[[np.ndarray], np.ndarray],
) -> float:
    """Solve constant continuous Z-spread (decimal) equating curve-discounted price to market_price."""
    return float(
        brentq(
            lambda z: price_from_zero_curve(bond, zero_yield_fn, z_spread=z) - market_price,
            -0.25,
            0.50,
            xtol=1e-10,
        )
    )


def bond_risk_metrics(bond: BondSpec, ytm: float) -> Dict[str, float]:
    """Exact analytical Macaulay Duration, Modified Duration, Convexity, and DV01 per 100 face & notional."""
    times, cfs = cashflows(bond)
    periods = times * bond.freq
    step = 1.0 + ytm / bond.freq
    pv = cfs * (step ** (-periods))
    price = float(np.sum(pv))

    mac_dur = float(np.sum(times * pv) / price)
    mod_dur = mac_dur / step
    convexity = float(np.sum(pv * times * (times + 1.0 / bond.freq)) / (price * (step**2)))
    # DV01 = dollar price change for a 1 bp (0.0001) yield move
    dv01_per_100 = price * mod_dur * 1e-4
    market_value = bond.notional * (price / bond.face_value)
    dv01_notional = market_value * mod_dur * 1e-4

    return {
        "price_per_100": round(price, 4),
        "ytm_pct": round(ytm * 100.0, 4),
        "macaulay_duration": round(mac_dur, 4),
        "modified_duration": round(mod_dur, 4),
        "convexity": round(convexity, 2),
        "dv01_per_100": round(dv01_per_100, 5),
        "market_value": round(market_value, 2),
        "dv01_notional": round(dv01_notional, 2),
    }


def _tent_weight(t: np.ndarray, tenors: Sequence[float], idx: int) -> np.ndarray:
    """Piecewise-linear localized tent bump centered at tenors[idx] forming a partition of unity."""
    k = len(tenors)
    w = np.zeros_like(t, dtype=float)
    tk = tenors[idx]
    if idx == 0:
        t_next = tenors[1]
        w = np.where(t <= tk, 1.0, np.where(t < t_next, (t_next - t) / (t_next - tk), 0.0))
    elif idx == k - 1:
        t_prev = tenors[k - 2]
        w = np.where(t >= tk, 1.0, np.where(t > t_prev, (t - t_prev) / (tk - t_prev), 0.0))
    else:
        t_prev, t_next = tenors[idx - 1], tenors[idx + 1]
        left = np.where((t > t_prev) & (t <= tk), (t - t_prev) / (tk - t_prev), 0.0)
        right = np.where((t > tk) & (t < t_next), (t_next - t) / (t_next - tk), 0.0)
        w = left + right
    return w


def key_rate_durations(
    bond: BondSpec,
    zero_yield_fn: Callable[[np.ndarray], np.ndarray],
    tenors: Sequence[float] = KEY_RATE_TENORS,
    bump_bps: float = 1.0,
) -> Dict[str, float]:
    """
    Compute Key-Rate Durations (KRDs) using partition-of-unity tent shocks across tenors.
    Because the tent basis sums identically to 1.0 everywhere, sum(KRDs) equals effective
    continuous parallel duration to high precision.
    """
    p0 = price_from_zero_curve(bond, zero_yield_fn)
    dy_pct = bump_bps / 100.0  # percent units
    dy_dec = bump_bps / 10000.0
    krds: Dict[str, float] = {}
    for i, tenor in enumerate(tenors):
        def bumped_up(t: np.ndarray, idx: int = i) -> np.ndarray:
            return np.asarray(zero_yield_fn(t), dtype=float) + dy_pct * _tent_weight(np.asarray(t, dtype=float), tenors, idx)

        def bumped_dn(t: np.ndarray, idx: int = i) -> np.ndarray:
            return np.asarray(zero_yield_fn(t), dtype=float) - dy_pct * _tent_weight(np.asarray(t, dtype=float), tenors, idx)

        p_up = price_from_zero_curve(bond, bumped_up)
        p_dn = price_from_zero_curve(bond, bumped_dn)
        krd = -(p_up - p_dn) / (2.0 * p0 * dy_dec)
        krds[f"{int(tenor)}Y"] = round(float(krd), 4)
    return krds
