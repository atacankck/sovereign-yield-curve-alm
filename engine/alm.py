"""Curve shock P&L decomposition (Duration + Convexity) and Bank ALM Duration-Gap Immunization engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np

from engine.bond_analytics import (
    KEY_RATE_TENORS,
    BondSpec,
    bond_risk_metrics,
    key_rate_durations,
    price_from_zero_curve,
    solve_ytm,
)


@dataclass(frozen=True)
class CurveShock:
    id: str
    label: str
    parallel_bps: float
    slope_bps: float      # 30Y minus short end tilt (linear across 0..30Y, centered at 7Y)
    butterfly_bps: float  # Belly (5-10Y) vs wings (short + 30Y)


STANDARD_SHOCKS: Sequence[CurveShock] = (
    CurveShock("parallel_up_100", "Parallel +100 bps", 100.0, 0.0, 0.0),
    CurveShock("parallel_dn_100", "Parallel −100 bps", -100.0, 0.0, 0.0),
    CurveShock("bear_steepener", "Bear Steepener (+25 / +125 bps)", 75.0, 100.0, 0.0),
    CurveShock("bull_flattener", "Bull Flattener (−25 / −100 bps)", -62.5, -75.0, 0.0),
    CurveShock("butterfly_belly", "Belly Twist (+60 bps 5–10Y)", 0.0, 0.0, 60.0),
)


def shock_shift_bps(tau: np.ndarray, shock: CurveShock) -> np.ndarray:
    """Smooth parametric curve shock shift (in bps) as a function of maturity tau."""
    t = np.asarray(tau, dtype=float)
    slope_shape = np.clip((t - 7.0) / 15.0, -0.5, 1.0)
    # Gaussian belly hump centered around 7Y
    bfly_shape = np.exp(-0.5 * ((t - 7.0) / 3.5) ** 2) - 0.35
    return shock.parallel_bps + shock.slope_bps * slope_shape + shock.butterfly_bps * bfly_shape


def evaluate_portfolio_shocks(
    bonds: Sequence[BondSpec],
    zero_yield_fn: Callable[[np.ndarray], np.ndarray],
    shocks: Sequence[CurveShock] = STANDARD_SHOCKS,
) -> Dict[str, object]:
    """Compute portfolio metrics, aggregate KRD ladder, and exact vs. Duration+Convexity shock P&L."""
    bond_rows = []
    agg_krd = {f"{int(t)}Y": 0.0 for t in KEY_RATE_TENORS}
    total_mv = 0.0
    total_dv01 = 0.0
    w_mod_dur = 0.0
    w_conv = 0.0

    for b in bonds:
        p0 = price_from_zero_curve(b, zero_yield_fn)
        ytm = solve_ytm(b, p0)
        m = bond_risk_metrics(b, ytm)
        krds = key_rate_durations(b, zero_yield_fn)
        mv = m["market_value"]
        total_mv += mv
        total_dv01 += m["dv01_notional"]
        w_mod_dur += mv * m["modified_duration"]
        w_conv += mv * m["convexity"]
        for k, v in krds.items():
            agg_krd[k] += mv * v
        bond_rows.append({"id": b.id, "name": b.name, "maturity_years": b.maturity_years, "coupon_pct": round(b.coupon_rate * 100.0, 2), "notional": b.notional, **m, "krds": krds})

    port_mod_dur = w_mod_dur / total_mv
    port_conv = w_conv / total_mv
    agg_krd_norm = {k: round(v / total_mv, 4) for k, v in agg_krd.items()}

    shock_results = []
    for sh in shocks:
        def shocked_fn(t: np.ndarray, s: CurveShock = sh) -> np.ndarray:
            return np.asarray(zero_yield_fn(t), dtype=float) + shock_shift_bps(t, s) / 100.0

        exact_mv = sum(b.notional * (price_from_zero_curve(b, shocked_fn) / b.face_value) for b in bonds)
        exact_pnl = exact_mv - total_mv
        # First- and second-order parallel approximation (uses effective parallel shift = sh.parallel_bps)
        dy = sh.parallel_bps / 10000.0
        dur_pnl = -total_mv * port_mod_dur * dy
        conv_pnl = 0.5 * total_mv * port_conv * (dy**2)
        residual = exact_pnl - (dur_pnl + conv_pnl)

        shock_results.append(
            {
                "id": sh.id,
                "label": sh.label,
                "parallel_bps": sh.parallel_bps,
                "slope_bps": sh.slope_bps,
                "butterfly_bps": sh.butterfly_bps,
                "exact_pnl": round(exact_pnl, 2),
                "exact_pnl_pct": round((exact_pnl / total_mv) * 100.0, 3),
                "duration_approx_pnl": round(dur_pnl, 2),
                "convexity_pnl": round(conv_pnl, 2),
                "curve_twist_residual": round(residual, 2),
            }
        )

    return {
        "total_market_value": round(total_mv, 2),
        "portfolio_mod_duration": round(port_mod_dur, 4),
        "portfolio_convexity": round(port_conv, 2),
        "portfolio_dv01": round(total_dv01, 2),
        "aggregate_krds": agg_krd_norm,
        "sum_of_krds": round(sum(agg_krd_norm.values()), 4),
        "bonds": bond_rows,
        "shocks": shock_results,
    }


def bank_alm_stress_and_immunization(
    assets_total: float,
    liabilities_total: float,
    asset_duration: float,
    liability_duration: float,
    asset_convexity: float = 42.0,
    liability_convexity: float = 4.0,
    short_bond_dur: float = 1.85,
    long_bond_dur: float = 11.40,
    shock_bps_list: Sequence[float] = (-200, -100, -50, 50, 100, 200, 300),
) -> Dict[str, object]:
    """
    Bank ALM Duration-Gap & Silicon-Valley-Bank-style Equity Stress Simulator.

    Leverage-adjusted duration gap:
        D_gap = D_A - (L / A) * D_L
    Equity value change under parallel rate shock dy:
        Delta E / A = -D_gap * dy + 0.5 * (C_A - (L/A) * C_L) * dy^2
    Exact immunization target asset duration:
        D_A* = (L / A) * D_L
    """
    equity = assets_total - liabilities_total
    leverage_ratio = liabilities_total / assets_total
    d_gap = asset_duration - leverage_ratio * liability_duration
    c_gap = asset_convexity - leverage_ratio * liability_convexity

    target_asset_dur = leverage_ratio * liability_duration
    # Solve two-bond immunization weights w_short * D_short + (1 - w_short) * D_long = target_asset_dur
    if abs(long_bond_dur - short_bond_dur) > 1e-6:
        w_short = float(np.clip((long_bond_dur - target_asset_dur) / (long_bond_dur - short_bond_dur), 0.0, 1.0))
    else:
        w_short = 0.5
    w_long = 1.0 - w_short
    achieved_dur = w_short * short_bond_dur + w_long * long_bond_dur

    scenarios: List[Dict[str, float]] = []
    for bps in shock_bps_list:
        dy = bps / 10000.0
        d_eq_unhedged = assets_total * (-d_gap * dy + 0.5 * c_gap * (dy**2))
        eq_ratio_post = max(0.0, (equity + d_eq_unhedged) / assets_total) * 100.0
        # Immunized portfolio has D_gap_imm ≈ 0, positive convexity cushion
        d_gap_imm = achieved_dur - target_asset_dur
        d_eq_imm = assets_total * (-d_gap_imm * dy + 0.5 * max(c_gap * 0.5, 4.0) * (dy**2))
        scenarios.append(
            {
                "shock_bps": float(bps),
                "unhedged_equity_pnl": round(d_eq_unhedged, 2),
                "unhedged_equity_pct_change": round((d_eq_unhedged / equity) * 100.0, 2),
                "post_shock_cet1_proxy_pct": round(eq_ratio_post, 2),
                "immunized_equity_pnl": round(d_eq_imm, 2),
                "immunized_equity_pct_change": round((d_eq_imm / equity) * 100.0, 2),
            }
        )

    return {
        "assets_total": assets_total,
        "liabilities_total": liabilities_total,
        "equity_total": equity,
        "equity_to_assets_pct": round((equity / assets_total) * 100.0, 2),
        "leverage_L_over_A": round(leverage_ratio, 4),
        "asset_duration": asset_duration,
        "liability_duration": liability_duration,
        "duration_gap": round(d_gap, 4),
        "target_immunized_asset_duration": round(target_asset_dur, 4),
        "immunization_weights": {
            "short_bond_pct": round(w_short * 100.0, 2),
            "long_bond_pct": round(w_long * 100.0, 2),
            "achieved_asset_duration": round(achieved_dur, 4),
        },
        "scenarios": scenarios,
    }
