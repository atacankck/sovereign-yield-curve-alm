"""Unit tests verifying Nelson-Siegel-Svensson limits, bond analytics, KRD summation identity, and ALM immunization."""

from __future__ import annotations

import math
import numpy as np

from engine.alm import bank_alm_stress_and_immunization, evaluate_portfolio_shocks
from engine.bond_analytics import (
    BondSpec,
    bond_risk_metrics,
    key_rate_durations,
    price_from_ytm,
    price_from_zero_curve,
    solve_ytm,
    solve_z_spread,
)
from engine.yield_curve import SvenssonFit, fit_nelson_siegel, fit_svensson


def test_svensson_limiting_rates_and_exact_synthetic_recovery():
    true_curve = SvenssonFit("Svensson", beta0=4.6, beta1=-1.2, beta2=1.1, beta3=-0.7, tau1=1.4, tau2=6.0, rmse_bps=0.0, max_abs_err_bps=0.0)
    assert math.isclose(float(true_curve.spot_yield(1e-6)), 4.6 - 1.2, rel_tol=1e-4)
    assert math.isclose(float(true_curve.spot_yield(500.0)), 4.6, abs_tol=0.05)

    mats = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    obs = true_curve.spot_yield(mats)
    fitted = fit_svensson(mats, obs)
    assert fitted.rmse_bps < 2.0  # sub-2 bps RMSE recovery

    ns = fit_nelson_siegel(mats, obs)
    assert ns.rmse_bps < 10.0


def test_bond_price_ytm_roundtrip_and_finite_difference_duration_convexity_dv01():
    bond = BondSpec("B10", "10Y Benchmark", maturity_years=10.0, coupon_rate=0.045, freq=2, notional=1_000_000.0)
    ytm = 0.0485
    p = price_from_ytm(bond, ytm)
    assert math.isclose(solve_ytm(bond, p), ytm, abs_tol=1e-8)

    m = bond_risk_metrics(bond, ytm)
    dy = 1e-5
    p_up = price_from_ytm(bond, ytm + dy)
    p_dn = price_from_ytm(bond, ytm - dy)
    fd_mod_dur = -(p_up - p_dn) / (2.0 * p * dy)
    fd_conv = (p_up - 2.0 * p + p_dn) / (p * (dy**2))
    fd_dv01 = -(price_from_ytm(bond, ytm + 1e-4) - price_from_ytm(bond, ytm - 1e-4)) / 2.0

    assert math.isclose(m["modified_duration"], fd_mod_dur, rel_tol=1e-4)
    assert math.isclose(m["convexity"], fd_conv, rel_tol=1e-3)
    assert math.isclose(m["dv01_per_100"], fd_dv01, rel_tol=1e-3)


def test_krd_partition_of_unity_sums_to_effective_parallel_duration_and_z_spread_zero():
    curve = SvenssonFit("Svensson", beta0=4.5, beta1=-0.8, beta2=0.5, beta3=0.2, tau1=1.5, tau2=5.5, rmse_bps=0.0, max_abs_err_bps=0.0)
    bond = BondSpec("B10", "10Y Sovereign", maturity_years=10.0, coupon_rate=0.042, freq=2, notional=1_000_000.0)

    p0 = price_from_zero_curve(bond, curve.spot_yield)
    z = solve_z_spread(bond, p0, curve.spot_yield)
    assert abs(z) < 1e-9

    # Parallel continuous effective duration via ±1 bp global shift
    dy_pct = 0.01
    p_up = price_from_zero_curve(bond, lambda t: curve.spot_yield(t) + dy_pct)
    p_dn = price_from_zero_curve(bond, lambda t: curve.spot_yield(t) - dy_pct)
    eff_dur = -(p_up - p_dn) / (2.0 * p0 * 1e-4)

    krds = key_rate_durations(bond, curve.spot_yield)
    assert math.isclose(sum(krds.values()), eff_dur, rel_tol=1e-3)


def test_alm_duration_gap_immunization_turns_symmetric_shocks_convexity_positive():
    alm = bank_alm_stress_and_immunization(
        assets_total=100_000_000.0,
        liabilities_total=90_000_000.0,
        asset_duration=6.0,
        liability_duration=1.5,
        short_bond_dur=1.0,
        long_bond_dur=10.0,
        shock_bps_list=(-100, 100),
    )
    # Target D_A* = 0.90 * 1.5 = 1.35 -> achievable between 1.0 and 10.0
    assert math.isclose(alm["target_immunized_asset_duration"], 1.35, abs_tol=1e-6)
    assert math.isclose(alm["immunization_weights"]["achieved_asset_duration"], 1.35, abs_tol=1e-4)
    # Unhedged bank loses sharply on +100 bps shock; immunized bank gains tiny convexity cushion on BOTH +/-100 bps
    sc_dn, sc_up = alm["scenarios"]
    assert sc_up["unhedged_equity_pnl"] < -4_000_000.0
    assert sc_dn["immunized_equity_pnl"] > 0.0
    assert sc_up["immunized_equity_pnl"] > 0.0


def test_portfolio_shock_decomposition_matches_parallel_second_order_taylor():
    curve = SvenssonFit("Nelson-Siegel", beta0=4.0, beta1=-0.5, beta2=0.4, beta3=0.0, tau1=1.8, tau2=1.0, rmse_bps=0.0, max_abs_err_bps=0.0)
    bonds = [
        BondSpec("B2", "2Y", 2.0, 0.038, notional=1_000_000.0),
        BondSpec("B10", "10Y", 10.0, 0.042, notional=1_000_000.0),
    ]
    res = evaluate_portfolio_shocks(bonds, curve.spot_yield)
    par_up = next(s for s in res["shocks"] if s["id"] == "parallel_up_100")
    # For a pure parallel +100 bps shock, Duration + Convexity should capture >95% of exact P&L
    approx = par_up["duration_approx_pnl"] + par_up["convexity_pnl"]
    assert abs(par_up["exact_pnl"] - approx) / abs(par_up["exact_pnl"]) < 0.05
