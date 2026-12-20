"""Fetch live ECB Euro-Area AAA & US Treasury sovereign yield curves, fit Nelson-Siegel-Svensson, and run ALM/KRD analytics."""

from __future__ import annotations

import csv
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.alm import bank_alm_stress_and_immunization, evaluate_portfolio_shocks
from engine.bond_analytics import BondSpec
from engine.yield_curve import fit_nelson_siegel, fit_svensson

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}

ECB_TENOR_MAP = {
    "SR_3M": 0.25,
    "SR_6M": 0.50,
    "SR_1Y": 1.0,
    "SR_2Y": 2.0,
    "SR_3Y": 3.0,
    "SR_5Y": 5.0,
    "SR_7Y": 7.0,
    "SR_10Y": 10.0,
    "SR_15Y": 15.0,
    "SR_20Y": 20.0,
    "SR_30Y": 30.0,
}

UST_COL_MAP = {
    "1 Mo": 1.0 / 12.0,
    "2 Mo": 2.0 / 12.0,
    "3 Mo": 0.25,
    "6 Mo": 0.50,
    "1 Yr": 1.0,
    "2 Yr": 2.0,
    "3 Yr": 3.0,
    "5 Yr": 5.0,
    "7 Yr": 7.0,
    "10 Yr": 10.0,
    "20 Yr": 20.0,
    "30 Yr": 30.0,
}


def fetch_ecb_aaa_yield_curve(start_period: str = "2020-01-01") -> pd.DataFrame:
    """Fetch Euro-Area AAA central-government zero-coupon yields from ECB SDMX REST API."""
    mats = "+".join(ECB_TENOR_MAP.keys())
    url = (
        f"https://data-api.ecb.europa.eu/service/data/YC/"
        f"B.U2.EUR.4F.G_N_A.SV_C_YM.{mats}?startPeriod={start_period}&format=csvdata"
    )
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    reader = csv.DictReader(io.StringIO(r.text))
    records = []
    for row in reader:
        dt_str = row.get("TIME_PERIOD")
        dtype = row.get("DATA_TYPE_FM")
        val_str = row.get("OBS_VALUE")
        if dt_str and dtype in ECB_TENOR_MAP and val_str:
            try:
                records.append((dt_str, ECB_TENOR_MAP[dtype], float(val_str)))
            except ValueError:
                pass
    df = pd.DataFrame(records, columns=["date", "tenor", "yield_pct"])
    df["date"] = pd.to_datetime(df["date"])
    piv = df.pivot_table(index="date", columns="tenor", values="yield_pct", aggfunc="last").sort_index()
    return piv.dropna(how="all")


def fetch_us_treasury_curves(years: Tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026)) -> pd.DataFrame:
    """Fetch official U.S. Department of the Treasury daily par yield curve CSVs."""
    frames: List[pd.DataFrame] = []
    for yr in years:
        url = (
            f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{yr}/all?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={yr}&page&_format=csv"
        )
        r = requests.get(url, headers=HEADERS, timeout=25)
        if r.status_code != 200 or not r.text.strip():
            continue
        raw = pd.read_csv(io.StringIO(r.text))
        if "Date" not in raw.columns:
            continue
        raw["date"] = pd.to_datetime(raw["Date"], format="mixed")
        keep = {"date": raw["date"]}
        for col, tenor in UST_COL_MAP.items():
            if col in raw.columns:
                keep[tenor] = pd.to_numeric(raw[col], errors="coerce")
        sub = pd.DataFrame(keep).set_index("date")
        frames.append(sub)
    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="last")]
    return full.dropna(how="all")


def extract_snapshot(df: pd.DataFrame, target_date: str | None = None) -> Tuple[str, List[float], List[float]]:
    """Extract clean (date_str, tenors, yields) at latest date or nearest trading day <= target_date."""
    if target_date is None:
        row = df.dropna(thresh=8).iloc[-1]
    else:
        sub = df.loc[:target_date].dropna(thresh=8)
        row = sub.iloc[-1] if len(sub) > 0 else df.dropna(thresh=8).iloc[0]
    clean = row.dropna()
    tenors = [float(t) for t in clean.index]
    yields = [round(float(v), 4) for v in clean.values]
    return row.name.strftime("%Y-%m-%d"), tenors, yields


def main() -> None:
    print("1/4 Fetching live ECB Euro-Area AAA sovereign yield curves (2020–2026)...")
    ecb_df = fetch_ecb_aaa_yield_curve("2020-01-01")
    print(f"    -> {len(ecb_df)} ECB trading dates ({ecb_df.index[0].date()} to {ecb_df.index[-1].date()})")

    print("2/4 Fetching official U.S. Treasury daily par yield curves (2020–2026)...")
    ust_df = fetch_us_treasury_curves()
    print(f"    -> {len(ust_df)} US Treasury trading dates ({ust_df.index[0].date()} to {ust_df.index[-1].date()})")

    print("3/4 Fitting Nelson-Siegel & Svensson models and running Bond KRD + Bank ALM analytics...")
    ust_date, ust_t, ust_y = extract_snapshot(ust_df)
    ecb_date, ecb_t, ecb_y = extract_snapshot(ecb_df)

    ust_ns = fit_nelson_siegel(np.array(ust_t), np.array(ust_y))
    ust_sv = fit_svensson(np.array(ust_t), np.array(ust_y))
    ecb_ns = fit_nelson_siegel(np.array(ecb_t), np.array(ecb_y))
    ecb_sv = fit_svensson(np.array(ecb_t), np.array(ecb_y))

    # Smooth evaluation grid for spot, instantaneous forward, and US-EUR spread curves
    grid_tau = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0]
    g_arr = np.array(grid_tau)
    ust_spot_grid = [round(float(v), 4) for v in ust_sv.spot_yield(g_arr)]
    ust_fwd_grid = [round(float(v), 4) for v in ust_sv.forward_rate(g_arr)]
    ecb_spot_grid = [round(float(v), 4) for v in ecb_sv.spot_yield(g_arr)]
    ecb_fwd_grid = [round(float(v), 4) for v in ecb_sv.forward_rate(g_arr)]
    spread_us_eur_bps = [round((u - e) * 100.0, 1) for u, e in zip(ust_spot_grid, ecb_spot_grid)]

    # Historical snapshots (Zero-rate 2020, Tightening 2022, Peak Inversion 2023/2024, Latest 2026)
    hist_targets = [
        ("2020 Zero-Rate Era", "2020-08-04"),
        ("2022 Rate-Hike Shock", "2022-10-24"),
        ("2023 Peak Inversion", "2023-07-03"),
        ("Latest Curve", None),
    ]
    ust_snapshots = []
    ecb_snapshots = []
    for label, dt_target in hist_targets:
        d_u, tu, yu = extract_snapshot(ust_df, dt_target)
        d_e, te, ye = extract_snapshot(ecb_df, dt_target)
        ust_snapshots.append({"label": label, "date": d_u, "tenors": tu, "yields": yu})
        ecb_snapshots.append({"label": label, "date": d_e, "tenors": te, "yields": ye})

    # Weekly 2s10s and 3m10y inversion history (2020-2026)
    ust_wk = ust_df.resample("W-FRI").last().dropna(subset=[0.25, 2.0, 10.0])
    ecb_wk = ecb_df.resample("W-FRI").last().dropna(subset=[2.0, 10.0]).reindex(ust_wk.index, method="pad")
    spread_history = {
        "dates": [d.strftime("%Y-%m-%d") for d in ust_wk.index],
        "ust_2s10s_bps": [round(float((ust_wk.loc[d, 10.0] - ust_wk.loc[d, 2.0]) * 100.0), 1) for d in ust_wk.index],
        "ust_3m10y_bps": [round(float((ust_wk.loc[d, 10.0] - ust_wk.loc[d, 0.25]) * 100.0), 1) for d in ust_wk.index],
        "ecb_2s10s_bps": [round(float((ecb_wk.loc[d, 10.0] - ecb_wk.loc[d, 2.0]) * 100.0), 1) for d in ust_wk.index],
        "ust_10y_pct": [round(float(ust_wk.loc[d, 10.0]), 3) for d in ust_wk.index],
        "ecb_10y_pct": [round(float(ecb_wk.loc[d, 10.0]), 3) for d in ust_wk.index],
    }

    # Sample Institutional Sovereign Bond Portfolio (US Treasury & Euro AAA)
    us_bonds = [
        BondSpec("UST_2Y", "US Treasury 2Y Note", 2.0, 0.0425, notional=2_000_000.0),
        BondSpec("UST_5Y", "US Treasury 5Y Note", 5.0, 0.0425, notional=2_500_000.0),
        BondSpec("UST_10Y", "US Treasury 10Y Note", 10.0, 0.0450, notional=3_000_000.0),
        BondSpec("UST_20Y", "US Treasury 20Y Bond", 20.0, 0.0475, notional=1_500_000.0),
        BondSpec("UST_30Y", "US Treasury 30Y Bond", 30.0, 0.0475, notional=1_000_000.0),
    ]
    eur_bonds = [
        BondSpec("BUND_2Y", "Euro AAA / Bund 2Y", 2.0, 0.0250, freq=1, notional=2_000_000.0),
        BondSpec("BUND_5Y", "Euro AAA / Bund 5Y", 5.0, 0.0260, freq=1, notional=2_500_000.0),
        BondSpec("BUND_10Y", "Euro AAA / Bund 10Y", 10.0, 0.0280, freq=1, notional=3_000_000.0),
        BondSpec("BUND_20Y", "Euro AAA / Bund 20Y", 20.0, 0.0300, freq=1, notional=1_500_000.0),
        BondSpec("BUND_30Y", "Euro AAA / Bund 30Y", 30.0, 0.0300, freq=1, notional=1_000_000.0),
    ]

    us_port = evaluate_portfolio_shocks(us_bonds, ust_sv.spot_yield)
    eur_port = evaluate_portfolio_shocks(eur_bonds, ecb_sv.spot_yield)

    # Bank ALM Duration-Gap baseline (Regional Bank with long HTM bond book & short deposits)
    alm_baseline = bank_alm_stress_and_immunization(
        assets_total=100_000_000.0,
        liabilities_total=91_000_000.0,
        asset_duration=5.8,
        liability_duration=1.2,
        asset_convexity=48.0,
        liability_convexity=3.5,
        short_bond_dur=0.50,
        long_bond_dur=8.10,
    )

    # Export CSVs
    exports_dir = ROOT / "data" / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    ust_df.round(4).to_csv(exports_dir / "us_treasury_daily_curves.csv")
    ecb_df.round(4).to_csv(exports_dir / "ecb_aaa_daily_curves.csv")
    pd.DataFrame(us_port["bonds"]).to_csv(exports_dir / "us_bond_portfolio_analytics.csv", index=False)

    payload = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latest_kpis": {
            "ust_date": ust_date,
            "ecb_date": ecb_date,
            "ust_2y": round(float(ust_df.loc[ust_date, 2.0]), 3),
            "ust_10y": round(float(ust_df.loc[ust_date, 10.0]), 3),
            "ust_30y": round(float(ust_df.loc[ust_date, 30.0]), 3),
            "ust_2s10s_bps": round(float((ust_df.loc[ust_date, 10.0] - ust_df.loc[ust_date, 2.0]) * 100.0), 1),
            "ecb_2y": round(float(ecb_df.loc[ecb_date, 2.0]), 3),
            "ecb_10y": round(float(ecb_df.loc[ecb_date, 10.0]), 3),
            "ecb_30y": round(float(ecb_df.loc[ecb_date, 30.0]), 3),
            "ecb_2s10s_bps": round(float((ecb_df.loc[ecb_date, 10.0] - ecb_df.loc[ecb_date, 2.0]) * 100.0), 1),
            "us_eur_10y_spread_bps": round(float((ust_df.loc[ust_date, 10.0] - ecb_df.loc[ecb_date, 10.0]) * 100.0), 1),
        },
        "fits": {
            "us_nelson_siegel": ust_ns.to_dict(),
            "us_svensson": ust_sv.to_dict(),
            "ecb_nelson_siegel": ecb_ns.to_dict(),
            "ecb_svensson": ecb_sv.to_dict(),
        },
        "fitted_grid": {
            "maturities": grid_tau,
            "ust_spot_pct": ust_spot_grid,
            "ust_forward_pct": ust_fwd_grid,
            "ecb_spot_pct": ecb_spot_grid,
            "ecb_forward_pct": ecb_fwd_grid,
            "us_eur_spread_bps": spread_us_eur_bps,
        },
        "observed_latest": {
            "us": {"date": ust_date, "tenors": ust_t, "yields": ust_y},
            "ecb": {"date": ecb_date, "tenors": ecb_t, "yields": ecb_y},
        },
        "historical_snapshots": {
            "us": ust_snapshots,
            "ecb": ecb_snapshots,
        },
        "spread_history": spread_history,
        "portfolios": {
            "us": us_port,
            "eur": eur_port,
        },
        "alm_baseline": alm_baseline,
    }

    out_path = ROOT / "docs" / "data" / "yield_curve_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"4/4 Saved {out_path} ({out_path.stat().st_size:,} bytes) + CSV exports!")
    print("\n=== LIVE SOVEREIGN CURVE & ALM SUMMARY ===")
    k = payload["latest_kpis"]
    print(f"  US Treasury ({k['ust_date']}): 2Y={k['ust_2y']}% | 10Y={k['ust_10y']}% | 30Y={k['ust_30y']}% | 2s10s={k['ust_2s10s_bps']:+.1f} bps | Svensson RMSE={ust_sv.rmse_bps:.2f} bps")
    print(f"  Euro AAA    ({k['ecb_date']}): 2Y={k['ecb_2y']}% | 10Y={k['ecb_10y']}% | 30Y={k['ecb_30y']}% | 2s10s={k['ecb_2s10s_bps']:+.1f} bps | Svensson RMSE={ecb_sv.rmse_bps:.2f} bps")
    print(f"  US–Euro 10Y Spread: {k['us_eur_10y_spread_bps']:+.1f} bps")
    print(f"  US Portfolio ($10M par): MV=${us_port['total_market_value']:,.0f} | ModDur={us_port['portfolio_mod_duration']:.3f} | Sum(KRD)={us_port['sum_of_krds']:.3f} | DV01=${us_port['portfolio_dv01']:,.0f}")
    print(f"  Bank ALM (D_A=5.8, D_L=1.2, 9% Eq): D_gap={alm_baseline['duration_gap']:.2f}y | +200bps Equity Impact={alm_baseline['scenarios'][5]['unhedged_equity_pct_change']:+.1f}% vs Immunized={alm_baseline['scenarios'][5]['immunized_equity_pct_change']:+.1f}%")


if __name__ == "__main__":
    main()
