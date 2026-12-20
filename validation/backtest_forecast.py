"""
Rolling-origin backtest of the Global Solar Yield Predictor forecasting pipeline:
  1. Empirical P10/P90 (80% interval) coverage at daily, monthly, and annual horizons
     using Prophet + AR(1) / Empirical Bayes multi-horizon uncertainty bounds.
  2. Forecast accuracy comparison of Prophet against a plain Day-of-Year (DOY)
     climatological mean baseline (daily MAE/RMSE and annual MAPE).

Uses the same five climates and 1.0 kWp crystalline-silicon array as
validation/compare_pvgis.py, evaluating 6 expanding-window 1-year holdouts per
site (30 site-years total, ~5 to ~10 years of training history per fold).

Usage:
    python validation/backtest_forecast.py
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_loader import fetch_nasa_data  # noqa: E402
from forecaster import forecast_solar_weather  # noqa: E402
from physics import (  # noqa: E402
    aggregate_monthly_forecast,
    calibrate_persistence_metrics,
    compute_calibrated_annual_yield,
    compute_forecasted_yield,
    compute_solar_metrics,
)

SITES: list[dict[str, Any]] = [
    {"name": "Singapore", "climate": "Equatorial / humid", "lat": 1.3521, "lon": 103.8198},
    {"name": "Phoenix, US", "climate": "Hot desert", "lat": 33.4484, "lon": -112.0740},
    {"name": "Sydney, AU", "climate": "Temperate sunny (S)", "lat": -33.8688, "lon": 151.2093},
    {"name": "London, UK", "climate": "Maritime cloudy", "lat": 51.5074, "lon": -0.1278},
    {"name": "Oslo, NO", "climate": "High-latitude cold", "lat": 59.9139, "lon": 10.7522},
]

# 1.0 kWp DC nameplate: 5.0 m^2 * 20% STC efficiency = 1.0 kWp
PANEL_AREA_M2 = 5.0
BASE_EFFICIENCY = 0.20
TEMP_COEFFICIENT = 0.0035
NOCT_C = 45.0

NASA_YEARS = 11
N_FOLDS = 6
HORIZON_DAYS = 365
INTERVAL_WIDTH = 0.80

_MONTH_ABBR_TO_NUM: dict[str, int] = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}


def compute_doy_irradiance_climatology(train_df: pd.DataFrame) -> pd.Series:
    """Compute multi-year Day-of-Year (1..366) mean daily GHI from training history."""
    irr = train_df["ALLSKY_SFC_SW_DWN"].clip(lower=0.0)
    doy_attr = "day_of_year" if hasattr(train_df.index, "day_of_year") else "dayofyear"
    doy_series = irr.groupby(getattr(train_df.index, doy_attr)).mean()
    if 366 not in doy_series.index and 365 in doy_series.index:
        doy_series.loc[366] = doy_series.loc[365]
    return doy_series


def evaluate_site(site: dict[str, Any]) -> dict[str, Any]:
    """Run expanding-window rolling-origin backtest for one site."""
    name = str(site["name"])
    lat = float(site["lat"])
    lon = float(site["lon"])
    print(f"Fetching {NASA_YEARS} yrs for {name} ({lat:.4f}, {lon:.4f})...", file=sys.stderr)

    full_df = fetch_nasa_data(lat=lat, lon=lon, years=NASA_YEARS).sort_index()
    actual_full_df = compute_solar_metrics(
        df=full_df,
        area=PANEL_AREA_M2,
        base_efficiency=BASE_EFFICIENCY,
        temp_coefficient=TEMP_COEFFICIENT,
        noct=NOCT_C,
    )

    max_date = full_df.index.max()
    folds: list[dict[str, Any]] = []

    for fold_idx, fold_offset in enumerate(range(N_FOLDS, 0, -1), start=1):
        test_end = max_date - pd.Timedelta(days=(fold_offset - 1) * HORIZON_DAYS)
        target_cutoff = test_end - pd.Timedelta(days=HORIZON_DAYS)

        train_df = full_df.loc[full_df.index <= target_cutoff]
        if len(train_df) < 365:
            raise ValueError(f"Insufficient training data for {name} fold {fold_idx}: {len(train_df)} rows")

        print(
            f"  [{name}] Fold {fold_idx}/{N_FOLDS}: train {len(train_df)}d "
            f"(to {train_df.index[-1].strftime('%Y-%m-%d')})",
            file=sys.stderr,
        )

        # 1. Production forecast + physics + uncertainty calibration
        forecast_weather_df = forecast_solar_weather(
            df=train_df,
            periods=HORIZON_DAYS,
            interval_width=INTERVAL_WIDTH,
        )
        forecast_yield_df = compute_forecasted_yield(
            forecast_df=forecast_weather_df,
            area=PANEL_AREA_M2,
            base_efficiency=BASE_EFFICIENCY,
            temp_coefficient=TEMP_COEFFICIENT,
            noct=NOCT_C,
            annual_degradation=0.0,
        )

        # Align strictly on dates present in both forecast and actual NASA records
        common_dates = forecast_yield_df.index.intersection(actual_full_df.index)
        fc_aligned = forecast_yield_df.loc[common_dates]
        act_aligned = actual_full_df.loc[common_dates]
        actual_daily = act_aligned["Daily_Yield_kWh"].to_numpy(dtype=float)

        persistence = calibrate_persistence_metrics(train_df)
        annual_bounds = compute_calibrated_annual_yield(
            forecast_yield_df=fc_aligned,
            persistence_metrics=persistence,
        )
        monthly_df = aggregate_monthly_forecast(
            forecast_yield_df=fc_aligned,
            electricity_rate=0.0,
            persistence_metrics=persistence,
        )

        # 2. Daily coverage & width
        fc_pred = fc_aligned["yield_pred"].to_numpy(dtype=float)
        fc_low = fc_aligned["yield_lower"].to_numpy(dtype=float)
        fc_high = fc_aligned["yield_upper"].to_numpy(dtype=float)
        daily_hits = int(np.sum((actual_daily >= fc_low) & (actual_daily <= fc_high)))
        daily_n = len(actual_daily)
        daily_half_width_sum = float(0.5 * np.sum(fc_high - fc_low))
        daily_pred_sum = float(np.sum(fc_pred))

        # 3. Monthly coverage & width (grouped identically by calendar month 1..12)
        actual_by_month = act_aligned["Daily_Yield_kWh"].groupby(act_aligned.index.month).sum()
        month_nums = [
            _MONTH_ABBR_TO_NUM[str(label).split()[0]] for label in monthly_df["Month"]
        ]
        act_monthly = np.array([float(actual_by_month.loc[m]) for m in month_nums], dtype=float)
        mo_pred = monthly_df["yield_pred"].to_numpy(dtype=float)
        mo_low = monthly_df["yield_lower"].to_numpy(dtype=float)
        mo_high = monthly_df["yield_upper"].to_numpy(dtype=float)
        monthly_hits = int(np.sum((act_monthly >= mo_low) & (act_monthly <= mo_high)))
        monthly_n = len(act_monthly)
        monthly_half_width_sum = float(0.5 * np.sum(mo_high - mo_low))
        monthly_pred_sum = float(np.sum(mo_pred))

        # 4. Annual coverage & width (calibrated vs. naive linear sum of daily bounds)
        actual_annual = float(np.sum(actual_daily))
        ann_pred = float(annual_bounds["annual_pred_kwh"])
        ann_low = float(annual_bounds["annual_lower_kwh"])
        ann_high = float(annual_bounds["annual_upper_kwh"])
        annual_hit = int(ann_low <= actual_annual <= ann_high)
        annual_half_width = 0.5 * (ann_high - ann_low)

        naive_low = float(np.sum(fc_low))
        naive_high = float(np.sum(fc_high))
        naive_annual_hit = int(naive_low <= actual_annual <= naive_high)
        naive_annual_half_width = 0.5 * (naive_high - naive_low)

        # 5. Plain DOY climatology baseline (same DOY temp climatology & NOCT physics)
        doy_ghi = compute_doy_irradiance_climatology(train_df)
        doy_attr = "day_of_year" if hasattr(fc_aligned.index, "day_of_year") else "dayofyear"
        test_doys = getattr(fc_aligned.index, doy_attr)
        fallback_ghi = float(train_df["ALLSKY_SFC_SW_DWN"].clip(lower=0.0).mean())
        clim_ghi = test_doys.map(doy_ghi).fillna(fallback_ghi).to_numpy(dtype=float)

        clim_weather_df = pd.DataFrame(
            {
                "irradiance_pred": clim_ghi,
                "irradiance_lower": clim_ghi,
                "irradiance_upper": clim_ghi,
                "temp_pred": fc_aligned["temp_pred"].to_numpy(dtype=float),
            },
            index=fc_aligned.index,
        )
        clim_yield_df = compute_forecasted_yield(
            forecast_df=clim_weather_df,
            area=PANEL_AREA_M2,
            base_efficiency=BASE_EFFICIENCY,
            temp_coefficient=TEMP_COEFFICIENT,
            noct=NOCT_C,
            annual_degradation=0.0,
        )
        clim_pred = clim_yield_df["yield_pred"].to_numpy(dtype=float)
        clim_annual = float(np.sum(clim_pred))

        prophet_err = fc_pred - actual_daily
        clim_err = clim_pred - actual_daily

        folds.append(
            {
                "daily_hits": daily_hits,
                "daily_n": daily_n,
                "daily_hw_sum": daily_half_width_sum,
                "daily_pred_sum": daily_pred_sum,
                "monthly_hits": monthly_hits,
                "monthly_n": monthly_n,
                "monthly_hw_sum": monthly_half_width_sum,
                "monthly_pred_sum": monthly_pred_sum,
                "annual_hit": annual_hit,
                "annual_hw": annual_half_width,
                "annual_pred": ann_pred,
                "actual_annual": actual_annual,
                "naive_annual_hit": naive_annual_hit,
                "naive_annual_hw": naive_annual_half_width,
                "prophet_abs_err_sum": float(np.sum(np.abs(prophet_err))),
                "prophet_sq_err_sum": float(np.sum(prophet_err ** 2)),
                "clim_abs_err_sum": float(np.sum(np.abs(clim_err))),
                "clim_sq_err_sum": float(np.sum(clim_err ** 2)),
                "prophet_annual_ape": abs(ann_pred - actual_annual) / actual_annual * 100.0,
                "clim_annual_ape": abs(clim_annual - actual_annual) / actual_annual * 100.0,
            }
        )

    return {
        "name": name,
        "lat": lat,
        "nasa_start": full_df.index.min().strftime("%Y-%m-%d"),
        "nasa_end": full_df.index.max().strftime("%Y-%m-%d"),
        "folds": folds,
    }


def summarize_folds(folds: list[dict[str, Any]]) -> dict[str, float]:
    """Aggregate coverage, interval half-widths, and error metrics across folds."""
    daily_n = sum(f["daily_n"] for f in folds)
    daily_hits = sum(f["daily_hits"] for f in folds)
    daily_hw_pct = (sum(f["daily_hw_sum"] for f in folds) / sum(f["daily_pred_sum"] for f in folds)) * 100.0

    monthly_n = sum(f["monthly_n"] for f in folds)
    monthly_hits = sum(f["monthly_hits"] for f in folds)
    monthly_hw_pct = (
        sum(f["monthly_hw_sum"] for f in folds) / sum(f["monthly_pred_sum"] for f in folds)
    ) * 100.0

    annual_n = len(folds)
    annual_hits = sum(f["annual_hit"] for f in folds)
    annual_hw_pct = (sum(f["annual_hw"] for f in folds) / sum(f["annual_pred"] for f in folds)) * 100.0

    naive_annual_hits = sum(f["naive_annual_hit"] for f in folds)
    naive_annual_hw_pct = (
        sum(f["naive_annual_hw"] for f in folds) / sum(f["annual_pred"] for f in folds)
    ) * 100.0

    prophet_daily_mae = sum(f["prophet_abs_err_sum"] for f in folds) / daily_n
    prophet_daily_rmse = float(np.sqrt(sum(f["prophet_sq_err_sum"] for f in folds) / daily_n))
    clim_daily_mae = sum(f["clim_abs_err_sum"] for f in folds) / daily_n
    clim_daily_rmse = float(np.sqrt(sum(f["clim_sq_err_sum"] for f in folds) / daily_n))

    prophet_annual_mape = float(np.mean([f["prophet_annual_ape"] for f in folds]))
    clim_annual_mape = float(np.mean([f["clim_annual_ape"] for f in folds]))

    return {
        "site_years": annual_n,
        "daily_n": daily_n,
        "daily_cov_pct": (daily_hits / daily_n) * 100.0,
        "daily_hw_pct": daily_hw_pct,
        "monthly_n": monthly_n,
        "monthly_cov_pct": (monthly_hits / monthly_n) * 100.0,
        "monthly_hw_pct": monthly_hw_pct,
        "annual_hits": annual_hits,
        "annual_cov_pct": (annual_hits / annual_n) * 100.0,
        "annual_hw_pct": annual_hw_pct,
        "naive_annual_hits": naive_annual_hits,
        "naive_annual_cov_pct": (naive_annual_hits / annual_n) * 100.0,
        "naive_annual_hw_pct": naive_annual_hw_pct,
        "prophet_daily_mae": prophet_daily_mae,
        "prophet_daily_rmse": prophet_daily_rmse,
        "clim_daily_mae": clim_daily_mae,
        "clim_daily_rmse": clim_daily_rmse,
        "prophet_annual_mape": prophet_annual_mape,
        "clim_annual_mape": clim_annual_mape,
    }


def print_report(site_results: list[dict[str, Any]]) -> None:
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    first = site_results[0]
    all_folds = [f for s in site_results for f in s["folds"]]
    pooled = summarize_folds(all_folds)

    print(f"\nRolling-Origin Forecast & Uncertainty Backtest ({run_date})")
    print(
        f"System: 1.0 kWp c-Si ({PANEL_AREA_M2:g} m^2 @ {BASE_EFFICIENCY * 100:g}% STC, "
        f"{TEMP_COEFFICIENT * 100:.2f}%/C, NOCT={NOCT_C:g} C)"
    )
    print(
        f"NASA POWER window: ~{NASA_YEARS} years ({first['nasa_start']} to {first['nasa_end']}), "
        f"{N_FOLDS} expanding-window 1-yr holdouts/site ({int(pooled['site_years'])} site-years total)\n"
    )

    print("### 1. Empirical 80% Prediction Interval Coverage (Target: 80%)\n")
    print(
        "| Site | Site-Years | Daily Cov. (Half-Width) | Monthly Cov. (Half-Width) | "
        "Annual Cov. (Half-Width) |"
    )
    print("|---|---:|---:|---:|---:|")
    for s in site_results:
        m = summarize_folds(s["folds"])
        print(
            f"| {s['name']} | {int(m['site_years'])} | "
            f"{m['daily_cov_pct']:.1f}% (±{m['daily_hw_pct']:.1f}%) | "
            f"{m['monthly_cov_pct']:.1f}% (±{m['monthly_hw_pct']:.1f}%) | "
            f"{m['annual_cov_pct']:.1f}% ({int(m['annual_hits'])}/{int(m['site_years'])}, "
            f"±{m['annual_hw_pct']:.1f}%) |"
        )
    print(
        f"| **Pooled (All Sites)** | **{int(pooled['site_years'])}** | "
        f"**{pooled['daily_cov_pct']:.1f}% (±{pooled['daily_hw_pct']:.1f}%)** | "
        f"**{pooled['monthly_cov_pct']:.1f}% (±{pooled['monthly_hw_pct']:.1f}%)** | "
        f"**{pooled['annual_cov_pct']:.1f}% ({int(pooled['annual_hits'])}/{int(pooled['site_years'])}, "
        f"±{pooled['annual_hw_pct']:.1f}%)** |"
    )

    print(
        f"\nNaive linear daily-sum annual interval (reference): "
        f"{pooled['naive_annual_cov_pct']:.1f}% coverage "
        f"({int(pooled['naive_annual_hits'])}/{int(pooled['site_years'])}), "
        f"±{pooled['naive_annual_hw_pct']:.1f}% avg half-width "
        f"(vs. ±{pooled['annual_hw_pct']:.1f}% AR(1)-adjusted)."
    )

    print("\n### 2. Prophet vs. Day-of-Year Climatology Baseline (kWh/kWp)\n")
    print(
        "| Site | Prophet Daily MAE | Clim. Daily MAE | Prophet Daily RMSE | "
        "Clim. Daily RMSE | Prophet Annual MAPE | Clim. Annual MAPE |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for s in site_results:
        m = summarize_folds(s["folds"])
        print(
            f"| {s['name']} | {m['prophet_daily_mae']:.3f} | {m['clim_daily_mae']:.3f} | "
            f"{m['prophet_daily_rmse']:.3f} | {m['clim_daily_rmse']:.3f} | "
            f"{m['prophet_annual_mape']:.2f}% | {m['clim_annual_mape']:.2f}% |"
        )
    print(
        f"| **Pooled (All Sites)** | **{pooled['prophet_daily_mae']:.3f}** | "
        f"**{pooled['clim_daily_mae']:.3f}** | **{pooled['prophet_daily_rmse']:.3f}** | "
        f"**{pooled['clim_daily_rmse']:.3f}** | **{pooled['prophet_annual_mape']:.2f}%** | "
        f"**{pooled['clim_annual_mape']:.2f}%** |"
    )


def run_backtest() -> list[dict[str, Any]]:
    return [evaluate_site(site) for site in SITES]


if __name__ == "__main__":
    results = run_backtest()
    print_report(results)
