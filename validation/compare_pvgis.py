"""
Validate the Global Solar Yield Predictor physics model (NASA POWER GHI + Ross NOCT
thermal derating) against the EU JRC PVGIS v5.3 PVcalc benchmark across five climates.

Compares a 1 kWp crystalline-silicon system (5.0 m^2 @ 20% STC efficiency, 0.35%/C
temperature coefficient, NOCT = 45 C) against two PVGIS v5.3 configurations with
system losses set to 0% (matching our DC module-level scope):
  1. Flat horizontal (angle=0)       -> apples-to-apples physics & irradiance check
  2. Optimal fixed tilt & azimuth    -> empirically quantifies the GHI-vs-tilt gap

Usage:
    python validation/compare_pvgis.py
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import Any

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_loader import fetch_nasa_data  # noqa: E402
from physics import compute_solar_metrics  # noqa: E402

PVGIS_PVCALC_URL = "https://re.jrc.ec.europa.eu/api/v5_3/PVcalc"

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
NASA_YEARS = 10


def fetch_pvgis_pvcalc(
    lat: float,
    lon: float,
    optimal_angles: bool,
    timeout: int = 30,
) -> dict[str, Any]:
    """Query PVGIS v5.3 PVcalc for a 1 kWp c-Si array with 0% system losses."""
    params: dict[str, Any] = {
        "lat": lat,
        "lon": lon,
        "peakpower": 1.0,
        "loss": 0.0,
        "pvtechchoice": "crystSi",
        "outputformat": "json",
    }
    if optimal_angles:
        # Use optimalinclination=1 with equator-facing azimuth (PVGIS convention:
        # 0 = South, 180 = North) rather than optimalangles=1, which exhibits
        # degenerate slopes in PVGIS v5.3 near the equator and Southern Hemisphere.
        params["optimalinclination"] = 1
        params["aspect"] = 0 if lat >= 0.0 else 180
    else:
        params["angle"] = 0
        params["aspect"] = 0

    response = requests.get(PVGIS_PVCALC_URL, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    fixed_totals = payload["outputs"]["totals"]["fixed"]
    meteo = payload["inputs"]["meteo_data"]
    slope = payload["inputs"]["mounting_system"]["fixed"]["slope"]["value"]

    return {
        "annual_kwh_per_kwp": float(fixed_totals["E_y"]),
        "annual_irradiance_kwh_m2": float(fixed_totals["H(i)_y"]),
        "radiation_db": str(meteo["radiation_db"]),
        "year_min": int(meteo["year_min"]),
        "year_max": int(meteo["year_max"]),
        "tilt_deg": float(slope),
    }


def run_validation() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for site in SITES:
        name = site["name"]
        lat = float(site["lat"])
        lon = float(site["lon"])
        print(f"Fetching {name} ({lat:.4f}, {lon:.4f})...", file=sys.stderr)

        nasa_df = fetch_nasa_data(lat=lat, lon=lon, years=NASA_YEARS)
        metrics_df = compute_solar_metrics(
            df=nasa_df,
            area=PANEL_AREA_M2,
            base_efficiency=BASE_EFFICIENCY,
            temp_coefficient=TEMP_COEFFICIENT,
            noct=NOCT_C,
        )

        our_annual_yield = float(metrics_df["Daily_Yield_kWh"].mean()) * 365.0
        our_annual_ghi = float(metrics_df["ALLSKY_SFC_SW_DWN"].clip(lower=0.0).mean()) * 365.0
        avg_cell_temp = float(metrics_df["Cell_Temp_C"].mean())

        pvgis_flat = fetch_pvgis_pvcalc(lat=lat, lon=lon, optimal_angles=False)
        time.sleep(0.3)
        pvgis_tilt = fetch_pvgis_pvcalc(lat=lat, lon=lon, optimal_angles=True)
        time.sleep(0.3)

        diff_flat_pct = ((our_annual_yield - pvgis_flat["annual_kwh_per_kwp"]) / pvgis_flat["annual_kwh_per_kwp"]) * 100.0
        diff_tilt_pct = ((our_annual_yield - pvgis_tilt["annual_kwh_per_kwp"]) / pvgis_tilt["annual_kwh_per_kwp"]) * 100.0
        ghi_diff_pct = ((our_annual_ghi - pvgis_flat["annual_irradiance_kwh_m2"]) / pvgis_flat["annual_irradiance_kwh_m2"]) * 100.0

        results.append(
            {
                "name": name,
                "climate": site["climate"],
                "lat": lat,
                "nasa_start": nasa_df.index.min().strftime("%Y-%m-%d"),
                "nasa_end": nasa_df.index.max().strftime("%Y-%m-%d"),
                "nasa_days": len(nasa_df),
                "our_yield": our_annual_yield,
                "our_ghi": our_annual_ghi,
                "avg_cell_temp": avg_cell_temp,
                "pvgis_flat_yield": pvgis_flat["annual_kwh_per_kwp"],
                "pvgis_flat_ghi": pvgis_flat["annual_irradiance_kwh_m2"],
                "pvgis_tilt_yield": pvgis_tilt["annual_kwh_per_kwp"],
                "opt_tilt_deg": pvgis_tilt["tilt_deg"],
                "pvgis_db": pvgis_flat["radiation_db"],
                "pvgis_years": f"{pvgis_flat['year_min']}-{pvgis_flat['year_max']}",
                "diff_flat_pct": diff_flat_pct,
                "diff_tilt_pct": diff_tilt_pct,
                "ghi_diff_pct": ghi_diff_pct,
            }
        )

    return results


def print_report(results: list[dict[str, Any]]) -> None:
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    first = results[0]

    print(f"\nPVGIS v5.3 Validation Run ({run_date})")
    print(
        f"System: 1.0 kWp c-Si ({PANEL_AREA_M2:g} m^2 @ {BASE_EFFICIENCY * 100:g}% STC, "
        f"{TEMP_COEFFICIENT * 100:.2f}%/C, NOCT={NOCT_C:g} C)"
    )
    print(f"NASA POWER window: ~{NASA_YEARS} years ({first['nasa_start']} to {first['nasa_end']})\n")

    print("### README-Ready Markdown Table\n")
    print(
        "| Site | Lat | Our Model (kWh/kWp/yr) | PVGIS Flat (0% loss) | Diff vs. Flat | "
        "PVGIS Opt. Tilt (0% loss) | Diff vs. Tilt | PVGIS DB |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in results:
        print(
            f"| {r['name']} | {r['lat']:+.1f}° | {r['our_yield']:,.0f} | "
            f"{r['pvgis_flat_yield']:,.0f} | {r['diff_flat_pct']:+.1f}% | "
            f"{r['pvgis_tilt_yield']:,.0f} ({r['opt_tilt_deg']:.0f}°) | {r['diff_tilt_pct']:+.1f}% | "
            f"`{r['pvgis_db']}` ({r['pvgis_years']}) |"
        )

    print("\n### Diagnostics (Irradiance Source vs. Thermal/Optical Model)\n")
    print(
        "| Site | NASA GHI (kWh/m²/yr) | PVGIS Flat GHI | GHI Diff | Avg Cell Temp | "
        "Our PR (Yield/GHI) | PVGIS Flat PR |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        our_pr = (r["our_yield"] / r["our_ghi"]) * 100.0
        pvgis_pr = (r["pvgis_flat_yield"] / r["pvgis_flat_ghi"]) * 100.0
        print(
            f"| {r['name']} | {r['our_ghi']:,.0f} | {r['pvgis_flat_ghi']:,.0f} | "
            f"{r['ghi_diff_pct']:+.1f}% | {r['avg_cell_temp']:.1f}°C | "
            f"{our_pr:.1f}% | {pvgis_pr:.1f}% |"
        )


if __name__ == "__main__":
    validation_results = run_validation()
    print_report(validation_results)
