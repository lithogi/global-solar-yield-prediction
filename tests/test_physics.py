import unittest
import pandas as pd
import numpy as np

from physics import (
    estimate_cell_temperature,
    calculate_adjusted_efficiency,
    calculate_daily_yield,
    compute_solar_metrics,
    compute_forecasted_yield,
    calculate_financial_roi,
    calibrate_persistence_metrics,
    compute_calibrated_annual_yield,
    aggregate_monthly_forecast,
    format_energy,
)


class TestSolarPhysics(unittest.TestCase):

    def setUp(self):
        self.dates = pd.date_range("2023-01-01", periods=4, freq="D")
        self.temps = pd.Series([10.0, 25.0, 35.0, 45.0], index=self.dates, name="T2M")
        self.irradiance = pd.Series([4.0, 5.0, 6.0, 5.5], index=self.dates, name="ALLSKY_SFC_SW_DWN")

    def test_efficiency_at_and_below_stc(self):
        # Base efficiency 0.20, coeff 0.0035 (0.35%/°C)
        eff = calculate_adjusted_efficiency(self.temps, base_efficiency=0.20, temp_coefficient=0.0035)

        # 10°C is below 25°C -> no loss, efficiency remains exactly 0.20
        self.assertAlmostEqual(eff.iloc[0], 0.20, places=5)
        # 25°C is equal to 25°C -> efficiency remains exactly 0.20
        self.assertAlmostEqual(eff.iloc[1], 0.20, places=5)

    def test_efficiency_above_stc(self):
        eff = calculate_adjusted_efficiency(self.temps, base_efficiency=0.20, temp_coefficient=0.0035)

        # 35°C: delta = 10°C, loss = 10 * 0.0035 = 0.035.
        # Adjusted = 0.20 * (1 - 0.035) = 0.20 * 0.965 = 0.193
        self.assertAlmostEqual(eff.iloc[2], 0.193, places=5)

        # 45°C: delta = 20°C, loss = 20 * 0.0035 = 0.07.
        # Adjusted = 0.20 * (1 - 0.07) = 0.20 * 0.93 = 0.186
        self.assertAlmostEqual(eff.iloc[3], 0.186, places=5)

    def test_negative_temp_coefficient_handled_identically(self):
        eff_pos = calculate_adjusted_efficiency(self.temps, base_efficiency=0.20, temp_coefficient=0.0035)
        eff_neg = calculate_adjusted_efficiency(self.temps, base_efficiency=0.20, temp_coefficient=-0.0035)
        pd.testing.assert_series_equal(eff_pos, eff_neg)

    def test_daily_yield_calculation(self):
        eff = calculate_adjusted_efficiency(self.temps, base_efficiency=0.20, temp_coefficient=0.0035)
        area = 50.0  # 50 m^2

        daily_yield = calculate_daily_yield(self.irradiance, area=area, adjusted_efficiency=eff)

        # Day 1: 4.0 kWh/m^2 * 50 m^2 * 0.20 = 40.0 kWh
        self.assertAlmostEqual(daily_yield.iloc[0], 40.0, places=4)
        # Day 2: 5.0 kWh/m^2 * 50 m^2 * 0.20 = 50.0 kWh
        self.assertAlmostEqual(daily_yield.iloc[1], 50.0, places=4)
        # Day 3: 6.0 kWh/m^2 * 50 m^2 * 0.193 = 57.9 kWh
        self.assertAlmostEqual(daily_yield.iloc[2], 57.9, places=4)
        # Day 4: 5.5 kWh/m^2 * 50 m^2 * 0.186 = 51.15 kWh
        self.assertAlmostEqual(daily_yield.iloc[3], 51.15, places=4)

    def test_estimate_cell_temperature_noct(self):
        # Day 1: 20°C air, 0.0 irradiance -> 20.0°C cell temp (no radiative heating)
        # Day 2: 20°C air, 6.4 kWh/m^2/day (0.8 kW/m^2 over 8h) -> exact NOCT = 45.0°C
        # Day 3: 18°C temperate summer day, 5.6 kWh/m^2/day (0.7 kW/m^2) -> 18 + 31.25*0.7 = 39.875°C (> 25°C!)
        dates = pd.date_range("2024-06-01", periods=3, freq="D")
        air_temp = pd.Series([20.0, 20.0, 18.0], index=dates)
        insolation = pd.Series([0.0, 6.4, 5.6], index=dates)

        cell_temp = estimate_cell_temperature(air_temp, insolation, noct=45.0, effective_sun_hours=8.0)
        self.assertAlmostEqual(cell_temp.iloc[0], 20.0, places=5)
        self.assertAlmostEqual(cell_temp.iloc[1], 45.0, places=5)
        self.assertAlmostEqual(cell_temp.iloc[2], 39.875, places=5)

        with self.assertRaises(ValueError):
            estimate_cell_temperature(air_temp, insolation, noct=15.0)
        with self.assertRaises(ValueError):
            estimate_cell_temperature(air_temp, insolation, effective_sun_hours=0.0)

    def test_compute_solar_metrics_dataframe(self):
        df = pd.DataFrame({
            "ALLSKY_SFC_SW_DWN": self.irradiance,
            "T2M": self.temps,
        }, index=self.dates)

        res = compute_solar_metrics(df, area=100.0, base_efficiency=0.20, temp_coefficient=0.0035)

        self.assertIn("Cell_Temp_C", res.columns)
        self.assertIn("Adjusted_Efficiency", res.columns)
        self.assertIn("Daily_Yield_kWh", res.columns)
        self.assertEqual(len(res), 4)
        # Day 1: 10°C air + (25 / 0.8) * (4.0 / 8.0) = 10 + 15.625 = 25.625°C (> 25°C, slight thermal loss!)
        self.assertAlmostEqual(res["Cell_Temp_C"].iloc[0], 25.625, places=5)
        self.assertLess(res["Adjusted_Efficiency"].iloc[0], 0.20)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            calculate_adjusted_efficiency(self.temps, base_efficiency=-0.1)
        with self.assertRaises(ValueError):
            calculate_adjusted_efficiency(self.temps, base_efficiency=1.5)
        with self.assertRaises(ValueError):
            calculate_daily_yield(self.irradiance, area=0.0, adjusted_efficiency=self.temps)
        with self.assertRaises(ValueError):
            calculate_daily_yield(self.irradiance, area=-10.0, adjusted_efficiency=self.temps)

    def test_compute_forecasted_yield(self):
        # Day 1: Cold winter day (5°C air, 4.0 kWh/m^2 -> Cell_Temp = 5 + 15.625 = 20.625°C <= 25°C -> eff = 0.20)
        # Day 2: Temperate summer day at NOCT condition (20°C air, 6.4 kWh/m^2 -> Cell_Temp = 45.0°C -> eff = 0.186)
        forecast_weather = pd.DataFrame(
            {
                "irradiance_pred": [4.0, 6.4],
                "irradiance_lower": [3.0, 5.0],
                "irradiance_upper": [5.0, 7.5],
                "temp_pred": [5.0, 20.0],
            },
            index=pd.date_range("2024-01-01", periods=2, freq="D"),
        )
        res = compute_forecasted_yield(
            forecast_weather, area=100.0, base_efficiency=0.20, temp_coefficient=0.0035
        )
        self.assertIn("Cell_Temp_C", res.columns)
        self.assertIn("yield_pred", res.columns)
        self.assertIn("yield_lower", res.columns)
        self.assertIn("yield_upper", res.columns)
        self.assertIn("Adjusted_Efficiency", res.columns)

        # Day 1: Cell_Temp = 20.625°C <= 25°C -> eff = 0.20
        self.assertAlmostEqual(res["Adjusted_Efficiency"].iloc[0], 0.20, places=5)
        self.assertAlmostEqual(res["yield_pred"].iloc[0], 80.0, places=4)
        self.assertAlmostEqual(res["yield_lower"].iloc[0], 60.0, places=4)
        self.assertAlmostEqual(res["yield_upper"].iloc[0], 100.0, places=4)

        # Day 2: Air is only 20°C, but Cell_Temp = 45.0°C -> eff = 0.20 * (1 - 20 * 0.0035) = 0.186
        self.assertAlmostEqual(res["Cell_Temp_C"].iloc[1], 45.0, places=5)
        self.assertAlmostEqual(res["Adjusted_Efficiency"].iloc[1], 0.186, places=5)
        self.assertAlmostEqual(res["yield_pred"].iloc[1], 6.4 * 100.0 * 0.186, places=4)

        # Missing columns raises ValueError
        bad_df = pd.DataFrame({"irradiance_pred": [5.0]})
        with self.assertRaises(ValueError):
            compute_forecasted_yield(bad_df, area=100.0, base_efficiency=0.20, temp_coefficient=0.0035)

    def test_calculate_financial_roi_with_install_cost(self):
        roi = calculate_financial_roi(
            annual_yield_kwh=10000.0,
            electricity_rate=0.15,
            yield_lower_kwh=8000.0,
            yield_upper_kwh=12000.0,
            installation_cost=15000.0,
        )
        # Expected annual savings = 10,000 * $0.15 = $1,500
        self.assertAlmostEqual(roi["annual_savings"], 1500.0)
        self.assertAlmostEqual(roi["monthly_avg_savings"], 125.0)
        self.assertAlmostEqual(roi["savings_lower"], 1200.0)
        self.assertAlmostEqual(roi["savings_upper"], 1800.0)
        # Payback = $15,000 / $1,500 = 10.0 years (10.0% annual ROI)
        self.assertAlmostEqual(roi["payback_years"], 10.0)
        self.assertAlmostEqual(roi["annual_roi_pct"], 10.0)
        # Fastest payback = $15,000 / $1,800 = 8.3333 years; slowest = $15,000 / $1,200 = 12.5 years
        self.assertAlmostEqual(roi["payback_fastest_years"], 15000.0 / 1800.0)
        self.assertAlmostEqual(roi["payback_slowest_years"], 12.5)

    def test_calculate_financial_roi_without_install_cost_and_edge_cases(self):
        # Installation cost disabled (checkbox unchecked -> None)
        roi_no_cost = calculate_financial_roi(
            annual_yield_kwh=5000.0,
            electricity_rate=0.20,
            installation_cost=None,
        )
        self.assertAlmostEqual(roi_no_cost["annual_savings"], 1000.0)
        self.assertIsNone(roi_no_cost["payback_years"])
        self.assertIsNone(roi_no_cost["annual_roi_pct"])

        # Zero electricity rate -> $0 savings, payback_years is None (no division by zero)
        roi_zero_rate = calculate_financial_roi(
            annual_yield_kwh=5000.0,
            electricity_rate=0.0,
            installation_cost=10000.0,
        )
        self.assertEqual(roi_zero_rate["annual_savings"], 0.0)
        self.assertIsNone(roi_zero_rate["payback_years"])
        self.assertEqual(roi_zero_rate["annual_roi_pct"], 0.0)

        # Zero installation cost -> 0.0 payback years
        roi_zero_cost = calculate_financial_roi(
            annual_yield_kwh=5000.0,
            electricity_rate=0.16,
            installation_cost=0.0,
        )
        self.assertEqual(roi_zero_cost["payback_years"], 0.0)
        self.assertIsNone(roi_zero_cost["annual_roi_pct"])

        # Negative inputs raise ValueError
        with self.assertRaises(ValueError):
            calculate_financial_roi(annual_yield_kwh=-10.0, electricity_rate=0.16)
        with self.assertRaises(ValueError):
            calculate_financial_roi(annual_yield_kwh=100.0, electricity_rate=-0.05)
        with self.assertRaises(ValueError):
            calculate_financial_roi(annual_yield_kwh=100.0, electricity_rate=0.16, installation_cost=-500.0)

    def test_aggregate_monthly_forecast_365_days_mid_month_start(self):
        # Start Dec 14, 2026 for 365 days -> Dec 2026 has 18 days vs 13 in Dec 2027, so Dec '26 leads
        dates = pd.date_range("2026-12-14", periods=365, freq="D")
        fc_df = pd.DataFrame(
            {
                "yield_pred": np.full(365, 20.0),
                "yield_lower": np.full(365, 15.0),
                "yield_upper": np.full(365, 25.0),
            },
            index=dates,
        )
        monthly = aggregate_monthly_forecast(fc_df, electricity_rate=0.16)

        self.assertEqual(len(monthly), 12)
        self.assertEqual(
            monthly["Month"].tolist(),
            [
                "Dec '26",
                "Jan '27",
                "Feb '27",
                "Mar '27",
                "Apr '27",
                "May '27",
                "Jun '27",
                "Jul '27",
                "Aug '27",
                "Sep '27",
                "Oct '27",
                "Nov '27",
            ],
        )
        self.assertEqual(int(monthly["Days"].sum()), 365)
        # Monthly totals reconcile 100% with the 365-day annual totals
        self.assertAlmostEqual(float(monthly["yield_pred"].sum()), float(fc_df["yield_pred"].sum()))
        self.assertAlmostEqual(float(monthly["savings_pred"].sum()), float(fc_df["yield_pred"].sum() * 0.16))

        # Calibrated monthly bounds are strictly tighter than naive linear summation (30 * 5 = 150 kWh)
        jan_row = monthly.loc[monthly["Month"] == "Jan '27"].iloc[0]
        naive_jan_half = 31 * 5.0
        cal_jan_half = float(jan_row["yield_pred"] - jan_row["yield_lower"])
        self.assertGreater(cal_jan_half, 0.0)
        self.assertLess(cal_jan_half, naive_jan_half * 0.5)

        # Late-month start (Jul 25, 2026): Jul 2026 has 7 days vs 24 in Jul 2027, so Aug '26 leads and Jul '27 finishes
        late_dates = pd.date_range("2026-07-25", periods=365, freq="D")
        late_fc_df = fc_df.set_index(late_dates)
        late_monthly = aggregate_monthly_forecast(late_fc_df, electricity_rate=0.16)
        self.assertEqual(
            late_monthly["Month"].tolist(),
            [
                "Aug '26",
                "Sep '26",
                "Oct '26",
                "Nov '26",
                "Dec '26",
                "Jan '27",
                "Feb '27",
                "Mar '27",
                "Apr '27",
                "May '27",
                "Jun '27",
                "Jul '27",
            ],
        )

    def test_persistence_and_calibrated_annual_yield_bounds(self):
        rng = np.random.default_rng(123)
        n_days = 365 * 5
        hist_dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
        doy = np.arange(n_days) % 365
        seasonal = 4.8 + 2.2 * np.sin(2.0 * np.pi * (doy - 80) / 365.25)

        # Generate AR(1) weather shocks with true rho = 0.40
        ar_noise = np.zeros(n_days)
        for i in range(1, n_days):
            ar_noise[i] = 0.40 * ar_noise[i - 1] + rng.normal(0.0, 0.7)

        hist_5y = pd.DataFrame(
            {"ALLSKY_SFC_SW_DWN": np.clip(seasonal + ar_noise, 0.1, 10.0)},
            index=hist_dates,
        )
        hist_1y = hist_5y.iloc[-365:]

        m_5y = calibrate_persistence_metrics(hist_5y)
        m_1y = calibrate_persistence_metrics(hist_1y)

        # Recovers positive synoptic persistence without seasonal inflation (~0.40, not 0.85)
        self.assertGreater(m_5y["rho1"], 0.25)
        self.assertLess(m_5y["rho1"], 0.55)
        # 5 years of history yields lower baseline model estimation error than 1 year
        self.assertLess(m_5y["sigma_model"], m_1y["sigma_model"])

        # Daily forecast with ±40% daily cloud/sun spread (20 kWh expected, 12–28 kWh daily 80% range)
        fc_dates = pd.date_range("2026-01-01", periods=365, freq="D")
        fc_df = pd.DataFrame(
            {
                "yield_pred": np.full(365, 20.0),
                "yield_lower": np.full(365, 12.0),
                "yield_upper": np.full(365, 28.0),
            },
            index=fc_dates,
        )
        ann = compute_calibrated_annual_yield(fc_df, persistence_metrics=m_5y)
        expected_annual = 365.0 * 20.0  # 7,300 kWh
        self.assertAlmostEqual(ann["annual_pred_kwh"], expected_annual)

        rel_lower = (expected_annual - ann["annual_lower_kwh"]) / expected_annual
        rel_upper = (ann["annual_upper_kwh"] - expected_annual) / expected_annual
        # Realistic P10/P90 annual solar band (~4% to ~10%), far narrower than ±40% naive sum
        self.assertGreater(rel_lower, 0.04)
        self.assertLess(rel_lower, 0.11)
        self.assertAlmostEqual(rel_lower, rel_upper, places=4)

        # Weather and model quadrature components reconcile identically to Year-1 annual half-width
        reconstructed_lower = np.hypot(ann["weather_half_lower_kwh"], ann["model_half_lower_kwh"])
        self.assertAlmostEqual(reconstructed_lower, expected_annual - ann["annual_lower_kwh"], places=5)

    def test_annual_degradation_across_forecast_and_payback(self):
        fc_weather = pd.DataFrame(
            {
                "irradiance_pred": np.full(365, 5.0),
                "irradiance_lower": np.full(365, 3.5),
                "irradiance_upper": np.full(365, 6.5),
                "temp_pred": np.full(365, 20.0),
            },
            index=pd.date_range("2026-01-01", periods=365, freq="D"),
        )
        base_fc = compute_forecasted_yield(fc_weather, area=50.0, base_efficiency=0.20, temp_coefficient=0.0035)
        deg_fc = compute_forecasted_yield(
            fc_weather,
            area=50.0,
            base_efficiency=0.20,
            temp_coefficient=0.0035,
            annual_degradation=0.005,
        )

        # Day 365 experiences exact 1-year (0.5%) degradation
        self.assertAlmostEqual(
            float(deg_fc["yield_pred"].iloc[-1]),
            float(base_fc["yield_pred"].iloc[-1]) * 0.995,
            places=6,
        )
        self.assertLess(float(deg_fc["yield_pred"].sum()), float(base_fc["yield_pred"].sum()))

        # Degraded payback is longer than zero-degradation payback and matches continuous 25y cash-flow crossover
        roi_no_deg = calculate_financial_roi(10000.0, 0.15, installation_cost=15000.0, annual_degradation=0.0)
        roi_deg = calculate_financial_roi(10000.0, 0.15, installation_cost=15000.0, annual_degradation=0.005)
        self.assertAlmostEqual(roi_no_deg["payback_years"], 10.0)
        self.assertGreater(roi_deg["payback_years"], 10.0)

        # Unreachable payback (cost >= S1 / d) returns None cleanly
        roi_unreach = calculate_financial_roi(1000.0, 0.10, installation_cost=50000.0, annual_degradation=0.005)
        self.assertIsNone(roi_unreach["payback_years"])

    def test_format_energy(self):
        self.assertEqual(format_energy(0.0), "0.0 kWh")
        self.assertEqual(format_energy(425.67), "425.7 kWh")
        self.assertEqual(format_energy(999.9), "999.9 kWh")
        self.assertEqual(format_energy(1000.0), "1.00 MWh")
        self.assertEqual(format_energy(12_345.0), "12.35 MWh")
        self.assertEqual(format_energy(-1500.0), "-1.50 MWh")


if __name__ == "__main__":
    unittest.main()
