import unittest
import numpy as np
import pandas as pd
from datetime import datetime
from forecaster import compute_doy_temperature_climatology, forecast_solar_weather
from physics import compute_forecasted_yield


class TestForecaster(unittest.TestCase):
    def setUp(self):
        # Create 2 years of synthetic daily weather data (730 days)
        dates = pd.date_range(start="2022-01-01", periods=730, freq="D")
        np.random.seed(42)

        # Seasonal solar irradiance: peak ~7 in summer, ~2 in winter + noise
        doy_attr = "day_of_year" if hasattr(dates, "day_of_year") else "dayofyear"
        doy = getattr(dates, doy_attr)
        seasonal_irradiance = 4.5 + 2.5 * np.sin(2 * np.pi * (doy - 80) / 365.25)
        irradiance = np.clip(seasonal_irradiance + np.random.normal(0, 0.5, len(dates)), 0.1, 10.0)

        # Seasonal temperature: peak ~30 in summer, ~5 in winter
        seasonal_temp = 17.5 + 12.5 * np.sin(2 * np.pi * (doy - 100) / 365.25)
        temp = seasonal_temp + np.random.normal(0, 1.0, len(dates))

        self.df = pd.DataFrame(
            {
                "ALLSKY_SFC_SW_DWN": irradiance,
                "T2M": temp,
            },
            index=dates,
        )

    def test_doy_temperature_climatology(self):
        climatology = compute_doy_temperature_climatology(self.df)
        self.assertGreaterEqual(len(climatology), 365)
        # Summer (day ~200) should be warmer than winter (day ~20)
        self.assertGreater(climatology.loc[200], climatology.loc[20])

    def test_forecast_solar_weather_structure(self):
        forecast_df = forecast_solar_weather(self.df, periods=30)
        self.assertEqual(len(forecast_df), 30)
        self.assertTrue({"irradiance_pred", "irradiance_lower", "irradiance_upper", "temp_pred"}.issubset(forecast_df.columns))

        # Check date continuity: first forecast date must be day after history ends
        expected_first_date = self.df.index[-1] + pd.Timedelta(days=1)
        self.assertEqual(forecast_df.index[0], expected_first_date)

        # Check non-negativity clipping
        self.assertTrue((forecast_df["irradiance_pred"] >= 0.0).all())
        self.assertTrue((forecast_df["irradiance_lower"] >= 0.0).all())
        self.assertTrue((forecast_df["irradiance_upper"] >= 0.0).all())

        # Check confidence interval monotonicity: lower <= pred <= upper
        self.assertTrue((forecast_df["irradiance_lower"] <= forecast_df["irradiance_pred"] + 1e-6).all())
        self.assertTrue((forecast_df["irradiance_pred"] <= forecast_df["irradiance_upper"] + 1e-6).all())

    def test_compute_forecasted_yield(self):
        forecast_df = forecast_solar_weather(self.df, periods=10)
        yield_df = compute_forecasted_yield(
            forecast_df=forecast_df,
            area=50.0,
            base_efficiency=0.20,
            temp_coefficient=0.0035,
        )

        self.assertTrue({"yield_pred", "yield_lower", "yield_upper", "Adjusted_Efficiency"}.issubset(yield_df.columns))
        self.assertTrue((yield_df["yield_lower"] <= yield_df["yield_pred"] + 1e-6).all())
        self.assertTrue((yield_df["yield_pred"] <= yield_df["yield_upper"] + 1e-6).all())
        self.assertTrue((yield_df["yield_lower"] >= 0.0).all())


if __name__ == "__main__":
    unittest.main()
