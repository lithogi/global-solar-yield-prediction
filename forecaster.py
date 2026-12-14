import logging
import io
import warnings
import contextlib
import pandas as pd
import numpy as np
import cmdstanpy
from prophet import Prophet

# Suppress verbose diagnostics and log spam from cmdstanpy & prophet
for logger_name in ("cmdstanpy", "prophet", "prophet.plot"):
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.ERROR)
    logger.propagate = False

# cmdstanpy attaches an explicit StreamHandler(stderr, INFO) to its internal logger
cmdstanpy_logger = cmdstanpy.utils.get_logger()
cmdstanpy_logger.setLevel(logging.ERROR)
for handler in cmdstanpy_logger.handlers:
    handler.setLevel(logging.ERROR)


@contextlib.contextmanager
def suppress_model_output():
    """
    Safely suppress stdout, stderr, and user warnings during Prophet model
    fitting and prediction using pure-Python streams without touching low-level
    OS file descriptors (preventing Windows CRT handle crashes on Ctrl+C).
    """
    buffer = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            yield



def compute_doy_temperature_climatology(df: pd.DataFrame) -> pd.Series:
    """
    Compute the multi-year mean temperature for each day of the year (1..366).

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with DatetimeIndex and 'T2M' column.

    Returns:
    --------
    pd.Series
        Indexed by day of year (1-366) with mean temperature in °C.
    """
    if "T2M" not in df.columns:
        raise ValueError("DataFrame must contain 'T2M' column for temperature climatology.")

    doy_attr = "day_of_year" if hasattr(df.index, "day_of_year") else "dayofyear"
    doy_series = df.groupby(getattr(df.index, doy_attr))["T2M"].mean()

    # If day 366 (leap day) is missing from history, fill with day 365's value
    if 366 not in doy_series.index and 365 in doy_series.index:
        doy_series.loc[366] = doy_series.loc[365]

    return doy_series


def forecast_solar_weather(
    df: pd.DataFrame,
    periods: int = 365,
    interval_width: float = 0.80,
) -> pd.DataFrame:
    """
    Forecast future daily solar irradiance using Meta's Prophet model and project
    expected ambient temperature using historical day-of-year climatology (Option B).

    Parameters:
    -----------
    df : pd.DataFrame
        Historical meteorological DataFrame with DatetimeIndex and columns
        'ALLSKY_SFC_SW_DWN' (Irradiance) and 'T2M' (Temperature).
    periods : int, default 365
        Number of future days to forecast.
    interval_width : float, default 0.80
        Confidence interval width (0.80 corresponds to an 80% prediction interval).

    Returns:
    --------
    pd.DataFrame
        DataFrame indexed by future DatetimeIndex with columns:
        - 'irradiance_pred' (kWh/m²/day)
        - 'irradiance_lower' (kWh/m²/day)
        - 'irradiance_upper' (kWh/m²/day)
        - 'temp_pred' (°C)
    """
    required_cols = {"ALLSKY_SFC_SW_DWN", "T2M"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    if len(df) < 30:
        raise ValueError(f"Insufficient historical data for forecasting: {len(df)} rows found (minimum 30 required).")

    # 1. Prepare historical data for Prophet (requires columns 'ds' and 'y')
    prophet_df = pd.DataFrame({
        "ds": pd.to_datetime(df.index),
        "y": df["ALLSKY_SFC_SW_DWN"].astype(float).values,
    }).dropna()

    # 2. Configure Prophet with annual seasonality (daily solar data has strong 365-day cycle)
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=interval_width,
    )

    # 3. Fit model cleanly without console spam
    with suppress_model_output():
        model.fit(prophet_df)

    # 4. Generate future dates starting the day after historical data ends
    future = model.make_future_dataframe(periods=periods, freq="D", include_history=False)

    with suppress_model_output():
        forecast = model.predict(future)

    # 5. Extract predictions and clip at 0.0 (solar irradiance cannot be negative)
    result_df = pd.DataFrame(index=pd.to_datetime(forecast["ds"]))
    result_df["irradiance_pred"] = forecast["yhat"].values.clip(min=0.0)
    result_df["irradiance_lower"] = forecast["yhat_lower"].values.clip(min=0.0)
    result_df["irradiance_upper"] = forecast["yhat_upper"].values.clip(min=0.0)

    # Ensure yhat_upper is at least yhat, and yhat_lower is at most yhat after clipping
    result_df["irradiance_lower"] = np.minimum(result_df["irradiance_lower"], result_df["irradiance_pred"])
    result_df["irradiance_upper"] = np.maximum(result_df["irradiance_upper"], result_df["irradiance_pred"])

    # 6. Apply day-of-year historical temperature climatology for future dates
    doy_climatology = compute_doy_temperature_climatology(df)
    future_doy_attr = "day_of_year" if hasattr(result_df.index, "day_of_year") else "dayofyear"
    future_doys = getattr(result_df.index, future_doy_attr)
    result_df["temp_pred"] = future_doys.map(doy_climatology).fillna(df["T2M"].mean())

    return result_df
