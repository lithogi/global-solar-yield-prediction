import pandas as pd
import numpy as np


def estimate_cell_temperature(
    ambient_temp_series: pd.Series,
    irradiance_series: pd.Series,
    noct: float = 45.0,
    effective_sun_hours: float = 8.0,
) -> pd.Series:
    """
    Estimate daytime operating solar cell temperature (°C) from ambient air
    temperature and daily solar insolation using the Ross / IEC 61215 NOCT model.

    Ross NOCT formula:
        T_cell = T_ambient + ((NOCT - 20.0) / 0.8 kW/m^2) * G_daytime
    where daily insolation H (kWh/m^2/day) is converted to mean generation-window
    irradiance G_daytime = max(0, H) / effective_sun_hours (kW/m^2).

    At H = 6.4 kWh/m^2/day (G_daytime = 0.8 kW/m^2 = 800 W/m^2) and T_ambient = 20°C,
    T_cell equals NOCT (45.0°C).

    Parameters:
    -----------
    ambient_temp_series : pd.Series
        Daily ambient air temperature in °C (e.g., NASA POWER 'T2M').
    irradiance_series : pd.Series
        Daily solar insolation in kWh/m^2/day (e.g., NASA POWER 'ALLSKY_SFC_SW_DWN').
    noct : float, default 45.0
        Nominal Operating Cell Temperature (°C) rated at 800 W/m^2 and 20°C ambient air.
    effective_sun_hours : float, default 8.0
        Core daytime generation window (hours/day) used to estimate mean active irradiance.

    Returns:
    --------
    pd.Series
        Estimated operating solar cell temperature in °C ('Cell_Temp_C').
    """
    if noct < 20.0:
        raise ValueError(f"NOCT must be at least 20.0°C. Received: {noct}")
    if effective_sun_hours <= 0.0 or effective_sun_hours > 24.0:
        raise ValueError(f"effective_sun_hours must be in (0, 24]. Received: {effective_sun_hours}")

    g_daytime_kw_m2 = irradiance_series.clip(lower=0.0) / effective_sun_hours
    cell_heating_c = ((noct - 20.0) / 0.8) * g_daytime_kw_m2
    cell_temp = ambient_temp_series + cell_heating_c
    cell_temp.name = "Cell_Temp_C"
    return cell_temp


def calculate_adjusted_efficiency(
    temp_series: pd.Series,
    base_efficiency: float = 0.20,
    temp_coefficient: float = 0.0035,
    stc_temp: float = 25.0
) -> pd.Series:
    """
    Calculate adjusted solar panel efficiency based on operating cell temperature.

    Thermodynamic model:
        Actual_Efficiency = Base_Efficiency * [1 - |Temp_Coefficient| * (Cell_Temp - STC_Temp)]
        Only applies thermal loss when Cell_Temp > STC_Temp (25°C).

    Parameters:
    -----------
    temp_series : pd.Series
        Daily operating cell temperature series in °C (e.g., 'Cell_Temp_C').
    base_efficiency : float, default 0.20
        Nominal panel efficiency at STC as a decimal (e.g., 0.20 for 20%).
    temp_coefficient : float, default 0.0035
        Temperature coefficient of power as a decimal per °C (e.g., 0.0035 for 0.35%/°C).
    stc_temp : float, default 25.0
        Standard Test Condition cell rating temperature in °C.

    Returns:
    --------
    pd.Series
        Adjusted daily efficiency as a decimal series (same index as temp_series).
    """
    if base_efficiency <= 0.0 or base_efficiency > 1.0:
        raise ValueError(f"base_efficiency must be in (0, 1]. Received: {base_efficiency}")
    
    coeff = abs(temp_coefficient)
    
    # Calculate degrees above STC rating temp (never negative)
    temp_delta = (temp_series - stc_temp).clip(lower=0.0)
    
    # Calculate derated efficiency with floor of 0.0
    adjusted_eff = (base_efficiency * (1.0 - coeff * temp_delta)).clip(lower=0.0)
    adjusted_eff.name = "Adjusted_Efficiency"
    return adjusted_eff


def calculate_daily_yield(
    irradiance_series: pd.Series,
    area: float,
    adjusted_efficiency: pd.Series
) -> pd.Series:
    """
    Calculate daily energy yield in kilowatt-hours (kWh).

    Formula:
        Yield (kWh) = Irradiance (kWh/m^2/day) * Area (m^2) * Adjusted_Efficiency

    Parameters:
    -----------
    irradiance_series : pd.Series
        Surface solar irradiance in kWh/m^2/day (e.g., NASA POWER 'ALLSKY_SFC_SW_DWN').
    area : float
        Total solar panel surface area in square meters (m^2).
    adjusted_efficiency : pd.Series
        Daily adjusted efficiency as a decimal.

    Returns:
    --------
    pd.Series
        Daily energy yield in kWh (same index as irradiance_series).
    """
    if area <= 0.0:
        raise ValueError(f"Panel area must be greater than 0. Received: {area}")

    daily_yield = (irradiance_series.clip(lower=0.0) * area * adjusted_efficiency).clip(lower=0.0)
    daily_yield.name = "Daily_Yield_kWh"
    return daily_yield


def compute_solar_metrics(
    df: pd.DataFrame,
    area: float,
    base_efficiency: float,
    temp_coefficient: float,
    noct: float = 45.0,
) -> pd.DataFrame:
    """
    Augment a meteorological DataFrame with NOCT-estimated cell temperature,
    daily adjusted efficiency, and energy yield.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'ALLSKY_SFC_SW_DWN' and 'T2M' columns.
    area : float
        Panel area in m^2.
    base_efficiency : float
        Base efficiency as a decimal (e.g. 0.20 for 20%).
    temp_coefficient : float
        Temperature coefficient as a decimal per °C (e.g. 0.0035 for 0.35%/°C).
    noct : float, default 45.0
        Nominal Operating Cell Temperature (°C) at 800 W/m^2 and 20°C ambient air.

    Returns:
    --------
    pd.DataFrame
        A copy of df with added columns:
        - 'Cell_Temp_C'
        - 'Adjusted_Efficiency'
        - 'Daily_Yield_kWh'
    """
    required_cols = {"ALLSKY_SFC_SW_DWN", "T2M"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    result_df = df.copy()
    result_df["Cell_Temp_C"] = estimate_cell_temperature(
        ambient_temp_series=result_df["T2M"],
        irradiance_series=result_df["ALLSKY_SFC_SW_DWN"],
        noct=noct,
    )
    result_df["Adjusted_Efficiency"] = calculate_adjusted_efficiency(
        temp_series=result_df["Cell_Temp_C"],
        base_efficiency=base_efficiency,
        temp_coefficient=temp_coefficient,
    )
    result_df["Daily_Yield_kWh"] = calculate_daily_yield(
        irradiance_series=result_df["ALLSKY_SFC_SW_DWN"],
        area=area,
        adjusted_efficiency=result_df["Adjusted_Efficiency"],
    )
    return result_df


def compute_forecasted_yield(
    forecast_df: pd.DataFrame,
    area: float,
    base_efficiency: float,
    temp_coefficient: float,
    noct: float = 45.0,
) -> pd.DataFrame:
    """
    Transform a forecasted weather DataFrame into projected daily energy yields
    (expected, conservative lower, and optimistic upper scenarios) incorporating
    NOCT solar cell temperature derating.

    Parameters:
    -----------
    forecast_df : pd.DataFrame
        DataFrame with columns 'irradiance_pred', 'irradiance_lower',
        'irradiance_upper', and 'temp_pred'.
    area : float
        Total solar panel surface area in m^2.
    base_efficiency : float
        Base efficiency as a decimal (e.g. 0.20 for 20%).
    temp_coefficient : float
        Temperature coefficient as a decimal per °C (e.g. 0.0035 for 0.35%/°C).
    noct : float, default 45.0
        Nominal Operating Cell Temperature (°C) at 800 W/m^2 and 20°C ambient air.

    Returns:
    --------
    pd.DataFrame
        A copy of forecast_df with added columns:
        - 'Cell_Temp_C'
        - 'Adjusted_Efficiency'
        - 'yield_pred' (kWh/day)
        - 'yield_lower' (kWh/day)
        - 'yield_upper' (kWh/day)
    """
    required_cols = {"irradiance_pred", "irradiance_lower", "irradiance_upper", "temp_pred"}
    if not required_cols.issubset(forecast_df.columns):
        missing = required_cols - set(forecast_df.columns)
        raise ValueError(f"Forecast DataFrame is missing required columns: {missing}")

    result_df = forecast_df.copy()
    result_df["Cell_Temp_C"] = estimate_cell_temperature(
        ambient_temp_series=result_df["temp_pred"],
        irradiance_series=result_df["irradiance_pred"],
        noct=noct,
    )
    result_df["Adjusted_Efficiency"] = calculate_adjusted_efficiency(
        temp_series=result_df["Cell_Temp_C"],
        base_efficiency=base_efficiency,
        temp_coefficient=temp_coefficient,
    )

    result_df["yield_pred"] = calculate_daily_yield(
        irradiance_series=result_df["irradiance_pred"],
        area=area,
        adjusted_efficiency=result_df["Adjusted_Efficiency"],
    )
    result_df["yield_lower"] = calculate_daily_yield(
        irradiance_series=result_df["irradiance_lower"],
        area=area,
        adjusted_efficiency=result_df["Adjusted_Efficiency"],
    )
    result_df["yield_upper"] = calculate_daily_yield(
        irradiance_series=result_df["irradiance_upper"],
        area=area,
        adjusted_efficiency=result_df["Adjusted_Efficiency"],
    )
    return result_df


def calculate_financial_roi(
    annual_yield_kwh: float,
    electricity_rate: float,
    yield_lower_kwh: float | None = None,
    yield_upper_kwh: float | None = None,
    installation_cost: float | None = None,
) -> dict[str, float | None]:
    """
    Calculate projected financial savings and optional capital payback / ROI metrics.

    Parameters:
    -----------
    annual_yield_kwh : float
        Expected annual solar energy generation in kWh.
    electricity_rate : float
        Retail electricity price in USD per kWh ($/kWh).
    yield_lower_kwh : float | None, optional
        Conservative (lower 80% prediction bound) annual yield in kWh.
    yield_upper_kwh : float | None, optional
        Optimistic (upper 80% prediction bound) annual yield in kWh.
    installation_cost : float | None, optional
        Net solar system installation cost in USD ($). Pass None when disabled.

    Returns:
    --------
    dict[str, float | None]
        Financial metrics dictionary containing:
        - 'annual_savings': Expected annual savings ($)
        - 'monthly_avg_savings': Average monthly savings ($)
        - 'savings_lower': Conservative annual savings ($) or None
        - 'savings_upper': Optimistic annual savings ($) or None
        - 'installation_cost': Installation cost ($) or None
        - 'payback_years': Expected simple payback period (years) or None
        - 'payback_fastest_years': Optimistic payback period (years) or None
        - 'payback_slowest_years': Conservative payback period (years) or None
        - 'annual_roi_pct': Simple annual return on investment (%) or None
    """
    if annual_yield_kwh < 0.0:
        raise ValueError(f"annual_yield_kwh cannot be negative. Received: {annual_yield_kwh}")
    if electricity_rate < 0.0:
        raise ValueError(f"electricity_rate cannot be negative. Received: {electricity_rate}")
    if installation_cost is not None and installation_cost < 0.0:
        raise ValueError(f"installation_cost cannot be negative. Received: {installation_cost}")

    annual_savings = float(annual_yield_kwh * electricity_rate)
    monthly_avg_savings = annual_savings / 12.0
    savings_lower = float(yield_lower_kwh * electricity_rate) if yield_lower_kwh is not None else None
    savings_upper = float(yield_upper_kwh * electricity_rate) if yield_upper_kwh is not None else None

    payback_years: float | None = None
    payback_fastest_years: float | None = None
    payback_slowest_years: float | None = None
    annual_roi_pct: float | None = None

    if installation_cost is not None:
        if installation_cost == 0.0:
            payback_years = 0.0
            payback_fastest_years = 0.0 if savings_upper is not None else None
            payback_slowest_years = 0.0 if savings_lower is not None else None
        else:
            annual_roi_pct = (annual_savings / installation_cost) * 100.0
            if annual_savings > 0.0:
                payback_years = installation_cost / annual_savings
            if savings_upper is not None and savings_upper > 0.0:
                payback_fastest_years = installation_cost / savings_upper
            if savings_lower is not None and savings_lower > 0.0:
                payback_slowest_years = installation_cost / savings_lower

    return {
        "annual_savings": annual_savings,
        "monthly_avg_savings": monthly_avg_savings,
        "savings_lower": savings_lower,
        "savings_upper": savings_upper,
        "installation_cost": float(installation_cost) if installation_cost is not None else None,
        "payback_years": payback_years,
        "payback_fastest_years": payback_fastest_years,
        "payback_slowest_years": payback_slowest_years,
        "annual_roi_pct": annual_roi_pct,
    }


def aggregate_monthly_forecast(
    forecast_yield_df: pd.DataFrame,
    electricity_rate: float,
) -> pd.DataFrame:
    """
    Aggregate a 365-day daily forecasted yield DataFrame into a 12-month
    (Jan-Dec) energy and financial savings profile.

    Grouping by calendar month (1..12) across a 365-day horizon avoids
    partial-month boundary artifacts at the start and end dates while ensuring
    monthly totals sum identically to the 365-day annual projection.

    Parameters:
    -----------
    forecast_yield_df : pd.DataFrame
        DataFrame with DatetimeIndex and columns 'yield_pred', 'yield_lower',
        and 'yield_upper'.
    electricity_rate : float
        Retail electricity price in USD per kWh ($/kWh).

    Returns:
    --------
    pd.DataFrame
        12-row DataFrame (where months are present) with columns:
        - 'Month': Short month label ('Jan'..'Dec')
        - 'Days': Number of forecasted days in that month
        - 'yield_pred': Expected monthly generation (kWh)
        - 'yield_lower': Conservative monthly generation (kWh)
        - 'yield_upper': Optimistic monthly generation (kWh)
        - 'savings_pred': Expected monthly savings ($)
        - 'savings_lower': Conservative monthly savings ($)
        - 'savings_upper': Optimistic monthly savings ($)
    """
    required_cols = {"yield_pred", "yield_lower", "yield_upper"}
    if not required_cols.issubset(forecast_yield_df.columns):
        missing = required_cols - set(forecast_yield_df.columns)
        raise ValueError(f"Forecast yield DataFrame is missing required columns: {missing}")
    if electricity_rate < 0.0:
        raise ValueError(f"electricity_rate cannot be negative. Received: {electricity_rate}")

    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }

    grouped = (
        forecast_yield_df.groupby(forecast_yield_df.index.month)
        .agg(
            Days=("yield_pred", "count"),
            yield_pred=("yield_pred", "sum"),
            yield_lower=("yield_lower", "sum"),
            yield_upper=("yield_upper", "sum"),
        )
        .sort_index()
    )

    grouped.insert(0, "Month", [month_names[m] for m in grouped.index])
    grouped["savings_pred"] = grouped["yield_pred"] * electricity_rate
    grouped["savings_lower"] = grouped["yield_lower"] * electricity_rate
    grouped["savings_upper"] = grouped["yield_upper"] * electricity_rate

    return grouped.reset_index(drop=True)


