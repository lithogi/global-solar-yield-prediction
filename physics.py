import math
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
    annual_degradation: float = 0.0,
) -> pd.DataFrame:
    """
    Transform a forecasted weather DataFrame into projected daily energy yields
    (expected, conservative lower, and optimistic upper scenarios) incorporating
    NOCT solar cell temperature derating and optional compound panel degradation.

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
    annual_degradation : float, default 0.0
        Compound annual PV output degradation rate as a decimal (e.g. 0.005 for 0.5%/yr).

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
    if not (0.0 <= annual_degradation < 1.0):
        raise ValueError(f"annual_degradation must be in [0.0, 1.0). Received: {annual_degradation}")

    result_df = forecast_df.copy()
    result_df["Cell_Temp_C"] = estimate_cell_temperature(
        ambient_temp_series=result_df["temp_pred"],
        irradiance_series=result_df["irradiance_pred"],
        noct=noct,
    )
    adjusted_eff = calculate_adjusted_efficiency(
        temp_series=result_df["Cell_Temp_C"],
        base_efficiency=base_efficiency,
        temp_coefficient=temp_coefficient,
    )
    if annual_degradation > 0.0 and len(result_df) > 0:
        day_number = np.arange(1, len(result_df) + 1, dtype=float)
        degradation_factor = (1.0 - annual_degradation) ** (day_number / 365.0)
        adjusted_eff = adjusted_eff * degradation_factor
        adjusted_eff.name = "Adjusted_Efficiency"

    result_df["Adjusted_Efficiency"] = adjusted_eff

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


def _compute_payback_years(
    installation_cost: float,
    year1_savings: float,
    annual_degradation: float = 0.0,
) -> float | None:
    """
    Compute undiscounted payback period (years), interpolating linearly within
    the crossover year when compound annual panel degradation is active.
    """
    if installation_cost == 0.0:
        return 0.0
    if year1_savings <= 0.0:
        return None
    if annual_degradation <= 0.0:
        return float(installation_cost / year1_savings)

    max_lifetime_inflow = year1_savings / annual_degradation
    if installation_cost >= max_lifetime_inflow * (1.0 - 1e-12):
        return None

    exact_exp_years = math.log(1.0 - (annual_degradation * installation_cost) / year1_savings) / math.log(
        1.0 - annual_degradation
    )
    m_year = max(1, int(math.ceil(exact_exp_years - 1e-12)))
    cum_prev = year1_savings * (1.0 - ((1.0 - annual_degradation) ** (m_year - 1))) / annual_degradation
    year_m_cash = year1_savings * ((1.0 - annual_degradation) ** (m_year - 1))
    return float((m_year - 1) + (installation_cost - cum_prev) / year_m_cash)


def calculate_financial_roi(
    annual_yield_kwh: float,
    electricity_rate: float,
    yield_lower_kwh: float | None = None,
    yield_upper_kwh: float | None = None,
    installation_cost: float | None = None,
    annual_degradation: float = 0.0,
) -> dict[str, float | None]:
    """
    Calculate projected financial savings and optional capital payback / ROI metrics.

    Parameters:
    -----------
    annual_yield_kwh : float
        Expected Year-1 solar energy generation in kWh.
    electricity_rate : float
        Retail electricity price in USD per kWh ($/kWh).
    yield_lower_kwh : float | None, optional
        Conservative (lower 80% prediction bound) Year-1 yield in kWh.
    yield_upper_kwh : float | None, optional
        Optimistic (upper 80% prediction bound) Year-1 yield in kWh.
    installation_cost : float | None, optional
        Net solar system installation cost in USD ($). Pass None when disabled.
    annual_degradation : float, default 0.0
        Compound annual PV output degradation rate as a decimal (e.g. 0.005 for 0.5%/yr).

    Returns:
    --------
    dict[str, float | None]
        Financial metrics dictionary containing:
        - 'annual_savings': Expected Year-1 annual savings ($)
        - 'monthly_avg_savings': Average Year-1 monthly savings ($)
        - 'savings_lower': Conservative Year-1 annual savings ($) or None
        - 'savings_upper': Optimistic Year-1 annual savings ($) or None
        - 'installation_cost': Installation cost ($) or None
        - 'payback_years': Expected simple payback period (years) or None
        - 'payback_fastest_years': Optimistic payback period (years) or None
        - 'payback_slowest_years': Conservative payback period (years) or None
        - 'annual_roi_pct': Year-1 simple annual return on investment (%) or None
    """
    if annual_yield_kwh < 0.0:
        raise ValueError(f"annual_yield_kwh cannot be negative. Received: {annual_yield_kwh}")
    if electricity_rate < 0.0:
        raise ValueError(f"electricity_rate cannot be negative. Received: {electricity_rate}")
    if installation_cost is not None and installation_cost < 0.0:
        raise ValueError(f"installation_cost cannot be negative. Received: {installation_cost}")
    if not (0.0 <= annual_degradation < 1.0):
        raise ValueError(f"annual_degradation must be in [0.0, 1.0). Received: {annual_degradation}")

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
            payback_years = _compute_payback_years(installation_cost, annual_savings, annual_degradation)
            if savings_upper is not None:
                payback_fastest_years = _compute_payback_years(
                    installation_cost, savings_upper, annual_degradation
                )
            if savings_lower is not None:
                payback_slowest_years = _compute_payback_years(
                    installation_cost, savings_lower, annual_degradation
                )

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


_Z_80_TWO_SIDED: float = 1.2815515655446004  # 90th percentile standard normal quantile (80% interval)


def _ar1_sum_variance_factor(n_days: int, rho1: float) -> float:
    """
    Exact finite-sample variance inflation factor for the sum of `n_days`
    consecutive observations from an AR(1) process with lag-1 correlation `rho1`.
    """
    if n_days <= 1 or rho1 <= 0.0:
        return 1.0
    r = min(float(rho1), 0.75)
    omr = 1.0 - r
    return float(1.0 + (2.0 * r / omr) * (1.0 - (1.0 - (r ** n_days)) / (n_days * omr)))


def calibrate_persistence_metrics(historical_df: pd.DataFrame | None = None) -> dict[str, float]:
    """
    Estimate synoptic daily weather persistence (lag-1 autocorrelation `rho1`),
    excess low-frequency inter-annual climate variability (`sigma_regime`), and
    long-term resource/model estimation uncertainty (`sigma_model`) from
    historical NASA POWER daily irradiance records.
    """
    default_metrics = {
        "rho1": 0.30,
        "sigma_regime": 0.030,
        "sigma_model": 0.032,
    }
    if historical_df is None or "ALLSKY_SFC_SW_DWN" not in historical_df.columns:
        return default_metrics

    irr = historical_df["ALLSKY_SFC_SW_DWN"].dropna().astype(float).clip(lower=0.0)
    n_obs = len(irr)
    if n_obs < 14:
        return default_metrics

    idx = pd.to_datetime(irr.index)
    doy_attr = "day_of_year" if hasattr(idx, "day_of_year") else "dayofyear"
    doy = getattr(idx, doy_attr).to_numpy(dtype=float)
    omega = 2.0 * np.pi / 365.25

    # Deseasonalize daily irradiance via 2-harmonic annual Fourier regression
    design = np.column_stack(
        [
            np.ones(n_obs),
            np.cos(omega * doy),
            np.sin(omega * doy),
            np.cos(2.0 * omega * doy),
            np.sin(2.0 * omega * doy),
        ]
    )
    beta, _, _, _ = np.linalg.lstsq(design, irr.to_numpy(), rcond=None)
    residuals = irr.to_numpy() - (design @ beta)

    # Compute lag-1 autocorrelation strictly across contiguous calendar days
    is_adjacent = (idx[1:] - idx[:-1]) == pd.Timedelta(days=1)
    rho1 = 0.30
    if np.sum(is_adjacent) >= 10:
        prev_res = residuals[:-1][is_adjacent]
        curr_res = residuals[1:][is_adjacent]
        if np.std(prev_res) > 1e-8 and np.std(curr_res) > 1e-8:
            corr_val = float(np.corrcoef(prev_res, curr_res)[0, 1])
            if np.isfinite(corr_val):
                rho1 = float(np.clip(corr_val, 0.0, 0.75))

    # Empirical Bayes estimation of inter-annual climate variance and baseline model error
    k_eff = max(1.0, n_obs / 365.0)
    n_full_years = n_obs // 365
    mean_irr = float(irr.mean())

    sigma_inter = 0.040
    sigma_regime = 0.030

    if n_full_years >= 2 and mean_irr > 1e-6:
        trimmed = irr.to_numpy()[-n_full_years * 365 :].reshape(n_full_years, 365)
        yearly_means = trimmed.mean(axis=1)
        cv_emp = float(np.std(yearly_means, ddof=1) / mean_irr)

        ar1_annual_var = (
            _ar1_sum_variance_factor(365, rho1) * float(np.var(residuals, ddof=1)) / (365.0 * (mean_irr ** 2))
        )
        excess_regime_var = max(0.0, (cv_emp ** 2) - ar1_annual_var)

        eb_weight = (n_full_years - 1.0) / ((n_full_years - 1.0) + 3.0)
        sigma_inter = float(
            np.clip(np.sqrt(eb_weight * (cv_emp ** 2) + (1.0 - eb_weight) * (0.040 ** 2)), 0.025, 0.10)
        )
        sigma_regime = float(
            np.clip(np.sqrt(eb_weight * excess_regime_var + (1.0 - eb_weight) * (0.030 ** 2)), 0.015, 0.08)
        )

    # Long-term mean estimation error shrinks with sqrt(k_eff), floored by 2.5% satellite GHI uncertainty
    sigma_model = float(np.sqrt((sigma_inter ** 2) / k_eff + (0.025 ** 2)))

    return {
        "rho1": rho1,
        "sigma_regime": sigma_regime,
        "sigma_model": sigma_model,
    }


def _calibrate_period_yield_bounds(
    pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    persistence_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Propagate daily 80% yield uncertainty across a multi-day aggregation period
    using AR(1)-inflated quadrature combined with inter-annual climate and
    long-term resource estimation variance.
    """
    metrics = persistence_metrics or calibrate_persistence_metrics(None)
    rho1 = float(metrics.get("rho1", 0.30))
    sigma_regime = float(metrics.get("sigma_regime", 0.030))
    sigma_model = float(metrics.get("sigma_model", 0.032))

    pred_clean = np.maximum(0.0, np.asarray(pred, dtype=float))
    lower_clean = np.clip(np.asarray(lower, dtype=float), 0.0, pred_clean)
    upper_clean = np.maximum(pred_clean, np.asarray(upper, dtype=float))

    n_days = len(pred_clean)
    y_hat = float(pred_clean.sum())
    if n_days == 0:
        return {
            "yield_pred": 0.0,
            "yield_lower": 0.0,
            "yield_upper": 0.0,
            "weather_half_lower": 0.0,
            "weather_half_upper": 0.0,
            "model_half_lower": 0.0,
            "model_half_upper": 0.0,
        }

    delta_minus = pred_clean - lower_clean
    delta_plus = upper_clean - pred_clean
    linear_cap_minus = float(delta_minus.sum())
    linear_cap_plus = float(delta_plus.sum())

    ar1_factor = _ar1_sum_variance_factor(n_days, rho1)
    synoptic_minus = float(np.sqrt(ar1_factor * np.sum(delta_minus ** 2)))
    synoptic_plus = float(np.sqrt(ar1_factor * np.sum(delta_plus ** 2)))

    regime_half = _Z_80_TWO_SIDED * sigma_regime * y_hat * float(np.sqrt(n_days / 365.0))
    model_half = _Z_80_TWO_SIDED * sigma_model * y_hat

    if linear_cap_minus <= 1e-12:
        w_minus, m_minus, eff_minus = 0.0, 0.0, 0.0
    else:
        w_raw_minus = float(np.sqrt(synoptic_minus ** 2 + regime_half ** 2))
        m_raw_minus = model_half
        raw_total_minus = float(np.sqrt(w_raw_minus ** 2 + m_raw_minus ** 2))
        eff_minus = min(raw_total_minus, linear_cap_minus, y_hat)
        scale_m = (eff_minus / raw_total_minus) if raw_total_minus > 0.0 else 0.0
        w_minus = w_raw_minus * scale_m
        m_minus = m_raw_minus * scale_m

    if linear_cap_plus <= 1e-12:
        w_plus, m_plus, eff_plus = 0.0, 0.0, 0.0
    else:
        w_raw_plus = float(np.sqrt(synoptic_plus ** 2 + regime_half ** 2))
        m_raw_plus = model_half
        raw_total_plus = float(np.sqrt(w_raw_plus ** 2 + m_raw_plus ** 2))
        eff_plus = min(raw_total_plus, linear_cap_plus)
        scale_p = (eff_plus / raw_total_plus) if raw_total_plus > 0.0 else 0.0
        w_plus = w_raw_plus * scale_p
        m_plus = m_raw_plus * scale_p

    return {
        "yield_pred": y_hat,
        "yield_lower": max(0.0, y_hat - eff_minus),
        "yield_upper": y_hat + eff_plus,
        "weather_half_lower": w_minus,
        "weather_half_upper": w_plus,
        "model_half_lower": m_minus,
        "model_half_upper": m_plus,
    }


def compute_calibrated_annual_yield(
    forecast_yield_df: pd.DataFrame,
    historical_df: pd.DataFrame | None = None,
    persistence_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Compute expected annual solar yield and autocorrelation-calibrated 80%
    (P10/P90) annual bounds, decomposed into transient inter-annual weather
    uncertainty and systematic long-term resource uncertainty.
    """
    required_cols = {"yield_pred", "yield_lower", "yield_upper"}
    if not required_cols.issubset(forecast_yield_df.columns):
        missing = required_cols - set(forecast_yield_df.columns)
        raise ValueError(f"Forecast yield DataFrame is missing required columns: {missing}")

    metrics = (
        persistence_metrics
        if persistence_metrics is not None
        else calibrate_persistence_metrics(historical_df)
    )
    res = _calibrate_period_yield_bounds(
        pred=forecast_yield_df["yield_pred"].to_numpy(),
        lower=forecast_yield_df["yield_lower"].to_numpy(),
        upper=forecast_yield_df["yield_upper"].to_numpy(),
        persistence_metrics=metrics,
    )
    return {
        "annual_pred_kwh": res["yield_pred"],
        "annual_lower_kwh": res["yield_lower"],
        "annual_upper_kwh": res["yield_upper"],
        "weather_half_lower_kwh": res["weather_half_lower"],
        "weather_half_upper_kwh": res["weather_half_upper"],
        "model_half_lower_kwh": res["model_half_lower"],
        "model_half_upper_kwh": res["model_half_upper"],
    }


def aggregate_monthly_forecast(
    forecast_yield_df: pd.DataFrame,
    electricity_rate: float,
    persistence_metrics: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Aggregate a 365-day daily forecasted yield DataFrame into a chronological
    12-month energy and financial savings profile with autocorrelation-calibrated
    80% monthly uncertainty bounds.

    Grouping by calendar month (1..12) across a 365-day horizon avoids
    partial-month boundary stubs at the start and end dates while ensuring
    expected monthly totals sum identically to the 365-day annual projection.
    """
    required_cols = {"yield_pred", "yield_lower", "yield_upper"}
    if not required_cols.issubset(forecast_yield_df.columns):
        missing = required_cols - set(forecast_yield_df.columns)
        raise ValueError(f"Forecast yield DataFrame is missing required columns: {missing}")
    if electricity_rate < 0.0:
        raise ValueError(f"electricity_rate cannot be negative. Received: {electricity_rate}")

    if forecast_yield_df.empty:
        return pd.DataFrame(
            columns=[
                "Month",
                "Days",
                "yield_pred",
                "yield_lower",
                "yield_upper",
                "savings_pred",
                "savings_lower",
                "savings_upper",
            ]
        )

    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }

    metrics = persistence_metrics or calibrate_persistence_metrics(None)
    working = forecast_yield_df.copy()
    working["_ts"] = pd.to_datetime(working.index)

    rows: list[dict[str, object]] = []
    for month_num, grp in working.groupby(working.index.month):
        bounds = _calibrate_period_yield_bounds(
            pred=grp["yield_pred"].to_numpy(),
            lower=grp["yield_lower"].to_numpy(),
            upper=grp["yield_upper"].to_numpy(),
            persistence_metrics=metrics,
        )
        rows.append(
            {
                "_month_num": int(month_num),
                "_median_date": grp["_ts"].median(),
                "Days": int(len(grp)),
                "yield_pred": bounds["yield_pred"],
                "yield_lower": bounds["yield_lower"],
                "yield_upper": bounds["yield_upper"],
            }
        )

    grouped = pd.DataFrame(rows).sort_values("_median_date").reset_index(drop=True)
    grouped.insert(
        0,
        "Month",
        [
            f"{month_names[int(m)]} '{int(dt.year) % 100:02d}"
            for m, dt in zip(grouped["_month_num"], grouped["_median_date"])
        ],
    )
    grouped = grouped.drop(columns=["_month_num", "_median_date"])
    grouped["savings_pred"] = grouped["yield_pred"] * electricity_rate
    grouped["savings_lower"] = grouped["yield_lower"] * electricity_rate
    grouped["savings_upper"] = grouped["yield_upper"] * electricity_rate

    return grouped


def format_energy(kwh_val: float) -> str:
    """Format kWh values cleanly into kWh or MWh depending on scale."""
    if abs(kwh_val) >= 1000.0:
        return f"{kwh_val / 1000.0:,.2f} MWh"
    return f"{kwh_val:,.1f} kWh"



