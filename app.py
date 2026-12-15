import html
import importlib
import inspect
import re
import streamlit as st
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from data_loader import fetch_nasa_data, normalize_longitude, reverse_geocode_location
import physics

if (
    not hasattr(physics, "compute_calibrated_annual_yield")
    or "annual_degradation" not in inspect.signature(physics.calculate_financial_roi).parameters
):
    importlib.reload(physics)

from physics import (
    compute_solar_metrics,
    compute_forecasted_yield,
    calculate_financial_roi,
    calibrate_persistence_metrics,
    compute_calibrated_annual_yield,
    aggregate_monthly_forecast,
)
from forecaster import forecast_solar_weather

# 1. Set up the Streamlit page layout
st.set_page_config(page_title="Solar Yield Predictor", layout="wide")
st.title("☀️ Global Solar Yield Predictor")
st.markdown(
    "Click anywhere on the map to capture coordinates, model thermodynamic panel losses from NASA "
    "meteorological records, and forecast 1-year energy yield and financial ROI."
)

# Sidebar: Quick Presets, System Configuration & Financial ROI
SYSTEM_PRESETS: dict[str, dict[str, str | float]] = {
    "home": {"label": "Home", "area": 25.0, "cost": 7500.0},
    "small_business": {"label": "Small Business", "area": 50.0, "cost": 15000.0},
    "commercial": {"label": "Commercial", "area": 250.0, "cost": 65000.0},
}


def _matching_preset(area: float, cost: float) -> str | None:
    """Return the preset key when area and installation cost match a tier, else None."""
    for preset_key, cfg in SYSTEM_PRESETS.items():
        if abs(area - float(cfg["area"])) < 1e-6 and abs(cost - float(cfg["cost"])) < 1e-6:
            return preset_key
    return None


if "panel_area_input" not in st.session_state:
    st.session_state["panel_area_input"] = float(SYSTEM_PRESETS["small_business"]["area"])
if "installation_cost_input" not in st.session_state:
    st.session_state["installation_cost_input"] = float(SYSTEM_PRESETS["small_business"]["cost"])
if "system_preset" not in st.session_state:
    st.session_state["system_preset"] = _matching_preset(
        float(st.session_state["panel_area_input"]),
        float(st.session_state["installation_cost_input"]),
    )


def _on_preset_change() -> None:
    selected = st.session_state.get("system_preset")
    if selected in SYSTEM_PRESETS:
        st.session_state["panel_area_input"] = float(SYSTEM_PRESETS[selected]["area"])
        st.session_state["installation_cost_input"] = float(SYSTEM_PRESETS[selected]["cost"])
    else:
        st.session_state["system_preset"] = _matching_preset(
            float(st.session_state.get("panel_area_input", 50.0)),
            float(st.session_state.get("installation_cost_input", 15000.0)),
        )


def _sync_preset_from_inputs() -> None:
    st.session_state["system_preset"] = _matching_preset(
        float(st.session_state.get("panel_area_input", 50.0)),
        float(st.session_state.get("installation_cost_input", 15000.0)),
    )


st.sidebar.selectbox(
    "System Scale Preset",
    options=list(SYSTEM_PRESETS.keys()),
    format_func=lambda key: str(SYSTEM_PRESETS[key]["label"]),
    placeholder="Custom configuration",
    filter_mode=None,
    key="system_preset",
    on_change=_on_preset_change,
    help="Snap panel area and installation cost to typical residential or commercial tiers.",
)

st.sidebar.divider()
st.sidebar.header("Solar Panel Configuration")
panel_area = float(
    st.sidebar.number_input(
        "Panel Area (m²)",
        min_value=1.0,
        max_value=100000.0,
        step=5.0,
        key="panel_area_input",
        on_change=_sync_preset_from_inputs,
        help="Active PV surface area. A typical home roof array is 20–40 m².",
    )
)

base_efficiency_pct = st.sidebar.slider(
    "Base Efficiency (%)",
    min_value=5.0,
    max_value=30.0,
    value=20.0,
    step=0.5,
    help="Rated conversion efficiency at 25°C (modern panels: 19–22%).",
)

temp_coefficient_pct = st.sidebar.slider(
    "Temperature Coefficient (% / °C)",
    min_value=0.0,
    max_value=1.0,
    value=0.35,
    step=0.01,
    help="Relative efficiency lost per °C above 25°C cell temp (typical: 0.30–0.45%).",
)

apply_degradation = st.sidebar.checkbox(
    "Apply 0.5%/yr panel degradation",
    value=False,
    key="apply_degradation",
    help=(
        "Models typical tier-1 PV output decay of 0.5% per year across forecasted yield, "
        "ROI, payback period, and 25-year cash flow (~88.5% output by Year 25)."
    ),
)
annual_degradation_rate = 0.005 if apply_degradation else 0.0

nameplate_kwp = panel_area * (float(base_efficiency_pct) / 100.0)
if nameplate_kwp >= 1000.0:
    capacity_str = f"{nameplate_kwp / 1000.0:,.2f} MWp"
elif nameplate_kwp < 1.0:
    capacity_str = f"{nameplate_kwp:,.2f} kWp"
else:
    capacity_str = f"{nameplate_kwp:,.1f} kWp"
approx_panels = max(1, round(panel_area / 2.0))
panel_word = "panel" if approx_panels == 1 else "panels"
st.sidebar.caption(
    f"Equivalent to a **{capacity_str}** nameplate system (~{approx_panels:,} {panel_word} at 2 m² each)."
)

# Sidebar: Financial & ROI Parameters (Phase 5)
st.sidebar.divider()
st.sidebar.header("Financial & ROI Calculator")

electricity_rate = st.sidebar.number_input(
    "Electricity Rate ($ / kWh)",
    min_value=0.0,
    max_value=5.0,
    value=0.16,
    step=0.01,
    format="%.2f",
    help="Retail grid tariff per kWh used to value your generated solar power.",
)

installation_cost = float(
    st.sidebar.number_input(
        "Estimated Installation Cost ($)",
        min_value=0.0,
        max_value=10000000.0,
        step=500.0,
        format="%.0f",
        key="installation_cost_input",
        on_change=_sync_preset_from_inputs,
        help="Net upfront system cost after any rebates or tax credits.",
    )
)


@st.cache_data(show_spinner=False)
def get_cached_nasa_data(lat: float, lon: float, years: int = 5) -> pd.DataFrame:
    return fetch_nasa_data(lat=lat, lon=lon, years=years)


@st.cache_data(show_spinner=False)
def get_cached_solar_forecast(df: pd.DataFrame, periods: int = 365) -> pd.DataFrame:
    return forecast_solar_weather(df=df, periods=periods)


@st.cache_data(show_spinner=False, ttl=86400)
def _get_cached_location_name(lat: float, lon: float) -> str:
    return reverse_geocode_location(lat=lat, lon=lon)


def resolve_location_name(lat: float, lon: float) -> str | None:
    """Resolve a human-readable location string while leaving transient network errors uncached."""
    try:
        return _get_cached_location_name(round(lat, 4), round(lon, 4))
    except Exception:
        return None


def format_energy(kwh_val: float) -> str:
    """Format kWh values cleanly into kWh or MWh depending on scale."""
    if abs(kwh_val) >= 1000.0:
        return f"{kwh_val / 1000.0:,.2f} MWh"
    return f"{kwh_val:,.1f} kWh"


def format_currency(val: float) -> str:
    """Format USD KPI values cleanly without false-precision cents at larger scales."""
    if abs(val) >= 1_000_000.0:
        return f"${val / 1_000_000.0:,.2f}M"
    if abs(val) >= 100.0:
        return f"${val:,.0f}"
    return f"${val:,.2f}"


def format_compact_currency(val: float) -> str:
    """Compact USD formatting for side-by-side range bounds to prevent card truncation."""
    if abs(val) >= 1_000_000.0:
        return f"${val / 1_000_000.0:,.2f}M"
    if abs(val) >= 10_000.0:
        return f"${val / 1_000.0:,.1f}k"
    return f"${val:,.0f}"


def create_combined_yield_chart(
    historical_df: pd.DataFrame,
    forecast_yield_df: pd.DataFrame,
    title: str,
) -> go.Figure:
    """
    Plot historical daily solar energy yield (faded daily + 30-day rolling trend)
    alongside the 365-day Prophet forecast and its 80% prediction interval envelope.
    """
    fig = go.Figure()

    hist_series = historical_df["Daily_Yield_kWh"]
    rolling_hist = hist_series.rolling(window=30, min_periods=1, center=True).mean()
    last_hist_date = hist_series.index[-1]

    fc_dates = forecast_yield_df.index
    fc_pred = forecast_yield_df["yield_pred"].values
    fc_lower = forecast_yield_df["yield_lower"].values
    fc_upper = forecast_yield_df["yield_upper"].values
    fc_bounds = np.stack([fc_lower, fc_upper], axis=-1)

    # Historical daily yield trace (faded background)
    fig.add_trace(
        go.Scatter(
            x=hist_series.index,
            y=hist_series.values,
            mode="lines",
            name="Daily Historical",
            line=dict(color="rgba(2, 132, 199, 0.28)", width=1.1),
            hovertemplate="Daily: <b>%{y:.2f} kWh</b><extra></extra>",
        )
    )

    # Historical 30-day centered rolling average
    fig.add_trace(
        go.Scatter(
            x=rolling_hist.index,
            y=rolling_hist.values,
            mode="lines",
            name="30-Day Rolling Avg",
            line=dict(color="#0284c7", width=2.4),
            hovertemplate="30d Avg: <b>%{y:.2f} kWh</b><extra></extra>",
        )
    )

    # Forecast upper bound (invisible anchor for shaded band)
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_upper,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Forecast lower bound filled to upper bound
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_lower,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.22)",
            name="80% Prediction Interval",
            hoverinfo="skip",
        )
    )

    # Forecast expected yield trace
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_pred,
            mode="lines",
            name="1-Year Forecast",
            line=dict(color="#10b981", width=2.3),
            customdata=fc_bounds,
            hovertemplate=(
                "Forecast: <b>%{y:.2f} kWh</b> "
                "(%{customdata[0]:.1f}–%{customdata[1]:.1f} kWh)<extra></extra>"
            ),
        )
    )

    min_date = hist_series.index.min()
    max_date = forecast_yield_df.index.max()
    # Default view: trailing 365 days of history + 365 days of forecast for readable comparison
    default_start = max(min_date, last_hist_date - pd.Timedelta(days=365))
    split_date_str = last_hist_date.strftime("%Y-%m-%d")

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=15),
            x=0.0,
            y=0.98,
            xanchor="left",
            yanchor="top",
            pad=dict(b=15),
        ),
        margin=dict(l=50, r=25, t=85, b=35),
        height=410,
        hovermode="x unified",
        xaxis=dict(
            type="date",
            hoverformat="%b %d, %Y",
            range=[default_start.strftime("%Y-%m-%d"), max_date.strftime("%Y-%m-%d")],
            minallowed=min_date,
            maxallowed=max_date,
            rangeselector=dict(
                x=0.0,
                xanchor="left",
                y=1.04,
                buttons=[
                    dict(count=1, label="Forecast Only", step="year", stepmode="backward"),
                    dict(count=2, label="1Y Hist + Forecast", step="year", stepmode="backward"),
                    dict(count=3, label="2Y Hist + Forecast", step="year", stepmode="backward"),
                    dict(step="all", label="All"),
                ],
            ),
            rangeslider=dict(visible=False),
        ),
        yaxis=dict(title="Daily Energy Yield (kWh)", rangemode="tozero"),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
        shapes=[
            dict(
                type="line",
                xref="x",
                yref="paper",
                x0=split_date_str,
                x1=split_date_str,
                y0=0.0,
                y1=1.0,
                line=dict(color="#64748b", width=1.5, dash="dash"),
            )
        ],
        annotations=[
            dict(
                x=split_date_str,
                y=0.98,
                xref="x",
                yref="paper",
                text="Forecast Start",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                xshift=6,
                font=dict(size=11, color="#64748b"),
            )
        ],
    )
    return fig


def create_monthly_breakdown_chart(monthly_df: pd.DataFrame, electricity_rate: float) -> go.Figure:
    """
    Create a 12-month bar chart displaying projected monthly energy yield (kWh)
    with asymmetric 80% uncertainty bars and USD savings annotations.
    """
    fig = go.Figure()

    err_plus = (monthly_df["yield_upper"] - monthly_df["yield_pred"]).clip(lower=0.0)
    err_minus = (monthly_df["yield_pred"] - monthly_df["yield_lower"]).clip(lower=0.0)

    bar_labels = [f"${s:,.0f}" for s in monthly_df["savings_pred"]]
    custom_data = np.stack(
        [
            monthly_df["savings_pred"].values,
            monthly_df["savings_lower"].values,
            monthly_df["savings_upper"].values,
            monthly_df["yield_lower"].values,
            monthly_df["yield_upper"].values,
        ],
        axis=-1,
    )

    fig.add_trace(
        go.Bar(
            x=monthly_df["Month"],
            y=monthly_df["yield_pred"],
            name="Projected Monthly Yield",
            marker_color="#10b981",
            text=bar_labels if electricity_rate > 0 else None,
            textposition="outside",
            cliponaxis=False,
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color="rgba(100, 116, 139, 0.7)",
                thickness=1.5,
                width=4,
            ),
            customdata=custom_data,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Expected Yield: <b>%{y:,.1f} kWh</b> (%{customdata[3]:,.0f} – %{customdata[4]:,.0f} kWh)<br>"
                "Expected Savings: <b>$%{customdata[0]:,.0f}</b> ($%{customdata[1]:,.0f} – $%{customdata[2]:,.0f})"
                "<extra></extra>"
            ),
        )
    )

    max_y = float(monthly_df["yield_upper"].max()) if len(monthly_df) else 100.0
    fig.update_layout(
        title=dict(
            text="<b>Projected Monthly Energy Generation & Bill Savings (Next 12 Months)</b>",
            font=dict(size=15),
            x=0.0,
            y=0.98,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(l=50, r=25, t=70, b=35),
        height=390,
        xaxis=dict(title="Forecast Month"),
        yaxis=dict(title="Monthly Energy Yield (kWh)", range=[0, max_y * 1.16]),
        showlegend=False,
    )
    return fig


def _cumulative_cash_flow(
    installation_cost: float,
    year1_savings: float,
    horizon_years: int,
    annual_degradation: float,
) -> np.ndarray:
    """Compute cumulative net cash flow across years 0..horizon_years with compound annual degradation."""
    if horizon_years <= 0:
        return np.array([-installation_cost], dtype=float)
    t = np.arange(1, horizon_years + 1, dtype=float)
    yearly_cash = year1_savings * ((1.0 - annual_degradation) ** (t - 1.0))
    return np.concatenate([[-installation_cost], -installation_cost + np.cumsum(yearly_cash)])


def _cumulative_cash_flow_bounds(
    net_expected: np.ndarray,
    installation_cost: float,
    horizon_years: int,
    annual_degradation: float,
    weather_half_lower: float,
    weather_half_upper: float,
    model_half_lower: float,
    model_half_upper: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Propagate 1-year calibrated savings uncertainty across years 0..horizon_years:
    year-to-year weather variance scales as sqrt(sum(w_t^2)), while systematic
    long-term resource/model uncertainty scales as sum(w_t).
    """
    if horizon_years <= 0:
        base = np.array([-installation_cost], dtype=float)
        return base, base

    t = np.arange(1, horizon_years + 1, dtype=float)
    weights = (1.0 - annual_degradation) ** (t - 1.0)
    w1 = np.concatenate([[0.0], np.cumsum(weights)])
    w2 = np.concatenate([[0.0], np.sqrt(np.cumsum(weights ** 2))])

    half_lower = np.hypot(weather_half_lower * w2, model_half_lower * w1)
    half_upper = np.hypot(weather_half_upper * w2, model_half_upper * w1)

    net_lower = np.maximum(-installation_cost, net_expected - half_lower)
    net_upper = net_expected + half_upper
    return net_lower, net_upper


def create_payback_chart(
    installation_cost: float,
    annual_savings: float,
    savings_lower: float | None,
    savings_upper: float | None,
    horizon_years: int = 25,
    annual_degradation: float = 0.0,
    weather_savings_half_lower: float | None = None,
    weather_savings_half_upper: float | None = None,
    model_savings_half_lower: float | None = None,
    model_savings_half_upper: float | None = None,
) -> go.Figure:
    """
    Create a 25-year cumulative net cash flow chart illustrating the break-even
    payback crossover point, optional panel degradation, and calibrated 80% fan.
    """
    years = np.arange(0, horizon_years + 1)
    net_expected = _cumulative_cash_flow(
        installation_cost=installation_cost,
        year1_savings=annual_savings,
        horizon_years=horizon_years,
        annual_degradation=annual_degradation,
    )

    fig = go.Figure()

    if savings_lower is not None and savings_upper is not None:
        if (
            weather_savings_half_lower is not None
            and weather_savings_half_upper is not None
            and model_savings_half_lower is not None
            and model_savings_half_upper is not None
        ):
            net_lower, net_upper = _cumulative_cash_flow_bounds(
                net_expected=net_expected,
                installation_cost=installation_cost,
                horizon_years=horizon_years,
                annual_degradation=annual_degradation,
                weather_half_lower=weather_savings_half_lower,
                weather_half_upper=weather_savings_half_upper,
                model_half_lower=model_savings_half_lower,
                model_half_upper=model_savings_half_upper,
            )
        else:
            net_upper = _cumulative_cash_flow(
                installation_cost=installation_cost,
                year1_savings=savings_upper,
                horizon_years=horizon_years,
                annual_degradation=annual_degradation,
            )
            net_lower = _cumulative_cash_flow(
                installation_cost=installation_cost,
                year1_savings=savings_lower,
                horizon_years=horizon_years,
                annual_degradation=annual_degradation,
            )

        fig.add_trace(
            go.Scatter(
                x=years,
                y=net_upper,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=years,
                y=net_lower,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.18)",
                name="80% Cash Flow Range",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=years,
            y=net_expected,
            mode="lines",
            name="Expected Net Cash Flow",
            line=dict(color="#10b981", width=2.5),
            hovertemplate="Net Cash Flow: <b>$%{y:,.0f}</b><extra></extra>",
        )
    )

    # Interpolate continuous break-even crossover year where cumulative cash flow reaches $0
    crossover_indices = np.where(net_expected >= 0.0)[0]
    if len(crossover_indices) > 0:
        idx = int(crossover_indices[0])
        if idx == 0:
            breakeven_year = 0.0
        else:
            prev_val = float(net_expected[idx - 1])
            curr_val = float(net_expected[idx])
            denom = curr_val - prev_val
            breakeven_year = (idx - 1) + (-prev_val / denom if denom > 0 else 0.0)

        breakeven_x = round(breakeven_year, 1)
        label_pos = "bottom right" if breakeven_year < horizon_years * 0.72 else "top left"
        fig.add_trace(
            go.Scatter(
                x=[breakeven_x],
                y=[0.0],
                mode="markers+text",
                name=f"Break-Even ({breakeven_year:.1f} yrs)",
                marker=dict(
                    color="#f59e0b",
                    size=10,
                    symbol="diamond",
                    line=dict(color="#ffffff", width=1.5),
                ),
                text=[f"Break-even: {breakeven_year:.1f} yrs"],
                textposition=label_pos,
                textfont=dict(size=11, color="#b45309"),
                hovertemplate=f"Break-Even: <b>{breakeven_year:.1f} yrs</b> ($0 net)<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"<b>{horizon_years}-Year Cumulative Net Cash Flow & Break-Even Trajectory</b>",
            font=dict(size=15),
            x=0.0,
            y=0.98,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(l=55, r=25, t=70, b=40),
        height=370,
        hovermode="x unified",
        xaxis=dict(title="Years Since Installation", dtick=5),
        yaxis=dict(title="Cumulative Net Savings ($ USD)", tickprefix="$"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        shapes=[
            dict(
                type="line",
                xref="paper",
                yref="y",
                x0=0.0,
                x1=1.0,
                y0=0.0,
                y1=0.0,
                line=dict(color="#64748b", width=1.5, dash="dash"),
            )
        ],
    )
    return fig


def create_time_series_chart(
    series: pd.Series,
    title: str,
    y_title: str,
    unit_suffix: str,
    line_color: str,
    faded_color: str,
    rangemode: str = "normal",
) -> go.Figure:
    """
    Plot a daily meteorological series (faded background) alongside its centered
    30-day rolling average trend.
    """
    min_date = series.index.min()
    max_date = series.index.max()
    rolling_series = series.rolling(window=30, min_periods=1, center=True).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series.values,
            mode="lines",
            name="Daily",
            line=dict(color=faded_color, width=1.1),
            hovertemplate=f"Daily: <b>%{{y:.2f}} {unit_suffix}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rolling_series.index,
            y=rolling_series.values,
            mode="lines",
            name="30-Day Rolling Avg",
            line=dict(color=line_color, width=2.4),
            hovertemplate=f"30d Avg: <b>%{{y:.2f}} {unit_suffix}</b><extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=15),
            x=0.0,
            y=0.98,
            xanchor="left",
            yanchor="top",
            pad=dict(b=15),
        ),
        margin=dict(l=50, r=25, t=85, b=30),
        height=360,
        hovermode="x unified",
        xaxis=dict(
            type="date",
            hoverformat="%b %d, %Y",
            minallowed=min_date,
            maxallowed=max_date,
            rangeselector=dict(
                x=0.0,
                xanchor="left",
                y=1.04,
                buttons=[
                    dict(count=6, label="6m", step="month", stepmode="backward"),
                    dict(count=1, label="1y", step="year", stepmode="backward"),
                    dict(count=3, label="3y", step="year", stepmode="backward"),
                    dict(step="all", label="All"),
                ],
            ),
            rangeslider=dict(visible=False),
        ),
        yaxis=dict(title=y_title, fixedrange=False, rangemode=rangemode),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    return fig


def create_efficiency_chart(eff_percent_series: pd.Series, base_efficiency_pct: float) -> go.Figure:
    """
    Plot NOCT-adjusted daily operating efficiency (%) alongside a centered
    30-day rolling average wave and labeled STC nominal reference line.
    """
    min_date = eff_percent_series.index.min()
    max_date = eff_percent_series.index.max()
    rolling_eff = eff_percent_series.rolling(window=30, min_periods=1, center=True).mean()

    min_eff = float(eff_percent_series.min()) if len(eff_percent_series) else base_efficiency_pct - 2.0
    eff_span = max(0.6, float(base_efficiency_pct) - min_eff)
    y_min = max(0.0, min_eff - eff_span * 0.12)
    y_max = float(base_efficiency_pct) + max(0.35, eff_span * 0.18)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=eff_percent_series.index,
            y=eff_percent_series.values,
            mode="lines",
            name="Daily",
            line=dict(color="rgba(139, 92, 246, 0.28)", width=1.1),
            hovertemplate="Daily: <b>%{y:.2f}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rolling_eff.index,
            y=rolling_eff.values,
            mode="lines",
            name="30-Day Rolling Avg",
            line=dict(color="#8b5cf6", width=2.4),
            hovertemplate="30d Avg: <b>%{y:.2f}%</b><extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="<b>Solar Panel Operating Efficiency (Daily & 30-Day Rolling Avg)</b>",
            font=dict(size=15),
            x=0.0,
            y=0.98,
            xanchor="left",
            yanchor="top",
            pad=dict(b=15),
        ),
        margin=dict(l=50, r=25, t=85, b=30),
        height=360,
        hovermode="x unified",
        xaxis=dict(
            type="date",
            hoverformat="%b %d, %Y",
            minallowed=min_date,
            maxallowed=max_date,
            rangeselector=dict(
                x=0.0,
                xanchor="left",
                y=1.04,
                buttons=[
                    dict(count=6, label="6m", step="month", stepmode="backward"),
                    dict(count=1, label="1y", step="year", stepmode="backward"),
                    dict(count=3, label="3y", step="year", stepmode="backward"),
                    dict(step="all", label="All"),
                ],
            ),
            rangeslider=dict(visible=False),
        ),
        yaxis=dict(title="Operating Efficiency (%)", range=[y_min, y_max], fixedrange=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
        shapes=[
            dict(
                type="line",
                xref="paper",
                yref="y",
                x0=0.0,
                x1=1.0,
                y0=base_efficiency_pct,
                y1=base_efficiency_pct,
                line=dict(color="#64748b", width=1.2, dash="dot"),
            )
        ],
        annotations=[
            dict(
                xref="paper",
                yref="y",
                x=0.99,
                y=base_efficiency_pct,
                xanchor="right",
                yanchor="bottom",
                yshift=2,
                text=f"STC Rated ({base_efficiency_pct:g}%)",
                showarrow=False,
                font=dict(size=11, color="#64748b"),
            )
        ],
    )
    return fig


def create_temperature_comparison_chart(
    air_temp_series: pd.Series,
    cell_temp_series: pd.Series,
    stc_temp: float = 25.0,
) -> go.Figure:
    """
    Overlay operating solar cell temperature (Ross NOCT model) against 2-meter
    ambient air temperature (daily + 30-day rolling averages) and the 25°C STC
    thermal derating threshold.
    """
    min_date = air_temp_series.index.min()
    max_date = air_temp_series.index.max()
    rolling_cell = cell_temp_series.rolling(window=30, min_periods=1, center=True).mean()
    rolling_air = air_temp_series.rolling(window=30, min_periods=1, center=True).mean()

    low_t = min(float(air_temp_series.min()), float(cell_temp_series.min())) if len(air_temp_series) else 0.0
    high_t = max(float(cell_temp_series.max()), stc_temp) if len(cell_temp_series) else 45.0
    span_t = max(5.0, high_t - low_t)
    y_min = low_t - span_t * 0.08
    y_max = high_t + max(2.5, span_t * 0.10)

    fig = go.Figure()

    # Operating cell temperature (daily background + 30d rolling trend grouped together)
    fig.add_trace(
        go.Scatter(
            x=cell_temp_series.index,
            y=cell_temp_series.values,
            mode="lines",
            legendgroup="cell",
            showlegend=False,
            hoverinfo="skip",
            line=dict(color="rgba(239, 68, 68, 0.22)", width=1.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rolling_cell.index,
            y=rolling_cell.values,
            mode="lines",
            name="Operating Cell Temp (NOCT)",
            legendgroup="cell",
            line=dict(color="#ef4444", width=2.4),
            customdata=cell_temp_series.values,
            hovertemplate="Cell Temp: <b>%{customdata:.1f} °C</b> (30d avg: %{y:.1f} °C)<extra></extra>",
        )
    )

    # Ambient 2m air temperature (daily background + 30d rolling trend grouped together)
    fig.add_trace(
        go.Scatter(
            x=air_temp_series.index,
            y=air_temp_series.values,
            mode="lines",
            legendgroup="air",
            showlegend=False,
            hoverinfo="skip",
            line=dict(color="rgba(2, 132, 199, 0.22)", width=1.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rolling_air.index,
            y=rolling_air.values,
            mode="lines",
            name="Ambient Air Temp (2m)",
            legendgroup="air",
            line=dict(color="#0284c7", width=2.4),
            customdata=air_temp_series.values,
            hovertemplate="Ambient Air: <b>%{customdata:.1f} °C</b> (30d avg: %{y:.1f} °C)<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="<b>Ambient Air vs. Operating Solar Cell Temperature (Daily & 30-Day Rolling Avg)</b>",
            font=dict(size=15),
            x=0.0,
            y=0.98,
            xanchor="left",
            yanchor="top",
            pad=dict(b=15),
        ),
        margin=dict(l=50, r=25, t=85, b=30),
        height=370,
        hovermode="x unified",
        xaxis=dict(
            type="date",
            hoverformat="%b %d, %Y",
            minallowed=min_date,
            maxallowed=max_date,
            rangeselector=dict(
                x=0.0,
                xanchor="left",
                y=1.04,
                buttons=[
                    dict(count=6, label="6m", step="month", stepmode="backward"),
                    dict(count=1, label="1y", step="year", stepmode="backward"),
                    dict(count=3, label="3y", step="year", stepmode="backward"),
                    dict(step="all", label="All"),
                ],
            ),
            rangeslider=dict(visible=False),
        ),
        yaxis=dict(title="Temperature (°C)", range=[y_min, y_max], fixedrange=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
        shapes=[
            dict(
                type="line",
                xref="paper",
                yref="y",
                x0=0.0,
                x1=1.0,
                y0=stc_temp,
                y1=stc_temp,
                line=dict(color="#64748b", width=1.3, dash="dash"),
            )
        ],
        annotations=[
            dict(
                xref="paper",
                yref="y",
                x=0.99,
                y=stc_temp,
                xanchor="right",
                yanchor="bottom",
                yshift=2,
                text=f"{stc_temp:g}°C STC Derating Threshold",
                showarrow=False,
                font=dict(size=11, color="#64748b"),
            )
        ],
    )
    return fig


# 2. Initialize the Folium map (centered globally) and prepare the persistent selection pin
m = folium.Map(location=[20.0, 0.0], zoom_start=1.5)
selected_pin_fg = folium.FeatureGroup(name="Selected Location")

prior_click = (st.session_state.get("solar_map") or {}).get("last_clicked") or st.session_state.get(
    "_synced_map_click"
)
clicked_lat: float | None = None
clicked_lon: float | None = None
clicked_location_name: str | None = None

if prior_click:
    raw_click_lat = float(prior_click["lat"])
    raw_click_lon = float(prior_click["lng"])
    clicked_lat = round(raw_click_lat, 4)
    clicked_lon = round(normalize_longitude(raw_click_lon), 4)
    clicked_location_name = resolve_location_name(clicked_lat, clicked_lon)

    tooltip_label = clicked_location_name or f"{clicked_lat}, {clicked_lon}"
    safe_tooltip = html.escape(tooltip_label).replace("`", "'").replace("${", "$ {")
    folium.Marker(
        location=[raw_click_lat, raw_click_lon],
        tooltip=folium.Tooltip(safe_tooltip),
        icon=folium.Icon(color="red", icon="sun", prefix="fa"),
    ).add_to(selected_pin_fg)

# 3. Render the map in Streamlit and capture clicks without resetting zoom or pan
col_map, col_info = st.columns([3, 2])

with col_map:
    map_data = st_folium(
        m,
        key="solar_map",
        use_container_width=True,
        height=450,
        returned_objects=["last_clicked"],
        feature_group_to_add=selected_pin_fg,
    )

with col_info:
    # 4. Extract and display the clicked coordinates and resolved geographic location
    active_click = (map_data or {}).get("last_clicked") or prior_click
    if active_click:
        if prior_click != active_click:
            st.session_state["_synced_map_click"] = active_click
            st.rerun()

        lat = clicked_lat if clicked_lat is not None else round(float(active_click["lat"]), 4)
        lon = (
            clicked_lon
            if clicked_lon is not None
            else round(normalize_longitude(float(active_click["lng"])), 4)
        )
        location_name = clicked_location_name or resolve_location_name(lat, lon)

        location_line = f"  \n**Location:** {location_name}" if location_name else ""
        st.success(
            f"**Location Selected**\n\n"
            f"**Latitude:** `{lat}` | **Longitude:** `{lon}`"
            f"{location_line}"
        )

        years = st.slider("Historical Data Range (Years)", min_value=1, max_value=10, value=5)

        if st.button("Fetch NASA Meteorological Data", type="primary"):
            with st.spinner(f"Fetching {years} years of daily data from NASA POWER API..."):
                try:
                    df = get_cached_nasa_data(lat, lon, years=years)
                    st.session_state["solar_data"] = df
                    st.session_state["selected_coords"] = (lat, lon)
                    st.session_state["selected_location"] = (
                        location_name or resolve_location_name(lat, lon) or f"{lat}, {lon}"
                    )
                    st.success(f"Successfully loaded {len(df):,} daily records!")
                except Exception as e:
                    st.error(f"Error fetching NASA data: {e}")
    else:
        st.info("Click any point on the map to select coordinates.")

# 5. Display executive KPIs, financial ROI, and interactive visualizations once loaded
if "solar_data" in st.session_state:
    raw_df = st.session_state["solar_data"]
    coords = st.session_state.get("selected_coords", ("-", "-"))
    selected_location = st.session_state.get("selected_location") or f"{coords[0]}, {coords[1]}"

    # Compute Phase 3 historical physics metrics
    df = compute_solar_metrics(
        df=raw_df,
        area=float(panel_area),
        base_efficiency=float(base_efficiency_pct / 100.0),
        temp_coefficient=float(temp_coefficient_pct / 100.0),
    )

    # Compute Phase 4 365-day weather forecast (cached per historical dataset) & apply panel physics
    with st.spinner("Generating 365-day solar weather forecast with Prophet..."):
        forecast_weather_df = get_cached_solar_forecast(raw_df, periods=365)

    forecast_yield_df = compute_forecasted_yield(
        forecast_df=forecast_weather_df,
        area=float(panel_area),
        base_efficiency=float(base_efficiency_pct / 100.0),
        temp_coefficient=float(temp_coefficient_pct / 100.0),
        annual_degradation=annual_degradation_rate,
    )

    # Compute Phase 5 Financial ROI & 12-Month aggregations with autocorrelation-calibrated bounds
    persistence_metrics = calibrate_persistence_metrics(raw_df)
    annual_bounds = compute_calibrated_annual_yield(
        forecast_yield_df=forecast_yield_df,
        persistence_metrics=persistence_metrics,
    )
    annual_pred_kwh = float(annual_bounds["annual_pred_kwh"])
    annual_lower_kwh = float(annual_bounds["annual_lower_kwh"])
    annual_upper_kwh = float(annual_bounds["annual_upper_kwh"])
    avg_future_daily = float(forecast_yield_df["yield_pred"].mean())

    roi = calculate_financial_roi(
        annual_yield_kwh=annual_pred_kwh,
        electricity_rate=float(electricity_rate),
        yield_lower_kwh=annual_lower_kwh,
        yield_upper_kwh=annual_upper_kwh,
        installation_cost=installation_cost,
        annual_degradation=annual_degradation_rate,
    )
    monthly_df = aggregate_monthly_forecast(
        forecast_yield_df=forecast_yield_df,
        electricity_rate=float(electricity_rate),
        persistence_metrics=persistence_metrics,
    )

    # Historical summary stats (energy-weighted operating efficiency reflects actual generation losses)
    total_yield_kwh = float(df["Daily_Yield_kWh"].sum())
    avg_daily_yield = float(df["Daily_Yield_kWh"].mean())
    hist_annual_yield_kwh = avg_daily_yield * 365.0
    specific_yield_kwh_kwp = (
        hist_annual_yield_kwh / nameplate_kwp if nameplate_kwp > 0.0 else 0.0
    )
    total_insolation_kwh = float((df["ALLSKY_SFC_SW_DWN"].clip(lower=0.0) * float(panel_area)).sum())
    avg_eff_pct = (
        (total_yield_kwh / total_insolation_kwh) * 100.0
        if total_insolation_kwh > 0.0
        else float(base_efficiency_pct)
    )
    eff_delta_pct = avg_eff_pct - base_efficiency_pct
    rel_thermal_loss_pct = (
        ((base_efficiency_pct - avg_eff_pct) / base_efficiency_pct) * 100.0
        if base_efficiency_pct > 0.0
        else 0.0
    )

    st.divider()
    st.subheader(f"Solar Yield & Financial ROI ({selected_location})")

    # Row 1: Headline 1-Year Forecast & Financial ROI KPI Cards
    st.markdown("#### 1-Year Projected Performance & ROI")
    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Predicted Annual Yield",
        format_energy(annual_pred_kwh),
        delta=f"~{avg_future_daily:.1f} kWh/day avg",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help=(
            f"Projected 365-day generation (80% range: "
            f"{format_energy(annual_lower_kwh)} – {format_energy(annual_upper_kwh)})."
        ),
    )

    k2.metric(
        "Expected Annual Savings",
        format_currency(float(roi["annual_savings"])),
        delta=f"~{format_currency(float(roi['monthly_avg_savings']))} / mo",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help=f"Projected annual bill savings valued at ${electricity_rate:.2f}/kWh.",
    )

    if roi["payback_years"] is None:
        payback_str = "N/A"
        payback_delta = "Increase rate or yield"
        payback_color = "off"
        payback_help = (
            "Payback cannot be reached when annual savings are $0."
            if float(roi["annual_savings"]) == 0.0
            else "Cumulative savings do not reach installation cost under the selected degradation rate."
        )
    elif roi["payback_years"] == 0.0:
        payback_str = "Immediate (0 yrs)"
        payback_delta = "$0 upfront cost"
        payback_color = "normal"
        payback_help = "Installation cost is set to $0."
    else:
        payback_str = f"{roi['payback_years']:.1f} Years"
        payback_delta = f"{roi['annual_roi_pct']:.1f}% annual ROI"
        payback_color = "normal"
        fast = roi["payback_fastest_years"]
        slow = roi["payback_slowest_years"]
        range_note = (
            f" (80% range: {fast:.1f} – {slow:.1f} yrs)"
            if (fast is not None and slow is not None)
            else ""
        )
        deg_note = " Includes 0.5%/yr panel degradation." if apply_degradation else ""
        payback_help = f"Break-even time on ${installation_cost:,.0f} cost{range_note}.{deg_note}"

    k3.metric(
        "Simple Payback Period",
        payback_str,
        delta=payback_delta,
        delta_color=payback_color,
        delta_arrow="off",
        border=True,
        help=payback_help,
    )

    savings_low = float(roi["savings_lower"])
    savings_high = float(roi["savings_upper"])
    exact_range_note = (
        f" (${savings_low:,.0f} – ${savings_high:,.0f})" if savings_high >= 10_000.0 else ""
    )
    k4.metric(
        "80% Annual Savings Range",
        f"{format_compact_currency(savings_low)} – {format_compact_currency(savings_high)}",
        delta=f"${installation_cost:,.0f} system cost",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help=f"10th to 90th percentile annual savings from weather uncertainty{exact_range_note}.",
    )

    # Row 2: Historical Baseline & Thermodynamic Physics Summary
    st.markdown("#### Historical Baseline & Physics Summary")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric(
        "Historical Annual Yield",
        format_energy(hist_annual_yield_kwh),
        delta=f"~{specific_yield_kwh_kwp:,.0f} kWh/kWp/yr",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help=(
            f"Annualized historical generation across {len(df):,} days "
            f"({format_energy(total_yield_kwh)} cumulative; peak {df['Daily_Yield_kWh'].max():.1f} kWh/day). "
            f"Subtext shows site specific yield per kWp of nameplate capacity."
        ),
    )
    h2.metric(
        "Avg Daily Generation (Hist.)",
        f"{avg_daily_yield:.2f} kWh/day",
        delta=f"Min: {df['Daily_Yield_kWh'].min():.1f} kWh/day",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="Mean daily historical output across all seasons.",
    )

    has_thermal_drop = avg_eff_pct < base_efficiency_pct - 1e-4
    h3.metric(
        "Avg Operating Efficiency",
        f"{avg_eff_pct:.2f}%",
        delta=f"{eff_delta_pct:.2f}% vs STC" if has_thermal_drop else "0.00% vs STC",
        delta_color="normal" if has_thermal_drop else "off",
        delta_arrow="auto" if has_thermal_drop else "off",
        border=True,
        help=(
            f"Output-weighted efficiency after heat losses "
            f"({rel_thermal_loss_pct:.1f}% thermal loss; {df['Cell_Temp_C'].mean():.1f}°C avg cell temp)."
        ),
    )
    h4.metric(
        "Avg Daily Irradiance",
        f"{df['ALLSKY_SFC_SW_DWN'].mean():.2f} kWh/m²/day",
        delta=f"Avg Temp: {df['T2M'].mean():.1f} °C",
        delta_color="off",
        delta_arrow="off",
        border=True,
        help="Mean daily solar insolation (equivalent to Peak Sun Hours/day).",
    )

    # Interactive visualization tabs
    tab_combined, tab_monthly, tab_weather, tab_data = st.tabs(
        [
            "📈 Yield Forecast",
            "💰 Monthly & 25-Yr ROI",
            "🌡️ Physics & Climate",
            "📥 Data & Export",
        ]
    )

    plotly_config = {
        "scrollZoom": False,
        "displaylogo": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    }

    with tab_combined:
        fig_combined = create_combined_yield_chart(
            historical_df=df,
            forecast_yield_df=forecast_yield_df,
            title=(
                f"Historical & 1-Year Forecasted Daily Solar Yield "
                f"({panel_area:g} m² array @ {base_efficiency_pct:g}% STC eff)"
            ),
        )
        st.plotly_chart(fig_combined, width="stretch", config=plotly_config)

    with tab_monthly:
        fig_monthly = create_monthly_breakdown_chart(
            monthly_df=monthly_df,
            electricity_rate=float(electricity_rate),
        )
        st.plotly_chart(fig_monthly, width="stretch", config=plotly_config)

        if installation_cost > 0:
            rate_val = float(electricity_rate)
            fig_payback = create_payback_chart(
                installation_cost=installation_cost,
                annual_savings=float(roi["annual_savings"]),
                savings_lower=roi["savings_lower"],
                savings_upper=roi["savings_upper"],
                horizon_years=25,
                annual_degradation=annual_degradation_rate,
                weather_savings_half_lower=float(annual_bounds["weather_half_lower_kwh"]) * rate_val,
                weather_savings_half_upper=float(annual_bounds["weather_half_upper_kwh"]) * rate_val,
                model_savings_half_lower=float(annual_bounds["model_half_lower_kwh"]) * rate_val,
                model_savings_half_upper=float(annual_bounds["model_half_upper_kwh"]) * rate_val,
            )
            st.plotly_chart(fig_payback, width="stretch", config=plotly_config)

        max_monthly_savings = float(monthly_df["savings_upper"].max()) if len(monthly_df) else 0.0
        savings_fmt = "$%.2f" if (0.0 < max_monthly_savings < 25.0) else "$%d"
        monthly_table = pd.DataFrame(
            {
                "Month": monthly_df["Month"],
                "Conservative Yield (kWh)": monthly_df["yield_lower"].round(1),
                "Expected Yield (kWh)": monthly_df["yield_pred"].round(1),
                "Optimistic Yield (kWh)": monthly_df["yield_upper"].round(1),
                "Conservative Savings ($)": monthly_df["savings_lower"],
                "Expected Savings ($)": monthly_df["savings_pred"],
                "Optimistic Savings ($)": monthly_df["savings_upper"],
            }
        )
        with st.expander("12-Month Projected Energy & Savings Schedule"):
            st.dataframe(
                monthly_table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Conservative Yield (kWh)": st.column_config.NumberColumn(format="%.1f"),
                    "Expected Yield (kWh)": st.column_config.NumberColumn(format="%.1f"),
                    "Optimistic Yield (kWh)": st.column_config.NumberColumn(format="%.1f"),
                    "Conservative Savings ($)": st.column_config.NumberColumn(format=savings_fmt),
                    "Expected Savings ($)": st.column_config.NumberColumn(format=savings_fmt),
                    "Optimistic Savings ($)": st.column_config.NumberColumn(format=savings_fmt),
                },
            )

    with tab_weather:
        eff_percent_series = df["Adjusted_Efficiency"] * 100.0
        fig_efficiency = create_efficiency_chart(
            eff_percent_series=eff_percent_series,
            base_efficiency_pct=float(base_efficiency_pct),
        )
        st.plotly_chart(fig_efficiency, width="stretch", config=plotly_config)

        fig_temp = create_temperature_comparison_chart(
            air_temp_series=df["T2M"],
            cell_temp_series=df["Cell_Temp_C"],
            stc_temp=25.0,
        )
        st.plotly_chart(fig_temp, width="stretch", config=plotly_config)

        fig_irradiance = create_time_series_chart(
            series=df["ALLSKY_SFC_SW_DWN"],
            title="Solar Insolation (Peak Sun Hours / GHI) — Daily & 30-Day Rolling Avg",
            y_title="Insolation (kWh/m²/day)",
            unit_suffix="kWh/m²/day",
            line_color="#f59e0b",
            faded_color="rgba(245, 158, 11, 0.26)",
            rangemode="tozero",
        )
        st.plotly_chart(fig_irradiance, width="stretch", config=plotly_config)

    with tab_data:
        loc_slug = re.sub(r"[^a-z0-9]+", "_", str(selected_location).lower()).strip("_")[:48] or "location"

        fc_display = pd.DataFrame(
            {
                "Date": forecast_yield_df.index.strftime("%Y-%m-%d"),
                "Irradiance (kWh/m²)": forecast_yield_df["irradiance_pred"].round(2),
                "Air Temp (°C)": forecast_yield_df["temp_pred"].round(1),
                "Cell Temp (°C)": forecast_yield_df["Cell_Temp_C"].round(1),
                "Operating Eff. (%)": (forecast_yield_df["Adjusted_Efficiency"] * 100.0).round(2),
                "Conservative Yield (kWh)": forecast_yield_df["yield_lower"].round(2),
                "Expected Yield (kWh)": forecast_yield_df["yield_pred"].round(2),
                "Optimistic Yield (kWh)": forecast_yield_df["yield_upper"].round(2),
                "Expected Savings ($)": (forecast_yield_df["yield_pred"] * float(electricity_rate)).round(2),
            }
        )

        monthly_export_df = pd.DataFrame(
            {
                "Month": monthly_df["Month"],
                "Conservative Yield (kWh)": monthly_df["yield_lower"].round(1),
                "Expected Yield (kWh)": monthly_df["yield_pred"].round(1),
                "Optimistic Yield (kWh)": monthly_df["yield_upper"].round(1),
                "Conservative Savings ($)": monthly_df["savings_lower"].round(2),
                "Expected Savings ($)": monthly_df["savings_pred"].round(2),
                "Optimistic Savings ($)": monthly_df["savings_upper"].round(2),
            }
        )

        hist_display = pd.DataFrame(
            {
                "Date": df.index.strftime("%Y-%m-%d"),
                "Irradiance (kWh/m²)": df["ALLSKY_SFC_SW_DWN"].round(2),
                "Air Temp (°C)": df["T2M"].round(1),
                "Cell Temp (°C)": df["Cell_Temp_C"].round(1),
                "Operating Eff. (%)": (df["Adjusted_Efficiency"] * 100.0).round(2),
                "Modeled Yield (kWh)": df["Daily_Yield_kWh"].round(2),
            }
        )

        dataset_specs = {
            "365-Day Forecast": (
                fc_display,
                f"solar_365d_forecast_{loc_slug}.csv",
                f"365 daily forecast records ({fc_display['Date'].iloc[0]} to {fc_display['Date'].iloc[-1]}).",
                {
                    "Irradiance (kWh/m²)": st.column_config.NumberColumn(format="%.2f"),
                    "Air Temp (°C)": st.column_config.NumberColumn(format="%.1f"),
                    "Cell Temp (°C)": st.column_config.NumberColumn(format="%.1f"),
                    "Operating Eff. (%)": st.column_config.NumberColumn(format="%.2f"),
                    "Conservative Yield (kWh)": st.column_config.NumberColumn(format="%.2f"),
                    "Expected Yield (kWh)": st.column_config.NumberColumn(format="%.2f"),
                    "Optimistic Yield (kWh)": st.column_config.NumberColumn(format="%.2f"),
                    "Expected Savings ($)": st.column_config.NumberColumn(format="$%.2f"),
                },
            ),
            "12-Month Summary": (
                monthly_export_df,
                f"solar_12m_summary_{loc_slug}.csv",
                f"12 chronological monthly totals ({monthly_df['Month'].iloc[0]} to {monthly_df['Month'].iloc[-1]}).",
                {
                    "Conservative Yield (kWh)": st.column_config.NumberColumn(format="%.1f"),
                    "Expected Yield (kWh)": st.column_config.NumberColumn(format="%.1f"),
                    "Optimistic Yield (kWh)": st.column_config.NumberColumn(format="%.1f"),
                    "Conservative Savings ($)": st.column_config.NumberColumn(format=savings_fmt),
                    "Expected Savings ($)": st.column_config.NumberColumn(format=savings_fmt),
                    "Optimistic Savings ($)": st.column_config.NumberColumn(format=savings_fmt),
                },
            ),
            "Historical Record": (
                hist_display,
                f"solar_historical_daily_{loc_slug}.csv",
                f"{len(hist_display):,} historical daily NASA POWER records ({hist_display['Date'].iloc[0]} to {hist_display['Date'].iloc[-1]}).",
                {
                    "Irradiance (kWh/m²)": st.column_config.NumberColumn(format="%.2f"),
                    "Air Temp (°C)": st.column_config.NumberColumn(format="%.1f"),
                    "Cell Temp (°C)": st.column_config.NumberColumn(format="%.1f"),
                    "Operating Eff. (%)": st.column_config.NumberColumn(format="%.2f"),
                    "Modeled Yield (kWh)": st.column_config.NumberColumn(format="%.2f"),
                },
            ),
        }

        col_view, col_dl = st.columns([3, 1], vertical_alignment="center")
        with col_view:
            dataset_view = (
                st.segmented_control(
                    "Dataset View",
                    options=list(dataset_specs.keys()),
                    default="365-Day Forecast",
                    required=True,
                    label_visibility="collapsed",
                    key="active_dataset_view",
                )
                or "365-Day Forecast"
            )

        active_df, active_filename, active_caption, active_col_cfg = dataset_specs[dataset_view]

        with col_dl:
            st.download_button(
                label="Download CSV",
                data=active_df.to_csv(index=False).encode("utf-8"),
                file_name=active_filename,
                mime="text/csv",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
                key=f"dl_{dataset_view}",
            )

        st.caption(active_caption)
        st.dataframe(
            active_df,
            hide_index=True,
            width="stretch",
            column_config=active_col_cfg,
        )

    st.divider()
    with st.expander("Methodology & Key Assumptions"):
        col_meth, col_assump = st.columns(2)
        with col_meth:
            st.markdown(
                "**Modeling Pipeline**\n"
                "- **Thermodynamics:** Estimates daytime solar cell heating above air temperature "
                "via Ross / IEC 61215 (`NOCT = 45°C`), applying linear efficiency derating above `25°C` STC.\n"
                "- **Forecasting:** Projects 365-day insolation with Meta's `Prophet` (annual Fourier "
                "seasonality) paired with historical Day-of-Year ambient temperature climatology.\n"
                "- **Uncertainty (P10–P90):** Aggregates daily intervals using deseasonalized AR(1) "
                "storm-persistence quadrature and Empirical Bayes inter-annual climate variance from NASA records."
            )
        with col_assump:
            st.markdown(
                "**Scope & Assumptions**\n"
                "- **Horizontal Irradiance:** Uses NASA POWER horizontal insolation (GHI)—a conservative "
                "baseline vs. optimally tilted roof arrays (typically +10–20% annual yield).\n"
                "- **Tariff Parity:** Values output at a flat retail rate assuming 100% self-consumption "
                "or 1:1 net-metering credit.\n"
                "- **Simple Cash Flow:** Undiscounted payback excluding inverter replacement, "
                "wiring/clipping losses, financing, and O&M costs."
            )
        st.caption(
            "Full equations and architecture details are available in the "
            "[GitHub README](https://github.com/lithogi/global-solar-yield-prediction#methodology)."
        )

    st.caption(
        "Meteorological data obtained from the NASA Langley Research Center (LaRC) Prediction of Worldwide "
        "Energy Resource (POWER) Project funded through the NASA Earth Science/Applied Science Program."
    )
