import numpy as np
import pandas as pd
import plotly.graph_objects as go

from finance import (
    compute_cumulative_cash_flow,
    compute_cumulative_cash_flow_bounds,
)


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
    net_expected = compute_cumulative_cash_flow(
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
            net_lower, net_upper = compute_cumulative_cash_flow_bounds(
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
            net_upper = compute_cumulative_cash_flow(
                installation_cost=installation_cost,
                year1_savings=savings_upper,
                horizon_years=horizon_years,
                annual_degradation=annual_degradation,
            )
            net_lower = compute_cumulative_cash_flow(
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
