import numpy as np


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


def compute_cumulative_cash_flow(
    installation_cost: float,
    year1_savings: float,
    horizon_years: int,
    annual_degradation: float = 0.0,
) -> np.ndarray:
    """Compute cumulative net cash flow across years 0..horizon_years with compound annual degradation."""
    if horizon_years <= 0:
        return np.array([-installation_cost], dtype=float)
    t = np.arange(1, horizon_years + 1, dtype=float)
    yearly_cash = year1_savings * ((1.0 - annual_degradation) ** (t - 1.0))
    return np.concatenate([[-installation_cost], -installation_cost + np.cumsum(yearly_cash)])


def compute_cumulative_cash_flow_bounds(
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
