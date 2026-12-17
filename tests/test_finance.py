import unittest
import numpy as np

from finance import (
    compute_cumulative_cash_flow,
    compute_cumulative_cash_flow_bounds,
    format_compact_currency,
    format_currency,
)


class TestFinance(unittest.TestCase):

    def test_cumulative_cash_flow_no_degradation(self):
        cf = compute_cumulative_cash_flow(
            installation_cost=15000.0,
            year1_savings=1500.0,
            horizon_years=25,
            annual_degradation=0.0,
        )

        # Length covers years 0..25 inclusive
        self.assertEqual(len(cf), 26)
        self.assertAlmostEqual(cf[0], -15000.0)
        # Year 10 reaches exact break-even: -15,000 + 10 * 1,500 = 0
        self.assertAlmostEqual(cf[10], 0.0, places=6)
        # Year 25: -15,000 + 25 * 1,500 = +22,500
        self.assertAlmostEqual(cf[25], 22500.0, places=6)
        np.testing.assert_allclose(np.diff(cf), np.full(25, 1500.0))

    def test_cumulative_cash_flow_with_degradation(self):
        cost = 15000.0
        s1 = 1500.0
        d = 0.005
        horizon = 25

        cf_base = compute_cumulative_cash_flow(cost, s1, horizon, annual_degradation=0.0)
        cf_deg = compute_cumulative_cash_flow(cost, s1, horizon, annual_degradation=d)

        # Year 1 inflow equals exact Year-1 savings (decay exponent t - 1 = 0)
        self.assertAlmostEqual(cf_deg[1] - cf_deg[0], s1, places=6)
        # Year 2 inflow decays by (1 - d)
        self.assertAlmostEqual(cf_deg[2] - cf_deg[1], s1 * (1.0 - d), places=6)
        # Strictly lower cumulative net cash flow than zero-degradation for t >= 2
        self.assertTrue(np.all(cf_deg[2:] < cf_base[2:]))
        # Final year matches closed-form geometric series: -cost + S1 * (1 - (1 - d)^N) / d
        expected_final = -cost + s1 * (1.0 - ((1.0 - d) ** horizon)) / d
        self.assertAlmostEqual(cf_deg[-1], expected_final, places=6)

    def test_cumulative_cash_flow_edge_cases(self):
        # Non-positive horizon returns only Year 0
        cf_zero_horizon = compute_cumulative_cash_flow(10000.0, 1200.0, horizon_years=0)
        np.testing.assert_allclose(cf_zero_horizon, np.array([-10000.0]))

        cf_neg_horizon = compute_cumulative_cash_flow(10000.0, 1200.0, horizon_years=-3)
        np.testing.assert_allclose(cf_neg_horizon, np.array([-10000.0]))

        # Zero installation cost starts at $0
        cf_zero_cost = compute_cumulative_cash_flow(0.0, 1000.0, horizon_years=5)
        self.assertAlmostEqual(cf_zero_cost[0], 0.0)
        self.assertAlmostEqual(cf_zero_cost[5], 5000.0)

        # Zero savings stays flat at -installation_cost
        cf_zero_savings = compute_cumulative_cash_flow(8000.0, 0.0, horizon_years=5)
        np.testing.assert_allclose(cf_zero_savings, np.full(6, -8000.0))

    def test_cumulative_cash_flow_bounds_scaling_and_floor(self):
        cost = 15000.0
        s1 = 2000.0
        horizon = 25
        net_expected = compute_cumulative_cash_flow(cost, s1, horizon, annual_degradation=0.0)

        # 1. Pure transient weather uncertainty (model=0, d=0) scales as sqrt(t)
        low_w, high_w = compute_cumulative_cash_flow_bounds(
            net_expected=net_expected,
            installation_cost=cost,
            horizon_years=horizon,
            annual_degradation=0.0,
            weather_half_lower=100.0,
            weather_half_upper=120.0,
            model_half_lower=0.0,
            model_half_upper=0.0,
        )
        self.assertAlmostEqual(low_w[0], -cost)
        self.assertAlmostEqual(high_w[0], -cost)
        # At Year 25, sqrt(25) = 5
        self.assertAlmostEqual(net_expected[25] - low_w[25], 500.0, places=6)
        self.assertAlmostEqual(high_w[25] - net_expected[25], 600.0, places=6)

        # 2. Pure systematic model uncertainty (weather=0, d=0) scales linearly as t
        low_m, high_m = compute_cumulative_cash_flow_bounds(
            net_expected=net_expected,
            installation_cost=cost,
            horizon_years=horizon,
            annual_degradation=0.0,
            weather_half_lower=0.0,
            weather_half_upper=0.0,
            model_half_lower=80.0,
            model_half_upper=90.0,
        )
        # At Year 25, linear factor = 25
        self.assertAlmostEqual(net_expected[25] - low_m[25], 2000.0, places=6)
        self.assertAlmostEqual(high_m[25] - net_expected[25], 2250.0, places=6)

        # 3. Combined uncertainty with degradation reconciles in quadrature and stays monotonic
        d = 0.005
        net_deg = compute_cumulative_cash_flow(cost, s1, horizon, annual_degradation=d)
        low_c, high_c = compute_cumulative_cash_flow_bounds(
            net_expected=net_deg,
            installation_cost=cost,
            horizon_years=horizon,
            annual_degradation=d,
            weather_half_lower=100.0,
            weather_half_upper=120.0,
            model_half_lower=80.0,
            model_half_upper=90.0,
        )
        self.assertTrue(np.all(low_c <= net_deg + 1e-9))
        self.assertTrue(np.all(net_deg <= high_c + 1e-9))
        weights = (1.0 - d) ** np.arange(0, horizon, dtype=float)
        expected_half_up_25 = np.hypot(120.0 * np.sqrt(np.sum(weights ** 2)), 90.0 * np.sum(weights))
        self.assertAlmostEqual(high_c[25] - net_deg[25], expected_half_up_25, places=6)

        # 4. Lower bound is floored at -installation_cost when uncertainty exceeds cumulative savings
        low_floor, _ = compute_cumulative_cash_flow_bounds(
            net_expected=compute_cumulative_cash_flow(cost, 100.0, 5, annual_degradation=0.0),
            installation_cost=cost,
            horizon_years=5,
            annual_degradation=0.0,
            weather_half_lower=500.0,
            weather_half_upper=500.0,
            model_half_lower=500.0,
            model_half_upper=500.0,
        )
        self.assertTrue(np.all(low_floor >= -cost))
        self.assertAlmostEqual(low_floor[1], -cost)

        # 5. Non-positive horizon returns ([-cost], [-cost])
        low_0, high_0 = compute_cumulative_cash_flow_bounds(
            net_expected=np.array([-cost]),
            installation_cost=cost,
            horizon_years=0,
            annual_degradation=0.0,
            weather_half_lower=100.0,
            weather_half_upper=100.0,
            model_half_lower=50.0,
            model_half_upper=50.0,
        )
        np.testing.assert_allclose(low_0, np.array([-cost]))
        np.testing.assert_allclose(high_0, np.array([-cost]))

    def test_format_currency_and_compact_currency(self):
        # format_currency: cents below $100, whole dollars $100..<$1M, $M at >=$1M
        self.assertEqual(format_currency(0.0), "$0.00")
        self.assertEqual(format_currency(42.5), "$42.50")
        self.assertEqual(format_currency(99.99), "$99.99")
        self.assertEqual(format_currency(100.0), "$100")
        self.assertEqual(format_currency(1250.4), "$1,250")
        self.assertEqual(format_currency(1_250_000.0), "$1.25M")
        self.assertEqual(format_currency(-1_500_000.0), "$-1.50M")

        # format_compact_currency: whole dollars <$10k, $k for $10k..<$1M, $M at >=$1M
        self.assertEqual(format_compact_currency(0.0), "$0")
        self.assertEqual(format_compact_currency(500.0), "$500")
        self.assertEqual(format_compact_currency(9_999.0), "$9,999")
        self.assertEqual(format_compact_currency(10_000.0), "$10.0k")
        self.assertEqual(format_compact_currency(25_500.0), "$25.5k")
        self.assertEqual(format_compact_currency(2_500_000.0), "$2.50M")


if __name__ == "__main__":
    unittest.main()
