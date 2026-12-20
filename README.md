# Global Solar Yield Predictor

[![tests](https://github.com/lithogi/global-solar-yield-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/lithogi/global-solar-yield-prediction/actions/workflows/tests.yml)

Click any point on a world map to estimate solar panel output, heat losses, a 1-year forecast with P10/P90 uncertainty ranges, and 25-year financial payback using 1–10 years of NASA weather data.

**Live Application:** [https://global-solar-yield.streamlit.app/](https://global-solar-yield.streamlit.app/)

![Global Solar Yield Predictor Dashboard](assets/dashboard.png)

---

## Key Highlights

* **Global weather data on demand:** Fetches 1–10 years of daily sunlight and air temperature for any coordinates from the [NASA POWER API](https://power.larc.nasa.gov/), with coordinate wrapping and reverse geocoding across land and ocean.
* **Heat-loss & degradation modeling:** Estimates daytime panel heating above ambient air temperature (Ross / NOCT model), applies efficiency derating above $25^\circ\text{C}$ STC, and supports optional $0.5\%/\text{yr}$ compound module aging.
* **Instant what-if recalculation:** Caches the weather forecast (`Prophet` + day-of-year temperature averages) separately from panel size, efficiency, degradation, and electricity rate so slider changes recalculate immediately without refitting.
* **Realistic multi-horizon P10/P90 ranges:** Scales daily prediction intervals to monthly, annual, and 25-year horizons using historical day-to-day weather persistence and inter-annual variance rather than naively adding daily bounds (`80.0%` empirical annual coverage across 30 backtested site-years).
* **Tested & benchmarked:** Modular codebase (`data_loader.py`, `physics.py`, `finance.py`, `forecaster.py`, `charts.py`, `app.py`) with 28 unit tests in CI and reproducible benchmarks against EU PVGIS v5.3 and a 30 site-year rolling backtest.

---

## Architecture & Data Pipeline

```mermaid
flowchart LR
    A["Map Click (Lat, Lon)"] --> B["NASA POWER API & Reverse Geocoder"]
    B --> C["Historical Daily GHI & 2m Air Temp"]
    C --> D["Prophet Irradiance Model + DOY Temp Climatology"]
    C --> E["Historical NOCT Physics & Persistence Estimation"]
    D --> F["365-Day Forecasted Panel Yield & Degradation"]
    E --> G["Monthly, Annual & 25-Yr P10/P90 ROI"]
    F --> G
```

---

## Methodology

### 1. Geospatial & Meteorological Data Acquisition
> **TL;DR:** Click the map, pull daily sunlight and air temperature from NASA POWER, and drop missing-data placeholders.

Clicking any point on the interactive Folium map normalizes longitude into $[-180^\circ, 180^\circ]$, resolves a human-readable locality or water body via the keyless BigDataCloud Reverse Geocoding API, and queries the NASA POWER Renewable Energy (`RE`) daily point endpoint for two primary parameters:
* **`ALLSKY_SFC_SW_DWN`:** All-Sky Surface Shortwave Downward Irradiance (Global Horizontal Irradiance / daily solar insolation $H$, in $\text{kWh/m}^2\text{/day}$, numerically equivalent to Peak Sun Hours per day).
* **`T2M`:** Ambient air temperature at 2 meters above surface ($T_{\text{air}}$, in $^\circ\text{C}$).

Missing fill records (`-999.0`) from NASA POWER are dropped prior to modeling.

### 2. Photovoltaic Thermodynamics & Degradation
> **TL;DR:** Dark solar panels run $15\text{–}25^\circ\text{C}$ hotter than the surrounding air, so we estimate cell temperature first, derate efficiency above $25^\circ\text{C}$, and optionally apply $0.5\%/\text{yr}$ aging.

Solar panels are rated under Standard Test Conditions ($\text{STC}$) at a **cell** temperature of $25^\circ\text{C}$ ($T_{\text{STC}} = 25^\circ\text{C}$). Because dark silicon modules absorb solar radiation, daytime operating cell temperatures routinely exceed ambient air temperature by $15^\circ\text{C}\text{–}25^\circ\text{C}$, triggering thermal efficiency losses even on mild spring days.

1. **Operating Cell Temperature (Ross / IEC 61215 NOCT Model):**
   Daily insolation $H$ ($\text{kWh/m}^2\text{/day}$) is mapped to mean active daytime irradiance $G_{\text{day}}$ ($\text{kW/m}^2$) across an effective generation window $h_{\text{sun}} = 8.0\text{ h}$:

$$
G_{\text{day}} = \frac{\max(0,\, H)}{h_{\text{sun}}}, \qquad T_{\text{cell}} = T_{\text{air}} + \left(\frac{\text{NOCT} - 20^\circ\text{C}}{0.8\text{ kW/m}^2}\right) G_{\text{day}}
$$

   At $\text{NOCT} = 45^\circ\text{C}$, $H = 6.4\text{ kWh/m}^2\text{/day}$ ($G_{\text{day}} = 0.8\text{ kW/m}^2$), and $T_{\text{air}} = 20^\circ\text{C}$, the cell reaches exactly $45^\circ\text{C}$.

2. **Thermal Efficiency Derating & Daily Energy Yield:**
   Efficiency degrades linearly by temperature coefficient $\gamma$ (default $0.35\%/^\circ\text{C}$) whenever $T_{\text{cell}} > 25^\circ\text{C}$:

$$
\eta_{\text{adj}} = \eta_{\text{STC}} \cdot \max\!\Big(0,\; 1 - |\gamma|\,\max(0,\, T_{\text{cell}} - 25^\circ\text{C})\Big)
$$

$$
E_{\text{daily}} = \max(0,\, H) \cdot A \cdot \eta_{\text{adj}}
$$

   where $A$ is active array area ($\text{m}^2$) and $A \cdot \eta_{\text{STC}}$ defines nameplate DC capacity ($\text{kWp}$). Headline historical operating efficiency is energy-weighted ($\sum E_{\text{daily}} / \sum (H \cdot A)$) so mid-summer generation hours are weighted proportionally to output, alongside site **Specific Yield** ($\text{kWh/kWp/yr}$).

3. **Optional Module Degradation:**
   When enabled, forecasted daily efficiency and multi-year generation decay at a compound annual rate $d = 0.5\%/\text{yr}$:

$$
\eta_{\text{deg}}(t) = \eta_{\text{adj}}(t) \cdot (1 - d)^{t_{\text{years}}}
$$

   retaining $\approx 88.5\%$ of initial rated output by Year 25.

### 3. Time-Series Forecasting & Multi-Horizon Uncertainty
> **TL;DR:** Prophet forecasts daily sunlight and day-of-year averages project temperature; multi-day P10/P90 bounds scale with historical weather persistence instead of naively adding daily worst cases.

* **Irradiance & Temperature Projection:** Meta's `Prophet` is fitted on historical daily insolation with annual Fourier seasonality enabled (weekly and diurnal terms disabled) to project 365 days of expected irradiance ($\hat{H}_t$) and an $80\%$ daily prediction interval ($[H_{\text{low}, t}, H_{\text{high}, t}]$, clipped at $0$). Future daily ambient temperature is projected from multi-year Day-of-Year ($1\dots 366$) historical climatology so cell-heating derating reflects seasonal thermal regimes without fitting noisy weather trends.
* **Autocorrelation-Adjusted Multi-Day Bounds:** Prophet's daily $80\%$ interval captures single-day cloud-cover variability. Linearly summing daily 10th-percentile bounds across a year implicitly assumes 365 consecutive overcast days ($100\%$ day-to-day error correlation), inflating annual uncertainty to $\pm 30\%\text{–}45\%$ (averaging $\pm 33.5\%$ in our backtest below). Instead, for any aggregation period $P$ of length $N$ days:
  1. Historical irradiance is deseasonalized via a 2-harmonic annual Fourier regression to estimate lag-1 weather persistence $\hat{\rho}_1 \in [0, 0.75]$ across contiguous days.
  2. Daily lower/upper yield half-widths $\delta_{\pm, t}$ aggregate via the finite-sample AR(1) sum-variance inflation factor:

$$
f_{\text{AR1}}(N, \hat{\rho}_1) = 1 + \frac{2\hat{\rho}_1}{1 - \hat{\rho}_1}\left(1 - \frac{1 - \hat{\rho}_1^N}{N(1 - \hat{\rho}_1)}\right), \qquad \Delta_{\text{syn}, \pm}(P) = \sqrt{f_{\text{AR1}}(N, \hat{\rho}_1) \sum_{t \in P} \delta_{\pm, t}^2}
$$

  3. Synoptic variance is combined in quadrature with Empirical Bayes inter-annual climate regime variance ($\sigma_{\text{regime}}$) and sample-size-dependent baseline estimation error ($\sigma_{\text{model}} = \sqrt{\sigma_{\text{inter}}^2 / K_{\text{eff}} + 0.025^2}$, where $K_{\text{eff}}$ is historical years fetched). Across the 25-year horizon, transient year-to-year weather uncertainty scales sub-linearly as $\sqrt{\sum_{t=1}^T w_t^2}$ while systematic resource uncertainty scales as $\sum_{t=1}^T w_t$ (with degradation weights $w_t = (1 - d)^{t-1}$).

### 4. Financial & Payback Model
> **TL;DR:** Multiply projected kWh by your electricity rate to estimate annual savings, simple ROI, and undiscounted break-even year.

Projected generation is valued against the user's retail electricity tariff ($r_{\text{elec}}$, in USD/kWh). Simple annual ROI reflects Year-1 bill savings relative to net installation cost ($C_0$), and undiscounted payback period is interpolated continuously within the crossover year $M$ where cumulative cash inflow $\sum_{m=1}^M S_1 (1 - d)^{m-1}$ reaches $C_0$.

---

## Model Validation

> **TL;DR:** Across five climates, modeled yields sit `-4%` to `-13%` below optimally tilted EU PVGIS v5.3 benchmarks (consistent with using horizontal irradiance), 30 rolling-origin site-years achieve `80.0%` annual P10/P90 coverage (`84.1%` daily, `71.4%` monthly), and Prophet beats plain climatology on daily error while trailing on annual totals.

### Physics Benchmark vs. EU PVGIS v5.3

To benchmark our module-level physics against an established industry simulator, [`validation/compare_pvgis.py`](validation/compare_pvgis.py) compares a $1.0\text{ kWp}$ crystalline-silicon array ($5\text{ m}^2$ at $20\%$ STC efficiency, $0.35\%/^\circ\text{C}$ temperature coefficient, $\text{NOCT} = 45^\circ\text{C}$) across five climates using 10 years of NASA POWER records (`2016-12-22` to `2026-12-14`, run `2026-12-20`) against the European Commission's [PVGIS v5.3](https://re.jrc.ec.europa.eu/pvg_tools/en/) `PVcalc` API with user balance-of-system losses set to `0%` (`loss=0`).

| Site | Lat | Our Model (kWh/kWp/yr) | PVGIS Flat (0% loss) | Diff vs. Flat | PVGIS Opt. Tilt (0% loss) | Diff vs. Tilt |
|---|---:|---:|---:|---:|---:|---:|
| Singapore | +1.4° | 1,544 | 1,611 | -4.2% | 1,611 (0°) | -4.2% |
| Phoenix, US | +33.4° | 1,929 | 1,839 | +4.9% | 2,127 (34°) | -9.3% |
| Sydney, AU | -33.9° | 1,600 | 1,565 | +2.3% | 1,819 (35°) | -12.1% |
| London, UK | +51.5° | 1,084 | 983 | +10.3% | 1,188 (40°) | -8.8% |
| Oslo, NO | +59.9° | 972 | 864 | +12.5% | 1,114 (45°) | -12.7% |

*PVGIS databases (`2005–2023`): `PVGIS-ERA5` for Singapore, Phoenix, and Sydney; `PVGIS-SARAH3` for London and Oslo. Reproduce with `python validation/compare_pvgis.py` (values shift slightly over time as the rolling 10-year NASA POWER window advances).*

* **Conservative vs. optimally tilted arrays (`-4.2%` to `-12.7%`):** Using horizontal insolation (GHI) rather than tilted Plane-of-Array (POA) irradiance keeps annual estimates consistently below optimally tilted PVGIS output—closest near the equator in Singapore (`0°` optimal tilt) and roughly `9%–13%` lower across mid- and high-latitude sites.
* **Flat-panel differences decompose cleanly into radiation source + unmodeled optical losses:** Even at `loss=0%`, PVGIS models angle-of-incidence (AOI) reflection, low-irradiance efficiency drop, spectral effects, and wind cooling, whereas our module model applies Ross NOCT thermal derating only. As a result, our effective performance ratio (`Yield / GHI`) is `3.2–6.2` percentage points higher than PVGIS flat-panel PR across all five sites (most pronounced at high latitudes where shallow sun angles increase flat-panel reflection). Meanwhile, NASA POWER (`2016–2026`) reports `-7.7%` lower GHI than `PVGIS-ERA5` (`2005–2023`) in Singapore and `+4.5%` to `+5.4%` higher GHI than `PVGIS-SARAH3` (`2005–2023`) in London and Oslo, explaining the remainder of the flat-panel spread.

<details>
<summary>Diagnostics: Irradiance Source (GHI) vs. Conversion Model (Performance Ratio)</summary>

| Site | PVGIS DB (2005–2023) | NASA GHI (kWh/m²/yr) | PVGIS Flat GHI | GHI Diff | Avg Cell Temp | Our PR (Yield/GHI) | PVGIS Flat PR |
|---|---|---:|---:|---:|---:|---:|---:|
| Singapore | `PVGIS-ERA5` | 1,669 | 1,809 | -7.7% | 45.2°C | 92.5% | 89.0% |
| Phoenix, US | `PVGIS-ERA5` | 2,119 | 2,145 | -1.2% | 45.8°C | 91.0% | 85.7% |
| Sydney, AU | `PVGIS-ERA5` | 1,698 | 1,720 | -1.3% | 37.2°C | 94.2% | 91.0% |
| London, UK | `PVGIS-SARAH3` | 1,118 | 1,070 | +4.5% | 23.1°C | 96.9% | 91.8% |
| Oslo, NO | `PVGIS-SARAH3` | 1,000 | 949 | +5.4% | 15.8°C | 97.2% | 91.0% |

</details>

### Rolling-Origin P10/P90 Uncertainty Backtest

To test whether the $80\%$ prediction intervals match empirical outcomes, [`validation/backtest_forecast.py`](validation/backtest_forecast.py) runs 6 expanding-window 1-year holdouts per site across the same five climates using ~11 years of NASA POWER data (`2015-12-23` to `2026-12-14`, run `2026-12-20`; training windows of `~5` to `~10` years, **30 site-years / 360 site-months / ~10,950 days** total). Each fold runs the exact production pipeline (`forecast_solar_weather` → `compute_forecasted_yield` → AR(1) + Empirical Bayes multi-horizon bounds) and checks how often realized yield falls inside the predicted $80\%$ interval.

| Site | Site-Years | Daily Cov. (Half-Width) | Monthly Cov. (Half-Width) | Annual Cov. (Half-Width) |
|---|---:|---:|---:|---:|
| Singapore | 6 | 83.9% (±31.1%) | 62.5% (±7.8%) | 100.0% (6/6, ±5.0%) |
| Phoenix, US | 6 | 88.4% (±18.4%) | 76.4% (±6.1%) | 83.3% (5/6, ±4.4%) |
| Sydney, AU | 6 | 82.5% (±39.3%) | 63.9% (±11.0%) | 66.7% (4/6, ±6.3%) |
| London, UK | 6 | 82.7% (±43.9%) | 75.0% (±12.5%) | 50.0% (3/6, ±6.0%) |
| Oslo, NO | 6 | 83.1% (±46.4%) | 79.2% (±13.1%) | 100.0% (6/6, ±6.8%) |
| **Pooled (All Sites)** | **30** | **84.1% (±33.5%)** | **71.4% (±9.5%)** | **80.0% (24/30, ±5.5%)** |

*Reproduce with `python validation/backtest_forecast.py`. Reference: naively summing daily bounds linearly yields `100.0%` (`30/30`) annual coverage at an unusable `±33.5%` average half-width.*

* **Annual intervals (`80.0%`, `24/30`, `±5.5%`):** Pooled annual coverage hits the nominal `80%` target while reducing interval width $6\times$ relative to naive daily summation (`±5.5%` vs. `±33.5%`).
* **Daily intervals (`84.1%`, `±33.5%`):** Slightly conservative out of the box from Prophet's symmetric Gaussian `interval_width=0.80` (most visible in Phoenix at `88.4%`, where clear-sky desert days cluster tightly near the upper ceiling).
* **Monthly intervals (`71.4%`, `±9.5%`):** Modestly under-cover the `80%` nominal target—primarily in Singapore (`62.5%`) and Sydney (`63.9%`), where multi-week monsoon and synoptic weather regimes persist longer than a lag-1 AR(1) decay captures.

### Prophet vs. Day-of-Year Climatology Baseline

On the same 30 rolling-origin holdouts, [`validation/backtest_forecast.py`](validation/backtest_forecast.py) benchmarks Prophet's yield forecast against a plain Day-of-Year ($1\dots 366$) mean GHI baseline using identical DOY temperature climatology and Ross NOCT physics (`kWh/kWp`):

| Site | Prophet Daily MAE | Clim. Daily MAE | Prophet Daily RMSE | Clim. Daily RMSE | Prophet Annual MAPE | Clim. Annual MAPE |
|---|---:|---:|---:|---:|---:|---:|
| Singapore | 0.795 | 0.832 | 1.017 | 1.072 | 1.36% | 1.62% |
| Phoenix, US | 0.523 | 0.535 | 0.760 | 0.791 | 2.33% | 1.43% |
| Sydney, AU | 1.035 | 1.053 | 1.324 | 1.367 | 4.87% | 3.91% |
| London, UK | 0.745 | 0.772 | 0.988 | 1.033 | 6.96% | 4.32% |
| Oslo, NO | 0.727 | 0.751 | 1.038 | 1.091 | 3.34% | 2.19% |
| **Pooled (All Sites)** | **0.765** | **0.789** | **1.041** | **1.086** | **3.77%** | **2.69%** |

* **Daily accuracy:** Prophet beats raw DOY climatology at every site (`0.765` vs. `0.789` kWh/kWp/day MAE, `-3.0%`; `1.041` vs. `1.086` RMSE, `-4.1%`), because smooth Fourier seasonality avoids the sampling noise of averaging only 5–10 observations per calendar day.
* **Annual totals:** Plain DOY climatology achieves lower annual MAPE (`2.69%` vs. `3.77%`, winning at 4 of 5 sites; largest gap in London at `4.32%` vs. `6.96%`). Because solar irradiance is largely stationary over 5–10 year windows, Prophet's default piecewise-linear trend can occasionally over-extrapolate short-term multi-year weather anomalies (which also explains London's lower `3/6` annual interval coverage). Prophet is retained for its smooth daily seasonal curve and daily uncertainty bounds, with this trade-off documented explicitly.

---

## Assumptions & Scope Boundaries

* **Global Horizontal vs. Plane-of-Array Irradiance:** NASA's `ALLSKY_SFC_SW_DWN` measures horizontal surface insolation (GHI) rather than tilted Plane-of-Array (POA) irradiance. For optimally tilted mid- and high-latitude arrays, horizontal insolation serves as a conservative baseline—running roughly $9\%\text{–}13\%$ lower in our [PVGIS benchmark](#physics-benchmark-vs-eu-pvgis-v53) (and excluding angle-of-incidence reflection, spectral, and low-irradiance losses).
* **Daytime Irradiance Window:** Mean daytime cell heating distributes daily insolation across a fixed $8\text{-hour}$ effective generation window without wind-speed convective cooling adjustments.
* **Tariff & Net-Metering Parity:** Financial projections assume $100\%$ self-consumption (or $1\!:\!1$ retail net-metering credit) at a flat electricity rate. Cash flows are undiscounted and exclude inverter replacement, balance-of-system clipping/wiring losses, financing costs, and O&M expenses.

---

## Repository Structure

```text
├── app.py                        # Streamlit UI, Folium map interaction, sidebar, and KPI layout
├── charts.py                     # Plotly figure builders for yield, monthly, payback, and climate views
├── data_loader.py                # NASA POWER API client, coordinate normalization, and reverse geocoding
├── physics.py                    # Ross NOCT thermodynamics, degradation, P10/P90 bounds, and ROI math
├── finance.py                    # Currency formatting and 25-year cumulative cash-flow / uncertainty curves
├── forecaster.py                 # Prophet annual-seasonality irradiance model and DOY temperature climatology
├── requirements.txt              # Runtime dependencies
├── validation/
│   ├── compare_pvgis.py          # Reproducible 5-climate physics benchmark against EU PVGIS v5.3
│   └── backtest_forecast.py      # Rolling-origin P10/P90 coverage backtest and DOY climatology baseline
└── tests/
    ├── test_data_loader.py       # Unit tests for API parsing, longitude wrapping, and geocoding payloads
    ├── test_physics.py           # Unit tests for cell heating, efficiency derating, persistence, and ROI
    ├── test_finance.py           # Unit tests for currency formatting and multi-year cash-flow bounds
    └── test_forecaster.py        # Unit tests for climatology and Prophet forecast invariants
```

---

## Local Setup & Testing

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit dashboard
streamlit run app.py

# 4. Run the unit test suite
python -m unittest discover -v
```

---

## Acknowledgments

* Meteorological data obtained from the NASA Langley Research Center (LaRC) Prediction of Worldwide Energy Resource (POWER) Project funded through the NASA Earth Science/Applied Science Program.
* Benchmark photovoltaic yield comparisons use the [Photovoltaic Geographical Information System (PVGIS v5.3)](https://re.jrc.ec.europa.eu/pvg_tools/en/) provided by the European Commission Joint Research Centre (JRC).
