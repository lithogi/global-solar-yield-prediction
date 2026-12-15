# Global Solar Yield Predictor

An interactive geospatial web application that estimates photovoltaic (PV) energy generation, thermodynamic efficiency losses, and 25-year financial payback for any coordinates on Earth.

**Live Application:** [https://global-solar-yield.streamlit.app/](https://global-solar-yield.streamlit.app/)

![Global Solar Yield Predictor Dashboard](assets/dashboard.png)

---

## Key Highlights

* **Global Satellite Meteorology:** Streams 1–10 years of daily solar insolation and 2-meter air temperature records on demand from the [NASA POWER API](https://power.larc.nasa.gov/), paired with antimeridian-safe coordinate wrapping and reverse geocoding across land and marine regions.
* **Cell-Level PV Thermodynamics:** Models daytime solar cell heating above ambient air temperature via the Ross / IEC 61215 Nominal Operating Cell Temperature ($\text{NOCT}$) relation before applying Standard Test Condition ($\text{STC}$) thermal derating and optional $0.5\%/\text{yr}$ compound module degradation.
* **Zero-Latency Sensitivity Architecture:** Decouples and caches meteorological time-series forecasting (`Prophet` + Day-of-Year temperature climatology) from panel geometry, efficiency, degradation, and tariff inputs so parameter changes recalculate instantaneously without re-fitting the model.
* **Calibrated Multi-Horizon Uncertainty (P10 / P90):** Propagates daily prediction intervals to monthly, annual, and 25-year horizons using deseasonalized AR(1) storm-persistence quadrature and Empirical Bayes inter-annual climate variance rather than naively summing daily quantiles.
* **Modular, Unit-Tested Codebase:** Strict separation between API ingestion (`data_loader.py`), physics and financial modeling (`physics.py`), forecasting (`forecaster.py`), and presentation (`app.py`).

---

## Architecture & Data Pipeline

```mermaid
flowchart LR
    A["Map Click (Lat, Lon)"] --> B["NASA POWER API & Reverse Geocoder"]
    B --> C["Historical Daily GHI & 2m Air Temp"]
    C --> D["Prophet Irradiance Model + DOY Temp Climatology"]
    C --> E["Historical NOCT Physics & Persistence Calibration"]
    D --> F["365-Day Forecasted Panel Yield & Degradation"]
    E --> G["Calibrated Monthly, Annual & 25-Yr P10/P90 ROI"]
    F --> G
```

---

## Methodology

### 1. Geospatial & Meteorological Data Acquisition
Clicking any point on the interactive Folium map normalizes longitude into $[-180^\circ, 180^\circ]$, resolves a human-readable locality or water body via the keyless BigDataCloud Reverse Geocoding API, and queries the NASA POWER Renewable Energy (`RE`) daily point endpoint for two primary parameters:
* **`ALLSKY_SFC_SW_DWN`:** All-Sky Surface Shortwave Downward Irradiance (Global Horizontal Irradiance / daily solar insolation $H$, in $\text{kWh/m}^2\text{/day}$, numerically equivalent to Peak Sun Hours per day).
* **`T2M`:** Ambient air temperature at 2 meters above surface ($T_{\text{air}}$, in $^\circ\text{C}$).

Missing fill records (`-999.0`) reported by NASA satellite assimilation are filtered prior to modeling.

### 2. Photovoltaic Thermodynamics & Degradation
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

### 3. Time-Series Forecasting & Uncertainty Calibration
* **Irradiance & Temperature Projection:** Meta's `Prophet` is fitted on historical daily insolation with annual Fourier seasonality enabled (weekly and diurnal terms disabled) to project 365 days of expected irradiance ($\hat{H}_t$) and an $80\%$ daily prediction interval ($[H_{\text{low}, t}, H_{\text{high}, t}]$, clipped at $0$). Future daily ambient temperature is projected from multi-year Day-of-Year ($1\dots 366$) historical climatology so cell-heating derating reflects seasonal thermal regimes without fitting noisy weather trends.
* **Autocorrelation-Calibrated Multi-Day Bounds:** Prophet's daily $80\%$ interval captures single-day cloud-cover variability. Linearly summing daily 10th-percentile bounds across a month or year would implicitly assume 365 consecutive overcast days ($100\%$ day-to-day error correlation), inflating annual uncertainty to $\pm 40\%\text{–}60\%$. Instead, for any aggregation period $P$ of length $N$ days:
  1. Historical irradiance is deseasonalized via a 2-harmonic annual Fourier regression to estimate lag-1 synoptic weather persistence $\hat{\rho}_1 \in [0, 0.75]$ across contiguous days.
  2. Daily lower/upper yield half-widths $\delta_{\pm, t}$ aggregate via the exact finite-sample AR(1) sum-variance inflation factor:

$$
f_{\text{AR1}}(N, \hat{\rho}_1) = 1 + \frac{2\hat{\rho}_1}{1 - \hat{\rho}_1}\left(1 - \frac{1 - \hat{\rho}_1^N}{N(1 - \hat{\rho}_1)}\right), \qquad \Delta_{\text{syn}, \pm}(P) = \sqrt{f_{\text{AR1}}(N, \hat{\rho}_1) \sum_{t \in P} \delta_{\pm, t}^2}
$$

  3. Synoptic variance is combined in quadrature with Empirical Bayes inter-annual climate regime variance ($\sigma_{\text{regime}}$) and sample-size-dependent baseline estimation error ($\sigma_{\text{model}} = \sqrt{\sigma_{\text{inter}}^2 / K_{\text{eff}} + 0.025^2}$, where $K_{\text{eff}}$ is historical years fetched). Across the 25-year horizon, transient year-to-year weather uncertainty scales sub-linearly as $\sqrt{\sum_{t=1}^T w_t^2}$ while systematic resource uncertainty scales as $\sum_{t=1}^T w_t$ (with degradation weights $w_t = (1 - d)^{t-1}$).

### 4. Financial & Payback Model
Projected generation is valued against the user's retail electricity tariff ($r_{\text{elec}}$, in USD/kWh). Simple annual ROI reflects Year-1 bill savings relative to net installation cost ($C_0$), and undiscounted payback period is interpolated continuously within the crossover year $M$ where cumulative cash inflow $\sum_{m=1}^M S_1 (1 - d)^{m-1}$ reaches $C_0$.

---

## Assumptions & Scope Boundaries

* **Global Horizontal vs. Plane-of-Array Irradiance:** NASA's `ALLSKY_SFC_SW_DWN` measures horizontal surface insolation (GHI) rather than tilted Plane-of-Array (POA) irradiance. For optimally tilted mid-latitude arrays, horizontal insolation serves as a conservative baseline (tilted arrays typically capture $10\%\text{–}20\%$ more annual energy depending on latitude and azimuth).
* **Daytime Irradiance Window:** Mean daytime cell heating distributes daily insolation across a fixed $8\text{-hour}$ effective generation window without wind-speed convective cooling adjustments.
* **Tariff & Net-Metering Parity:** Financial projections assume $100\%$ self-consumption (or $1\!:\!1$ retail net-metering credit) at a flat electricity rate. Cash flows are undiscounted and exclude inverter replacement, balance-of-system clipping/wiring losses, financing costs, and O&M expenses.

---

## Repository Structure

```text
├── app.py                # Streamlit UI, Folium map interaction, KPI cards, and Plotly charts
├── data_loader.py        # NASA POWER API client, coordinate normalization, and reverse geocoding
├── physics.py            # Ross NOCT thermodynamics, degradation, P10/P90 calibration, and ROI math
├── forecaster.py         # Prophet annual-seasonality irradiance model and DOY temperature climatology
├── requirements.txt      # Pinned runtime dependencies
├── test_data_loader.py   # Unit tests for API parsing, longitude wrapping, and geocoding payloads
├── test_physics.py       # Unit tests for cell heating, efficiency derating, persistence, and ROI
└── test_forecaster.py    # Unit tests for climatology and Prophet forecast invariants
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

Meteorological data obtained from the NASA Langley Research Center (LaRC) Prediction of Worldwide Energy Resource (POWER) Project funded through the NASA Earth Science/Applied Science Program.
