# AO25_visibility_analysis

Analysis code for the paper

> Schulte, L., Donati, L. L., Lopez Garcia, V., Magnusson, L., Juuso, N., Svensson, G., and Brooks, I. M.:
> *A user-oriented approach to improving visibility forecasts over the Arctic Ocean*. Submitted to JEMS, 2026.

The scripts evaluate visibility forecasts for helicopter operations from icebreaker Oden during the
Canada-Sweden Arctic Ocean Expedition 2025 (AO2025). Hourly observed visibility (Vaisala PWD22) is compared with:

- the forecaster's Terminal Aerodrome Forecasts (TAFs), in three interpretations (Base, Pessimistic, Optimistic);
- the ECMWF IFS deterministic surface visibility (cycle CY49R1, 12 UTC run, lead times 12–36 h);
- the IFS ensemble (50 members), converted to binary forecasts with 20 %, 50 % and 80 % probability thresholds;
- the new **LowLvlMean** diagnostic (IFS visibility parametrisation applied to the mean hydrometeor content of the 8 lowest model levels);
- a persistence baseline (06 UTC observation kept constant).

Verification uses an 800 m threshold (contingency table, POD, FAR, bias, CSI, ETS, performance diagrams) and SEEPS with thresholds at 800 m and 3000 m.

---

## Where things are

| What | Where |
|---|---|
| Scripts (this repository) | GitHub: [https://github.com/loretet/JEMS_AO25_visibility_codebase](https://github.com/loretet/JEMS_AO25_visibility_codebase) |
| PWD22 visibility observations | Bolin Centre Database, [https://doi.org/10.17043/oden-ao-2025-present-weather-1](https://doi.org/10.17043/oden-ao-2025-present-weather-1) |
| All other input data and the derived files | Zenodo, [https://doi.org/10.5281/zenodo.24744624](https://doi.org/10.5281/zenodo.24744624) |

No data are stored in this repository. The scripts expect the data in a local `data/` folder (ignored by git), with the layout below. All paths are set in `config.py`.

```
AO25_visibility_analysis/
├── README.md
├── LICENSE                         GNU GPL v3
├── requirements.txt                Python packages
├── check_dependencies.py           checks/installs missing packages
├── run_all.py                      runs steps 1–5 in order
├── config.py                       all input/output paths, periods, threshold
├── utils.py                        extinction parametrisations, plotting helpers
├── vis_functions.py                TAF parsing, verification metrics, plotting
│
├── 0_retrieve_model_data/          Step 0: IFS retrieval from ECMWF MARS (optional)
│   ├── 1_retrieve_model_data_deterministic.py
│   ├── 2_concat_model_data_deterministic_daily.py
│   ├── 3_retrieve_model_data_ens.py
│   ├── 4_concat_model_data_ens_daily.py
│   └── ml137.csv                   ECMWF L137 model-level coefficients
├── 1_process_observations.py       Step 1
├── 2_create_persistence_baseline.py Step 2
├── 3_process_model.py              Step 3
├── 4_overview_plots.py             Step 4
├── 5_evaluate_forecasts.py         Step 5
│
├── data/                           (not on GitHub)
│   ├── raw/
│   │   ├── obs/PWD22_PresentWeatherSensor_AO2025_30s_v01.nc      Bolin Centre (auto-download in step 1)
│   │   ├── AO25_TAFs.xlsx                                        Zenodo
│   │   ├── AO25_Icestations_red.xlsx                             Zenodo
│   │   ├── AO2025_ship_position_hourly.csv                       Zenodo
│   │   ├── asi-AMSR2-n6250-20250816-v5.4.nc                      University of Bremen 
│   │   └── ifs/
│   │       ├── ifs_oper_oden_20250812_20250915_day1p5_12z.nc     Zenodo (or step 0)
│   │       └── ifs_ens_oden_20250812_20250915_day1p5_12z.nc      Zenodo (or step 0)
│   └── processed/                                                written by steps 1–3 (also on Zenodo)
│       ├── AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc
│       ├── AO2025_20250812-20250915_persistence_forecast_v3.nc
│       └── ifs_oper_oden_20250811_20250915_day1p5_new_visibility_diagnostic_v3.nc
└── figures/                        (not on GitHub) all figures are written here
```

### Input data

| File | Content | Source |
|---|---|---|
| `PWD22_PresentWeatherSensor_AO2025_30s_v01.nc` | PWD22 visibility, 1-min and 10-min values, 30-s records | Brooks, I. and Schulte, L. (2026), Bolin Centre Database |
| `AO25_TAFs.xlsx` | TAFs issued on Oden, 12 Aug – 15 Sep 2025 | Zenodo |
| `AO25_Icestations_red.xlsx` | Helicopter flights to ice stations (time, aborted/successful) | Zenodo |
| `AO2025_ship_position_hourly.csv` | Hourly ship position (time, lat, lon) | Zenodo |
| `ifs_oper_..._day1p5_12z.nc` | IFS deterministic forecast at the grid point nearest to Oden: surface fields (incl. visibility) and model-level profiles (levels 74–137) | Zenodo / step 0 |
| `ifs_ens_..._day1p5_12z.nc` | IFS ensemble surface visibility, members 1–50 | Zenodo / step 0 |
| `asi-AMSR2-n6250-20250816-v5.4.nc` | AMSR2 sea-ice concentration, 16 Aug 2025 (only for Fig. 1) | University of Bremen; Spreen et al. (2008) |

The IFS files are derived from ECMWF operational forecasts; retrieving them again (step 0) requires MARS access.

---

## Installation

Python ≥ 3.10. From the repository folder:

```bash
pip install -r requirements.txt
# or: python check_dependencies.py
```

`earthkit-data` and `earthkit-geo` are needed only for step 0.

---

## Workflow

Run the scripts from the repository folder (they import `config.py`, `utils.py` and `vis_functions.py`).

To run the whole chain (steps 1–5):

```bash
python run_all.py          # all steps
python run_all.py 4 5      # only selected steps
```

Figures go to `figures/`; the printed tables and the Python/package versions are written to `figures/run_log.txt`.
To reproduce the paper figures from the Zenodo files it is enough to run steps 4 and 5. Steps 1–3 regenerate the files in `data/processed/`.

| Step | Script | Input | Output |
|---|---|---|---|
| 0 | `0_retrieve_model_data/*` (on ECMWF HPC) | MARS, ship track | `data/raw/ifs/*.nc` |
| 1 | `1_process_observations.py` | PWD22 file (Bolin) | hourly observations (`processed/…_10minmin.nc`) |
| 2 | `2_create_persistence_baseline.py` | hourly observations | persistence forecast |
| 3 | `3_process_model.py` | IFS deterministic, hourly observations | LowLvlMean diagnostic (1–11 levels) |
| 4 | `4_overview_plots.py` | hourly observations, flights, ship track, sea ice | Fig. 1, Fig. 2 |
| 5 | `5_evaluate_forecasts.py` | TAFs, hourly observations, IFS, LowLvlMean, ensemble, persistence | Figs. 4–6, S4, Table 2 |

### Step 0 – IFS retrieval (optional)
Retrieves day-1.5 forecasts (steps 12–36 h of the 12 UTC run) on the native O1280 grid, extracts the grid point nearest to the ship at each valid hour, and saves daily files, which the `2_`/`4_` scripts concatenate. Set the output directories in the `CONFIG` dictionaries of the four scripts, then copy the concatenated files to `data/raw/ifs/`.

### Step 1 – Observations
If the PWD22 file is not in `data/raw/obs/`, the script downloads and unzips the Bolin Centre archive there (`CONFIG['download'] = True`). Keep `CONFIG['preprocess_to_clean_1_min'] = False` to reproduce the paper (the raw PWD22 output is used directly). The variable used in the paper is `visas10m_minimum`: the minimum 10-min visibility within the hour centred on each full hour. Harmonic and arithmetic hourly means are also saved (Supplement S1).

### Step 2 – Persistence
`persistence_10m_minimum` is the variable used in the paper: the hourly value at 06 UTC (minimum 10-min visibility between 05:30 and 06:30 UTC), kept until 05 UTC of the next day.

### Step 3 – LowLvlMean diagnostic
Recomputes visibility from cloud liquid, cloud ice, rain and snow contents (`utils.py`) averaged over the *N* lowest model levels, *N* = 1…11. The paper uses *N* = 8 (`vis_from_hydro_lowLvlMean_8levels`, set by `LOWLVLMEAN_LVLS` in step 5).

### Step 5 – Evaluation
The evaluation uses only hours inside the TAF validity windows (318 hours). The first and second half of each window (07–10/11–15 UTC, or 07–12/13–18 UTC for the four longer TAFs) are evaluated separately for the lead-time analysis.
Tables are printed to screen. In the code the ensemble products are named `Ens_P20`, `Ens_Median`, `Ens_P80`; for low-visibility events these are `Ens_Pessimistic`, `Ens_Median`, `Ens_Optimistic` in the paper (the plotting functions apply this renaming).

---

## Figures and tables in the paper

| Paper | Produced by | Output file (in `figures/`) |
|---|---|---|
| Fig. 1 (left) – cruise track and sea ice | `4_overview_plots.py` | `timeseries/shiptrack_daily_annotations_ice.{png,pdf}` |
| Fig. 2 – visibility time series and flights | `4_overview_plots.py` | `timeseries/visibility_timeseries_flightwindows.{png,pdf}` |
| Table 2a, 2b – contingency table and metrics, low visibility | `5_evaluate_forecasts.py` | printed: `EVALUATION SUMMARY (ENTIRE CRUISE - LOW VISIBILITY WINDOW)`; SEEPS column from `VISIBILITY SEEPS SKILL`, row `Entire Cruise` |
| Fig. 4 – performance diagrams, entire cruise | `5_evaluate_forecasts.py` | `evaluation/performance_matrix_redux.{png,pdf}` |
| Fig. 5 – rank histogram | `5_evaluate_forecasts.py` | `evaluation/talagrand.{png,pdf}` |
| Fig. 6 – SEEPS skill | `5_evaluate_forecasts.py` | `evaluation/seeps.{png,pdf}` |
| Fig. S1 – observation processing, 12 Sep | `1_process_observations.py` | `obs_processing/examples/obs_processing_reducedSet_2025-09-12.{png,pdf}` |
| Fig. S2 – visibility categories vs. observation processing | `1_process_observations.py` | `obs_processing/visibility_category_counts_obsProcessing_percentage.{png,pdf}` |
| Fig. S3 – visibility categories vs. number of model levels | `3_process_model.py` | `model_processing/visibility_category_counts_lowLvlMeanRange.{png,pdf}` |
| Fig. S4 – performance diagrams, entire cruise and periods 1–3 | `5_evaluate_forecasts.py` | `evaluation/performance_matrix.{png,pdf}` |

The scripts also write diagnostic figures that are not in the paper (e.g. reliability diagram, metrics bar charts, model-level heights, category heat maps, daily observation-processing plots for every day).

---

## Citation

If you use this code, please cite the study:

- Schulte, L., Donati, L. L., Lopez Garcia, V., Magnusson, L., Juuso, N., Svensson, G., and Brooks, I. M.: *A user-oriented approach to improving visibility forecasts over the Arctic Ocean*. Submitted to JEMS, 2026.

Dataset citations:
- Brooks, I. and Schulte, L. (2026). Visibility data from a present weather sensor on the 7th deck of icebreaker Oden, expedition Canada-Sweden Arctic Ocean, 2025. Dataset version 1. Bolin Centre Database. https://doi.org/10.17043/oden-ao-2025-present-weather-1
- Donati, L. L., & Schulte, L. (2026). Forecasts, TAFs and derived visibility datasets for evaluating visibility forecasts during the Canada-Sweden Arctic Ocean Expedition 2025 (AO2025, icebreaker Oden) (Version v1.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24744624

TAF strings are parsed with [python-metar-taf-parser](https://github.com/mivek/python-metar-taf-parser).

## License

GNU General Public License v3.0.

## Contact (code maintainer and corresponding author)

Lorenzo Luca Donati (lorenzo.luca.donati@misu.su.se), Department of Meteorology, Stockholm University
