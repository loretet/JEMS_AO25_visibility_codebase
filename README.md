# AO25_visibility_analysis
Scripts used for analysing visibility data from AO2025 cruise onboard IB Oden and compare it to the forecaster's TAFs and ECMWF IFS model data.

- **`vis_functions.py`**:\
    Modular utility library containing the core logic for data parsing, statistical evaluation, and visualization.
    - Data Parsing: Features a custom TAF parser that converts raw string reports into structured objects, extracting visibility and probabilistic trends (TEMPO, PROB30/40, BCMG).
    - Probabilistic Logic: Implements a weighted probability system (`assign_event_probabilities`) to convert TAF trends into a single event probability, allowing for "Safety-First" vs. "Optimistic" verification.
    - Verification Metrics: Functions to compute standard contingency table metrics including POD, FAR, CSI, and the Equitable Threat Score (ETS).
    - Visualization Suite: A collection of `matplotlib` wrappers for:
        - Time-series analysis: Overlaying TAF validity windows on NWP and observation data.
        - Reliability diagrams: Assessing the calibration of ensemble forecasts.
        - Talagrand (Rank) Histograms: Evaluating ensemble spread and bias.

- **`vis_main.py`**:\
The main analysis pipeline used to ingest xarray/pandas datasets, perform regime-based filtering, and generate the final diagnostic figures and skill scores. It is the execution entry point, managing the data pipeline and high-level analysis.
    - Data Management: Uses Dictionaries (`model_data`, `event_lib`) to store and iterate through multiple forecast sources (IFS, Ensemble means, TAF Forecasters) efficiently.
    - Preprocessing: Handles the alignment of Xarray datasets and Pandas dataframes, ensuring NWP outputs and point-observations are synchronized in time.
    - Sensitivity Analysis: Controls the global configuration for the evaluation, such as the `FOG_THRESH` (e.g., 1km) and the logical switch `HIGHER_THAN_FOG_THRESH` to toggle between verifying "Fog" events and "Clear" windows.
    - Execution Flow:
        1. Loads and cleans raw NWP (NetCDF) and Obs/TAF (CSV) data.
        2. Generates an "Evaluation Library" of boolean event hits/misses.
        3. Produces a summary performance table and triggers the diagnostic plots defined in the functions library.

- **`setup.py`**:
Installs all the required Python packages to make the scripts work.

- **`vis_process_observations_hourly.py`**:\
    Processes the AO2025 present-weather sensor observations to create the hourly dataset used by `vis_main.py`.
    - Data Download: Downloads the 30-second source NetCDF data from the Bolin Centre database to `obs_data/download/` when `CONFIG['download']` is `True`.
    - Preprocessing: Optionally produces 1-minute and 10-minute visibility series resampled on round minute / 10-minute cadence for the configured analysis period. Set `CONFIG['preprocess_to_clean_1_min']` to `False` to turn preprocessing off and replicate the paper results.
    - Hourly Processing: Calculates multiple hourly aggregates. The dataset used in the study is `visas10m_minimum`, the minimum 10-minute visibility in a one-hour interval centered on the hour.
    - Output: Writes `obs_data/AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc` for use by the main analysis pipeline.
    - Configuration: Set `RUN_DIR` and `IMG_DIR` to local directories before execution.
    - Data Reference: Brooks, I. and Schulte, L. (2026). *Visibility data from a present weather sensor on the 7th deck of icebreaker Oden, expedition Canada-Sweden Arctic Ocean, 2025*, dataset version 1, Bolin Centre Database. https://doi.org/10.17043/oden-ao-2025-present-weather-1

- **`vis_create_persistence_baseline.py`**:\
    Creates persistence forecasts from the processed hourly visibility observations. The persistence baseline provides a reference forecast for evaluating the added value of the forecaster's TAFs and the NWP forecasts.
    - Persistence Reference: Uses the observation at 06:00 UTC as the forecast value for the subsequent forecast period, carrying it forward until the next 06:00 UTC observation.
    - Forecast Variants: Creates persistence series for `10m_minimum`, `01m_harmonic`, `10m_harmonic`, `01m_mean`, and `10m_mean` visibility aggregates.
    - Input: Reads `obs_data/AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc`.
    - Output: Writes `obs_data/AO2025_20250812-20250915_persistence_forecast_v3.nc`, containing the five `persistence_*` variables and metadata describing each forecast.
    - Configuration: Set `RUN_DIR` to local directories before execution. The input and output paths are defined in `CONFIG['paths']`.
    
- **`retrieve_model_data/`**:\
    Retrieves ECMWF IFS deterministic and ensemble forecasts for the AO2025 ship track and prepares point data for the analysis.
    - Deterministic Retrieval: `1_retrieve_model_data_deterministic.py` requests day 1.5 (T+12 to T+36) forecasts from the 12Z operational run, including surface visibility and model-level temperature, humidity, cloud, rain, and snow fields.
    - Ensemble Retrieval: `3_retrieve_model_data_ens.py` requests the corresponding ensemble surface visibility forecasts for members 1--50.
    - Track Extraction: For each valid hour, extracts the nearest model grid point to the ship position and saves daily NetCDF files (included in the retrieval scripts).
    - Concatenation: `2_concat_model_data_deterministic_daily.py` and `4_concat_model_data_ens_daily.py` combine the daily files into continuous deterministic and ensemble datasets.
    - Configuration: Set the ship-track path and local output directories in the retrieval scripts. The retrieval scripts use `earthkit` to access ECMWF MARS and require access to the relevant ECMWF data service.

- **`vis_process_model.py`**:\
    Processes the retrieved deterministic IFS dataset and derives visibility diagnostics from the lowest model levels.
    - Input: Reads the combined model dataset and the hourly observation dataset from the paths in `CONFIG['paths']`.
    - Extinction Calculation: Computes air density at the lowest model level and estimates extinction contributions from cloud liquid water, cloud ice, rain, and snow using the parameterizations in `utils.py`.
    - Visibility Diagnostics: Converts hydrometeor extinction to visibility for one through eleven lowest-level mean configurations, and compares the resulting categories with the observations.
    - Output: Writes the original model visibility and derived `vis_from_hydro_lowLvlMean_*levels` variables to the configured NetCDF output file and saves diagnostic figures to `Figures/model_processing/`.
    - Configuration: Set `RUN_DIR`, `IMG_DIR`, and the input/output paths before execution.

###  Work in progress.

**To do**:
- add other scripts (case analysis in Matlab)
- add link to reference data (e.g. Bolin centre + IFS)
- add paper reference/links
- fix headers in the scripts
