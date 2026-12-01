"""
Central configuration: all input/output paths used by the analysis scripts.

Edit only DATA_DIR and FIG_DIR if you keep the data or the figures somewhere
else. All other paths are derived from these two and match the folder layout
described in README.md (and in the Zenodo record).
"""
from pathlib import Path

# Root of the repository (folder containing this file)
REPO_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------------
DATA_DIR = REPO_DIR / "data"      # input data (Bolin Centre + Zenodo) and derived data
FIG_DIR = REPO_DIR / "figures"    # all figures are written here

# ---------------------------------------------------------------------------
# Derived paths (do not change unless you rename the files)
# ---------------------------------------------------------------------------
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"

PATHS = {
    # --- Bolin Centre Database (doi:10.17043/oden-ao-2025-present-weather-1)
    "obs_raw_dir": RAW_DIR / "obs",
    "obs_raw_file": "PWD22_PresentWeatherSensor_AO2025_30s_v01.nc",

    # --- Zenodo: expedition data
    "taf": RAW_DIR / "AO25_TAFs.xlsx",
    "icestations": RAW_DIR / "AO25_Icestations_red.xlsx",
    "ship_track": RAW_DIR / "AO2025_ship_position_hourly.csv",

    # --- Third-party: AMSR2 sea-ice concentration, University of Bremen (Spreen et al., 2008)
    "sea_ice": RAW_DIR / "asi-AMSR2-n6250-20250816-v5.4.nc",

    # --- Zenodo: ECMWF IFS point data along the ship track (output of 0_retrieve_model_data/)
    "ifs_oper": RAW_DIR / "ifs" / "ifs_oper_oden_20250812_20250915_day1p5_12z.nc",
    "ifs_ens": RAW_DIR / "ifs" / "ifs_ens_oden_20250812_20250915_day1p5_12z.nc",

    # --- Derived by the scripts in this repository (also on Zenodo)
    "obs_hourly": PROC_DIR / "AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc",   # 1_process_observations.py
    "persistence": PROC_DIR / "AO2025_20250812-20250915_persistence_forecast_v3.nc",        # 2_create_persistence_baseline.py
    "ifs_lowlvlmean": PROC_DIR / "ifs_oper_oden_20250811_20250915_day1p5_new_visibility_diagnostic_v3.nc",  # 3_process_model.py
}

# Analysis period (UTC) and the three sub-periods defined in Section 2.1 of the paper
START_DATE = "2025-08-12 00:00"
END_DATE = "2025-09-16 00:00"
PERIODS = [
    ("2025-08-12 00:00", "2025-08-16 12:00", "Period 1"),
    ("2025-08-16 13:00", "2025-09-03 00:00", "Period 2"),
    ("2025-09-03 01:00", "2025-09-16 00:00", "Period 3"),
    (START_DATE, END_DATE, "Entire Cruise"),
]

# Flight visibility threshold (km), Section 2.3
FOG_THRESH_KM = 0.8
