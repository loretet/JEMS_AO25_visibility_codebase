"""
Step 0 - Concatenate the daily IFS ensemble point files (output of
3_retrieve_model_data_ens.py) into one NetCDF file covering the cruise.

The output file name is built from the first/last valid date. Copy the result
to data/raw/ifs/ (file name as in config.PATHS['ifs_ens']).
Set CONFIG paths to your own directories before running.
"""
# %%
import os

import xarray as xr
import numpy as np

import pandas as pd


# %%

CONFIG = {
    "outpath_point_daily": "/perm/nelc/ao2025/ifs/ens/daily_day1p5_12z",
    "outpath": f"/perm/nelc/ao2025/ifs/ens",
}


# %%
data_path = CONFIG["outpath_point_daily"]


# %%
dates_list = pd.date_range('2025-08-11', '2025-09-14')
dates_list = [str(d.date()) for d in dates_list]


# %%
# Concat 1d
ds = xr.concat([xr.open_dataset(f"{data_path}/1d_params_oden_{date}.nc") for date in dates_list], dim='time')
ds

# %%
# Save combined file to nc
sdate = str(ds.time[0].dt.date.data).replace("-","")
edate = str(ds.time[-1].dt.date.data).replace("-","")
file = f"{CONFIG['outpath']}/ifs_ens_oden_{sdate}_{edate}_day1p5_12z.nc"

print(file)
ds.to_netcdf(file)



