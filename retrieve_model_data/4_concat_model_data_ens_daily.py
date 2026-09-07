# %%
import os

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath

import pandas as pd
import seaborn as sns
import cartopy

import cartopy.crs as ccrs


# %%

CONFIG = {
    "outpath_point_daily": "/perm/nelc/ao2025/ifs/ens/daily_day1p5_12z",
    "outpath": f"/perm/nelc/ao2025/ifs/ens",
}

# %%
model_level_file = CONFIG['model_level_file']

# %%
data_path = CONFIG["outpath_point_daily"]

np.sort(os.listdir(data_path))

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

# %%
ds


