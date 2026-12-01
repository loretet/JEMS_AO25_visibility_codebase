"""
Step 0 - Concatenate the daily IFS deterministic point files (output of
1_retrieve_model_data_deterministic.py) into one NetCDF file covering the cruise.

The output file name is built from the first/last valid date. Copy the result
to data/raw/ifs/ (file name as in config.PATHS['ifs_oper']).
Set CONFIG paths to your own directories before running.
"""
# %%
import os
from pathlib import Path

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
import seaborn as sns


# %%

CONFIG = {
    "outpath_point_daily": "/perm/nelc/ao2025/ifs/oper/daily_day1p5_12z",
    "outpath": f"/perm/nelc/ao2025/ifs/oper",
    "model_level_file": Path(__file__).resolve().parent / "ml137.csv",   # ECMWF L137 model-level a/b coefficients
}

# %%
model_level_file = CONFIG['model_level_file']


# %%
def pressure_on_ml(ps, f_param=model_level_file, max_level=None):
    '''
       Takes surface pressure and computes the pressure on model levels.
       
       Parameters a and b are used from f_param file .
       Returns tuple of pressure on half model levels and on full model levels.
    '''
    df = pd.read_csv(f_param)
    # clean column names
    df.columns = [s[:np.absolute(s.find('['))].strip() for s in df.columns]

    # Convert a's and b's to numpy arrays
    a = df.a.to_numpy()
    b = df.b.to_numpy()
    
    if max_level is not None:
        a = a[max_level-1:]
        b = b[max_level-1:]
        
    # Compute pressure on half and full levels
    p_half = (a[None,:] + b[None,:] * ps.values[:,None])
    p_full = (p_half[:,1:] + p_half[:,:-1])*0.5
    return p_half, p_full

# %%
data_path = CONFIG["outpath_point_daily"]

np.sort(os.listdir(data_path))

# %%
dates_list = pd.date_range('2025-08-11', '2025-09-14')
dates_list = [str(d.date()) for d in dates_list]




# %%
# Concat 1d
ds_1d = xr.concat([xr.open_dataset(f"{data_path}/1d_params_oden_{date}.nc") for date in dates_list], dim='time')
ds_1d

# %%
# Concat 2d
ds_2d = xr.concat([xr.open_dataset(f"{data_path}/2d_params_oden_{date}.nc") for date in dates_list], dim='time')
ds_2d

# %%
# Merge 1D and 2D datasets
ds = xr.merge([ds_1d, ds_2d], compat='no_conflicts')
ds

# %%
# Compute pressure on model levels
p_half, p_full = pressure_on_ml(ds.sp, f_param=model_level_file, max_level=74)

# Add pressure variable to the dataset
ds['pres'] = (('time', 'level'), p_full)
ds.pres.attrs['units'] = 'Pa'
ds.pres.attrs['long_name'] = 'Pressure'

ds['pres_half'] = (('time', 'halflevel'), p_half)
ds.pres_half.attrs['units'] = 'Pa'
ds.pres_half.attrs['long_name'] = 'Pressure'

# %%

# Compute geometric height by integrating the hydrostatic equation
g = 9.80665
Rd = 287.058

p = ds.pres.data

# compute virtual temperature as done in metview
epsilon = 0.621981
Tv = ds.t.data * (1 + (1-epsilon)/epsilon * ds.q.data)
# p[k]   pressure at level k (Pa), k=0 top → downward
# Tv[k]  virtual temperature (K)

# Compute phi on half model levels by integrating from the surface upwards
# Compute phi on full model levels following https://confluence.ecmwf.int/display/ECC/compute_geopotential_on_ml.py
phi_half = np.zeros_like(p_half)
phi_half[:,-1] = 0.0     # surface geopotential (z=0)
phi_full = np.zeros_like(p)
phi_full[:,-1] = phi_half[:,-1] * np.log(2)

for k in range(p_half.shape[1]-2,-1,-1):
    # Integrate from bottom to top
    Tv_layer = Tv[:,k]
    phi_half[:,k] = phi_half[:,k+1] + Rd * Tv_layer * np.log(p_half[:,k+1] / p_half[:,k])
    alpha = 1. - ((p_half[:,k] / (p_half[:,k+1] - p_half[:,k])) * np.log(p_half[:,k+1] / p_half[:,k]))
    phi_full[:,k] = phi_half[:,k+1] + Rd * Tv_layer * alpha

z_half = (phi_half / g)  # geometric height on half levels
z_full = (phi_full / g)


# Add geometric height variable to dataset
ds['z'] = (('time', 'level'), z_full)
ds['z_half'] = (('time', 'halflevel'), z_half)


# %%
ds.tcwv.plot()

# %%
ds.tclw.plot()

# %%
ds.vis.plot()
plt.yscale('log')

# %%
# Check that height levels look reasonable
ds_sel = ds.sel(level=slice(95,None)).sel(time="2025-08-20 06:00")
plt.plot(ds_sel.clwc,ds_sel.z)
plt.plot(ds_sel.ciwc,ds_sel.z)
plt.plot(ds_sel.crwc,ds_sel.z)
plt.plot(ds_sel.cswc,ds_sel.z)
# plt.plot(ds_sel.t-273.15,ds_sel.z)
# plt.plot(ds_sel.clwc,ds_sel.pres)
# plt.plot(ds_sel.ciwc,ds_sel.pres)
# plt.gca().invert_yaxis()

# %%


# %%
# Save combined file to nc
sdate = str(ds.time[0].dt.date.data).replace("-","")
edate = str(ds.time[-1].dt.date.data).replace("-","")
file = f"{CONFIG['outpath']}/ifs_oper_oden_{sdate}_{edate}_day1p5_12z.nc"

print(file)
ds.to_netcdf(file)

# %%
ds

# %%
ds.clwc.plot()

# %%



