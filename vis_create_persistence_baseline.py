# %% [markdown]
# # Creating persistence forecasts
# In the recommendation for verifying local forecasts, they suggest to evaluate model's and forecaster's forecast against a persistence forecast to asses the added value of both.
# 
# Nurmi 2003: "Recommendations on the verification of local weather forecasts",
# https://www.ecmwf.int/sites/default/files/elibrary/2003/11401-recommendations-verification-local-weather-forecasts.pdf

# %%
import xarray as xr
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# %%
import seaborn as sns
sns.set_style('whitegrid')
sns.set_context('talk')


#%% 1. CONFIGURATION AND REGISTRY
# All parameters, paths, and metadata governing the analysis.

RUN_DIR="/home/nelc/Projects/visibility_study"
CONFIG = {
    'paths': {
        'obs_in': f'{RUN_DIR}/obs_data/AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc',
        'persist_out': f'{RUN_DIR}/obs_data/AO2025_20250812-20250915_persistence_forecast_v3.nc'
    },
}



# %%
ds_obs = xr.open_dataset(CONFIG['paths']['obs_in'])
ds_obs

# %% [markdown]
# # Time reference for persistence
# The forecaster has to deliver his forecast at 7:00 UTC in the morning to captain and crew.
# He starts his preparation by 5:45/6:00.
# 
# For the persistence forecast, we take the visibility at 6:00 UTC.


# %%
# Set the persistence prediction to the visibility value at 6:00 UTC for the rest of the day, until next day 5:00 UTC
for avg in ['10m_minimum', '01m_harmonic', '10m_harmonic', '01m_mean', '10m_mean']:
    persistence_col = f'persistence_{avg}'
    visas_col = f'visas{avg}'
    
    ds_obs[persistence_col] = ds_obs[visas_col].where(
        (ds_obs['time'].dt.hour == 6) & (ds_obs['time'].dt.minute == 0), 
        other=np.nan
    )
    ds_obs[persistence_col] = ds_obs[persistence_col].ffill(dim='time')


# %%
ds_obs['persistence_10m_minimum'].sel(time=slice('2025-08-12', '2025-08-16')).plot()
ds_obs['visas10m_minimum'].sel(time=slice('2025-08-12', '2025-08-16')).plot()

# %%
ds_obs['persistence_01m_harmonic'].sel(time=slice('2025-08-12', '2025-08-16')).plot()
ds_obs['visas01m_harmonic'].sel(time=slice('2025-08-12', '2025-08-16')).plot()

# %%
plt.figure(figsize=(12, 4))
ds_obs['persistence_01m_mean'].sel(time=slice('2025-08-13', '2025-08-16')).plot()
ds_obs['visas01m_mean'].sel(time=slice('2025-08-13', '2025-08-16')).plot()

# %%
# Plot all persistence forecasts together
plt.figure(figsize=(12, 6))
for avg in ['10m_minimum', '01m_harmonic', '10m_harmonic', '01m_mean', '10m_mean']:
    persistence_col = f'persistence_{avg}'
    ds_obs[persistence_col].sel(time=slice('2025-08-12', '2025-08-16')).plot(label=persistence_col)
ds_obs['visas_10min'].sel(time_orig=slice('2025-08-12', '2025-08-16')).plot(label='visas (orig)', color='k', linestyle='--', lw=1)
plt.yscale('log')
plt.legend(loc='upper left', ncol=2)

# %%
# Plot all persistence forecasts together
plt.figure(figsize=(12, 6))
for avg in ['10m_minimum', '01m_harmonic', '10m_harmonic', '01m_mean', '10m_mean']:
    persistence_col = f'persistence_{avg}'
    ds_obs[persistence_col].plot(label=persistence_col, marker='.', lw=0)

# Locate legend outside the plot area
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.yscale('log')


# %%
ds_persistence = ds_obs[['persistence_10m_minimum', 'persistence_01m_harmonic', 'persistence_10m_harmonic', 'persistence_01m_mean', 'persistence_10m_mean']]
ds_persistence.persistence_10m_minimum.attrs['long_name'] = 'Persistence forecast 6 UTC (10m minimum from 5:30-6:30 UTC)'
ds_persistence.persistence_01m_harmonic.attrs['long_name'] = 'Persistence forecast 6 UTC (01m harmonic from 5:30-6:30 UTC)'
ds_persistence.persistence_10m_harmonic.attrs['long_name'] = 'Persistence forecast 6 UTC (10m harmonic from 5:30-6:30 UTC)'
ds_persistence.persistence_01m_mean.attrs['long_name'] = 'Persistence forecast 6 UTC (01m mean from 5:30-6:30 UTC)'
ds_persistence.persistence_10m_mean.attrs['long_name'] = 'Persistence forecast 6 UTC (10m mean from 5:30-6:30 UTC)'


ds_persistence.attrs = {}
ds_persistence.attrs['description'] = 'Persistence forecasts derived from observed visibility data'
file = CONFIG['paths']['persist_out']
ds_persistence.to_netcdf(file)
ds_persistence


