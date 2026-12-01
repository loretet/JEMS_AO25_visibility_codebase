"""
Step 1 - Process the visibility observations.

Converts the PWD22 present-weather-sensor output (30-s records containing the
1-min and 10-min visibility) into hourly visibility values. The value used in
the paper is `visas10m_minimum`: the minimum of the 10-min visibility within the
1-hour interval centred on each full hour (Section 2.1). Other hourly
aggregates (harmonic and arithmetic means) are kept for Supplement S1.

Input : Bolin Centre Database, PATHS['obs_raw_dir'] / PATHS['obs_raw_file']
        (downloaded automatically if CONFIG['download'] = True)
Output: PATHS['obs_hourly']
Paper figures: Fig. S1 (obs_processing_reducedSet_2025-09-12),
               Fig. S2 (visibility_category_counts_obsProcessing_percentage)

Data reference:
Brooks, I. and Schulte, L. (2026). Visibility data from a present weather sensor
on the 7th deck of icebreaker Oden, expedition Canada-Sweden Arctic Ocean, 2025.
Dataset version 1. Bolin Centre Database.
https://doi.org/10.17043/oden-ao-2025-present-weather-1
"""

# %%
import requests
import zipfile
import io
import os
import xarray as xr
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

sns.set_style('whitegrid')
sns.set_context('talk')


#%% 1. CONFIGURATION
# Paths, time range, and observation download settings.

from config import PATHS, FIG_DIR, START_DATE, END_DATE

IMG_DIR = str(FIG_DIR)
CONFIG = {
    'start_date': START_DATE,
    'end_date': END_DATE,
    'save_figures': True,
    'download': True,   # download from the Bolin Centre only if the raw file is not already present
    'download_link': "https://bolin.su.se/data/s3/upload-next/next-s3-uploads/138b9309-929c-464c-916f-178d032534e3/Oden-AO2025-present-weather.zip",
    'preprocess_to_clean_1_min': False,       # Should be set to False (use raw PWD output as starting point for hourly processing)
    'paths': {
        'obs_in_dir': str(PATHS['obs_raw_dir']),
        'obs_in_file': PATHS['obs_raw_file'],
        'obs_out': str(PATHS['obs_hourly']),
    },
}


#%% 2. DOWNLOAD OBSERVATIONS
# Download and extract the raw observations when needed.
raw_obs_file = os.path.join(CONFIG['paths']['obs_in_dir'], CONFIG['paths']['obs_in_file'])
if CONFIG['download'] and not os.path.exists(raw_obs_file):
    link = CONFIG['download_link']
    print(f"Ensuring download path exists: {CONFIG['paths']['obs_in_dir']}")
    os.makedirs(CONFIG['paths']['obs_in_dir'], exist_ok=True)

    file_name = link.split("/")[-1]
    file_path = os.path.join(CONFIG['paths']['obs_in_dir'], file_name)
    if not os.path.exists(file_path):
        print(f"Downloading observation data from {link} to {CONFIG['paths']['obs_in_dir']}")
        r = requests.get(link)
        with open(file_path, 'wb') as f:
            f.write(r.content)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(os.path.join(CONFIG['paths']['obs_in_dir']))




#%% 3. PREPROCESS OBSERVATIONS
# Load the raw 30-second observations and resample to 1- and 10-minute series.
ds = xr.open_dataset(os.path.join(CONFIG['paths']['obs_in_dir'], CONFIG['paths']['obs_in_file']))

print("Bring visibility data to clean 1 minute intervals")
def resample_and_average(data_frame, var_name, resample_period='10min', percent_required=50):

    # Require sufficient valid samples before calculating a period mean.
    orig_period = np.diff(data_frame.index.values).min().astype(int)/6e10
    new_period  = float(resample_period.strip('min'))
    num_points  = np.ceil(np.floor(new_period/orig_period)*(percent_required/100.0))

    def my_mean(series, min_count):
        if len(series) - series.isnull().sum() >=  min_count: return series.mean()
        else: return np.nan

    rsamped_series = data_frame[var_name].resample(resample_period).agg(my_mean, min_count=num_points) 

    return rsamped_series

ds = ds.sel(time=slice(CONFIG['start_date'], CONFIG['end_date']))

ds = ds[['visibility_in_air_1min', 'visibility_in_air_10min']]
ds = ds.rename({
    'visibility_in_air_1min': 'vis_1min',
    'visibility_in_air_10min': 'vis_10min'
})

preprocess_to_clean_1_min = CONFIG['preprocess_to_clean_1_min']

if preprocess_to_clean_1_min:
    vis_df_01m_series = resample_and_average(ds.to_dataframe(), 'vis_1min', '1min', 30)
    vis_df_10m_series = resample_and_average(ds.to_dataframe(), 'vis_10min', '10min', 30)

    # Combine the cleaned 1- and 10-minute series in one dataset.
    vis_df_01m = vis_df_01m_series.to_xarray().rename({'time': 'time01'})
    vis_df_10m = vis_df_10m_series.to_xarray().rename({'time': 'time10'})
    ds = xr.merge([vis_df_01m, vis_df_10m])


#%% 4. COMPUTE HOURLY VISIBILITY METRICS
# Shift the resampling origin by 30 minutes so hourly values are centered on the hour.
start_plus_half_hour = pd.to_datetime(CONFIG['start_date']) + pd.Timedelta(minutes=30)
if preprocess_to_clean_1_min:
    ds_start = ds.sel(time01=slice(start_plus_half_hour, None), time10=slice(start_plus_half_hour, None))
else:
    ds_start = ds.sel(time=slice(start_plus_half_hour, None))

def harmonic_mean(data, axis):
    return data.shape[axis] / np.sum(1.0 / data, axis=axis)

if preprocess_to_clean_1_min:
    # Hourly quantiles and summary statistics of the 1-minute series.
    vis_hourly_15min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(15/60, method='closest_observation', dim='time01')
    vis_hourly_10min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(10/60, method='closest_observation', dim='time01')
    vis_hourly_5min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(5/60, method='closest_observation', dim='time01')
    vis_hourly_1min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(1/60, method='closest_observation', dim='time01')

    # Drop quantile coordinates before merging arrays into a common dataset.
    vis_hourly_15min = vis_hourly_15min.drop_vars('quantile')
    vis_hourly_10min = vis_hourly_10min.drop_vars('quantile')
    vis_hourly_5min = vis_hourly_5min.drop_vars('quantile')
    vis_hourly_1min = vis_hourly_1min.drop_vars('quantile')

    vis_hourly_minimum = ds_start.vis_1min.resample(time01='1h', origin='start').min(dim='time01')
    vis_hourly_median = ds_start.vis_1min.resample(time01='1h', origin='start').median(dim='time01')

    # Hourly minimum of the 10-minute visibility series.
    vis_hourly_10mminimum = ds_start.vis_10min.resample(time10='1h', origin='start').min(dim='time10')

    # Hourly harmonic and arithmetic means of the 1- and 10-minute series.
    vis_hourly_01mharmonic = ds_start.vis_1min.resample(time01='1h', origin='start').reduce(harmonic_mean).assign_coords(time01=vis_hourly_15min.time01 + pd.Timedelta(minutes=30))
    vis_hourly_10mharmonic = ds_start.vis_10min.resample(time10='1h', origin='start').reduce(harmonic_mean).assign_coords(time10=vis_hourly_15min.time01.rename({'time01': 'time10'}) + pd.Timedelta(minutes=30))

    vis_hourly_01min_mean = ds_start.vis_1min.resample(time01='1h', origin='start').mean(dim='time01').assign_coords(time01=vis_hourly_15min.time01)
    vis_hourly_10min_mean = ds_start.vis_10min.resample(time10='1h', origin='start').mean(dim='time10').assign_coords(time10=vis_hourly_15min.time01.rename({'time01': 'time10'}))
else:
    # Hourly quantiles and summary statistics of the 1-minute series.
    origin = pd.to_datetime(CONFIG['start_date']) + pd.Timedelta(minutes=30)
    vis_hourly_15min = ds_start.vis_1min.resample(time='1h', origin=origin).quantile(15/60, method='closest_observation', dim='time')
    vis_hourly_10min = ds_start.vis_1min.resample(time='1h', origin=origin).quantile(10/60, method='closest_observation', dim='time')
    vis_hourly_5min = ds_start.vis_1min.resample(time='1h', origin=origin).quantile(5/60, method='closest_observation', dim='time')
    vis_hourly_1min = ds_start.vis_1min.resample(time='1h', origin=origin).quantile(1/60, method='closest_observation', dim='time')

    # Drop quantile coordinates before merging arrays into a common dataset.
    vis_hourly_15min = vis_hourly_15min.drop_vars('quantile')
    vis_hourly_10min = vis_hourly_10min.drop_vars('quantile')
    vis_hourly_5min = vis_hourly_5min.drop_vars('quantile')
    vis_hourly_1min = vis_hourly_1min.drop_vars('quantile')

    vis_hourly_minimum = ds_start.vis_1min.resample(time='1h', origin=origin).min(dim='time')
    vis_hourly_median = ds_start.vis_1min.resample(time='1h', origin=origin).median(dim='time')

    # Hourly minimum of the 10-minute output.
    vis_hourly_10mminimum = ds_start.vis_10min.resample(time='1h', origin=origin).min(dim='time')
    
    # Hourly harmonic and arithmetic means of the 1- and 10-minute series.
    vis_hourly_01mharmonic = ds_start.vis_1min.resample(time='1h', origin=origin).reduce(harmonic_mean)
    vis_hourly_10mharmonic = ds_start.vis_10min.resample(time='1h', origin=origin).reduce(harmonic_mean)

    vis_hourly_01min_mean = ds_start.vis_1min.resample(time='1h', origin=origin).mean(dim='time')
    vis_hourly_10min_mean = ds_start.vis_10min.resample(time='1h', origin=origin).mean(dim='time')

    
if preprocess_to_clean_1_min:
    # Shift hourly timestamps to the center of each interval.
    vis_hourly_15min_centered = vis_hourly_15min.assign_coords(time01=vis_hourly_15min.time01 + pd.Timedelta(minutes=30))
    vis_hourly_10min_centered = vis_hourly_10min.assign_coords(time01=vis_hourly_10min.time01 + pd.Timedelta(minutes=30))
    vis_hourly_5min_centered = vis_hourly_5min.assign_coords(time01=vis_hourly_5min.time01 + pd.Timedelta(minutes=30))
    vis_hourly_1min_centered = vis_hourly_1min.assign_coords(time01=vis_hourly_1min.time01 + pd.Timedelta(minutes=30))
    vis_hourly_minimum_centered = vis_hourly_minimum.assign_coords(time01=vis_hourly_minimum.time01 + pd.Timedelta(minutes=30))
    vis_hourly_median_centered = vis_hourly_median.assign_coords(time01=vis_hourly_median.time01 + pd.Timedelta(minutes=30))

    vis_hourly_10mminimum_centered = vis_hourly_10mminimum.assign_coords(time10=vis_hourly_10mminimum.time10 + pd.Timedelta(minutes=30))
    vis_hourly_01mharmonic_centered = vis_hourly_01mharmonic.assign_coords(time01=vis_hourly_15min_centered.time01)
    vis_hourly_10mharmonic_centered = vis_hourly_10mharmonic.assign_coords(time10=vis_hourly_15min_centered.time01.rename({'time01': 'time10'}))
    vis_hourly_01min_mean_centered = vis_hourly_01min_mean.assign_coords(time01=vis_hourly_15min_centered.time01)
    vis_hourly_10min_mean_centered = vis_hourly_10min_mean.assign_coords(time10=vis_hourly_15min_centered.time01.rename({'time01': 'time10'}))
else:
    # Shift hourly timestamps to the center of each interval.
    vis_hourly_15min_centered = vis_hourly_15min.assign_coords(time=vis_hourly_15min.time + pd.Timedelta(minutes=30))
    vis_hourly_10min_centered = vis_hourly_10min.assign_coords(time=vis_hourly_10min.time + pd.Timedelta(minutes=30))
    vis_hourly_5min_centered = vis_hourly_5min.assign_coords(time=vis_hourly_5min.time + pd.Timedelta(minutes=30))
    vis_hourly_1min_centered = vis_hourly_1min.assign_coords(time=vis_hourly_1min.time + pd.Timedelta(minutes=30))
    vis_hourly_minimum_centered = vis_hourly_minimum.assign_coords(time=vis_hourly_minimum.time + pd.Timedelta(minutes=30))
    vis_hourly_median_centered = vis_hourly_median.assign_coords(time=vis_hourly_median.time + pd.Timedelta(minutes=30))

    vis_hourly_10mminimum_centered = vis_hourly_10mminimum.assign_coords(time=vis_hourly_10mminimum.time + pd.Timedelta(minutes=30))
    vis_hourly_01mharmonic_centered = vis_hourly_01mharmonic.assign_coords(time=vis_hourly_01mharmonic.time + pd.Timedelta(minutes=30))
    vis_hourly_10mharmonic_centered = vis_hourly_10mharmonic.assign_coords(time=vis_hourly_10mharmonic.time + pd.Timedelta(minutes=30))
    vis_hourly_01min_mean_centered = vis_hourly_01min_mean.assign_coords(time=vis_hourly_01min_mean.time + pd.Timedelta(minutes=30))
    vis_hourly_10min_mean_centered = vis_hourly_10min_mean.assign_coords(time=vis_hourly_10min_mean.time + pd.Timedelta(minutes=30))

#%% 5. WRITE PROCESSED DATA
# Save the original-resolution series and hourly summary metrics to NetCDF.
if preprocess_to_clean_1_min:
    ds_hourly = xr.merge([
        ds.vis_1min.rename('visas_01min'),
        ds.vis_10min.rename('visas_10min'),
        vis_hourly_10mminimum_centered.rename('visas10m_minimum').rename({'time10': 'time'}),
        vis_hourly_01mharmonic_centered.rename('visas01m_harmonic').rename({'time01': 'time'}),
        vis_hourly_10mharmonic_centered.rename('visas10m_harmonic').rename({'time10': 'time'}),
        vis_hourly_01min_mean_centered.rename('visas01m_mean').rename({'time01': 'time'}),
        vis_hourly_10min_mean_centered.rename('visas10m_mean').rename({'time10': 'time'}),
        
    ])
else:
    ds_hourly = xr.merge([
        ds.vis_1min.rename('visas_01min').rename({'time':'time_orig'}),
        ds.vis_10min.rename('visas_10min').rename({'time':'time_orig'}),
        vis_hourly_10mminimum_centered.rename('visas10m_minimum'),
        vis_hourly_01mharmonic_centered.rename('visas01m_harmonic'),
        vis_hourly_10mharmonic_centered.rename('visas10m_harmonic'),
        vis_hourly_01min_mean_centered.rename('visas01m_mean'),
        vis_hourly_10min_mean_centered.rename('visas10m_mean'),
    ], join='outer')

os.makedirs(os.path.dirname(CONFIG['paths']['obs_out']), exist_ok=True)
ds_hourly.to_netcdf(CONFIG['paths']['obs_out'])


#%% 6.1 DIAGNOSTIC FIGURES – Timeseries
# Compare hourly aggregation methods and their visibility distributions.
plot_dir = f'{IMG_DIR}/obs_processing/examples'
os.makedirs(plot_dir, exist_ok=True)


for date in pd.date_range('2025-08-12', '2025-09-15', freq='1D'):
    print(date)
    plt.figure(figsize=(15,5))
    time_slice = slice(f'{date} 00:00:00', f'{date} 23:59:59')
    
    vis_hourly_harmonic = ds_hourly.visas01m_harmonic.sel(time=time_slice) 

    if preprocess_to_clean_1_min:
        ds.vis_1min.sel(time01=time_slice).plot(label='PWD22 1-min output',c ='k', alpha=0.5, lw=0.5, drawstyle='steps-mid')
        ds.vis_10min.sel(time10=time_slice).plot(label='PWD22 10-min output',c ='k', alpha=0.5, drawstyle='steps-mid')
    else:
        ds_hourly.visas_01min.sel(time_orig=time_slice).plot(label='PWD22 1-min output',c ='k', alpha=0.5, lw=0.5, drawstyle='steps-mid')
        ds_hourly.visas_10min.sel(time_orig=time_slice).plot(label='PWD22 10-min output',c ='k', alpha=0.5, drawstyle='steps-mid')

    ds_hourly.visas01m_harmonic.sel(time=time_slice).plot(label='Hourly harmonic mean of 1-min output', drawstyle='steps-mid')

    ds_hourly.visas10m_minimum.sel(time=time_slice).plot(label='Hourly minimum of 10-min output', drawstyle='steps-mid')

    plt.axhline(800, color='darkred', linestyle='--', label='800 m threshold')

    plt.yscale('log')

    plt.grid(which='minor', axis='y', linestyle=':', linewidth=0.5)
    
    plt.yticks([1000, 10000,], ['1000', '10000'])

    plt.ylabel('Visibility (m)')
    plt.xlabel('Time')
    plt.legend(ncol=3, loc='upper left', bbox_to_anchor=(-0.02, 1.25))
    if CONFIG['save_figures']:
        plt.savefig(f'{plot_dir}/obs_processing_reducedSet_{date.strftime("%Y-%m-%d")}.png', bbox_inches='tight')
        plt.savefig(f'{plot_dir}/obs_processing_reducedSet_{date.strftime("%Y-%m-%d")}.pdf', bbox_inches='tight')
    plt.show()
    plt.close()



#%% 6.1.2 DIAGNOSTIC FIGURES – Understand PWD processing
if not preprocess_to_clean_1_min:
    data_replicates = {}
    data_replicates['rolling_mean'] = ds_hourly.visas_01min.rolling(time_orig=20).mean()
    data_replicates['rolling_median'] = ds_hourly.visas_01min.rolling(time_orig=20).median()
    # data_replicates['rolling_harmonic_center'] = ds_hourly.visas_01min.rolling(time_orig=20, center=True).reduce(harmonic_mean)
    data_replicates['rolling_harmonic'] = ds_hourly.visas_01min.rolling(time_orig=20).reduce(harmonic_mean)

    # Plot timeseries orig 10_min data against attempts of replication from 1_min data
    for date in pd.date_range('2025-08-12', '2025-09-15', freq='1D'):
        print(date)
        plt.figure(figsize=(15,5))
        time_slice = slice(f'{date} 00:00:00', f'{date} 23:59:59')
        
 
        # ds_hourly.visas_01min.sel(time_orig=time_slice).plot(label='PWD22 1-min output',c ='k', alpha=0.5, lw=0.5, drawstyle='steps-mid')
        ds_hourly.visas_10min.sel(time_orig=time_slice).plot(label='PWD22 10-min output',c ='k', alpha=0.5, drawstyle='steps-mid')

        for key, data in data_replicates.items():
            data.sel(time_orig=time_slice).plot(label=f'10min-{key} of 1-min output', alpha=0.5, drawstyle='steps-mid')


        plt.axhline(800, color='darkred', linestyle='--')

        plt.yscale('log')

        plt.grid(which='minor', axis='y', linestyle=':', linewidth=0.5)
        
        plt.yticks([1000, 10000,], ['1000', '10000'])

        plt.ylabel('Visibility (m)')
        plt.xlabel('Time')
        plt.legend(ncol=2, loc='upper left', bbox_to_anchor=(-0.02, 1.25))
        if CONFIG['save_figures']:
            plt.savefig(f'{plot_dir}/obs_processing_PWD_{date.strftime("%Y-%m-%d")}.png', bbox_inches='tight')
            plt.savefig(f'{plot_dir}/obs_processing_PWD_{date.strftime("%Y-%m-%d")}.pdf', bbox_inches='tight')
        plt.show()
        plt.close()


    # Plot scatter plot orig 10_min data against attempts of replication from 1_min data
    ncols = len(data_replicates)
    fig, axs = plt.subplots(ncols=ncols, figsize=(8*ncols,6), dpi=300)
    for ax, (key, data) in zip(axs, data_replicates.items()):
        ax.scatter(ds_hourly.visas_10min, data, marker='.', alpha=0.5, label=key, s=1)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('PWD22 10-min output')
        ax.set_ylabel('Aggregated PWD22 1-min output')
        ax.set_title(f'Scatter plot of 10-min vs {key}')
        ax.grid(True, which='both', linestyle=':', linewidth=0.5)
        # ax.legend(loc='upper left', bbox_to_anchor=(1, 1))

    plt.show()
    plt.close()

#%% 6.2 DIAGNOSTIC FIGURES – Visibility Distributions

cp = sns.color_palette("colorblind")
# Insert light grey and gray before the colorblind palette
cp = ['lightgrey', 'grey'] + cp

variable_names_for_legend = {
    'visas_01min': 'PWD22 1-min output',
    'visas_10min': 'PWD22 10-min output',
    'visas10m_minimum': 'Hourly minimum of 10-min output',
    'visas01m_harmonic': 'Hourly harmonic mean of 1-min output',
    'visas10m_harmonic': 'Hourly harmonic mean of 10-min output',
    'visas01m_mean': 'Hourly mean of 1-min output',
    'visas10m_mean': 'Hourly mean of 10-min output'
}

# Compare visibility distributions across aggregation methods.
from utils import set_nice_log_ticks

bins = np.logspace(np.log10(100), np.log10(20000), 50)

plt.figure(figsize=(8,6), dpi=300)

kw_args = {
    'density': False,
    'bins': bins,
}

if CONFIG['preprocess_to_clean_1_min']:
    time_orig_to_hourly_01min = 1/60
    time_orig_to_hourly_10min = 1/6
else:
    time_orig_to_hourly_01min = ds_hourly.time.data.size / ds_hourly.time_orig.data.size
    time_orig_to_hourly_10min = time_orig_to_hourly_01min

counts, edges = np.histogram(ds_hourly.visas_10min, bins=bins)
plt.stairs(counts*time_orig_to_hourly_10min, edges, fill=True, alpha=0.2, color='k', label='PWD22 10-min output')

counts, edges = np.histogram(ds_hourly.visas_01min, bins=bins)
plt.stairs(counts*time_orig_to_hourly_01min, edges, fill=True, alpha=0.2, color='darkred', label='PWD22 1-min output')

counts, edges = np.histogram(ds_hourly.visas10m_minimum, bins=bins)
plt.stairs(counts, edges, fill=False, alpha=0.5, label='Hourly minimum of 10-min output')

counts, edges = np.histogram(ds_hourly.visas01m_harmonic, bins=bins)
plt.stairs(counts, edges, fill=False, alpha=0.5, label='Hourly harmonic mean of 1-min output')

counts, edges = np.histogram(ds_hourly.visas10m_harmonic, bins=bins)
plt.stairs(counts, edges, fill=False, alpha=0.5, label='Hourly harmonic mean of 10-min output')


plt.xscale('log')
set_nice_log_ticks(plt.gca(), which='x')
plt.xlabel('Visibility (m)')
plt.ylabel('Frequency')
plt.legend(loc='upper left', ncol=1)

plt.show()
plt.close()

def plot_quantiles(data, ax, plot_kwargs={}, time_var='time'):
    data = data.dropna(time_var).data
    ax.scatter(np.sort(data), np.linspace(0, 1, len(data), endpoint=False), **plot_kwargs)

plt.figure(figsize=(8,6), dpi=300)
ax = plt.gca()
for i, variable in enumerate(ds_hourly.data_vars):
    plot_quantiles(ds_hourly[variable], ax, plot_kwargs={'label': variable_names_for_legend[variable], 's': 10, 'color': cp[i]}, time_var=ds_hourly[variable].dims[0])
    plt.xscale('log')
    set_nice_log_ticks(plt.gca(), which='x')
    plt.xlabel('Visibility (m)')
    plt.ylabel('Cumulative Probability')
    plt.legend(loc='upper left', ncol=1)

plt.show()
plt.close()


#%% 6.3 DIAGNOSTIC FIGURES – Visibility Categories
# Compare hourly-equivalent counts across visibility categories.
plot_dir = f'{IMG_DIR}/obs_processing'
os.makedirs(plot_dir, exist_ok=True)

cp = sns.color_palette("colorblind")
# Insert light grey and gray before the colorblind palette
cp = ['lightgrey', 'grey'] + cp

variable_names_for_legend = {
    'visas_01min': 'PWD22 1-min output',
    'visas_10min': 'PWD22 10-min output',
    'visas10m_minimum': 'Hourly minimum of 10-min output',
    'visas01m_harmonic': 'Hourly harmonic mean of 1-min output',
    'visas10m_harmonic': 'Hourly harmonic mean of 10-min output',
    'visas01m_mean': 'Hourly mean of 1-min output',
    'visas10m_mean': 'Hourly mean of 10-min output'
}

bins = np.array([0,800,3000,100000])
labels = ['vis<=800m', '800m<vis<=3km', 'vis>3km']

vis_categories = {}
for variable in ds_hourly.data_vars:
    vis_categories[variable] = pd.cut(ds_hourly[variable], bins=bins, labels=labels)

vis_cat_counts = {}
for variable in ds_hourly.data_vars:
    vis_cat_counts[variable] = vis_categories[variable].value_counts().sort_index()

if CONFIG['preprocess_to_clean_1_min']:
    time_orig_to_hourly_01min = 1/60
    time_orig_to_hourly_10min = 1/6
else:
    time_orig_to_hourly_01min = ds_hourly.time.data.size / ds_hourly.time_orig.data.size
    time_orig_to_hourly_10min = time_orig_to_hourly_01min

# Normalize sub-hourly counts to hourly-equivalent frequencies.
vis_cat_counts['visas_10min'] = vis_cat_counts['visas_10min'] * time_orig_to_hourly_10min
vis_cat_counts['visas_01min'] = vis_cat_counts['visas_01min'] * time_orig_to_hourly_01min

df = pd.DataFrame({
    'Visibility Category': np.concatenate([vis_cat_counts[variable].index for variable in vis_cat_counts]),
    'Count': np.concatenate([vis_cat_counts[variable].values for variable in vis_cat_counts]),
    'Dataset': np.concatenate([[variable]*len(vis_cat_counts[variable]) for variable in vis_cat_counts])
})

plt.show()
plt.close()


plt.figure(figsize=(12,8))
p = sns.barplot(data=df, x='Visibility Category', y='Count', hue='Dataset', palette=cp)
handles, labels = plt.gca().get_legend_handles_labels()
labels = [variable_names_for_legend.get(label, label) for label in labels]
plt.legend(handles, labels, loc='upper left')
plt.ylabel('Frequency')

# Annotate the percentage on top of the bars only for bars
show_percentage = True

if show_percentage:
    for p in plt.gca().patches:
        if p.get_height() > 0: # check bar is larger than 0
            height = p.get_height()
            total = vis_cat_counts['visas_01min'].sum()
            percentage = height / total * 100
            plt.gca().annotate(f'{percentage:.0f}%', (p.get_x() + p.get_width() / 2., height), ha='center', va='center', xytext=(0, 10), textcoords='offset points', size=12)

if CONFIG['save_figures']:
    if show_percentage:
        plt.savefig(plot_dir + '/visibility_category_counts_obsProcessing_percentage.png', dpi=300, bbox_inches='tight')
        plt.savefig(plot_dir + '/visibility_category_counts_obsProcessing_percentage.pdf', dpi=300, bbox_inches='tight')
    else:
        plt.savefig(plot_dir + '/visibility_category_counts_obsProcessing.png', dpi=300, bbox_inches='tight')
        plt.savefig(plot_dir + '/visibility_category_counts_obsProcessing.pdf', dpi=300, bbox_inches='tight')

plt.show()
plt.close()


# %%
