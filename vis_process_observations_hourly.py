# %% [markdown]
# # Process observations
# Convert raw observations into hourly visibility metrics for model verification.
# The study uses the minimum 10-minute visibility within each hour, centered on the hour.
#
# Data Reference:
# 
# Ian Brooks, Luise Schulte (2026) Visibility data from a present weather sensor on the 7th deck of icebreaker Oden, expedition Canada-Sweden Arctic Ocean, 2025. Dataset version 1. Bolin Centre Database. https://doi.org/10.17043/oden-ao-2025-present-weather-1

# %%
import requests
import zipfile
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

RUN_DIR="/home/nelc/Projects/visibility_study"
IMG_DIR="/home/nelc/Projects/visibility_study/Figures"
CONFIG = {
    'start_date': '2025-08-12 00:00',
    'end_date': '2025-09-16 00:00',
    'download': True,
    'download_link': "https://bolin.su.se/data/s3/upload-next/next-s3-uploads/138b9309-929c-464c-916f-178d032534e3/Oden-AO2025-present-weather.zip",
    'paths': {
        'obs_in_dir': f'{RUN_DIR}/obs_data/download/',
        'obs_in_file': f'PWD22_PresentWeatherSensor_AO2025_30s_v01.nc',
        'obs_out': f'{RUN_DIR}/obs_data/AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc',
    },
}


#%% 2. DOWNLOAD OBSERVATIONS
# Download and extract the raw observations when needed.
if CONFIG['download']:
    link = CONFIG['download_link']

    print(f"Ensuring download path exists: {CONFIG['paths']['obs_in_dir']}")
    os.makedirs(CONFIG['paths']['obs_in_dir'], exist_ok=True)

    file_name = link.split("/")[-1]
    file_path = os.path.join(CONFIG['paths']['obs_in_dir'], file_name)
    if not os.path.exists(file_path):
        print(f"Downloading observation data from {link} to {CONFIG['paths']['obs_in_dir']}")
        with requests.get(link, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(file_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
    extracted_obs_file = os.path.join(CONFIG['paths']['obs_in_dir'], CONFIG['paths']['obs_in_file'])
    if not os.path.exists(extracted_obs_file):
        extract_dir = os.path.abspath(CONFIG['paths']['obs_in_dir'])
        with zipfile.ZipFile(file_path) as z:
            for member in z.infolist():
                member_path = os.path.abspath(os.path.join(extract_dir, member.filename))
                if member_path != extract_dir and not member_path.startswith(extract_dir + os.sep):
                    raise ValueError(f"Unsafe zip member path: {member.filename}")
            z.extractall(extract_dir)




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

vis_df_01m_series = resample_and_average(ds.to_dataframe(), 'vis_1min', '1min', 30)
vis_df_10m_series = resample_and_average(ds.to_dataframe(), 'vis_10min', '10min', 30)

# Combine the cleaned 1- and 10-minute series in one dataset.
vis_df_01m = vis_df_01m_series.to_xarray().rename({'time': 'time01'})
vis_df_10m = vis_df_10m_series.to_xarray().rename({'time': 'time10'})
ds = xr.merge([vis_df_01m, vis_df_10m])


#%% 4. COMPUTE HOURLY VISIBILITY METRICS
# Shift the resampling origin by 30 minutes so hourly values are centered on the hour.
start_plus_half_hour = pd.to_datetime(CONFIG['start_date']) + pd.Timedelta(minutes=30)
ds_start = ds.sel(time01=slice(start_plus_half_hour, None), time10=slice(start_plus_half_hour, None))

# Hourly quantiles and summary statistics of the 1-minute series.
vis_hourly_15min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(15/60, method='closest_observation', dim='time01')
vis_hourly_10min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(10/60, method='closest_observation', dim='time01')
vis_hourly_5min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(5/60, method='closest_observation', dim='time01')
vis_hourly_1min = ds_start.vis_1min.resample(time01='1h', origin='start').quantile(1/60, method='closest_observation', dim='time01')

vis_hourly_minimum = ds_start.vis_1min.resample(time01='1h', origin='start').min(dim='time01')
vis_hourly_median = ds_start.vis_1min.resample(time01='1h', origin='start').median(dim='time01')

# Drop quantile coordinates before merging arrays into a common dataset.
vis_hourly_15min = vis_hourly_15min.drop_vars('quantile')
vis_hourly_10min = vis_hourly_10min.drop_vars('quantile')
vis_hourly_5min = vis_hourly_5min.drop_vars('quantile')
vis_hourly_1min = vis_hourly_1min.drop_vars('quantile')


# Hourly minimum of the 10-minute visibility series.
vis_hourly_10mminimum = ds_start.vis_10min.resample(time10='1h', origin='start').min(dim='time10')

def harmonic_mean(data, axis):
    valid_data = np.where((data > 0) & np.isfinite(data), data, np.nan)
    reciprocal_sum = np.nansum(1.0 / valid_data, axis=axis)
    valid_count = np.sum(~np.isnan(valid_data), axis=axis)
    return np.where((valid_count > 0) & (reciprocal_sum > 0), valid_count / reciprocal_sum, np.nan)


# Hourly harmonic and arithmetic means of the 1- and 10-minute series.
vis_hourly_01mharmonic = ds_start.vis_1min.resample(time01='1h', origin='start').reduce(harmonic_mean).assign_coords(time01=vis_hourly_15min.time01)
vis_hourly_10mharmonic = ds_start.vis_10min.resample(time10='1h', origin='start').reduce(harmonic_mean).assign_coords(time10=vis_hourly_15min.time01.rename({'time01': 'time10'}))

vis_hourly_01min_mean = ds_start.vis_1min.resample(time01='1h', origin='start').mean(dim='time01').assign_coords(time01=vis_hourly_15min.time01)
vis_hourly_10min_mean = ds_start.vis_10min.resample(time10='1h', origin='start').mean(dim='time10').assign_coords(time10=vis_hourly_15min.time01.rename({'time01': 'time10'}))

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


#%% 5. WRITE PROCESSED DATA
# Save the original-resolution series and hourly summary metrics to NetCDF.
ds_hourly = xr.merge([
    ds.vis_1min.rename('visas_01min'),
    ds.vis_10min.rename('visas_10min'),
    vis_hourly_10mminimum_centered.rename('visas10m_minimum').rename({'time10': 'time'}),
    vis_hourly_01mharmonic_centered.rename('visas01m_harmonic').rename({'time01': 'time'}),
    vis_hourly_10mharmonic_centered.rename('visas10m_harmonic').rename({'time10': 'time'}),
    vis_hourly_01min_mean_centered.rename('visas01m_mean').rename({'time01': 'time'}),
    vis_hourly_10min_mean_centered.rename('visas10m_mean').rename({'time10': 'time'}),
    
])

os.makedirs(os.path.dirname(CONFIG['paths']['obs_out']), exist_ok=True)
ds_hourly.to_netcdf(CONFIG['paths']['obs_out'])


#%% 6. DIAGNOSTIC FIGURES
# Compare hourly aggregation methods and their visibility distributions.
plot_dir = f'{IMG_DIR}/obs_processing/examples'
os.makedirs(plot_dir, exist_ok=True)
for date in pd.date_range('2025-08-12', '2025-09-15', freq='1D'):
    print(date)
    plt.figure(figsize=(15,5))
    time_slice = slice(f'{date} 00:00:00', f'{date} 23:59:59')
    
    vis_hourly_harmonic = ds_start.vis_1min.sel(time01=time_slice).resample(time01='1h', origin='start').reduce(harmonic_mean).assign_coords(time01=vis_hourly_15min_centered.sel(time01=time_slice).time01)  
    
    ds.vis_1min.sel(time01=time_slice).plot(label='Original (1 min)',c ='k', alpha=0.5, lw=0.5, drawstyle='steps-mid')
    ds.vis_10min.sel(time10=time_slice).plot(label='Original (10 min)',c ='k', alpha=0.5, drawstyle='steps-mid')
    vis_hourly_harmonic.sel(time01=time_slice).plot(label='Hourly (1min Harmonic Mean)', drawstyle='steps-post')
    vis_hourly_10mminimum_centered.sel(time10=time_slice).plot(label='Hourly (10min Minimum)', drawstyle='steps-post')

    plt.axhline(800, color='darkred', linestyle='--', label='800 m threshold')

    plt.yscale('log')

    plt.grid(which='minor', axis='y', linestyle=':', linewidth=0.5)
    
    plt.yticks([1000, 10000,], ['1000', '10000'])

    plt.ylabel('Visibility (m)')
    plt.xlabel('Time')
    plt.legend()
    plt.savefig(f'{plot_dir}/obs_processing_reducedSet_{date.strftime("%Y-%m-%d")}.png', bbox_inches='tight')
    plt.close()




# Compare visibility distributions across aggregation methods.
from utils import set_nice_log_ticks

bins = np.logspace(np.log10(100), np.log10(20000), 50)

plt.figure(figsize=(6,4), dpi=300)

counts, edges = np.histogram(ds_hourly.visas_10min, bins=bins)
plt.stairs(counts/60*10, edges, fill=True, alpha=0.2, color='k', label='Orig (10min)')

counts, edges = np.histogram(ds_hourly.visas_01min, bins=bins)
plt.stairs(counts/60*1, edges, fill=True, alpha=0.2, color='darkred', label='Orig (01min)')

counts, edges = np.histogram(ds_hourly.visas10m_minimum, bins=bins)
plt.stairs(counts, edges, fill=False, alpha=0.5, label='Hourly (10min minimum)')

counts, edges = np.histogram(ds_hourly.visas01m_harmonic, bins=bins)
plt.stairs(counts, edges, fill=False, alpha=0.5, label='Hourly (01min harmonic mean)')

counts, edges = np.histogram(ds_hourly.visas10m_harmonic, bins=bins)
plt.stairs(counts, edges, fill=False, alpha=0.5, label='Hourly (10min harmonic mean)')


plt.xscale('log')
set_nice_log_ticks(plt.gca(), which='x')
plt.xlabel('Visibility (m)')
plt.ylabel('Frequency')
plt.legend(loc='upper left', fontsize=8, ncol=2)


def plot_quantiles(data, ax, plot_kwargs=None, time_var='time'):
    if plot_kwargs is None:
        plot_kwargs = {}
    data = data.dropna(time_var).data
    ax.scatter(np.sort(data), np.linspace(0, 1, len(data), endpoint=False), **plot_kwargs)

plt.figure(figsize=(8,6), dpi=300)
ax = plt.gca()
for variable in ds_hourly.data_vars:
    plot_quantiles(ds_hourly[variable], ax, plot_kwargs={'label': variable, 's': 10}, time_var=ds_hourly[variable].dims[0])
    plt.xscale('log')
    set_nice_log_ticks(plt.gca(), which='x')
    plt.xlabel('Visibility (m)')
    plt.ylabel('Cumulative Probability')
    plt.legend(loc='upper left', fontsize=8, ncol=2)


cp = sns.color_palette("colorblind")

# Compare hourly-equivalent counts across visibility categories.
plot_dir = f'{IMG_DIR}/obs_processing'
os.makedirs(plot_dir, exist_ok=True)


variable_names_for_legend = {
    'visas_01min': 'Orig (01min)',
    'visas_10min': 'Orig (10min)',
    'visas10m_minimum': 'Hourly (10min minimum)',
    'visas01m_harmonic': 'Hourly (01min harmonic mean)',
    'visas10m_harmonic': 'Hourly (10min harmonic mean)',
    'visas01m_mean': 'Hourly (01min mean)',
    'visas10m_mean': 'Hourly (10min mean)'
}

bins = np.array([0,800,3000,100000])
labels = ['vis<=800m', '800m<vis<=3km', 'vis>3km']

vis_categories = {}
for variable in ds_hourly.data_vars:
    vis_categories[variable] = pd.cut(ds_hourly[variable], bins=bins, labels=labels)

vis_cat_counts = {}
for variable in ds_hourly.data_vars:
    vis_cat_counts[variable] = vis_categories[variable].value_counts().sort_index()

# Normalize sub-hourly counts to hourly-equivalent frequencies.
vis_cat_counts['visas_10min'] = vis_cat_counts['visas_10min'] / 6
vis_cat_counts['visas_01min'] = vis_cat_counts['visas_01min'] / 60

df = pd.DataFrame({
    'Visibility Category': np.concatenate([vis_cat_counts[variable].index for variable in vis_cat_counts]),
    'Count': np.concatenate([vis_cat_counts[variable].values for variable in vis_cat_counts]),
    'Dataset': np.concatenate([[variable]*len(vis_cat_counts[variable]) for variable in vis_cat_counts])
})


plt.figure(figsize=(12,8))
p = sns.barplot(data=df, x='Visibility Category', y='Count', hue='Dataset', palette=cp)
handles, labels = plt.gca().get_legend_handles_labels()
labels = [variable_names_for_legend.get(label, label) for label in labels]
plt.legend(handles, labels, loc='upper left')
plt.ylabel('Frequency')

# Annotate the percentage on top of the bars only for bars
show_percentage = True
if show_percentage:
    ax = plt.gca()
    hue_order = list(vis_cat_counts.keys())
    target_dataset = 'visas_01min'
    if target_dataset in hue_order:
        container = ax.containers[hue_order.index(target_dataset)]
        total = vis_cat_counts[target_dataset].sum()
        for bar in container:
            if bar.get_height() <= 0:
                continue
            height = bar.get_height()
            percentage = height / total * 100
            ax.annotate(f'{percentage:.0f}%', (bar.get_x() + bar.get_width() / 2., height), ha='center', va='center', xytext=(0, 10), textcoords='offset points', size=12)


if show_percentage:
    plt.savefig(plot_dir + '/visibility_category_counts_obsProcessing_percentage.png', dpi=300, bbox_inches='tight')
else:
    plt.savefig(plot_dir + '/visibility_category_counts_obsProcessing.png', dpi=300, bbox_inches='tight')
