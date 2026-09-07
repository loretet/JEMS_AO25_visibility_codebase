# %%
import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import pandas as pd
import seaborn as sns


# %%
sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")


#%% 1. CONFIGURATION AND REGISTRY
# All parameters, paths, and metadata governing the analysis.

RUN_DIR="/home/nelc/Projects/visibility_study"
IMG_DIR="/home/nelc/Projects/visibility_study/Figures"
CONFIG = {
    'fog_thresh': 0.8,
    'start_date': '2025-08-12 00:00',
    'end_date': '2025-09-16 00:00',
    'paths': {
        # 'taf': f'{RUN_DIR}/AO25_visibility_analysis/AO25_TAFs.xlsx',
        'obs': f'{RUN_DIR}/obs_data/AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc',
        'icestations': f'{RUN_DIR}/AO25_visibility_analysis/AO25_Icestations_red.xlsx',
        # 'ens': f'{RUN_DIR}/model_data/ifs_ens_oden_2025-08-11_2025-09-15_vis_day2.nc'
    },
    'obs_var': 'visas10m_minimum'
}

PERIODS = [
    ('2025-08-12 00:00', '2025-08-16 12:00', 'Period 1'),
    ('2025-08-16 13:00', '2025-09-03 00:00', 'Period 2'),
    ('2025-09-03 01:00', '2025-09-16 00:00', 'Period 3'),
    (CONFIG['start_date'], CONFIG['end_date'], 'Entire Cruise')
]

# %%
# Define start and end date for data retrieval (max time range from MODF))
sdate = CONFIG['start_date']
edate = CONFIG['end_date']


# %%
# Read Obs
ds_obs = xr.open_dataset(CONFIG['paths']['obs'])

ds_obs


# %%
# load ice station csv
df_icestations = pd.read_excel(CONFIG['paths']['icestations'])
df_icestations['aborted_due_to_weather'] = df_icestations.Comments.fillna('').str.contains('aborted', case=False)

# Drop moored stations
df_icestations = df_icestations[df_icestations['Heli/moored'] == 'Heli']

# Add datetime where available
df_icestations['datetime'] = df_icestations['Date'] + pd.to_timedelta(df_icestations['UTC Time'].astype(str))

# Estimated datetime where time is missing (assume 12:00 UTC on the given date)
df_icestations['datetime_guessed'] = df_icestations['Date'] + pd.to_timedelta('12h')
df_icestations['datetime_guessed'][df_icestations['UTC Time'].notna()] = pd.NaT  # Set to NaT where we have actual time info

df_icestations

# %%
def set_nice_dayly_weekly_ticks(ax):
    # Minor ticks with days for as grid lines
    ax.minorticks_on()
    locator = mdates.DayLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_minor_locator(locator)
    ax.grid(which='minor', alpha=0.5)

    # Major ticks with label and axes tick line
    ax.xaxis.set_ticks_position('bottom')
    locator = mdates.DayLocator(interval=7)
    formatter = mdates.AutoDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.grid(which='major', alpha=1)
    return 0


# %%

PERIODS = [
    ('2025-08-12 00:00', '2025-08-16 12:00', 'Period 1'),
    ('2025-08-16 13:00', '2025-09-03 00:00', 'Period 2'),
    ('2025-09-03 01:00', '2025-09-16 00:00', 'Period 3'),
    (sdate, edate, 'Entire Cruise')
]


# %%
# Plot visibility timeseries in chunks
n_chunks = 2  # Number of chunks to split the time series into
time_chunks = np.array_split(ds_obs.time.data, n_chunks)

fig, axs = plt.subplots(n_chunks, 1, figsize=(16, 4*n_chunks), sharey=True)

label_periods_once = False
obs_var = CONFIG['obs_var']
fog_thresh_m = CONFIG['fog_thresh'] * 1e3  # Convert from km to meters
for i, chunk in enumerate(time_chunks):
    start_date = chunk[0]
    end_date = chunk[-1]

    print(f'Start date: {start_date}, end date: {end_date}')
      
    time_slice = slice(start_date, end_date)
    ds_obs_chunk = ds_obs.sel(time=time_slice, time_orig=time_slice)

    df_chunk = df_icestations[(df_icestations['Date'] >= pd.to_datetime(start_date)) & (df_icestations['Date'] <= pd.to_datetime(end_date))]
    print(f'Total flights in chunk: {len(df_chunk)}')
    timed_flights_done = df_chunk[df_chunk['UTC Time'].notna() * ~df_chunk['aborted_due_to_weather']]
    timed_flights_aborted = df_chunk[df_chunk['UTC Time'].notna() * df_chunk['aborted_due_to_weather']]

    nontimed_flights_done = df_chunk[df_chunk['UTC Time'].isna() * ~df_chunk['aborted_due_to_weather']]
    nontimed_flights_aborted = df_chunk[df_chunk['UTC Time'].isna() * df_chunk['aborted_due_to_weather']]
    print(f'Flights with time info: {len(timed_flights_done)}, Aborted flights with time info: {len(timed_flights_aborted)}')
    print(f'Flights without time info: {len(nontimed_flights_done)}, Aborted flights without time info: {len(nontimed_flights_aborted)}')
    
    plt.sca(axs[i])
    
    # Plot visibility data
    ds_obs_chunk.visas_10min.plot(label='Obs orig (PWD22 10min)', color='grey', alpha=1, lw=0.2)
    ds_obs_chunk[obs_var].plot(label='Obs 1h (minimum)', color='black')

    # Mark visibility threshold
    plt.axhline(fog_thresh_m, color='darkred', linestyle='--', label=f'Visibility threshold ({fog_thresh_m:.0f}m)')  # Example threshold, adjust as needed

    # Add hatching where visibility is below threshold in observations
    plt.fill_between(
        ds_obs_chunk.time, 
        2e4, 
        4e4, 
        where=ds_obs_chunk[obs_var].data <= fog_thresh_m, 
        facecolor='none',
        edgecolor=(0.55, 0, 0, 0.8), # Darkred as RGBA (red, green, blue, alpha=0.8)
        hatch='//', 
        label=f'Visibility <= {fog_thresh_m:.0f}m'
    )


    # Mark times during daytime with yellow background
    plt.fill_between(ds_obs_chunk.time, 0, 1, where=((ds_obs_chunk.time.dt.hour >= 8) & (ds_obs_chunk.time.dt.hour <= 18)), transform=plt.gca().get_xaxis_transform(), color='yellow', alpha=0.1, label='TAF validity time (8-18h)')  # daytime shading

    # Mark the 3 periods with vertical lines
    for start, end, label in PERIODS[:3]:  # Only the first 3 periods, excluding 'Entire Cruise'
        kw_periods = {
            'color': 'lightgrey',
            'linestyle': '--',
            'lw': 3,
            'alpha': 0.9
        }
        if pd.to_datetime(end) >= ds_obs_chunk.time.min() and pd.to_datetime(end) <= ds_obs_chunk.time.max():
            if not label_periods_once:
                plt.axvline(pd.to_datetime(end), **kw_periods, label="Time periods")
                label_periods_once = True
            else:
                plt.axvline(pd.to_datetime(end), **kw_periods)



    # Plot flight times
    y_offset = 3e4  # Offset for flight markers on the y-axis
    marker_scale = 100  # Scale for flight markers
    plt.scatter(timed_flights_done['datetime'], [y_offset]*len(timed_flights_done), color='blue', marker='*', s=marker_scale, label='Flight')    
    plt.scatter(timed_flights_aborted['datetime'], [y_offset]*len(timed_flights_aborted), color='red', marker='X', s=marker_scale, label='Aborted Flight')      
    plt.scatter(nontimed_flights_done['datetime_guessed'], [y_offset]*len(nontimed_flights_done), edgecolors='blue', facecolors='none', marker='*', s=marker_scale, label='Flight (no time info)')    
    plt.scatter(nontimed_flights_aborted['datetime_guessed'], [y_offset]*len(nontimed_flights_aborted), edgecolors='red', facecolors='none', marker='X', s=marker_scale, label='Aborted Flight (no time info)')    

    # Place legend outside the plot area
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left') if i==0 else None  # Show legend only for the first subplot
    plt.ylabel('Visibility (m)')
    plt.xlabel('')
    plt.yscale('log')

    # Show main ticks as plain numbers, not in scientific notation
    formatter = mticker.ScalarFormatter(useMathText=False)
    formatter.set_scientific(False)
    formatter.set_useOffset(False)
    plt.gca().yaxis.set_major_formatter(formatter)

    # Show minor ticks on log scale
    plt.gca().yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs='auto'))
    plt.gca().yaxis.set_minor_formatter(plt.NullFormatter())  # usually minor ticks have no labels
    plt.gca().yaxis.grid(which='minor', linestyle=':', linewidth=0.5)

    # Set nice daily and weekly ticks
    set_nice_dayly_weekly_ticks(plt.gca())



plotdir = IMG_DIR + '/timeseries/'
# Make sure the plot directory exists
os.makedirs(plotdir, exist_ok=True)
plot_name = f'visibility_timeseries_flightwindows.png'
print(f'Saving plot to: {plotdir}{plot_name}')
plt.savefig(f'{plotdir}{plot_name}', dpi=300, bbox_inches='tight')
# %%
