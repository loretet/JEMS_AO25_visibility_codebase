"""
Step 4 - Overview figures of the cruise.

Plots the ship track on the AMSR2 sea-ice concentration map, and the observed
visibility time series together with the helicopter flights, the 800 m
threshold, the three sub-periods and the TAF validity times.

Input : PATHS['obs_hourly'], PATHS['icestations'], PATHS['ship_track'], PATHS['sea_ice']
Output: figures only
Paper figures: Fig. 1 left (shiptrack_daily_annotations_ice)
               Fig. 2      (visibility_timeseries_flightwindows)
"""
# %%
import os
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.dates as mdates
import matplotlib.path as mpath

import pandas as pd
import seaborn as sns

# Plot sea-ice and track
import rioxarray
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy

import utils as u

# %%
sns.set_context("paper")
sns.set_style("whitegrid")


#%% 1. CONFIGURATION AND REGISTRY
# All parameters, paths, and metadata governing the analysis.

from config import PATHS, FIG_DIR, START_DATE, END_DATE, PERIODS, FOG_THRESH_KM

IMG_DIR = str(FIG_DIR)
CONFIG = {
    'fog_thresh': FOG_THRESH_KM,
    'start_date': START_DATE,
    'end_date': END_DATE,
    'paths': {
        'obs': PATHS['obs_hourly'],
        'icestations': PATHS['icestations'],
        'sea_ice': PATHS['sea_ice'],
        'ship_track': PATHS['ship_track'],
    },
    'obs_var': 'visas10m_minimum'
}

# %%
# Define start and end date for data retrieval (max time range from MODF))
sdate = CONFIG['start_date']
edate = CONFIG['end_date']

#%%
plotdir = IMG_DIR + '/timeseries/'
# Make sure the plot directory exists
os.makedirs(plotdir, exist_ok=True)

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

# %% Define TAF validity times for the plot
obs_var = CONFIG['obs_var']
ds_obs['taf_validity_times'] = ('time', np.zeros_like(ds_obs[obs_var].data))


# set between 8 and 15 UTC to 1
ds_obs['taf_validity_times'] = ds_obs['taf_validity_times'].where(
    (ds_obs['time'].dt.hour < 8) | (ds_obs['time'].dt.hour > 15), 1
)

# on 13 - 16 - 23 August and 06 Sept set to 1 between 8 and 18 UTC
special_dates = ['2025-08-13', '2025-08-16', '2025-08-23', '2025-09-06']
for date in special_dates:
    ds_obs['taf_validity_times'] = ds_obs['taf_validity_times'].where(
        ~((ds_obs['time'].dt.date == pd.to_datetime(date).date()) & 
          (ds_obs['time'].dt.hour >= 8) & (ds_obs['time'].dt.hour <= 18)), 1
    )

# for 14 September set to 0 (no TAF available)
ds_obs['taf_validity_times'] = ds_obs['taf_validity_times'].where(
    ds_obs['time'].dt.date != pd.to_datetime('2025-09-14').date(), 0
)

ds_obs['taf_validity_times']

# %%
# Plot visibility timeseries in chunks
n_chunks = 2  # Number of chunks to split the time series into
time_chunks = np.array_split(ds_obs.time.data, n_chunks)
width_to_height_ratio = 16/(3.8*n_chunks)
width = u.get_figure_width()
height = width / width_to_height_ratio
fig, axs = plt.subplots(n_chunks, 1, figsize=(width, height), sharey=True)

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
    ds_obs_chunk.visas_10min.plot(label='Obs orig (PWD22 10min)', color='grey', alpha=1, lw=0.25)
    ds_obs_chunk[obs_var].plot(label='Obs 1h (minimum)', color='black', lw=0.8)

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
    # plt.fill_between(ds_obs_chunk.time, 0, 1, where=((ds_obs_chunk.time.dt.hour >= 8) & (ds_obs_chunk.time.dt.hour <= 15)), transform=plt.gca().get_xaxis_transform(), color='yellow', alpha=0.1, label='TAF validity time (8-15h)')  # daytime shading
    plt.fill_between(
        ds_obs_chunk.time, 0, 1, where=((ds_obs_chunk.taf_validity_times == 1)), transform=plt.gca().get_xaxis_transform(), color='yellow', alpha=0.1, 
        # label='TAF validity time (mostly 8-15h)'
        )  # daytime shading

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
                plt.axvline(pd.to_datetime(end), **kw_periods, 
                            # label="Time periods"
                            )
                label_periods_once = True
            else:
                plt.axvline(pd.to_datetime(end), **kw_periods)



    # Plot flight times
    y_offset = 3e4  # Offset for flight markers on the y-axis
    # marker_scale = 100  # Scale for flight markers
    marker_scale = 80  # Scale for flight markers
    plt.scatter(timed_flights_done['datetime'], [y_offset]*len(timed_flights_done), color='blue', marker='*', s=marker_scale, label='Flight')    
    plt.scatter(timed_flights_aborted['datetime'], [y_offset]*len(timed_flights_aborted), color='red', marker='X', s=marker_scale, label='Aborted Flight')      
    plt.scatter(
        nontimed_flights_done['datetime_guessed'], [y_offset]*len(nontimed_flights_done), edgecolors='blue', facecolors='none', marker='*', s=marker_scale, 
        # label='Flight (no time info)'
        )    
    plt.scatter(
        nontimed_flights_aborted['datetime_guessed'], [y_offset]*len(nontimed_flights_aborted), edgecolors='red', facecolors='none', marker='X', s=marker_scale, 
        # label='Aborted Flight (no time info)'
        )    

    # Place legend outside the plot area
    # plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left') if i==0 else None  # Show legend only for the first subplot
    # above outside the figure
    # plt.legend(bbox_to_anchor=(0.12, 1.8), loc='upper left', ncol=2) if i==0 else None  # Show legend only for the first subplot
    plt.legend(bbox_to_anchor=(0.01, 1.45), loc='upper left', ncol=3) if i==0 else None  # Show legend only for the first subplot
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

    # set xlim to the range of observation times
    plt.xlim(ds_obs_chunk.time.min(), ds_obs_chunk.time.max())




plot_name = f'visibility_timeseries_flightwindows.png'
print(f'Saving plot to: {plotdir}{plot_name}')
plt.savefig(f'{plotdir}{plot_name}', dpi=300, bbox_inches='tight')
plot_name = f'visibility_timeseries_flightwindows.pdf'
print(f'Saving plot to: {plotdir}{plot_name}')
plt.savefig(f'{plotdir}{plot_name}', dpi=300, bbox_inches='tight')
# %%




# Create figure and axes
width = u.get_figure_width(kind='single')
width_to_height = 13/9
height = width / width_to_height
fig = plt.figure(figsize=(width, height), layout='constrained')
ax = plt.axes(projection=ccrs.NorthPolarStereo(central_longitude=0))

# Add basic map features (requires online data)
ax.add_feature(cfeature.COASTLINE)


# Add gridlines
gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                  linewidth=0.5, color='gray', alpha=0.5, linestyle='dashed')
gl.xformatter = cartopy.mpl.gridliner.LONGITUDE_FORMATTER
gl.yformatter = cartopy.mpl.gridliner.LATITUDE_FORMATTER
gl.top_labels = False
gl.right_labels = False

# This is necessary to prevent ax to collapse
ax.set_title("", y=1.0)    # explicit y sets _autotitlepos = False

# Set extent
ax.set_extent([-180, 180, 76, 90], crs=ccrs.PlateCarree())

# Plot sea-ice concentration
def read_sic(file):
    ds_sic = xr.open_dataset(file)

    ds_sic_rio = ds_sic.rio.write_crs('EPSG:3413')
    ds_sic_latlon = ds_sic_rio.rio.reproject('EPSG:4326')
    return ds_sic_latlon

ds_ice = read_sic(CONFIG['paths']['sea_ice'])


p_path = ax.pcolormesh(ds_ice.x, ds_ice.y, ds_ice.z, transform=ccrs.PlateCarree(), cmap='Blues_r', vmin=0, vmax=100, zorder=0, rasterized=True)

plt.colorbar(p_path, label='Sea Ice Concentration, 2025-08-16 [%]')

# Plot Shiptrack
df_ship = pd.read_csv(CONFIG['paths']['ship_track'])

df_ship['time'] = pd.to_datetime(df_ship['time'])
df_ship = df_ship.set_index('time')
ds_ship = df_ship.to_xarray()
p = ax.scatter(ds_ship.lon, ds_ship.lat, transform=ccrs.PlateCarree(), 
           color='k', marker='.', s=2, alpha=1, zorder=1)

# Annotate day of month at ship position
for day in pd.date_range("2025-08-12", "2025-09-15", freq='D'):
    day_start = day.strftime('%Y-%m-%d 00:00')
    if day in ds_ship.time:
        # offset_lon = -8 if day<=pd.to_datetime("2025-08-28") else 4
        # if day==pd.to_datetime("2025-08-22"):
        if day==pd.to_datetime("2025-08-12"):
            print(day)
            offset_right = 35
        else:
            offset_right = -5 if day<=pd.to_datetime("2025-08-28") else 35
        color = sns.color_palette()[1] if day<=pd.to_datetime("2025-08-28") else sns.color_palette()[2]

        lon, lat = ds_ship.sel(time=day).lon.data, ds_ship.sel(time=day).lat.data
        p = ax.scatter(lon, lat, transform=ccrs.PlateCarree(), 
            color=color, marker='.', s=30, alpha=1, zorder=1)

        if day.date() in [pd.to_datetime(p[0]).date() for p in PERIODS[:3]]:
            print(f"Annotate day {day}")
            ax.annotate(day.strftime('%d.%m'),
                xy=(lon, lat), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                xytext=(offset_right, 0), textcoords="offset points",   # <- move 30 pts left
                ha="right", va="center",
                fontsize=10, color=color)


# --- Make circular boundary ---
theta = np.linspace(0, 2*np.pi, 100)
center, radius = [0.5, 0.5], 0.5  # in axes coordinates (0–1)
verts = np.vstack([np.sin(theta), np.cos(theta)]).T
circle = mpath.Path(verts * radius + center)
ax.set_boundary(circle, transform=ax.transAxes)


fname = f'shiptrack_daily_annotations_ice.png'

plt.savefig(plotdir+fname, bbox_inches='tight', dpi=300)
fname = f'shiptrack_daily_annotations_ice.pdf'

plt.savefig(plotdir+fname, bbox_inches='tight', dpi=300)
plt.show()
# %%
