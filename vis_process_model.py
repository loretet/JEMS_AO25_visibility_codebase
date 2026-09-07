#%% Imports
import seaborn as sns
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from utils import compute_extinction_coefficient_liq, compute_extinction_coefficient_ice, compute_extinction_coefficient_rain, compute_extinction_coefficient_snow, extinction_coefficient_from_vis, vis_from_extinction_coefficient
plt.rcParams['figure.dpi'] = 300

#%% 1. CONFIGURATION AND REGISTRY
# All parameters, paths, and metadata governing the analysis.

RUN_DIR="/home/nelc/Projects/visibility_study"
IMG_DIR="/home/nelc/Projects/visibility_study/Figures"
CONFIG = {
    'fog_thresh': 0.8,
    'start_date': '2025-08-12 00:00',
    'end_date': '2025-09-16 00:00',
    'paths': {
        'model_in': f'{RUN_DIR}/model_data/ifs_oper_oden_20250812_20250915_day1p5_12z.nc',
        'model_out': f'{RUN_DIR}/model_data/ifs_oper_oden_20250811_20250915_day1p5_new_visibility_diagnostic_v3.nc',
        'obs_in': f'{RUN_DIR}/obs_data/AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc',
    },
}





# %%
sns.set_style('whitegrid')
sns.set_context('talk')

# %%
plotdir = IMG_DIR + '/model_processing'
# make sure the plot directory exists
os.makedirs(plotdir, exist_ok=True)

# %%
# Visualize extinction coefficient parametrisastion


q = np.linspace(1e-6, 1e-3, 1000)  # kg/kg
b_liq = compute_extinction_coefficient_liq(q)
b_ice = compute_extinction_coefficient_ice(q)
b_rain = compute_extinction_coefficient_rain(q)
b_snow = compute_extinction_coefficient_snow(q)

fig, ax = plt.subplots(1, 1, figsize=(8*1,6))

plt.sca(ax)
plt.plot(q*1.e3, b_liq, label='Liquid water', c=sns.color_palette()[0])# if i==0 else None
plt.plot(q*1.e3, b_ice, label='Cloud ice', c=sns.color_palette()[1])
plt.plot(q*1.e3, b_rain, label='Rain', c=sns.color_palette()[2])
plt.plot(q*1.e3, b_snow, label='Snow', c=sns.color_palette()[3])

plt.xscale('log')
plt.yscale('log')
# plt.ylim(-1.e-5, 1.e-4)

plt.xlabel('Mixing ratio (g/kg)')
plt.ylabel('Extinction coefficient (1/m)')

plt.legend()    

# plt.suptitle('Extinction coefficient parameterizations for different hydrometeors')

plt.savefig(plotdir + '/extinction_coefficient_parametrizations.png', bbox_inches='tight')


# %% [markdown]
# https://www.ecmwf.int/sites/default/files/elibrary/2003/11401-recommendations-verification-local-weather-forecasts.pdf

# %%
# Import datasets
file = CONFIG['paths']['model_in']
ds = xr.open_dataset(file)
ds

ds_obs_1h = xr.open_dataset(CONFIG['paths']['obs_in'])
# ds_obs_1h = xr.open_dataset('visibility_study_data/AO2025_MDF_20250812-20250915_hourly_quantiles_10minmin.nc')
ds_obs_1h

# %%
# Compute air density in lowest model level
# Compute density as it is done in the IFS code
R_d = 287.0597 # J kg-1 K-1 gas concstant for dry air (from IFS documentation)
ds_ll = ds.sel(level=137)

dens_ll = ds_ll.pres / (R_d * ds_ll.t)
ds['density'] = ('time', dens_ll.data)


# %%
# Add contribution to backscatter from liquid, ice, rain, snow
# Compute extinction coefficient contributions from different hydrometeors using the parameterizations and model mixing ratios

ds['b_liq'] = compute_extinction_coefficient_liq(ds.clwc.sel(level=137), ds.density)
ds['b_ice'] = compute_extinction_coefficient_ice(ds.ciwc.sel(level=137), ds.density)
ds['b_rain'] = compute_extinction_coefficient_rain(ds.crwc.sel(level=137), ds.density)
ds['b_snow'] = compute_extinction_coefficient_snow(ds.cswc.sel(level=137), ds.density)

ds['b_full'] = extinction_coefficient_from_vis(ds.vis)
b_air = -np.log(0.02) / 100000.  # Extinction coefficient of air for visibility of 100 km

ds['b_air'] = b_air
# Residual extinction coefficient that should be due to aerosol climatology
ds['b_residual'] = ds['b_full'] - (ds['b_liq'] + ds['b_ice'] + ds['b_rain'] + ds['b_snow'] + b_air)

ds




# %% Plot height of lowest model levels
ds = ds.assign_coords(halflevel=np.arange(74, 139))
for i in range(127,138):
    ds.z_half.sel(halflevel=i+1).plot(color='k', linestyle=':', lw=1, alpha=0.6)
    p = ds.z.sel(level=i).plot(label=f'level {i}')
plt.legend()
plt.ylabel('Height (m)')
plt.title('Height of Model Level Centers')

plt.savefig(plotdir + '/height_of_lowest_model_levels.png', bbox_inches='tight')
plt.show()
plt.close()

# %%

print("Height of model level 131 (7th lowest) and half-levels 131,132")
print(ds.z.sel(level=131).mean().item())
print(ds.z_half.sel(halflevel=131).mean().item(), ds.z_half.sel(halflevel=132).mean().item())


# # %%
# # Add vis and contributions for low lvl mean
# b_liq_lowLvlMean = compute_extinction_coefficient_liq(ds.clwc.sel(level=slice(128,137)).mean(dim='level'), ds.density)
# b_ice_lowLvlMean = compute_extinction_coefficient_ice(ds.ciwc.sel(level=slice(128,137)).mean(dim='level'), ds.density)
# b_rain_lowLvlMean = compute_extinction_coefficient_rain(ds.crwc.sel(level=slice(128,137)).mean(dim='level'), ds.density)
# b_snow_lowLvlMean = compute_extinction_coefficient_snow(ds.cswc.sel(level=slice(128,137)).mean(dim='level'), ds.density)

# # Add to dataset
# ds['b_liq_lowLvlMean'] = b_liq_lowLvlMean
# ds['b_ice_lowLvlMean'] = b_ice_lowLvlMean
# ds['b_rain_lowLvlMean'] = b_rain_lowLvlMean
# ds['b_snow_lowLvlMean'] = b_snow_lowLvlMean

# b_hydro_total_lowLvlMean = b_liq_lowLvlMean + b_ice_lowLvlMean + b_rain_lowLvlMean + b_snow_lowLvlMean
# vis_hydro_lowLvlMean = vis_from_extinction_coefficient(b_hydro_total_lowLvlMean + b_air)

# # %%
# vis_hydro_lowLvlMean.plot()
# ds.vis_from_hydro_lowLvlMean.plot()

# # %%
# def get_b_sums(ds):
#     sum_b_liq = ds.b_liq.sum()
#     sum_b_ice = ds.b_ice.sum()
#     sum_b_rain = ds.b_rain.sum()
#     sum_b_snow = ds.b_snow.sum()
#     return sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow

# def get_b_sums_lowLvlMean(ds):
#     sum_b_liq = ds.b_liq_lowLvlMean.sum(dim='time')
#     sum_b_ice = ds.b_ice_lowLvlMean.sum(dim='time')
#     sum_b_rain = ds.b_rain_lowLvlMean.sum(dim='time')
#     sum_b_snow = ds.b_snow_lowLvlMean.sum(dim='time')
#     return sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow

# def get_b_max_sum(ds):
#     """
#     Get the maximum contribution to the extinction coefficient from the different hydrometeors at each time step, and sum over time.
#     """
#     max_b_liq = np.zeros_like(ds.b_liq.data)
#     max_b_liq[(ds.b_liq.data > ds.b_ice.data)*(ds.b_liq.data > ds.b_rain.data)*(ds.b_liq.data > ds.b_snow.data)] = 1
#     max_b_liq = np.sum(max_b_liq)

#     max_b_ice = np.zeros_like(ds.b_ice.data)
#     max_b_ice[(ds.b_ice.data > ds.b_liq.data)*(ds.b_ice.data > ds.b_rain.data)*(ds.b_ice.data > ds.b_snow.data)] = 1
#     max_b_ice = np.sum(max_b_ice)

#     max_b_rain = np.zeros_like(ds.b_rain.data)
#     max_b_rain[(ds.b_rain.data > ds.b_liq.data)*(ds.b_rain.data > ds.b_ice.data)*(ds.b_rain.data > ds.b_snow.data)] = 1
#     max_b_rain = np.sum(max_b_rain) 
#     max_b_snow = np.zeros_like(ds.b_snow.data)
#     max_b_snow[(ds.b_snow.data > ds.b_liq.data)*(ds.b_snow.data > ds.b_ice.data)*(ds.b_snow.data > ds.b_rain.data)] = 1
#     max_b_snow = np.sum(max_b_snow)

#     return max_b_liq, max_b_ice, max_b_rain, max_b_snow 

# def get_b_max_sum_lowLvlMean(ds):
#     """
#     Get the maximum contribution to the extinction coefficient from the different hydrometeors at each time step, and sum over time.
#     """
#     max_b_liq = np.zeros_like(ds.b_liq_lowLvlMean.data)
#     max_b_liq[(ds.b_liq_lowLvlMean.data > ds.b_ice_lowLvlMean.data)*(ds.b_liq_lowLvlMean.data > ds.b_rain_lowLvlMean.data)*(ds.b_liq_lowLvlMean.data > ds.b_snow_lowLvlMean.data)] = 1
#     max_b_liq = np.sum(max_b_liq)

#     max_b_ice = np.zeros_like(ds.b_ice_lowLvlMean.data)
#     max_b_ice[(ds.b_ice_lowLvlMean.data > ds.b_liq_lowLvlMean.data)*(ds.b_ice_lowLvlMean.data > ds.b_rain_lowLvlMean.data)*(ds.b_ice_lowLvlMean.data > ds.b_snow_lowLvlMean.data)] = 1
#     max_b_ice = np.sum(max_b_ice)

#     max_b_rain = np.zeros_like(ds.b_rain_lowLvlMean.data)
#     max_b_rain[(ds.b_rain_lowLvlMean.data > ds.b_liq_lowLvlMean.data)*(ds.b_rain_lowLvlMean.data > ds.b_ice_lowLvlMean.data)*(ds.b_rain_lowLvlMean.data > ds.b_snow_lowLvlMean.data)] = 1
#     max_b_rain = np.sum(max_b_rain) 
#     max_b_snow = np.zeros_like(ds.b_snow_lowLvlMean.data)
#     max_b_snow[(ds.b_snow_lowLvlMean.data > ds.b_liq_lowLvlMean.data)*(ds.b_snow_lowLvlMean.data > ds.b_ice_lowLvlMean.data)*(ds.b_snow_lowLvlMean.data > ds.b_rain_lowLvlMean.data)] = 1
#     max_b_snow = np.sum(max_b_snow)

#     return max_b_liq, max_b_ice, max_b_rain, max_b_snow

# # %%
# sns.set_style('whitegrid')
# sns.set_context('talk')
# colors = {}
# colors['liq'] = "#44A6FB"
# colors['rain'] = "#0C5794"
# colors['ice'] = "#82F9FF"
# colors['snow'] = "#AF58E9"
# color_lightgrey = "#DBDBDB"

# periods = [("2025-08-12 00:00", "2025-08-16 12:00"), ("2025-08-16 13:00", "2025-09-03 00:00"), ("2025-09-03 01:00", "2025-09-16 00:00")]

# fig, axs = plt.subplots(2, len(periods), figsize=(4*len(periods),8), layout='constrained')

# for i, (start, end) in enumerate(periods):
#     # Oper
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_sums(ds.sel(time=slice(start, end)))
#     # Plot a pie chart
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[0, i].pie([sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], colors=[colors[hyd] for hyd in hydrometeors], labels=hydrometeors)
#     axs[0, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")
    
#     # Low lvl mean
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_sums_lowLvlMean(ds.sel(time=slice(start, end)))
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[1, i].pie([sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], colors=[colors[hyd] for hyd in hydrometeors], labels=hydrometeors)
#     # axs[1, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")

# # Add row titles not using the y-label but annotations (to make the y-label usable for an actual y-label)
# axs[0, 0].annotate('Operational', xy=(0, 0.5), xytext=(-axs[0, 0].yaxis.labelpad - 5, 0),
#             xycoords=axs[0, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')
# axs[1, 0].annotate('Low Lvl Mean', xy=(0, 0.5), xytext=(-axs[1, 0].yaxis.labelpad - 5, 0),
#             xycoords=axs[1, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')

# # Add a b c d e f to the subplots
# subplot_labels = ['a', 'b', 'c', 'd', 'e', 'f']
# for ax, label in zip(axs.flatten(), subplot_labels):
#     ax.text(0.95, 0.95, label, transform=ax.transAxes, fontsize=24, fontweight='bold', va='top', ha='right')

# plt.savefig(plotdir + '/extinction_coefficient_contribution_timeperiods_pies.png', dpi=300, bbox_inches='tight')

# # %%
# # Do the same plot but with bar charts instead of pie charts
# sns.set_style('whitegrid')
# sns.set_context('talk')
# colors = {}
# colors['liq'] = "#44A6FB"
# colors['rain'] = "#0C5794"
# colors['ice'] = "#82F9FF"
# colors['snow'] = "#AF58E9"
# color_lightgrey = "#DBDBDB"

# periods = [("2025-08-12 00:00", "2025-08-16 12:00"), ("2025-08-16 13:00", "2025-09-03 00:00"), ("2025-09-03 01:00", "2025-09-16 00:00")]

# fig, axs = plt.subplots(2, len(periods), figsize=(5*len(periods),10), layout='constrained', sharey=True)

# for i, (start, end) in enumerate(periods):
#     # Oper
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_sums(ds.sel(time=slice(start, end)))
#     # Plot a bar chart
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[0, i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     axs[0, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")
    
#     # Low lvl mean
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_sums_lowLvlMean(ds.sel(time=slice(start, end)))
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[1, i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     # axs[1, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")

# # Set y-label for the first column
# axs[0, 0].set_ylabel('Sum of extinction coefficient (m$^{-1}$)')
# axs[1, 0].set_ylabel('Sum of extinction coefficient (m$^{-1}$)')


# # Add row titles not using the y-label but annotations (to make the y-label usable for an actual y-label)
# axs[0, 0].annotate('Operational', xy=(0, 0.5), xytext=(-axs[0, 0].yaxis.labelpad - 5, 0),
#             xycoords=axs[0, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')
# axs[1, 0].annotate('Low Lvl Mean', xy=(0, 0.5), xytext=(-axs[1, 0].yaxis.labelpad - 5, 0),
#             xycoords=axs[1, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')

# # Add a b c d e f to the subplots
# subplot_labels = ['a', 'b', 'c', 'd', 'e', 'f']
# for ax, label in zip(axs.flatten(), subplot_labels):
#     ax.text(0.95, 0.95, label, transform=ax.transAxes, fontsize=24, fontweight='bold', va='top', ha='right')

# plt.savefig(plotdir + '/extinction_coefficient_contribution_timeperiods_bars.png', dpi=300, bbox_inches='tight')

# # %%
# # Do the same plot but with two separate plots for operational and low lvl mean instead of subplots in the same figure
# sns.set_style('whitegrid')
# sns.set_context('talk')
# colors = {}
# colors['liq'] = "#44A6FB"
# colors['rain'] = "#0C5794"
# colors['ice'] = "#82F9FF"
# colors['snow'] = "#AF58E9"
# color_lightgrey = "#DBDBDB"

# periods = [("2025-08-12 00:00", "2025-08-16 12:00"), ("2025-08-16 13:00", "2025-09-03 00:00"), ("2025-09-03 01:00", "2025-09-16 00:00")]

# fig, axs = plt.subplots(1, len(periods), figsize=(5*len(periods),5), layout='constrained', sharey=True)

# for i, (start, end) in enumerate(periods):
#     # Oper
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_sums(ds.sel(time=slice(start, end)))
#     # Plot a bar chart
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     axs[i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")
    
# # Set y-label for the first column
# axs[0].set_ylabel('Sum of extinction coefficient (m$^{-1}$)')
# # Add row titles not using the y-label but annotations (to make the y-label usable for an actual y-label)
# axs[0].annotate('Operational', xy=(0, 0.5), xytext=(-axs[0].yaxis.labelpad - 5, 0),
#             xycoords=axs[0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')


# # Add a b c  to the subplots
# subplot_labels = ['a', 'b', 'c', ]
# for ax, label in zip(axs.flatten(), subplot_labels):
#     ax.text(0.95, 0.95, label, transform=ax.transAxes, fontsize=24, fontweight='bold', va='top', ha='right')

# fig, axs = plt.subplots(1, len(periods), figsize=(5*len(periods),5), layout='constrained', sharey=True)
# for i, (start, end) in enumerate(periods):
#     # Low lvl mean
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_sums_lowLvlMean(ds.sel(time=slice(start, end)))
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     # axs[i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")

# # Set y-label for the first column
# axs[0].set_ylabel('Sum of extinction coefficient (m$^{-1}$)')


# axs[0].annotate('Low Lvl Mean', xy=(0, 0.5), xytext=(-axs[0].yaxis.labelpad - 5, 0),
#             xycoords=axs[0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')

# # Add a b c  to the subplots
# subplot_labels = ['a', 'b', 'c', ]
# for ax, label in zip(axs.flatten(), subplot_labels):
#     ax.text(0.95, 0.95, label, transform=ax.transAxes, fontsize=24, fontweight='bold', va='top', ha='right')

# # %%
# # Make a similar plot but count hours where b is largest for each category instead of summing b over the time period

# # Do the same plot but with bar charts instead of pie charts
# sns.set_style('whitegrid')
# sns.set_context('talk')
# colors = {}
# colors['liq'] = "#44A6FB"
# colors['rain'] = "#0C5794"
# colors['ice'] = "#82F9FF"
# colors['snow'] = "#AF58E9"
# color_lightgrey = "#DBDBDB"

# periods = [("2025-08-12 00:00", "2025-08-16 12:00"), ("2025-08-16 13:00", "2025-09-03 00:00"), ("2025-09-03 01:00", "2025-09-16 00:00")]

# fig, axs = plt.subplots(2, len(periods), figsize=(5*len(periods),10), layout='constrained', sharey=True)

# for i, (start, end) in enumerate(periods):
#     # Oper
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_max_sum(ds.sel(time=slice(start, end)))
#     # Plot a bar chart
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[0, i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     axs[0, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")
    
#     # Low lvl mean
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_max_sum_lowLvlMean(ds.sel(time=slice(start, end)))
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[1, i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     # axs[1, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")

# # Set y-label for the first column
# axs[0, 0].set_ylabel('Hours where hydrometeor\n dominates extinction')
# axs[1, 0].set_ylabel('Hours where hydrometeor\n dominates extinction')


# # Add row titles not using the y-label but annotations (to make the y-label usable for an actual y-label)
# axs[0, 0].annotate('Operational', xy=(0, 0.5), xytext=(-axs[0, 0].yaxis.labelpad - 5, 0),
#             xycoords=axs[0, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')
# axs[1, 0].annotate('Low Lvl Mean', xy=(0, 0.5), xytext=(-axs[1, 0].yaxis.labelpad - 5, 0),
#             xycoords=axs[1, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')

# # Add a b c d e f to the subplots
# subplot_labels = ['a', 'b', 'c', 'd', 'e', 'f']
# for ax, label in zip(axs.flatten(), subplot_labels):
#     ax.text(0.95, 0.95, label, transform=ax.transAxes, fontsize=24, fontweight='bold', va='top', ha='right')

# # %%
# # Make a similar plot but count hours where b is largest for each category instead of summing b over the time period
# # Only low visibility cases
# # Do the same plot but with bar charts instead of pie charts
# vis_thr = 800  # Only consider cases with visibility below this threshold

# sns.set_style('whitegrid')
# sns.set_context('talk')
# colors = {}
# colors['liq'] = "#44A6FB"
# colors['rain'] = "#0C5794"
# colors['ice'] = "#82F9FF"
# colors['snow'] = "#AF58E9"
# color_lightgrey = "#DBDBDB"

# periods = [("2025-08-12 00:00", "2025-08-16 12:00"), ("2025-08-16 13:00", "2025-09-03 00:00"), ("2025-09-03 01:00", "2025-09-16 00:00")]

# fig, axs = plt.subplots(2, len(periods), figsize=(5*len(periods),10), layout='constrained', sharey=True)

# ax_label = fig.add_subplot(111, frameon=False)
# # hide tick and tick label of the big axes
# plt.tick_params(labelcolor='none', top=False, bottom=False, left=False, right=False)
# plt.grid(False)
# # plt.xlabel("common X")
# plt.ylabel(f'Hours where hydrometeor\n dominates extinction vis<{vis_thr}m', labelpad=0)

# for i, (start, end) in enumerate(periods):
#     # Oper
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_max_sum(ds.sel(time=slice(start, end)).where(ds.vis<vis_thr))
#     # Plot a bar chart
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[0, i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     axs[0, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")
    
#     # Low lvl mean
#     sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow = get_b_max_sum_lowLvlMean(ds.sel(time=slice(start, end)).where(ds.vis<vis_thr))
#     hydrometeors = ['liq', 'ice', 'rain', 'snow']
#     axs[1, i].bar(hydrometeors, [sum_b_liq, sum_b_ice, sum_b_rain, sum_b_snow], color=[colors[hyd] for hyd in hydrometeors])
#     # axs[1, i].set_title(f"Period {i+1}\n{start[:10]} to {end[:10]}")

# # Set y-label for the first column
# # axs[0, 0].set_ylabel(f'Hours where hydrometeor\n dominates extinction vis<{vis_thr}m')
# # axs[1, 0].set_ylabel(f'Hours where hydrometeor\n dominates extinction vis<{vis_thr}m')


# # Add row titles not using the y-label but annotations (to make the y-label usable for an actual y-label)
# axs[0, 0].annotate('Operational', xy=(0, 0.5), xytext=(-axs[0, 0].yaxis.labelpad - 8, 0),
#             xycoords=axs[0, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')
# axs[1, 0].annotate('Low Lvl Mean', xy=(0, 0.5), xytext=(-axs[1, 0].yaxis.labelpad - 8, 0),
#             xycoords=axs[1, 0].yaxis.label, textcoords='offset points',
#             size='large', ha='right', va='center')


# # Add a b c d e f to the subplots
# subplot_labels = ['a', 'b', 'c', 'd', 'e', 'f']
# for ax, label in zip(axs.flatten(), subplot_labels):
#     ax.text(0.95, 0.95, label, transform=ax.transAxes, fontsize=24, fontweight='bold', va='top', ha='right')

# plt.savefig(plotdir + '/extinction_coefficient_contribution_hours_timeperiods_bars_visBelowThr.png', dpi=300, bbox_inches='tight')

# %%
# It could also be interesting to plot the sum of extinction coefficient but only for the cases the the observations had visibility below 800m




# # %%
# from utils import set_nice_log_ticks
# # Make sure we use the same time period for the observations and the model data
# common_time = np.intersect1d(ds.time, ds_obs_1h.time)
# ds_this = ds.sel(time=common_time)
# ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# # Plot distribution of visibility with lowLvlMean and control
# bins = np.logspace(np.log10(100), np.log10(20000), 50)
# # ds.vis.plot.hist(bins=bins, alpha=0.5, label='Operational')

# ds_obs_1h_this.visas10m_minimum.plot.hist(bins=bins, alpha=0.5, label='Observations', color='k')
# ds_this.vis_from_hydro_lowestLvl.plot.hist(bins=bins, alpha=0.5, label='Lowest Level')
# ds_this.vis_from_hydro_lowLvlMean.plot.hist(bins=bins, alpha=0.5, label='Low Level Mean')
# plt.xscale('log')
# set_nice_log_ticks(plt.gca(), which='x')
# plt.xlabel('Visibility (m)')
# plt.ylabel('Frequency')
# plt.legend()

# # %%
# from utils import set_nice_log_ticks
# # Make sure we use the same time period for the observations and the model data
# common_time = np.intersect1d(ds.time, ds_obs_1h.time)
# ds_this = ds.sel(time=common_time)
# ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# # Plot distribution of visibility with lowLvlMean and control
# bins = np.logspace(np.log10(100), np.log10(20000), 50)
# bins = np.array([100,800,5000,21000])

# ds_obs_1h_this.visas10m_minimum.plot.hist(bins=bins, alpha=0.5, label='Observations', color='k')
# ds_this.vis_from_hydro_lowestLvl.plot.hist(bins=bins, alpha=0.5, label='Lowest Level')
# ds_this.vis_from_hydro_lowLvlMean.plot.hist(bins=bins, alpha=0.5, label='Low Level Mean')
# plt.xscale('log')
# set_nice_log_ticks(plt.gca(), which='x')
# plt.xlabel('Visibility (m)')
# plt.ylabel('Frequency')
# plt.legend()

# # %%
# # make a sns grouped barchart with the same data as the previous histogram, but with the different visibility categories as groups
# # First we need to categorize the visibility into the same bins as before
# import pandas as pd
# bins = np.array([0,800,5000,21000])
# labels = ['<=800m', '800m-5km', '>5km']
# labels = ['vis<=800m', '800m<vis<=5km', 'vis>5km']
# vis_category_obs = pd.cut(ds_obs_1h_this.visas10m_minimum, bins=bins, labels=labels)
# vis_category_lowestLvl = pd.cut(ds_this.vis_from_hydro_lowestLvl, bins=bins, labels=labels)
# vis_category_lowLvlMean = pd.cut(ds_this.vis_from_hydro_lowLvlMean, bins=bins, labels=labels)

# # Now we can count the frequency of each category for the observations and the model data
# obs_counts = vis_category_obs.value_counts().sort_index()
# lowestLvl_counts = vis_category_lowestLvl.value_counts().sort_index()
# lowLvlMean_counts = vis_category_lowLvlMean.value_counts().sort_index()

# # Create a dataframe for seaborn
# df = pd.DataFrame({
#     'Visibility Category': np.concatenate([obs_counts.index, lowestLvl_counts.index, lowLvlMean_counts.index]),
#     'Count': np.concatenate([obs_counts.values, lowestLvl_counts.values, lowLvlMean_counts.values]),
#     'Dataset': ['Observations']*len(obs_counts) + ['Lowest Level']*len(lowestLvl_counts) + ['Low Level Mean']*len(lowLvlMean_counts)
# })

# plt.figure(figsize=(10,8))
# sns.barplot(data=df, x='Visibility Category', y='Count', hue='Dataset')
# plt.ylabel('Frequency')
# # plt.title('Frequency of visibility categories for observations and model data')
# plt.legend()

# # Annotate the percentage on top of the bars only for bars
# show_percentage = True
# if show_percentage:
#     for p in plt.gca().patches:
#         if p.get_height() > 0: # check bar is larger than 0
#             height = p.get_height()
#             total = obs_counts.sum()
#             percentage = height / total * 100
#             plt.gca().annotate(f'{percentage:.1f}%', (p.get_x() + p.get_width() / 2., height), ha='center', va='center', xytext=(0, 10), textcoords='offset points')

# # if show_percentage:
# #     plt.savefig(plotdir + '/visibility_category_counts_percentage.png', dpi=300, bbox_inches='tight')
# # else:
# #     plt.savefig(plotdir + '/visibility_category_counts.png', dpi=300, bbox_inches='tight')
# plt.gca().patches[0]

# %% [markdown]
# ## Explore different number of levels

# %%
# Add vis and contributions for low lvl mean
def compute_visibility_lowLvlMean(ds, level=slice(128,137)):
    if isinstance(level, int):
        b_liq_lowLvlMean = compute_extinction_coefficient_liq(ds.clwc.sel(level=level), ds.density)
        b_ice_lowLvlMean = compute_extinction_coefficient_ice(ds.ciwc.sel(level=level), ds.density)
        b_rain_lowLvlMean = compute_extinction_coefficient_rain(ds.crwc.sel(level=level), ds.density)
        b_snow_lowLvlMean = compute_extinction_coefficient_snow(ds.cswc.sel(level=level), ds.density)
    else:
        b_liq_lowLvlMean = compute_extinction_coefficient_liq(ds.clwc.sel(level=level).mean(dim='level'), ds.density)
        b_ice_lowLvlMean = compute_extinction_coefficient_ice(ds.ciwc.sel(level=level).mean(dim='level'), ds.density)
        b_rain_lowLvlMean = compute_extinction_coefficient_rain(ds.crwc.sel(level=level).mean(dim='level'), ds.density)
        b_snow_lowLvlMean = compute_extinction_coefficient_snow(ds.cswc.sel(level=level).mean(dim='level'), ds.density)

    b_hydro_total_lowLvlMean = b_liq_lowLvlMean + b_ice_lowLvlMean + b_rain_lowLvlMean + b_snow_lowLvlMean
    vis_hydro_lowLvlMean = vis_from_extinction_coefficient(b_hydro_total_lowLvlMean + ds.b_air)
    return vis_hydro_lowLvlMean

max_lev = 137
for i in range(11, 0, -1):
    min_lev = max_lev - i + 1
    print(f'{i}, Computing visibility from low level mean for levels {min_lev} to {max_lev}')
    if min_lev==max_lev:
        level = min_lev
    else:
        level = slice(min_lev, max_lev)
    vis_category_lowLvlMean = compute_visibility_lowLvlMean(ds, level=level)
    vis_category_lowLvlMean.name = f'vis_from_hydro_lowLvlMean_{i}levels'
    vis_category_lowLvlMean[vis_category_lowLvlMean>20000] = 20000
    ds[vis_category_lowLvlMean.name] = vis_category_lowLvlMean


# %%
# ds

# # %%
# xr.open_dataset('visibility_study_data/ifs_oper_oden_20250811_20250915_day2_new_visibility_diagnostic_v1.nc')

# %%
# Save new low level mean visibility variables to the output file
new_lowLvlMean_vars = [f'vis_from_hydro_lowLvlMean_{i}levels' for i in range(1, 12)]
variables = ['vis'] + new_lowLvlMean_vars
file = CONFIG['paths']['model_out']
ds[variables].to_netcdf(file)



# # %%
# start_time = CONFIG['start_date']
# end_time = CONFIG['end_date']
# # start_time = "2025-08-12 00:00"
# # end_time = "2025-09-15 23:00"
# ds_sel = ds.sel(time=slice(start_time, end_time))
# ds_obs_sel = ds_obs_1h.sel(time=slice(start_time, end_time))

# plt.figure(figsize=(12,6))
# ds_obs_sel.visas10m_minimum.plot(label='Observations', lw=0, marker='.', color='k')
# # fill between 100 and observations
# plt.fill_between(ds_obs_sel.time, 100, ds_obs_sel.visas10m_minimum, color='k', alpha=0.1)

# for i in range(11, 0, -1):
#     vis_name = f'vis_from_hydro_lowLvlMean_{i}levels'
#     ds_sel[vis_name].plot(label=f'{i} levels', lw=0, marker='.')

# plt.yscale('log')
# set_nice_log_ticks(plt.gca(), which='y')
# plt.ylabel('Visibility (m)')
# plt.xlabel('Time')
# plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
# plt.ylim(200, None)

# %%
# Make a heat map with time on x-axis and obs or number of levels on y-axis, and color is the visibility category (<=800m, 800m-5km, >5km)


# %%
# Make sure we use the same time period for the observations and the model data
common_time = np.intersect1d(ds.time, ds_obs_1h.time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# # %%
# ds_this

# # %%
# common_time

# # %%
# from utils import set_nice_log_ticks
# # Make sure we use the same time period for the observations and the model data
# common_time = np.intersect1d(ds.time, ds_obs_1h.time)
# # ds_this = ds.sel(time=common_time)
# # ds_obs_1h_this = ds_obs_1h.sel(time=common_time)
# ds_this = ds.where(ds.time.isin(common_time), drop=True)
# ds_obs_1h_this = ds_obs_1h.where(ds_obs_1h.time.isin(common_time), drop=True)


# # Plot distribution of visibility with lowLvlMean and control
# bins = np.logspace(np.log10(100), np.log10(20000), 50)
# bins = np.array([100,800,5000,100000])
# plt.figure(figsize=(10,8), dpi=300)

# ds_obs_1h_this.visas10m_minimum.plot.hist(bins=bins, alpha=0.2, label='Observations (10m minimum)', color='k', histtype='stepfilled')
# ds_obs_1h_this.visas01m_harmonic.plot.hist(bins=bins, alpha=0.2, label='Observations (01m harmonic)', color='k', histtype='stepfilled', alpha=0.2)
# # ds_this.vis_from_hydro_lowestLvl.plot.hist(bins=bins, alpha=1, label='Lowest Level', histtype='step')
# # ds_this.vis_from_hydro_lowLvlMean.plot.hist(bins=bins, alpha=1, label='Low Level Mean', histtype='step')

# for i in range(1,12):
#     vis_category_lowLvlMean = ds_this[f'vis_from_hydro_lowLvlMean_{i}levels']
#     vis_category_lowLvlMean.plot.hist(bins=bins, alpha=1, label=f'Low Level Mean {i} levels', histtype='step', color=plt.cm.rainbow(i/12))
#     # vis_category_lowLvlMean.plot.hist(bins=bins, alpha=1, label=f'Low Level Mean {i} levels', histtype='step')

# plt.xscale('log')
# set_nice_log_ticks(plt.gca(), which='x')
# plt.xlabel('Visibility (m)')
# plt.ylabel('Frequency')
# plt.legend(loc='upper left', fontsize=8, ncol=2)

# # %%
# from utils import set_nice_log_ticks
# # Make sure we use the same time period for the observations and the model data
# common_time = np.intersect1d(ds.time, ds_obs_1h.time)
# # ds_this = ds.sel(time=common_time)
# # ds_obs_1h_this = ds_obs_1h.sel(time=common_time)
# ds_this = ds.where(ds.time.isin(common_time), drop=True)
# ds_obs_1h_this = ds_obs_1h.where(ds_obs_1h.time.isin(common_time), drop=True)


# # Plot distribution of visibility with lowLvlMean and control
# bins = np.logspace(np.log10(100), np.log10(20000), 50)
# # bins = np.array([100,800,5000,100000])

# plt.figure(figsize=(6,4), dpi=300)

# ds_obs_1h_this.visas10m_minimum.plot.hist(bins=bins, alpha=0.2, label='Observations', color='k', histtype='stepfilled')
# # ds_this.vis_from_hydro_lowestLvl.plot.hist(bins=bins, alpha=1, label='Lowest Level', histtype='step')
# # ds_this.vis_from_hydro_lowLvlMean.plot.hist(bins=bins, alpha=1, label='Low Level Mean', histtype='step')

# for i in range(1,12):
#     vis_category_lowLvlMean = ds_this[f'vis_from_hydro_lowLvlMean_{i}levels']
#     vis_category_lowLvlMean.plot.hist(bins=bins, alpha=1, label=f'Low Level Mean {i} levels', histtype='step', color=plt.cm.rainbow(i/12))
#     # vis_category_lowLvlMean.plot.hist(bins=bins, alpha=1, label=f'Low Level Mean {i} levels', histtype='step')

# plt.xscale('log')
# set_nice_log_ticks(plt.gca(), which='x')
# plt.xlabel('Visibility (m)')
# plt.ylabel('Frequency')
# plt.legend(loc='upper left', fontsize=8, ncol=2)

# # %%
# import numpy as np

# # Make sure we use the same time period for the observations and the model data
# common_time = np.intersect1d(ds.time, ds_obs_1h.time)
# ds_this = ds.where(ds.time.isin(common_time), drop=True)
# ds_obs_1h_this = ds_obs_1h.where(ds_obs_1h.time.isin(common_time), drop=True)

# # Plot histogram count differences relative to observations
# bins = np.logspace(np.log10(100), np.log10(20000), 50)

# obs_vals = ds_obs_1h_this.visas10m_minimum.values
# obs_vals = obs_vals[np.isfinite(obs_vals)]
# obs_hist, bin_edges = np.histogram(obs_vals, bins=bins)
# bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])


# from utils import set_nice_log_ticks
# plt.figure(figsize=(6,6), dpi=300)
# plt.axhline(0, color='k', lw=1, alpha=0.6)

# plot_diff = True

# if not plot_diff:
#     plt.plot(bin_centers, obs_hist, label='Observations', color='k')
#     # fill between zero and obs_hist
#     plt.fill_between(bin_centers, 0, obs_hist, color='k', alpha=0.4)

# for i in range(1, 12):
#     vis_category_lowLvlMean = ds_this[f'vis_from_hydro_lowLvlMean_{i}levels'].values
#     vis_category_lowLvlMean = vis_category_lowLvlMean[np.isfinite(vis_category_lowLvlMean)]
#     model_hist, _ = np.histogram(vis_category_lowLvlMean, bins=bin_edges)
#     if plot_diff:
#         hist_diff = model_hist - obs_hist
#         plt.plot(bin_centers, hist_diff, label=f'Low Level Mean {i} levels', color=plt.cm.rainbow(i/12), alpha=0.8)
#     else:
#         plt.plot(bin_centers, model_hist, label=f'Low Level Mean {i} levels', color=plt.cm.rainbow(i/12), alpha=0.8)

# # mark the visibility thesholds of 800m and 5000m with vertical lines
# plt.axvline(800, color='darkred', lw=1, ls='--', alpha=0.6)

# plt.xscale('log')
# set_nice_log_ticks(plt.gca(), which='x')
# plt.xlabel('Visibility (m)')
# if plot_diff:
#     plt.ylabel('Frequency difference (model - obs)')
    
# else:
#     plt.ylabel('Frequency (model / obs)')
# plt.legend(loc='upper left', fontsize=8,ncol=1)

# %%
# cp = sns.color_palette("viridis", n_colors=13)
cp = sns.color_palette("hls", n_colors=13)
cp.reverse()
cp.append('lightgrey')
cp.append('grey')
cp.reverse()
cp

# # %%
# # Plot occurrence histogram of visibility categories for observations and model data
# # make a sns grouped barchart with the same data as the previous histogram, but with the different visibility categories as groups
# # First we need to categorize the visibility into the same bins as before



# bins = np.array([0,800,3000,100000])
# # labels = ['<=800m', '800m-2km', '>2km']
# labels = ['vis<=800m', '800m<vis<=3km', 'vis>3km']
# vis_category_obs = pd.cut(ds_obs_1h_this.visas10m_minimum, bins=bins, labels=labels)
# vis_category_lowestLvl = pd.cut(ds_this.vis_from_hydro_lowestLvl, bins=bins, labels=labels)
# vis_category_lowLvlMean = pd.cut(ds_this.vis_from_hydro_lowLvlMean, bins=bins, labels=labels)

# vis_vategory_lowLvlMean_range = {}
# for i in range(11, 0, -1):
#     vis_category_lowLvlMean_i = pd.cut(ds_this[f'vis_from_hydro_lowLvlMean_{i}levels'], bins=bins, labels=labels)
#     vis_vategory_lowLvlMean_range[f'{i}levels'] = vis_category_lowLvlMean_i

# # Now we can count the frequency of each category for the observations and the model data
# obs_counts = vis_category_obs.value_counts().sort_index()
# lowestLvl_counts = vis_category_lowestLvl.value_counts().sort_index()
# lowLvlMean_counts = vis_category_lowLvlMean.value_counts().sort_index()
# lowLvlMean_range_counts = {}
# for i in range(11, 0, -1):
#     lowLvlMean_range_counts[f'{i}levels'] = vis_vategory_lowLvlMean_range[f'{i}levels'].value_counts().sort_index()

# # Create a dataframe for seaborn
# df = pd.DataFrame({
#     'Visibility Category': np.concatenate([obs_counts.index, ]),
#     'Count': np.concatenate([obs_counts.values,]),
#     'Dataset': ['Observations']*len(obs_counts) 
# })
# # # Create a dataframe for seaborn
# # df = pd.DataFrame({
# #     'Visibility Category': np.concatenate([obs_counts.index, lowestLvl_counts.index, lowLvlMean_counts.index]),
# #     'Count': np.concatenate([obs_counts.values, lowestLvl_counts.values, lowLvlMean_counts.values]),
# #     'Dataset': ['Observations']*len(obs_counts) + ['Lowest Level']*len(lowestLvl_counts) + ['Low Level Mean']*len(lowLvlMean_counts)
# # })

# # Add the lowLvlMean_range_counts to the dataframe
# # for i in range(10, 0, -1):
# for i in range(1, 12):
#     df = pd.concat([df, pd.DataFrame({
#         'Visibility Category': lowLvlMean_range_counts[f'{i}levels'].index,
#         'Count': lowLvlMean_range_counts[f'{i}levels'].values,
#         'Dataset': [f'Low Level Mean {i} levels']*len(lowLvlMean_range_counts[f'{i}levels'])
#     })], ignore_index=True)

# plt.figure(figsize=(10,8))
# p = sns.barplot(data=df, x='Visibility Category', y='Count', hue='Dataset', palette=cp)
# plt.ylabel('Frequency')
# # plt.title('Frequency of visibility categories for observations and model data')
# plt.legend(loc='upper right', bbox_to_anchor=(1.5, 1))

# # Annotate the percentage on top of the bars only for bars
# show_percentage = False
# if show_percentage:
#     for p in plt.gca().patches:
#         if p.get_height() > 0: # check bar is larger than 0
#             height = p.get_height()
#             total = obs_counts.sum()
#             percentage = height / total * 100
#             plt.gca().annotate(f'{percentage:.0f}%', (p.get_x() + p.get_width() / 2., height), ha='center', va='center', xytext=(0, 10), textcoords='offset points', size=9)

# # mark frequency of observations with visibility below 800m with a horizontal line
# plt.axhline(obs_counts[labels[0]], xmin=0.02, xmax=0.32, color='grey', lw=1, ls='--', alpha=0.6)
# plt.axhline(obs_counts[labels[1]], xmin=0.35, xmax=0.65, color='grey', lw=1, ls='--', alpha=0.6)
# plt.axhline(obs_counts[labels[2]], xmin=0.68, xmax=0.98, color='grey', lw=1, ls='--', alpha=0.6)

# if show_percentage:
#     plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange_percentage.png', dpi=300, bbox_inches='tight')
# else:
#     plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange.png', dpi=300, bbox_inches='tight')



# # %%
# # Plot occurrence histogram of visibility categories for observations and model data
# # make a sns grouped barchart with the same data as the previous histogram, but with the different visibility categories as groups
# # First we need to categorize the visibility into the same bins as before



# bins = np.array([0,800,5000,100000])
# # labels = ['<=800m', '800m-2km', '>2km']
# labels = ['vis<=800m', '800m<vis<=5km', 'vis>5km']
# vis_category_obs = pd.cut(ds_obs_1h_this.visas10m_minimum, bins=bins, labels=labels)
# vis_category_lowestLvl = pd.cut(ds_this.vis_from_hydro_lowestLvl, bins=bins, labels=labels)
# vis_category_lowLvlMean = pd.cut(ds_this.vis_from_hydro_lowLvlMean, bins=bins, labels=labels)

# vis_vategory_lowLvlMean_range = {}
# for i in range(11, 0, -1):
#     vis_category_lowLvlMean_i = pd.cut(ds_this[f'vis_from_hydro_lowLvlMean_{i}levels'], bins=bins, labels=labels)
#     vis_vategory_lowLvlMean_range[f'{i}levels'] = vis_category_lowLvlMean_i

# # Now we can count the frequency of each category for the observations and the model data
# obs_counts = vis_category_obs.value_counts().sort_index()
# lowestLvl_counts = vis_category_lowestLvl.value_counts().sort_index()
# lowLvlMean_counts = vis_category_lowLvlMean.value_counts().sort_index()
# lowLvlMean_range_counts = {}
# for i in range(11, 0, -1):
#     lowLvlMean_range_counts[f'{i}levels'] = vis_vategory_lowLvlMean_range[f'{i}levels'].value_counts().sort_index()

# # Create a dataframe for seaborn
# df = pd.DataFrame({
#     'Visibility Category': np.concatenate([obs_counts.index, ]),
#     'Count': np.concatenate([obs_counts.values,]),
#     'Dataset': ['Observations']*len(obs_counts) 
# })
# # # Create a dataframe for seaborn
# # df = pd.DataFrame({
# #     'Visibility Category': np.concatenate([obs_counts.index, lowestLvl_counts.index, lowLvlMean_counts.index]),
# #     'Count': np.concatenate([obs_counts.values, lowestLvl_counts.values, lowLvlMean_counts.values]),
# #     'Dataset': ['Observations']*len(obs_counts) + ['Lowest Level']*len(lowestLvl_counts) + ['Low Level Mean']*len(lowLvlMean_counts)
# # })

# # Add the lowLvlMean_range_counts to the dataframe
# # for i in range(10, 0, -1):
# for i in range(1, 12):
#     df = pd.concat([df, pd.DataFrame({
#         'Visibility Category': lowLvlMean_range_counts[f'{i}levels'].index,
#         'Count': lowLvlMean_range_counts[f'{i}levels'].values,
#         'Dataset': [f'Low Level Mean {i} levels']*len(lowLvlMean_range_counts[f'{i}levels'])
#     })], ignore_index=True)

# plt.figure(figsize=(10,8))
# p = sns.barplot(data=df, x='Visibility Category', y='Count', hue='Dataset', palette=cp)
# plt.ylabel('Frequency')
# # plt.title('Frequency of visibility categories for observations and model data')
# plt.legend(loc='upper right', bbox_to_anchor=(1.5, 1))

# # Annotate the percentage on top of the bars only for bars
# show_percentage = False
# if show_percentage:
#     for p in plt.gca().patches:
#         if p.get_height() > 0: # check bar is larger than 0
#             height = p.get_height()
#             total = obs_counts.sum()
#             percentage = height / total * 100
#             plt.gca().annotate(f'{percentage:.0f}%', (p.get_x() + p.get_width() / 2., height), ha='center', va='center', xytext=(0, 10), textcoords='offset points', size=9)

# # mark frequency of observations with visibility below 800m with a horizontal line
# plt.axhline(obs_counts[labels[0]], xmin=0.02, xmax=0.32, color='grey', lw=1, ls='--', alpha=0.6)
# plt.axhline(obs_counts[labels[1]], xmin=0.35, xmax=0.65, color='grey', lw=1, ls='--', alpha=0.6)
# plt.axhline(obs_counts[labels[2]], xmin=0.68, xmax=0.98, color='grey', lw=1, ls='--', alpha=0.6)

# # if show_percentage:
# #     plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange_percentage.png', dpi=300, bbox_inches='tight')
# # else:
# #     plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange.png', dpi=300, bbox_inches='tight')
# plt.gca().patches[0]



# %%
# Plot occurrence histogram of visibility categories for observations and model data
# make a sns grouped barchart with the same data as the previous histogram, but with the different visibility categories as groups
# First we need to categorize the visibility into the same bins as before



bins = np.array([0,800,3000,100000])
# labels = ['<=800m', '800m-2km', '>2km']
labels = ['vis<=800m', '800m<vis<=3km', 'vis>3km']
vis_category_obs = pd.cut(ds_obs_1h_this.visas10m_minimum, bins=bins, labels=labels)
vis_category_obs_harm = pd.cut(ds_obs_1h_this.visas10m_harmonic, bins=bins, labels=labels)
# vis_category_lowestLvl = pd.cut(ds_this.vis_from_hydro_lowestLvl, bins=bins, labels=labels)
# vis_category_lowLvlMean = pd.cut(ds_this.vis_from_hydro_lowLvlMean, bins=bins, labels=labels)

vis_vategory_lowLvlMean_range = {}
for i in range(11, 0, -1):
    vis_category_lowLvlMean_i = pd.cut(ds_this[f'vis_from_hydro_lowLvlMean_{i}levels'], bins=bins, labels=labels)
    vis_vategory_lowLvlMean_range[f'{i}levels'] = vis_category_lowLvlMean_i

# Now we can count the frequency of each category for the observations and the model data
obs_counts = vis_category_obs.value_counts().sort_index()
obs_counts_harm = vis_category_obs_harm.value_counts().sort_index()
# lowestLvl_counts = vis_category_lowestLvl.value_counts().sort_index()
# lowLvlMean_counts = vis_category_lowLvlMean.value_counts().sort_index()
lowLvlMean_range_counts = {}
for i in range(11, 0, -1):
    lowLvlMean_range_counts[f'{i}levels'] = vis_vategory_lowLvlMean_range[f'{i}levels'].value_counts().sort_index()

# Create a dataframe for seaborn
df = pd.DataFrame({
    'Visibility Category': np.concatenate([obs_counts.index, obs_counts_harm.index]),
    'Count': np.concatenate([obs_counts.values, obs_counts_harm.values]),
    'Dataset': ['Obs (10min minimum)']*len(obs_counts) + ['Obs (Harmonic mean)']*len(obs_counts_harm)
})


# Add the lowLvlMean_range_counts to the dataframe
# for i in range(10, 0, -1):
for i in range(1, 12):
    df = pd.concat([df, pd.DataFrame({
        'Visibility Category': lowLvlMean_range_counts[f'{i}levels'].index,
        'Count': lowLvlMean_range_counts[f'{i}levels'].values,
        'Dataset': [f'Low Level Mean {i} levels']*len(lowLvlMean_range_counts[f'{i}levels'])
    })], ignore_index=True)

plt.figure(figsize=(10,8))
p = sns.barplot(data=df, x='Visibility Category', y='Count', hue='Dataset', palette=cp)
plt.ylabel('Frequency')
# plt.title('Frequency of visibility categories for observations and model data')
plt.legend(loc='upper right', bbox_to_anchor=(1.5, 1))

# Annotate the percentage on top of the bars only for bars
show_percentage = False
if show_percentage:
    for p in plt.gca().patches:
        if p.get_height() > 0: # check bar is larger than 0
            height = p.get_height()
            total = obs_counts.sum()
            percentage = height / total * 100
            plt.gca().annotate(f'{percentage:.0f}%', (p.get_x() + p.get_width() / 2., height), ha='center', va='center', xytext=(0, 10), textcoords='offset points', size=9)

# mark frequency of observations with visibility below 800m with a horizontal line
plt.axhline(obs_counts[labels[0]], xmin=0.02, xmax=0.32, color='grey', lw=1, ls='--', alpha=0.6)
plt.axhline(obs_counts[labels[1]], xmin=0.35, xmax=0.65, color='grey', lw=1, ls='--', alpha=0.6)
plt.axhline(obs_counts[labels[2]], xmin=0.68, xmax=0.98, color='grey', lw=1, ls='--', alpha=0.6)

if show_percentage:
    plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange_percentage.png', dpi=300, bbox_inches='tight')
else:
    plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange.png', dpi=300, bbox_inches='tight')




# %%
# for each visibility category, compute the difference in counts between the observations and the model data for each low level mean range, and plot it as a grouped bar chart


df_diff = pd.DataFrame(columns=['Visibility Category', 'Count Difference', 'Dataset'])
for i in range(1, 12):
    for category in labels:
        obs_count = obs_counts[category]
        model_count = lowLvlMean_range_counts[f'{i}levels'][category]
        count_diff = model_count - obs_count
        df_diff = pd.concat([df_diff, pd.DataFrame({
            'Visibility Category': [category],
            'Count Difference': [count_diff],
            'Dataset': [f'Low Level Mean {i} levels']
        })], ignore_index=True)

df_diff

# %%
# Plot occurrence histogram of visibility categories for observations and model data
# make a sns grouped barchart with the same data as the previous histogram, but with the different visibility categories as groups
# First we need to categorize the visibility into the same bins as before



plt.figure(figsize=(10,8), dpi=300)
sns.barplot(data=df_diff, x='Visibility Category', y='Count Difference', hue='Dataset')
plt.ylabel('Frequency')
# plt.title('Frequency of visibility categories for observations and model data')
plt.legend(loc='upper right', bbox_to_anchor=(1.5, 1))

# Annotate the percentage on top of the bars only for bars
show_percentage = True
if show_percentage:
    for p in plt.gca().patches:
        if np.abs(p.get_height()) > 0: # check bar is larger than 0
            height = p.get_height()
            total = obs_counts.sum()
            percentage = height / total * 100
            plt.gca().annotate(f'{percentage:.1f}%', (p.get_x() +  p.get_width() / 2., height), ha='center', va='center', xytext=(0, np.sign(p.get_height())*10), textcoords='offset points', size=8)

plt.title('Difference in counts between model and observations')
# if show_percentage:
#     plt.savefig(plotdir + '/visibility_category_counts_percentage.png', dpi=300, bbox_inches='tight')
# else:
#     plt.savefig(plotdir + '/visibility_category_counts.png', dpi=300, bbox_inches='tight')



# %%
# Heat map: time on x-axis, observations + number of levels on y-axis, color = visibility category
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator

# Use only common timestamps between model and observations
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility bins/categories
bins = np.array([0, 800, 3000, np.inf])

# Row 0: observations; Rows 1..11: low-level mean visibility using 1..11 levels
n_levels = 11
n_time = len(common_time)
cat_grid = np.full((n_levels + 1, n_time), fill_value=-1, dtype=int)

# Convert visibility values to category codes 0,1,2
obs_cat = pd.cut(ds_obs_1h_this.visas10m_minimum.values, bins=bins, labels=False, include_lowest=True)
cat_grid[0, :] = np.where(np.isnan(obs_cat), -1, obs_cat).astype(int)

for i in range(1, n_levels + 1):
    vis_name = f'vis_from_hydro_lowLvlMean_{i}levels'
    model_cat = pd.cut(ds_this[vis_name].values, bins=bins, labels=False, include_lowest=True)
    cat_grid[i, :] = np.where(np.isnan(model_cat), -1, model_cat).astype(int)

# Discrete colormap: missing + 3 visibility categories
# cmap = ListedColormap(['#D9D9D9', '#D62728', '#FFB000', '#2CA02C'])
cmap = ListedColormap(['#D9D9D9', '#D62728', '#FFB000', "#2C83DB"])
norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)

fig, ax = plt.subplots(figsize=(14, 7), dpi=300)

# pcolormesh expects one extra row/column edge; duplicate last row to satisfy shape
mesh = ax.pcolormesh(
    common_time,
    np.arange(n_levels + 2),
    np.vstack([cat_grid, cat_grid[-1, :]]),
    cmap=cmap,
    norm=norm,
    shading='auto'
 )

# Put y-ticks at row centers
y_ticks = np.arange(n_levels + 1) + 0.5
y_labels = ['Obs'] + [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Dataset / Number of levels')
ax.set_title('Visibility category by time (Obs and low-level mean configurations)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with category labels
cbar = fig.colorbar(mesh, ax=ax, ticks=[-1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '<=800m', '800m-3km', '>3km'])
cbar.set_label('Visibility category')

plt.tight_layout()
# plt.savefig(plotdir + '/visibility_category_heatmap_obs_and_levels.png', dpi=300, bbox_inches='tight')
plt.show()

# %%
# Heat map: time on x-axis, number of levels on y-axis, color = difference in visibility category to observations
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator

# Use only common timestamps between model and observations
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility categories: 0=<=800m, 1=800m-5km, 2=>5km
bins = np.array([0, 800, 5000, np.inf])
n_levels = 11
n_time = len(common_time)

# Observation categories (used as reference for every level row)
obs_cat = pd.cut(
    ds_obs_1h_this.visas10m_minimum.values,
    bins=bins,
    labels=False,
    include_lowest=True
).astype(float)

# Difference grid: rows are 1..11 levels, values are model_cat - obs_cat
diff_grid = np.full((n_levels, n_time), np.nan, dtype=float)

for i in range(1, n_levels + 1):
    vis_name = f'vis_from_hydro_lowLvlMean_{i}levels'
    model_cat = pd.cut(
        ds_this[vis_name].values,
        bins=bins,
        labels=False,
        include_lowest=True
    ).astype(float)

    valid = np.isfinite(model_cat) & np.isfinite(obs_cat)
    diff_row = np.full(n_time, np.nan, dtype=float)
    diff_row[valid] = model_cat[valid] - obs_cat[valid]
    diff_grid[i - 1, :] = diff_row

# Encode missing as -9 so it gets its own color
plot_grid = np.where(np.isfinite(diff_grid), diff_grid, -9)

# Colors for differences: missing, -2, -1, 0, +1, +2
cmap = ListedColormap([
    '#D9D9D9',  # missing
    '#2166AC',  # -2
    '#67A9CF',  # -1
    '#F7F7F7',  # 0
    '#EF8A62',  # +1
    '#B2182B',  # +2
])
norm = BoundaryNorm([-9.5, -8.5, -1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)

fig, ax = plt.subplots(figsize=(14, 6), dpi=300)

mesh = ax.pcolormesh(
    common_time,
    np.arange(n_levels + 1),
    np.vstack([plot_grid, plot_grid[-1, :]]),
    cmap=cmap,
    norm=norm,
    shading='auto'
 )

# Put y-ticks at row centers
y_ticks = np.arange(n_levels) + 0.5
y_labels = [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Number of levels')
ax.set_title('Visibility category difference vs observations (model - obs category)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with explicit category-difference labels
cbar = fig.colorbar(mesh, ax=ax, ticks=[-9, -2, -1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '-2', '-1', '0', '+1', '+2'])
cbar.set_label('Category difference (model - obs)')

plt.tight_layout()
# plt.savefig(plotdir + '/visibility_category_difference_heatmap_levels_vs_obs.png', dpi=300, bbox_inches='tight')
plt.show()

# %%
# plot both in one figure with two subplots, one for the categories and one for the differences
# Heat map: time on x-axis, observations + number of levels on y-axis, color = visibility category
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator

# Use only common timestamps between model and observations
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility bins/categories
bins = np.array([0, 800, 3000, np.inf])

# Row 0: observations; Rows 1..11: low-level mean visibility using 1..11 levels
n_levels = 11
n_time = len(common_time)
cat_grid = np.full((n_levels + 1, n_time), fill_value=-1, dtype=int)

# Convert visibility values to category codes 0,1,2
obs_cat = pd.cut(ds_obs_1h_this.visas10m_minimum.values, bins=bins, labels=False, include_lowest=True)
cat_grid[0, :] = np.where(np.isnan(obs_cat), -1, obs_cat).astype(int)

for i in range(1, n_levels + 1):
    vis_name = f'vis_from_hydro_lowLvlMean_{i}levels'
    model_cat = pd.cut(ds_this[vis_name].values, bins=bins, labels=False, include_lowest=True)
    cat_grid[i, :] = np.where(np.isnan(model_cat), -1, model_cat).astype(int)

# Discrete colormap: missing + 3 visibility categories
# cmap = ListedColormap(['#D9D9D9', '#D62728', '#FFB000', '#2CA02C'])
cmap = ListedColormap([ '#D62728', '#FFB000', "#2C83DB"])
norm = BoundaryNorm([ -0.5, 0.5, 1.5, 2.5], cmap.N)

fig, axs = plt.subplots(nrows=2, figsize=(20, 5*2), dpi=300)
ax=axs[0]
# pcolormesh expects one extra row/column edge; duplicate last row to satisfy shape
mesh = ax.pcolormesh(
    common_time,
    np.arange(n_levels + 2),
    np.vstack([cat_grid, cat_grid[-1, :]]),
    cmap=cmap,
    norm=norm,
    shading='auto'
 )

# Put y-ticks at row centers
y_ticks = np.arange(n_levels + 1) + 0.5
y_labels = ['Obs'] + [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Dataset / Number of levels')
ax.set_title('Visibility category by time (Obs and low-level mean configurations)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with category labels
cbar = fig.colorbar(mesh, ax=ax, ticks=[-1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '<=800m', '800m-3km', '>3km'])
cbar.set_label('Visibility category')

# Heat map: time on x-axis, number of levels on y-axis, color = difference in visibility category to observations
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator

# Use only common timestamps between model and observations
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility categories: 0=<=800m, 1=800m-5km, 2=>5km
# bins = np.array([0, 800, 3000, np.inf])
n_levels = 11
n_time = len(common_time)

# Observation categories (used as reference for every level row)
obs_cat = pd.cut(
    ds_obs_1h_this.visas10m_minimum.values,
    bins=bins,
    labels=False,
    include_lowest=True
).astype(float)

# Difference grid: rows are 1..11 levels, values are model_cat - obs_cat
diff_grid = np.full((n_levels, n_time), np.nan, dtype=float)

for i in range(1, n_levels + 1):
    vis_name = f'vis_from_hydro_lowLvlMean_{i}levels'
    model_cat = pd.cut(
        ds_this[vis_name].values,
        bins=bins,
        labels=False,
        include_lowest=True
    ).astype(float)

    valid = np.isfinite(model_cat) & np.isfinite(obs_cat)
    diff_row = np.full(n_time, np.nan, dtype=float)
    diff_row[valid] = model_cat[valid] - obs_cat[valid]
    diff_grid[i - 1, :] = diff_row

# Encode missing as -9 so it gets its own color
plot_grid = np.where(np.isfinite(diff_grid), diff_grid, -9)

# Colors for differences: missing, -2, -1, 0, +1, +2
cmap = ListedColormap([
    # '#D9D9D9',  # missing
    '#2166AC',  # -2
    '#67A9CF',  # -1
    '#F7F7F7',  # 0
    '#EF8A62',  # +1
    '#B2182B',  # +2
])
norm = BoundaryNorm([ -8.5, -1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)
# norm = BoundaryNorm([-9.5, -8.5, -1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)


ax=axs[1]
mesh = ax.pcolormesh(
    common_time,
    np.arange(n_levels + 1),
    np.vstack([plot_grid, plot_grid[-1, :]]),
    cmap=cmap,
    norm=norm,
    shading='auto'
 )

# Put y-ticks at row centers
y_ticks = np.arange(n_levels) + 0.5
y_labels = [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Number of levels')
ax.set_title('Visibility category difference vs observations (model - obs category)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with explicit category-difference labels
cbar = fig.colorbar(mesh, ax=ax, ticks=[-9, -2, -1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '-2', '-1', '0', '+1', '+2'])
cbar.set_label('Category difference (model - obs)')

plt.tight_layout()
plt.savefig(plotdir + '/visibility_category_heatmap_lowLvlMeanRanges.pdf', dpi=300, bbox_inches='tight')
plt.show()

# %%



