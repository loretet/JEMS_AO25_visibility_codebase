"""
Step 3 - Process the IFS deterministic forecast and build the LowLvlMean diagnostic.

Recomputes model visibility from the hydrometeor contents (cloud liquid, cloud
ice, rain, snow) using the extinction parametrisations in utils.py, and builds
the LowLvlMean diagnostic: the visibility parametrisation applied to the mean
hydrometeor content of the N lowest model levels (N = 1..11). The paper uses
N = 8, `vis_from_hydro_lowLvlMean_8levels` (Section 3.3, Supplement S2).

Input : PATHS['ifs_oper']    (from 0_retrieve_model_data/)
        PATHS['obs_hourly']  (from 1_process_observations.py)
Output: PATHS['ifs_lowlvlmean']
Paper figures: Fig. S3 (visibility_category_counts_lowLvlMeanRange)
"""

#%% Imports
# Utilities for loading model/observation data, computing visibility diagnostics,
# and producing the analysis figures.
import seaborn as sns
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import os
from utils import compute_extinction_coefficient_liq, compute_extinction_coefficient_ice, compute_extinction_coefficient_rain, compute_extinction_coefficient_snow, extinction_coefficient_from_vis, vis_from_extinction_coefficient
plt.rcParams['figure.dpi'] = 300

#%% 1. CONFIGURATION AND REGISTRY
# All parameters, paths, and metadata governing the analysis.

from config import PATHS, FIG_DIR

IMG_DIR = str(FIG_DIR)
CONFIG = {
    'visibility': {
        'bins': np.array([0,800,3000,100000]),
        'bin_labels': ['vis<=800m', '800m<vis<=3km', 'vis>3km'],
    },
    'paths': {
        'model_in': PATHS['ifs_oper'],
        'model_out': PATHS['ifs_lowlvlmean'],
        'obs_in': PATHS['obs_hourly'],
    },
}





#%% 2. PLOT SETUP
# Configure the common plotting style and output directory.
sns.set_style('whitegrid')
sns.set_context('talk')

# %%
plotdir = IMG_DIR + '/model_processing'
# Keep all figures produced by this processing script in one subdirectory.
os.makedirs(plotdir, exist_ok=True)

#%% 3. EXTINCTION COEFFICIENT PARAMETERIZATIONS
# Visualize how each hydrometeor contribution varies with mixing ratio.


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
plt.savefig(plotdir + '/extinction_coefficient_parametrizations.pdf', bbox_inches='tight')


# %% [markdown]
# https://www.ecmwf.int/sites/default/files/elibrary/2003/11401-recommendations-verification-local-weather-forecasts.pdf

#%% 4. LOAD INPUT DATA
# Load the IFS model data and the hourly observation dataset configured above.
file = CONFIG['paths']['model_in']
ds = xr.open_dataset(file)
ds

ds_obs_1h = xr.open_dataset(CONFIG['paths']['obs_in'])
ds_obs_1h

#%% 5. MODEL EXTINCTION DIAGNOSTICS
# Compute air density in the lowest model level (as done in the IFS) using the dry-air gas constant, pressure and temperature.
R_d = 287.0597 # J kg-1 K-1 gas concstant for dry air (from IFS documentation)
ds_ll = ds.sel(level=137)

dens_ll = ds_ll.pres / (R_d * ds_ll.t)
ds['density'] = ('time', dens_ll.data)


# Add extinction contributions from liquid water, ice, rain, and snow.
# The model mixing ratios are converted to extinction coefficients using the
# parameterizations imported from utils.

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




#%% 6. LOWEST MODEL-LEVEL GEOMETRY
# Inspect the heights of the model levels used in the low-level averaging.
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

# Inspect the heights of the model levels used in the low-level averaging.
ds = ds.assign_coords(halflevel=np.arange(74, 139))
for i in range(80,138):
    ds.z_half.sel(halflevel=i+1).plot(color='k', linestyle=':', lw=1, alpha=0.6)
    p = ds.z.sel(level=i).plot(label=f'level {i}')
plt.legend()
plt.ylabel('Height (m)')
plt.title('Height of Model Level Centers')

plt.savefig(plotdir + '/height_of_lower_model_levels.png', bbox_inches='tight')
plt.show()
plt.close()

# %%

print("Height of model level 131 (7th lowest) and half-levels 131,132")
print(ds.z.sel(level=131).mean().item())
print(ds.z_half.sel(halflevel=131).mean().item(), ds.z_half.sel(halflevel=132).mean().item())


#%% 7. LOW-LEVEL MEAN VISIBILITY
# Explore visibility estimates based on different numbers of model levels.

# %%
# Compute visibility from either one model level or the mean of a level range.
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
# Store one diagnostic for each low-level range ending at the lowest model level.
for i in range(11, 0, -1):
    min_lev = max_lev - i + 1
    print(f'{i}, Computing visibility from low level mean for levels {min_lev} to {max_lev}')
    if min_lev==max_lev:
        level = min_lev
    else:
        level = slice(min_lev, max_lev)
    vis_category_lowLvlMean = compute_visibility_lowLvlMean(ds, level=level)
    vis_category_lowLvlMean.name = f'vis_from_hydro_lowLvlMean_{i}levels'
    # Cap the diagnostic at 20 km to keep extreme values out of the comparisons.
    vis_category_lowLvlMean[vis_category_lowLvlMean>20000] = 20000
    ds[vis_category_lowLvlMean.name] = vis_category_lowLvlMean


#%% 8. SAVE MODEL DIAGNOSTICS
# Save the original visibility and the newly computed low-level diagnostics.
new_lowLvlMean_vars = [f'vis_from_hydro_lowLvlMean_{i}levels' for i in range(1, 12)]
variables = ['vis'] + new_lowLvlMean_vars
file = CONFIG['paths']['model_out']
ds[variables].to_netcdf(file)




#%% 9. VISIBILITY CATEGORY COUNTS
# Restrict both datasets to their common timestamps before comparing categories.
common_time = np.intersect1d(ds.time, ds_obs_1h.time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# %%
# Use a distinct color for each low-level configuration and neutral colors for
# the observation reference series.
cp = sns.color_palette("hls", n_colors=11)
cp.reverse()
cp.append('lightgrey')
cp.append('grey')
cp.reverse()
cp



# %%
# Categorize observations and model diagnostics using the same visibility bins.


bins = CONFIG['visibility']['bins']
labels = CONFIG['visibility']['bin_labels']
vis_category_obs = pd.cut(ds_obs_1h_this.visas10m_minimum, bins=bins, labels=labels)
vis_category_obs_harm = pd.cut(ds_obs_1h_this.visas10m_harmonic, bins=bins, labels=labels)

vis_vategory_lowLvlMean_range = {}
for i in range(11, 0, -1):
    vis_category_lowLvlMean_i = pd.cut(ds_this[f'vis_from_hydro_lowLvlMean_{i}levels'], bins=bins, labels=labels)
    vis_vategory_lowLvlMean_range[f'{i}levels'] = vis_category_lowLvlMean_i

# Count category frequencies for observations and each model configuration.
obs_counts = vis_category_obs.value_counts().sort_index()
obs_counts_harm = vis_category_obs_harm.value_counts().sort_index()
lowLvlMean_range_counts = {}
for i in range(11, 0, -1):
    lowLvlMean_range_counts[f'{i}levels'] = vis_vategory_lowLvlMean_range[f'{i}levels'].value_counts().sort_index()

# Assemble the counts in the long format expected by seaborn.
df = pd.DataFrame({
    'Visibility Category': np.concatenate([obs_counts.index, obs_counts_harm.index]),
    'Count': np.concatenate([obs_counts.values, obs_counts_harm.values]),
    'Dataset': ['Obs (10min minimum)']*len(obs_counts) + ['Obs (Harmonic mean)']*len(obs_counts_harm)
})


# Add the low-level mean counts to the plotting dataframe.
for i in range(1, 12):
    df = pd.concat([df, pd.DataFrame({
        'Visibility Category': lowLvlMean_range_counts[f'{i}levels'].index,
        'Count': lowLvlMean_range_counts[f'{i}levels'].values,
        'Dataset': [f'Low Level Mean {i} levels']*len(lowLvlMean_range_counts[f'{i}levels'])
    })], ignore_index=True)

plt.figure(figsize=(10,8))
p = sns.barplot(data=df, x='Visibility Category', y='Count', hue='Dataset', palette=cp)
plt.ylabel('Frequency')
plt.legend(loc='upper right', bbox_to_anchor=(1.5, 1))

# Optionally annotate bars with percentages relative to the observations.
show_percentage = False
if show_percentage:
    for p in plt.gca().patches:
        if p.get_height() > 0: # check bar is larger than 0
            height = p.get_height()
            total = obs_counts.sum()
            percentage = height / total * 100
            plt.gca().annotate(f'{percentage:.0f}%', (p.get_x() + p.get_width() / 2., height), ha='center', va='center', xytext=(0, 10), textcoords='offset points', size=9)

# Mark the observed frequency of each category for visual comparison.
plt.axhline(obs_counts[labels[0]], xmin=0.02, xmax=0.32, color='grey', lw=1, ls='--', alpha=0.6)
plt.axhline(obs_counts[labels[1]], xmin=0.35, xmax=0.65, color='grey', lw=1, ls='--', alpha=0.6)
plt.axhline(obs_counts[labels[2]], xmin=0.68, xmax=0.98, color='grey', lw=1, ls='--', alpha=0.6)

if show_percentage:
    plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange_percentage.png', dpi=300, bbox_inches='tight')
    plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange_percentage.pdf', dpi=300, bbox_inches='tight')
else:
    plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange.png', dpi=300, bbox_inches='tight')
    plt.savefig(plotdir + '/visibility_category_counts_lowLvlMeanRange.pdf', dpi=300, bbox_inches='tight')




#%% 10. CATEGORY-COUNT DIFFERENCES
# Compute model-minus-observation differences for every category and level range.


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

# Plot the category-count differences as a grouped bar chart.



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



#%% 11. VISIBILITY CATEGORY HEATMAP
# Show the observed and modeled visibility category at each common timestamp.
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator

# Use only common timestamps between model and observations.
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility bins/categories
bins = CONFIG['visibility']['bins']

# Row 0 contains observations; rows 1..11 contain the low-level configurations.
n_levels = 11
n_time = len(common_time)
cat_grid = np.full((n_levels + 1, n_time), fill_value=-1, dtype=int)

# Convert visibility values to category codes 0, 1, and 2; use -1 for missing.
obs_cat = pd.cut(ds_obs_1h_this.visas10m_minimum.values, bins=bins, labels=False, include_lowest=True)
cat_grid[0, :] = np.where(np.isnan(obs_cat), -1, obs_cat).astype(int)

for i in range(1, n_levels + 1):
    vis_name = f'vis_from_hydro_lowLvlMean_{i}levels'
    model_cat = pd.cut(ds_this[vis_name].values, bins=bins, labels=False, include_lowest=True)
    cat_grid[i, :] = np.where(np.isnan(model_cat), -1, model_cat).astype(int)

# Discrete colormap: missing + the three visibility categories.
cmap = ListedColormap(['#D9D9D9', '#D62728', '#FFB000', "#2C83DB"])
norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)

fig, ax = plt.subplots(figsize=(14, 7), dpi=300)

# pcolormesh needs one extra row edge, so duplicate the final row.
mesh = ax.pcolormesh(
    common_time,
    np.arange(n_levels + 2),
    np.vstack([cat_grid, cat_grid[-1, :]]),
    cmap=cmap,
    norm=norm,
    shading='auto'
 )

# Put y-ticks at row centers.
y_ticks = np.arange(n_levels + 1) + 0.5
y_labels = ['Obs'] + [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Dataset / Number of levels')
ax.set_title('Visibility category by time (Obs and low-level mean configurations)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with category labels.
cbar = fig.colorbar(mesh, ax=ax, ticks=[-1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '<=800m', '800m-3km', '>3km'])
cbar.set_label('Visibility category')

plt.tight_layout()
plt.show()

#%% 12. CATEGORY-DIFFERENCE HEATMAP
# Show model category minus observed category for each low-level configuration.
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator

# Use only common timestamps between model and observations.
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility categories: 0=<=800m, 1=800m-3km, 2=>3km
bins = CONFIG['visibility']['bins']
n_levels = 11
n_time = len(common_time)

# Observation categories are used as the reference for every model row.
obs_cat = pd.cut(
    ds_obs_1h_this.visas10m_minimum.values,
    bins=bins,
    labels=False,
    include_lowest=True
).astype(float)

# Difference grid: rows are 1..11 levels; values are model category minus
# observation category.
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

# Encode missing values as -9 so they receive their own color.
plot_grid = np.where(np.isfinite(diff_grid), diff_grid, -9)

# Colors for differences: missing, -2, -1, 0, +1, and +2.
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

# Put y-ticks at row centers.
y_ticks = np.arange(n_levels) + 0.5
y_labels = [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Number of levels')
ax.set_title('Visibility category difference vs observations (model - obs category)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with explicit category-difference labels.
cbar = fig.colorbar(mesh, ax=ax, ticks=[-9, -2, -1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '-2', '-1', '0', '+1', '+2'])
cbar.set_label('Category difference (model - obs)')

plt.tight_layout()
plt.show()

#%% 13. COMBINED CATEGORY FIGURE
# Plot the category and category-difference heatmaps together for direct comparison.


# Use only common timestamps between model and observations.
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility bins/categories
bins = CONFIG['visibility']['bins']

# Row 0 contains observations; rows 1..11 contain the low-level configurations.
n_levels = 11
n_time = len(common_time)
cat_grid = np.full((n_levels + 1, n_time), fill_value=-1, dtype=int)

# Convert visibility values to category codes 0, 1, and 2; use -1 for missing.
obs_cat = pd.cut(ds_obs_1h_this.visas10m_minimum.values, bins=bins, labels=False, include_lowest=True)
cat_grid[0, :] = np.where(np.isnan(obs_cat), -1, obs_cat).astype(int)

for i in range(1, n_levels + 1):
    vis_name = f'vis_from_hydro_lowLvlMean_{i}levels'
    model_cat = pd.cut(ds_this[vis_name].values, bins=bins, labels=False, include_lowest=True)
    cat_grid[i, :] = np.where(np.isnan(model_cat), -1, model_cat).astype(int)

# Discrete colormap for the three visibility categories.
cmap = ListedColormap([ '#D62728', '#FFB000', "#2C83DB"])
norm = BoundaryNorm([ -0.5, 0.5, 1.5, 2.5], cmap.N)

fig, axs = plt.subplots(nrows=2, figsize=(20, 5*2), dpi=300)
ax=axs[0]
# pcolormesh needs one extra row edge, so duplicate the final row.
mesh = ax.pcolormesh(
    common_time,
    np.arange(n_levels + 2),
    np.vstack([cat_grid, cat_grid[-1, :]]),
    cmap=cmap,
    norm=norm,
    shading='auto'
 )

# Put y-ticks at row centers.
y_ticks = np.arange(n_levels + 1) + 0.5
y_labels = ['Obs'] + [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Dataset / Number of levels')
ax.set_title('Visibility category by time (Obs and low-level mean configurations)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with category labels.
cbar = fig.colorbar(mesh, ax=ax, ticks=[-1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '<=800m', '800m-3km', '>3km'])
cbar.set_label('Visibility category')

# Add the category-difference heatmap below the category heatmap.
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import MaxNLocator

# Use only common timestamps between model and observations.
common_time = np.intersect1d(ds.time.values, ds_obs_1h.time.values)
common_time = pd.to_datetime(common_time)
ds_this = ds.sel(time=common_time)
ds_obs_1h_this = ds_obs_1h.sel(time=common_time)

# Visibility categories: 0=<=800m, 1=800m-3km, 2=>3km
n_levels = 11
n_time = len(common_time)

# Observation categories are used as the reference for every model row.
obs_cat = pd.cut(
    ds_obs_1h_this.visas10m_minimum.values,
    bins=bins,
    labels=False,
    include_lowest=True
).astype(float)

# Difference grid: rows are 1..11 levels; values are model category minus
# observation category.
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

# Encode missing values as -9 so they receive their own color.
plot_grid = np.where(np.isfinite(diff_grid), diff_grid, -9)

# Colors for differences: missing, -2, -1, 0, +1, and +2.
cmap = ListedColormap([
    # '#D9D9D9',  # missing
    '#2166AC',  # -2
    '#67A9CF',  # -1
    '#F7F7F7',  # 0
    '#EF8A62',  # +1
    '#B2182B',  # +2
])
norm = BoundaryNorm([ -8.5, -1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)


ax=axs[1]
mesh = ax.pcolormesh(
    common_time,
    np.arange(n_levels + 1),
    np.vstack([plot_grid, plot_grid[-1, :]]),
    cmap=cmap,
    norm=norm,
    shading='auto'
 )

# Put y-ticks at row centers.
y_ticks = np.arange(n_levels) + 0.5
y_labels = [f'{i} levels' for i in range(1, n_levels + 1)]
ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels)

ax.set_xlabel('Time')
ax.set_ylabel('Number of levels')
ax.set_title('Visibility category difference vs observations (model - obs category)')
ax.xaxis.set_major_locator(MaxNLocator(10))
fig.autofmt_xdate()

# Colorbar with explicit category-difference labels.
cbar = fig.colorbar(mesh, ax=ax, ticks=[-9, -2, -1, 0, 1, 2], pad=0.02)
cbar.ax.set_yticklabels(['missing', '-2', '-1', '0', '+1', '+2'])
cbar.set_label('Category difference (model - obs)')

plt.tight_layout()
plt.savefig(plotdir + '/visibility_category_heatmap_lowLvlMeanRanges.png', dpi=300, bbox_inches='tight')
plt.show()



