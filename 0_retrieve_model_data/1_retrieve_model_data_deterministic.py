#!/usr/bin/env python
# coding: utf-8

############################################################################
#  This scripts retrieves operational forecast data (day 1.5 from 12Z run) #
#  and extracts nearest points (at valid time) along an hourly ship track  #
#                                                                          #
#  The profile files are large, so you might put environment variable      #
#  TMPDIR=$SCRATCH/mars or so.                                             #
#  Also maybe don't run the profile in parallel.                           #
#  Step 0 (run on the ECMWF HPC / with MARS access, not needed to reproduce  #
#  the figures: the resulting point files are on Zenodo).                  #
#  Ship track: ../data/raw/AO2025_ship_position_hourly.csv (Zenodo).       #
############################################################################

from multiprocessing import Process
from pathlib import Path

import earthkit as ek
import earthkit.data as ekd

import pandas as pd
import xarray as xr
import numpy as np

from earthkit.geo.distance import nearest_point_haversine, nearest_point_kdtree, GeoKDTree


CONFIG = {
    "path_ship_track": Path(__file__).resolve().parents[1] / "data" / "raw" / "AO2025_ship_position_hourly.csv",
    "outpath_big": "/ec/res4/scratch/nelc/ifs/ao2025",                 # directory with lots of space
    "outpath_point_daily": "/perm/nelc/ao2025/ifs/oper/daily_day1p5_12z"   # must match 2_concat_model_data_deterministic_daily.py
}


outpath = CONFIG["outpath_big"]                      # directory with lots of space
outpath_perm = CONFIG["outpath_point_daily"]

# import matplotlib.pyplot as plt

# Which time steps to retrieve
# steps = '/'.join(map(str, list(range(24,48,1))))   # day 2
# steps = '/'.join(map(str, list(range(0,24,1))))    # day 1
steps = '/'.join(map(str, list(range(12,36,1))))     # day 1.5

# Which vertical levels to retrieve
# levels = list(range(1,138))
levels = list(range(74,138)) # only retrieve troposphere
levels = '/'.join(map(str, levels))

init_time = '12:00:00'

# Which initialisation dates to retrieve
dates_list = pd.date_range('2025-08-11', '2025-09-14')
dates_list = [str(d.date()) for d in dates_list]

# Test with most recent date which is on disk
# dates = -1

# define area to retrieve, should include the whole track    
area=[90, 0, 78, 360]

# 1D parameters to retrieve (surface)
params_1d = [
    "2t", 
    "sp",   # Surface pressure
    "tclw", # Total column liquid cloud water, LWP
    "tciw", # Total column ice cloud water, IWP
    "tcwv", # Total column water vapour, IWV
    "ssr",  # Surface net short-wave (solar) radiation
    "str",  # Surface net long-wave (thermal) radiation
    "ssrd", # Surface short-wave (solar) radiation downwards
    "strd", # Surface long-wave (thermal) radiation downwards
    "20.3",  # Visibility
]

params_1d_shortname = [
    "2t", 
    "sp",   # Surface pressure
    "tclw", # Total column liquid cloud water, LWP
    "tciw", # Total column ice cloud water, IWP
    "tcwv", # Total column water vapour, IWV
    "ssr",  # Surface net short-wave (solar) radiation
    "str",  # Surface net long-wave (thermal) radiation
    "ssrd", # Surface short-wave (solar) radiation downwards
    "strd", # Surface long-wave (thermal) radiation downwards
    "vis",  # Visibility
]

# 2D parameters to retrieve (profiles)
params_2d = [
    't',  # t temperature
    'q',  # q specific humidity
    'cc',  # cc fraction of cloud cover
    'clwc',  # clwc cloud liquid water content
    'ciwc',  # ciwc cloud ice water content
    'crwc',   # crwc rain water content
    'cswc',   # cswc snow water content
    # 162110, # ttpha Time-integrated temperature tendency due to parametrisations
]

params_2d_shortname_map = {
    't':'t',               # t temperature
    'q':'q',               # q specific humidity
    'cc':'cc',             # cc fraction of cloud cover
    'clwc':'clwc',         # clwc cloud liquid water content
    'ciwc':'ciwc',         # ciwc cloud ice water content
    'crwc':'crwc',         # crwc rain water content
    'cswc':'cswc',         # cswc snow water content
}




ship_track = pd.read_csv(CONFIG["path_ship_track"])
# Add datetime and date column
ship_track['datetime'] = pd.to_datetime(ship_track.time)
ship_track['date'] = ship_track['datetime'].apply(lambda x: str(x.date()))

def retrieve_surface_date(date, save=True):
    ds = ekd.from_source("mars",
            param=params_1d,
            levtype="sfc",
            type='fc',
            area=area, 
            grid='o1280', # specify native grid
            date=date,
            time=init_time,
            step=steps,
            )

    if save:
        outfile = f"{outpath}/oper_fc_1d_12to36_{date}.grib"
        ds.to_target("file", outfile)
        print(f"Retrieved {date} 1d fields, file saved to {outfile}")
    else:
        print(f"Retrieved {date} 1d fields")
    return ds

                               
def retrieve_profile_date(date, save=True):
    ds = ekd.from_source("mars",
        date=date,
        levelist=levels,
        levtype="ml",
        param=params_2d,
        area=area, #N,W,S,E
        grid='o1280',
        step=steps,
        stream='oper',
        time=init_time,
        type='fc',
        )

    if save:
        outfile = f"{outpath}/oper_fc_2d_12to36_{date}.grib"
        ds.to_target("file", outfile)
        print(f"Retrieved {date} 2d fields, file saved to {outfile}")
    else:
        print(f"Retrieved {date} 2d fields")
    return ds

    
def extract_nearest_hourly_shiptrack_surface(ds, date, tree, verbose=False):
    # Extract nearest point for each init time
    if verbose:
        print(date)
        print(ds.ls())
    datasets_hourly = []
    
    for i_time in range(24): # step through hourly position
        # Get index of nearest point
        # day1_datetime = pd.to_datetime(f"{date}T{i_time:02d}:00")
        day1p5_12z_datetime = pd.to_datetime(f"{date}T{i_time:02d}:00") + pd.to_timedelta('12h') + pd.to_timedelta('12h') # init at 12Z and 12 hour lead time at first timestep
        position = ship_track[ship_track.datetime==day1p5_12z_datetime]
        if verbose:
            print(f"Nearest position for {day1p5_12z_datetime}, i_time {i_time}:")
            print(position)
        position = [position.lat.values[0], position.lon.values[0]]
        if verbose:
            print(date, day1p5_12z_datetime, position)
        idx, distance = tree.nearest_point(position)
        for param in params_1d_shortname:
            if verbose:
                print(param)

        # choose nearest neighbour index and timestep
        ds_sel = ds.to_xarray().sel(values=idx).isel(step=i_time)
        ds_sel = ds_sel.squeeze().expand_dims(dim={"step": [ds_sel.step.data]})
        # print(ds_sel)

        datasets_hourly.append(ds_sel)

    # Concatenate all extracted points for this day
    ds_surface = xr.concat(datasets_hourly, dim='step')
    if verbose:
        print("Concatenated points for the day")
        print(ds_surface)
    # Set valid time as dimension
    valid_datetime = ds.sel({"parameter.variable":params_1d_shortname[0]}).get("time.valid_datetime")
    if verbose:
        print("Valid datetime for the surface dataset:")
        print(valid_datetime)
    ds_surface['time'] = ("step", valid_datetime)
    ds_surface = ds_surface.swap_dims({'step': 'time'})

    # Set latitude and longitude as variable along the time axis
    lat = np.ones(ds_surface.time.data.shape[0]) * ds_surface.latitude.data[0]
    lon = np.ones(ds_surface.time.data.shape[0]) * ds_surface.longitude.data[0]
    ds_surface = ds_surface.squeeze(drop=True)
    ds_surface['latitude'] = ("time", lat)
    ds_surface['longitude'] = ("time", lon)
    
    return ds_surface

def extract_nearest_hourly_shiptrack_profile(ds, date, tree, verbose=False):
    # Extract nearest point for each init time
    if verbose:
        print(date)
    datasets_hourly = []

    ds_xr = ds.to_xarray()
    for i_time in range(24): # step through hourly position
        # Get index of nearest point
        # day2_datetime = pd.to_datetime(f"{date}T{i_time:02d}:00") + pd.to_timedelta('1d')
        day1p5_12z_datetime = pd.to_datetime(f"{date}T{i_time:02d}:00") + pd.to_timedelta('12h') + pd.to_timedelta('12h') # init at 12Z and 12 hour lead time at first timestep
        # day1_datetime = pd.to_datetime(f"{date}T{i_time:02d}:00")
        position = ship_track[ship_track.datetime==day1p5_12z_datetime]
        position = [position.lat.values[0], position.lon.values[0]]
        if verbose:
            print(date, day1p5_12z_datetime, position)
        idx, distance = tree.nearest_point(position)
        if verbose:
            for param in params_2d:
                print(param, params_2d_shortname_map[param])

        ds_sel = ds_xr.sel(values=idx).isel(step=i_time)
        ds_sel = ds_sel.squeeze().expand_dims(dim={"step": [ds_sel.step.data]})
        datasets_hourly.append(ds_sel)

    # Concatenate all extracted points for this day
    ds_prof = xr.concat(datasets_hourly, dim='step')

    if verbose:
        print("Datasets concatenated for profile:")
        print(ds_prof)

    # Set valid time as dimension
    valid_datetime = ds.sel({"parameter.variable":params_2d_shortname_map[params_2d[0]], "vertical.level": 137}).get("time.valid_datetime")
    if verbose:
        print("Valid datetime for profile:")
        print(valid_datetime)
    ds_prof['time'] = ("step", valid_datetime)
    ds_prof = ds_prof.swap_dims({'step': 'time'})

    # Set latitude and longitude as variable along the time axis
    lat = np.ones(ds_prof.time.data.shape[0]) * ds_prof.latitude.data[0]
    lon = np.ones(ds_prof.time.data.shape[0]) * ds_prof.longitude.data[0]
    ds_prof = ds_prof.squeeze(drop=True)
    ds_prof['latitude'] = ("time", lat)
    ds_prof['longitude'] = ("time", lon)
    
    return ds_prof

def surface_date(date):
    # Read or retrieve surface data
    retrieve_data = True
    if retrieve_data:
        ds = retrieve_surface_date(date, save=False).to_fieldlist()
    else:
        file = f"{outpath}/oper_fc_1d_12to36_{date}.grib"
        ds = ekd.from_source("file", file).to_fieldlist()
        print(f"Read file {file}")

    # Construct tree to find nearest neighbour
    lat, lon = ds.geography.latlons()
    tree = GeoKDTree(lat, lon)
    print(f"Constructed tree for {date}")

    # Extract nearest neighbour along track
    ds_point = extract_nearest_hourly_shiptrack_surface(ds, date, tree, verbose=True)

    # Save to file
    outfile = f"{outpath_perm}/1d_params_oden_{date}.nc"
    ds_point.earthkit.to_netcdf(outfile)
    print(f"Extracted point and saved to {outfile}")

def profile_date(date):
    # Read or retrieve surface data
    retrieve_data = True
    if retrieve_data:
        ds = retrieve_profile_date(date, save=False).to_fieldlist()
    else:
        file = f"{outpath}/oper_fc_2d_12to36_{date}.grib"  # Saving file never worked
        ds = ekd.from_source("file", file).to_fieldlist()
        print(f"Read file {file}")

    # Construct tree to find nearest neighbour
    lat, lon = ds.geography.latlons()
    tree = GeoKDTree(lat, lon)
    print(f"Constructed tree for {date}")

    # Extract nearest neighbour along track
    ds_point = extract_nearest_hourly_shiptrack_profile(ds, date, tree, verbose=True)

    # Save to file
    outfile = f"{outpath_perm}/2d_params_oden_{date}.nc"
    ds_point.earthkit.to_netcdf(outfile)
    print(f"Extracted point and saved to {outfile}")
    

if True:
    # Retrieve 1d fields (surface)
    run_parallel = False
    for date in dates_list: # use parallel loop
        if run_parallel:
            p = Process(target=surface_date, args=(date,))
            p.start()

            print(f"Started processing 1D {date}...")
        else:
            print(f"Start processing 1D {date}...")
            surface_date(date)

if True:
    # Retrieve 2d fields (profiles)
    run_parallel = False  # might run into problems with disk space or queuing in MARS
    for date in dates_list: # use parallel loop
        if run_parallel:
            p = Process(target=profile_date, args=(date,))
            p.start()
            print(f"Started retrieving 2D {date}...")
        else:
            print(f"Start processing 2D {date}...")
            profile_date(date)


print("Main thread continues...")





