#!/usr/bin/env python
# coding: utf-8

# =================================
# Compute data for synoptic evolution figures
# =================================

import xarray as xr
import pandas as pd
from pathlib import Path

import src.wind as wind
import src.utils as utils
import src.read as read
import src.regions as regions
import src.meteorology as meteo

def iter_leaves(obj, key_path=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from iter_leaves(value, key_path + (str(key),))
    else:
        yield key_path, obj

def split_top(df):
    return {"top": wind.split_droughts(df, t1=3, t2=4)["top"]}

def event_slice(da, event_start, event_duration, days_before, days_after):
    """ Return da around event """
    time_slice = pd.date_range(
        pd.to_datetime(event_start) - pd.DateOffset(days=days_before),
        pd.to_datetime(event_start) + pd.DateOffset(days=event_duration + days_after - 1)
    )
    da["time"] = da["time"].dt.floor("D") # needed for pl data which is at 11:00 each day
    return da.sel(time=time_slice)

# def write_sfc_plot_data(event_df, meteo_dict, path, event_id, days_before=2, days_after=2, write_path=None):
#     """Return array of event data to plot"""
#     start = event_df.iloc[event_id].name.strftime("%Y-%m-%d")
#     duration, end = event_df[['WDD', 'end_date']].iloc[event_id]

#     # mean sea level pressure
#     msl = event_slice(meteo_dict["msl"]["msl"], start, duration, days_before, days_after)
#     msl.name = 'msl'
    
#     # 2m temperature anomalies
#     t2m_anom = event_slice(meteo_dict["t2m"]["t2m_anom"], start, duration, days_before, days_after)
#     t2m_anom.name = 't2m_anom'

#     # 100m u and v
#     u100 = event_slice(meteo_dict["u100"]["u100"], start, duration, days_before, days_after)
#     u100.name = 'u100'
#     v100 = event_slice(meteo_dict["v100"]["v100"], start, duration, days_before, days_after)
#     v100.name = 'v100'

#     # total cloud cover
#     tcc = event_slice(meteo_dict["tcc"]["tcc"], start, duration, days_before, days_after)
#     tcc.name = 'tcc'

#     da_list = [msl, t2m_anom, u100, v100, tcc]
#     da_list = [_da.drop_vars(["dayofyear"]) for _da in da_list]
#     ds = xr.merge(da_list, compat="no_conflicts")

#     # path += "/sfc_era/"
#     out_path = write_path.joinpath("wdd_composite_" + f"{event_id:02d}" + "_" + start + ".nc")
#     out_path.parent.mkdir(parents=True, exist_ok=True)
    
#     ds.to_netcdf(out_path)

def write_sfc_plot_data(
    event_df,
    meteo_dict,
    path,
    event_id,
    start_date,
    region_id,
    days_before=2,
    days_after=2,
    write_path=None,
):
    """Write surface meteorological data for one wind-drought event."""

    start = start_date.strftime("%Y-%m-%d")
    duration, end = event_df[["WDD", "end_date"]].iloc[event_id]

    # Mean sea-level pressure
    msl = event_slice(
        meteo_dict["msl"]["msl"],
        start,
        duration,
        days_before,
        days_after,
    )
    msl.name = "msl"

    # 2-m temperature anomalies
    t2m_anom = event_slice(
        meteo_dict["t2m"]["t2m_anom"],
        start,
        duration,
        days_before,
        days_after,
    )
    t2m_anom.name = "t2m_anom"

    # 100-m u and v
    u100 = event_slice(
        meteo_dict["u100"]["u100"],
        start,
        duration,
        days_before,
        days_after,
    )
    u100.name = "u100"

    v100 = event_slice(
        meteo_dict["v100"]["v100"],
        start,
        duration,
        days_before,
        days_after,
    )
    v100.name = "v100"

    # Total cloud cover
    tcc = event_slice(
        meteo_dict["tcc"]["tcc"],
        start,
        duration,
        days_before,
        days_after,
    )
    tcc.name = "tcc"

    da_list = [msl, t2m_anom, u100, v100, tcc]
    da_list = [
        da.drop_vars(["dayofyear"], errors="ignore")
        for da in da_list
    ]

    ds = xr.merge(da_list, compat="no_conflicts")

    write_path = Path(write_path)

    out_path = (
        write_path
        / f"sfc_{region_id}_wdd_{event_id:02d}_{start}.nc"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_path)
    
# def write_pl_plot_data(event_df, meteo_dict, path, event_id, days_before=2, days_after=2, write_path=None):
#     """Return array of event data to plot"""
#     start = event_df.iloc[event_id].name.strftime("%Y-%m-%d")
#     duration, end = event_df[['WDD', 'end_date']].iloc[event_id]

#     # 850 hPa temperature anomalies
#     t850 = event_slice(meteo_dict["t850"]["t_anom"], start, duration, days_before, days_after)
#     t850.name = 't850_anom'
    
#     # 850 hPa u and v 
#     u850 = event_slice(meteo_dict["u850"]["u"], start, duration, days_before, days_after)
#     u850.name = 'u850'
#     v850 = event_slice(meteo_dict["v850"]["v"], start, duration, days_before, days_after)
#     v850.name = 'v850'

#     # 500 hPa geopotential height
#     z500 = event_slice(meteo_dict["z500"]["z"], start, duration, days_before, days_after)
#     z500.name = 'z500'
#     z500_anom = event_slice(meteo_dict["z500"]["z_anom"], start, duration, days_before, days_after)
#     z500_anom.name = 'z500_anom'

#     # 300 hPa u
#     u300 = event_slice(meteo_dict["u300"]["u"], start, duration, days_before, days_after)
#     u300.name = 'u300'

#     da_list = [t850, u850, v850, z500, z500_anom, u300]
#     da_list = [_da.drop_vars(["dayofyear", "level"]) for _da in da_list]
#     ds = xr.merge(da_list, compat="no_conflicts")

#     # path += "/pl_era/"
#     out_path = write_path.joinpath("wdd_composite_" + f"{event_id:02d}" + "_" + start + ".nc")
#     out_path.parent.mkdir(parents=True, exist_ok=True)
    
#     ds.to_netcdf(out_path)

def write_pl_plot_data(
    event_df,
    meteo_dict,
    path,
    event_id,
    start_date,
    region_id,
    days_before=2,
    days_after=2,
    write_path=None,
):
    """Write pressure-level meteorological data for one wind-drought event."""

    start = start_date.strftime("%Y-%m-%d")
    duration, end = event_df[["WDD", "end_date"]].iloc[event_id]

    # 850-hPa temperature anomalies
    t850 = event_slice(
        meteo_dict["t850"]["t_anom"],
        start,
        duration,
        days_before,
        days_after,
    )
    t850.name = "t850_anom"

    # 850-hPa u and v
    u850 = event_slice(
        meteo_dict["u850"]["u"],
        start,
        duration,
        days_before,
        days_after,
    )
    u850.name = "u850"

    v850 = event_slice(
        meteo_dict["v850"]["v"],
        start,
        duration,
        days_before,
        days_after,
    )
    v850.name = "v850"

    # 500-hPa geopotential height
    z500 = event_slice(
        meteo_dict["z500"]["z"],
        start,
        duration,
        days_before,
        days_after,
    )
    z500.name = "z500"

    z500_anom = event_slice(
        meteo_dict["z500"]["z_anom"],
        start,
        duration,
        days_before,
        days_after,
    )
    z500_anom.name = "z500_anom"

    # 300-hPa zonal wind
    u300 = event_slice(
        meteo_dict["u300"]["u"],
        start,
        duration,
        days_before,
        days_after,
    )
    u300.name = "u300"

    da_list = [t850, u850, v850, z500, z500_anom, u300]

    da_list = [
        da.drop_vars(
            ["dayofyear", "level"],
            errors="ignore",
        )
        for da in da_list
    ]

    ds = xr.merge(da_list, compat="no_conflicts")

    write_path = Path(write_path)

    out_path = (
        write_path
        / f"pl_{region_id}_wdd_{event_id:02d}_{start}.nc"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out_path)

OUTPUT_ROOT = Path("/g/data/ng72/dr6273/work/projects/wind_drought/plotting/wind_drought_composites")

if __name__ == "__main__":

    # =================== Wind data ===================
    # Load WDD data - ERA5, capacity factor, SC30 weighted results
    wdd_dict = {}
    for dataset in ["ERA5"]:
        wdd_dict[dataset] = {}
    
        for variable in ["capacity_factor"]:
            wdd_dict[dataset][variable] = {}
    
            for region in ["NEM", "SE", "SWIS", "NWIS"]:
                
                if region in ["NEM", "SE"]:
                    for scenario in ["SC30"]:
                        wdd_dict[dataset][variable][region+"-"+scenario] = {}
    
                        for averaging in ["weighted"]:
                            da = read.load_wind(dataset, variable, region, scenario, averaging)[variable]
                            pctl = utils.sel_month(da, [5, 6, 7]).quantile(0.1, "time")
                            wdd = wind.calc_wdd_timeseries(da, pctl)
                            
                            wdd_dict[dataset][variable][region+"-"+scenario][averaging] = wdd
    
                else:
                    da = read.load_wind(dataset, variable, region)[variable]
                    pctl = utils.sel_month(da, [5, 6, 7]).quantile(0.1, "time")
                    wdd = wind.calc_wdd_timeseries(da, pctl)
                    
                    wdd_dict[dataset][variable][region] = wdd

    # Compute drought events
    events_dict = utils.map_leaves(
        wdd_dict,
        lambda value: wind.get_droughts(value)
    )
    
    # subset of longest droughts
    # events_dict = utils.map_leaves(events_dict, split_top)
    events_dict = utils.map_leaves(
        events_dict,
        lambda value: wind.split_droughts(value, t1=3, t2=4)
    )

    # =================== Meteorological data ===================
    # ERA5
    era_diagnostics_path = "/g/data/ng72/dr6273/work/projects/wind_drought/data/ERA5/"
    era_filename = "_dayofyear_anoms_1952-2025.zarr"

    variables = [
        "t850", "u300", "z500", "v850", "u850", "msl", "t2m", "v100", "u100", "tcc"
    ]
    
    era5_data = {}
    for var in variables:
        ds = xr.open_zarr(
            era_diagnostics_path + var + era_filename,
            consolidated=False
        )
        if var == "z500":
            # Convert to geopotential height
            g0 = 9.80665 # m / s^2
            ds = ds / g0
        era5_data[var] = ds

    # =================== Write data ===================
    # Loop through dictionary and write composite data for each event
    for key_path, leaf in iter_leaves(events_dict):

        # Example:
        # key_path = ("capacity_factor", "NEM-SC30", "weighted")
        region_id = "_".join(str(value) for value in key_path)
    
        df = (
            leaf.rename_axis("start_date")
            .reset_index()
            .sort_values(
                ["WDD", "start_date"],
                ascending=[False, True],
            )
            .set_index("start_date")
        )
    
        leaf_output_dir = OUTPUT_ROOT.joinpath(*key_path)
        leaf_output_dir.mkdir(parents=True, exist_ok=True)
    
        for event_id, start_date in enumerate(df.index):
    
            write_sfc_plot_data(
                df,
                era5_data,
                str(leaf_output_dir),
                event_id,
                start_date,
                region_id=region_id,
                write_path=OUTPUT_ROOT / "sfc_era",
            )
    
            write_pl_plot_data(
                df,
                era5_data,
                str(leaf_output_dir),
                event_id,
                start_date,
                region_id=region_id,
                write_path=OUTPUT_ROOT / "pl_era",
            )

        
    # for key_path, leaf in iter_leaves(events_dict):    
    #     df = (
    #         leaf.rename_axis("start_date")
    #         .reset_index()
    #         .sort_values(
    #             ["WDD", "start_date"],
    #             ascending=[False, True],
    #         )
    #         .set_index("start_date")
    #     )
    
    #     leaf_output_dir = OUTPUT_ROOT.joinpath(*key_path)
    #     leaf_output_dir.mkdir(parents=True, exist_ok=True) # Create directories if needed

    #     for event_id, start_date in enumerate(df.index):
    #         # if start_date.year < 2025:
    #             write_sfc_plot_data(df, era5_data, str(leaf_output_dir), event_id, write_path=OUTPUT_ROOT/"sfc_era")
    #             write_pl_plot_data(df, era5_data, str(leaf_output_dir), event_id, write_path=OUTPUT_ROOT/"pl_era")