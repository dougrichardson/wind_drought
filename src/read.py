# Functions to read and process data
from pathlib import Path
import glob
import re
import os
from zarr.codecs import BloscCodec
import xarray as xr

os.chdir("/g/data/w42/dr6273/work/wind_drought/")
import src.utils as utils
import src.wind as wind

def era_get_files(path, var, start_year=1979, end_year=2025):
    """Return files for years from start_year to end_year, inclusive."""
    files = (
        Path(path) / var
    ).glob("*/*.nc")
    
    return sorted(
        f for f in files
        if f.parent.name.isdigit()
        and start_year <= int(f.parent.name) <= end_year
    )

def era_1deg_get_files(path, var, start_year=1979, end_year=2025):
    """Return regridded ERA5 files for years from start_year to end_year, inclusive."""

    root = Path(path) / var
    print(root)

    files = []

    for file in root.glob("*.nc"):
        years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", file.name)

        if not years:
            continue

        year = int(years[-1])

        if start_year <= year <= end_year:
            files.append(file)

    return sorted(files)

def barra_get_files(path, var, start=197901, end=202512):
    """ Return files between start and end month """
    files = sorted(Path(path).glob(
        var + "/latest/*.nc"
    ))
    
    files = [
        f for f in files
        if start <= int(f.stem[-13:-7]) <= end
    ]
    
    return files

def open_files(files, preprocess):
    """
    Load and preprocess hourly data for a given year
    """
    # Open all hours in the year 
    ds = xr.open_mfdataset(
        files,
        preprocess=preprocess,
        chunks='auto',
        parallel=True
    )
    return ds

def specify_encoding(ds):
    codec = BloscCodec(cname="zstd", clevel=6, shuffle="bitshuffle")

    encoding = {}
    for name, da in ds.data_vars.items():
        chunks = tuple(da.chunksizes[dim][0] for dim in da.dims)
        encoding[name] = {
            "chunks": chunks,
            "compressors": codec,
            "dtype": "float32",
        }

    return encoding

def write_zarr(ds, path, filename, encoding, mode='w', append_dim=None):
    """ Write to zarr """
    ds.to_zarr(
        path + filename,
        mode=mode,
        append_dim=append_dim,
        encoding=encoding,
        zarr_format=3,
        consolidated=False
    )

def load_wind(dataset, variable, region, scenario=None, averaging="equal", period="1979-2025"):
    """ Return da of wind speed data for given criteria """
    
    wind_path = "/g/data/ng72/dr6273/work/projects/wind_drought/data/"+dataset+"/power_grid/"
    directory_path = Path(wind_path)

    # Filter by variable
    matching_files = [f.name for f in directory_path.iterdir() if f.is_file() and variable in f.name]

    # Filter by region
    matching_files = [f for f in matching_files if region in f]

    # Filter by scenario
    if scenario is not None:
        matching_files = [f for f in matching_files if scenario in f]

    # Filter by averaging method
    matching_files = [f for f in matching_files if averaging in f]

    # Filter by period
    matching_files = [f for f in matching_files if period in f]
    # print(matching_files)
    
    # Check that only one option remains
    if len(matching_files) > 1:
        raise ValueError("Need to filter more files")
    
    return xr.open_dataset(wind_path + matching_files[0])

def get_wdd(
    datasets=["ERA5"],
    variables=["capacity_factor"],
    regions=["NEM", "SE", "SWIS", "NWIS"],
    scenarios=["SC30"],
    averagings=["weighted"],
    data_period="1979-2025",
    clim_period="1979-2025",
    clim_months=[5, 6, 7],
    drought_quantile=0.1
):
    """Return dictionary of WDD data with user-defined climatological period"""
    # Get WDD for ERA5 early period
    wdd_dict = {}
    for dataset in datasets:
        wdd_dict[dataset] = {}
        
        for variable in variables:
            wdd_dict[dataset][variable] = {}
    
            for region in regions:
                
                if region in ["NEM", "SE"]:
                    for scenario in scenarios:
                        wdd_dict[dataset][variable][region+"-"+scenario] = {}
    
                        for averaging in averagings:
                            da = load_wind(dataset, variable, region, scenario, averaging, period=data_period)[variable]
    
                            # We want the percentile computed from the climatology period
                            da_clim = load_wind(dataset, variable, region, scenario, averaging, period=clim_period)[variable]
                            pctl = utils.sel_month(da_clim, clim_months).quantile(drought_quantile, "time")
                            
                            wdd = wind.calc_wdd_timeseries(da, pctl)
                            
                            wdd_dict[dataset][variable][region+"-"+scenario][averaging] = wdd
    
                else:
                    da = load_wind(dataset, variable, region, period=data_period)[variable]
    
                    # We want the percentile computed from the climatology period
                    da_clim = load_wind(dataset, variable, region, period=clim_period)[variable]
                    pctl = utils.sel_month(da_clim, clim_months).quantile(drought_quantile, "time")
    
                    wdd = wind.calc_wdd_timeseries(da, pctl)
                    
                    wdd_dict[dataset][variable][region] = wdd

    return wdd_dict