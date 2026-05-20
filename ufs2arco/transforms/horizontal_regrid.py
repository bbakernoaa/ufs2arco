import os
import logging
from typing import Optional

import numpy as np
import dask
import pandas as pd
import xarray as xr

import cf_xarray as cfxr

try:
    import xregrid

    _has_xregrid = True
except ImportError:
    _has_xregrid = False

from ufs2arco.regrid.gaussian_grid import gaussian_latitudes

logger = logging.getLogger("ufs2arco")

def horizontal_regrid(
    xds: xr.Dataset,
    target_grid_path: str,
    regridder_kwargs: dict,
    open_target_kwargs: Optional[dict] = None,
    source_is_on_gaussian_grid: bool = False,
):

    if not _has_xregrid:
        raise ImportError(
            "Cannot import xregrid. Install with 'pip install xregrid',"
            " or use the environment.yaml file to install via conda."
        )

    kw = {} if open_target_kwargs is None else open_target_kwargs
    ds_out = xr.open_dataset(os.path.expandvars(target_grid_path), **kw)

    # required for xregrid
    rename = {"longitude": "lon", "latitude": "lat"}
    for key, val in rename.items():
        if key in xds:
            xds = xds.rename({key: val})

    # for the first time, we have to compute the regridder weights no matter what
    # so, figure out if we have the file or not
    kw = regridder_kwargs.copy()
    filename = kw.get(
        "filename",
        f"{kw['method']}_{len(xds.lat)}x{len(xds.lon)}_{len(ds_out.lat)}x{len(ds_out.lon)}.nc",
    )
    filename = os.path.expandvars(filename)
    kw["filename"] = filename
    if os.path.isfile(filename):
        kw["reuse_weights"] = kw.get("reuse_weights", True)
    else:
        kw["reuse_weights"] = False
        logger.info(f"ufs2arco.transforms.horizontal_regrid: couldn't find xregrid weights filename {filename}, they'll be computed now.")

    # check if bounds are there
    if "lat_b" not in xds and "lon_b" not in xds:
        if not os.path.isfile(filename):
            logger.info(f"ufs2arco.transforms.horizontal_regrid: did not find 'lat_b' or 'lon_b' in source, computing bounds.")
        xds = get_bounds(xds, is_gaussian=source_is_on_gaussian_grid)
        if not os.path.isfile(filename):
            logger.info(f"ufs2arco.transforms.horizontal_regrid: computed bounds are\nLongitude\n{xds.lon_b}\nLatitude\n{xds.lat_b}")

    # xregrid requires bounds on the target grid for conservative regridding
    if "lat_b" not in ds_out and "lon_b" not in ds_out:
        if kw.get("method", "bilinear") == "conservative":
            ds_out = get_bounds(ds_out)

    # check input_array for c_contiguous or not
    xds = maybe_make_dataset_c_contiguous(xds)

    # do the work
    regridder = xregrid.Regridder(
        source_grid_ds=xds,
        target_grid_ds=ds_out,
        **kw,
    )

    # Save weights if they were just computed (not reused)
    if not kw.get("reuse_weights", False) or not os.path.isfile(filename):
        regridder._save_weights()

    # Preserve variable attributes (xregrid doesn't have keep_attrs)
    original_attrs = {name: xds[name].attrs.copy() for name in xds.data_vars}
    ds_out = regridder(xds)
    for name in ds_out.data_vars:
        if name in original_attrs:
            ds_out[name].attrs = original_attrs[name]

    # ds_out has the lat/lon boundaries from input dataset
    # remove these because it doesn't make sense anymore
    ds_out = ds_out.drop_vars(["lat_b", "lon_b"], errors="ignore")

    # xregrid may add vertex dimensions from bounds computation; remove them
    for vdim in ["lat_vertices", "lon_vertices", "bounds"]:
        if vdim in ds_out.dims and vdim not in ds_out.data_vars:
            # Drop any coordinates/variables that use this dimension
            to_drop = [v for v in ds_out.coords if vdim in ds_out[v].dims]
            if to_drop:
                ds_out = ds_out.drop_vars(to_drop, errors="ignore")

    # this one is a weird one, created by the global grid util creator
    if "latitude_longitude" in ds_out:
        if np.isnan(ds_out["latitude_longitude"]):
            ds_out = ds_out.drop_vars("latitude_longitude")
    ds_out = ds_out.rename({"lon": "longitude", "lat": "latitude",})
    return ds_out

def get_bounds(xds, is_gaussian=False):
    """
    Use cf_xarray to get the bounds of a rectilinear grid
    """
    xds = xds.cf.add_bounds(["lat", "lon"])

    for key in ["lat", "lon"]:
        corners = cfxr.bounds_to_vertices(
            bounds=xds[f"{key}_bounds"],
            bounds_dim="bounds",
            order=None,
        )
        xds = xds.assign_coords({f"{key}_b": corners})
        xds = xds.drop_vars(f"{key}_bounds")

    if is_gaussian:
        xds = xds.drop_vars("lat_b")
        _, lat_b = gaussian_latitudes(len(xds.lat)//2)
        lat_b = np.concatenate([lat_b[:,0], [lat_b[-1,-1]]])
        if xds["lat"][0] > 0:
            lat_b = lat_b[::-1]
        xds["lat_b"] = xr.DataArray(
            lat_b,
            dims="lat_vertices",
        )
        xds = xds.set_coords("lat_b")
    return xds


def create_output_dataset(lat, lon, is_gaussian):
    xds = xr.Dataset({
        "lat": lat,
        "lon": lon,
    })
    return get_bounds(xds, is_gaussian)

def maybe_make_dataset_c_contiguous(xds: xr.Dataset) -> xr.Dataset:
    """xregrid expects arrays to be C_CONTIGUOUS, conforming to python data standards.
    However, GCM data is often F_CONTIGUOUS, since most numerical cores are in fortran.
    Deal with that here...

    Args:
        xds (xr.Dataset): with the input data, pre regridding

    Returns:
        xds (xr.Dataset): with original data if it's already C_CONTIGUOUS, or
            with data modified to be C_CONTIGUOUS
    """
    modified = False
    new_vars = {}

    for name, xda in xds.data_vars.items():
        data = xda.data
        if hasattr(data, "flags") and not data.flags["C_CONTIGUOUS"]:
            data = np.ascontiguousarray(data)
            modified = True
            new_vars[name] = xr.DataArray(data, dims=xda.dims, coords=xda.coords, attrs=xda.attrs)
        else:
            new_vars[name] = xda

    if modified:
        return xr.Dataset(new_vars, coords=xds.coords, attrs=xds.attrs)
    else:
        return xds
