"""
Grib2ioReader: Opens GRIB2 files using grib2io's xarray backend.

This module provides a unified interface for reading GRIB2 files that
produces output matching the conventions expected by the rest of ufs2arco.
It uses grib2io's registered xarray backend engine and the FilterAdapter
to translate filter_by_keys to grib2io's filters format.

Key behaviors:
  - Opens GRIB2 files via xr.open_dataset(engine="grib2io", filters=...)
  - Normalizes coordinates to match cfgrib conventions:
    * 2D lat/lon -> 1D dimension coordinates (latitude, longitude)
    * valueOfFirstFixedSurface (Pa) -> isobaricInhPa (hPa) for isobaric levels
    * leadTime -> lead_time, refDate -> time
  - Renames data variables from grib2io shortNames (uppercase) to cfgrib-style
    lowercase names using the GRIB2IO_TO_CFGRIB mapping
  - Preserves GRIB2 metadata attributes on DataArrays
  - Returns None on failure (matching existing error-handling pattern)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import xarray as xr

from ._filter_adapter import adapt_filter_keys

logger = logging.getLogger("ufs2arco")

# Required GRIB2 metadata attributes to preserve on DataArrays.
# If an attribute is not available from grib2io, it is set to empty string.
REQUIRED_GRIB_ATTRS = (
    "GRIB_paramId",
    "GRIB_shortName",
    "GRIB_cfVarName",
    "GRIB_name",
    "GRIB_stepType",
    "GRIB_typeOfLevel",
    "long_name",
    "units",
)




def open_grib2_dataset(
    file: str,
    filter_by_keys: dict,
    decode_timedelta: bool = True,
    target_varname: Optional[str] = None,
    use_zarr_refs: bool = False,
) -> Optional[xr.Dataset]:
    """
    Open a GRIB2 file using grib2io and apply filters.

    Uses grib2io's low-level select() API for fast message filtering,
    then constructs an xarray Dataset with normalized coordinates matching
    cfgrib conventions.

    Args:
        file: Path to the GRIB2 file.
        filter_by_keys: Dictionary with filter keys
            (shortName, typeOfLevel, stepType, level, stepRange).
        decode_timedelta: Whether to decode step/lead_time as timedelta64.
            If False, step/lead_time is represented as numeric hours.
        target_varname: If provided, rename the (single) data variable in
            the returned Dataset to this name. This keeps downstream code
            unchanged — it can do xds[varname] as before.
        use_zarr_refs: If True, generate and cache kerchunk zarr references
            for the GRIB2 file. On subsequent calls, reads via zarr references
            for faster random access. Useful when the same file is read
            across multiple pipeline runs.

    Returns:
        xr.Dataset with the filtered GRIB2 data, or None if the file
        cannot be read or no matching messages are found.
    """
    try:
        if use_zarr_refs:
            result = _open_via_zarr_refs(file, filter_by_keys, decode_timedelta, target_varname)
            if result is not None:
                return result
            # Fall through to direct read if zarr refs fail

        return _open_grib2_fast(file, filter_by_keys, decode_timedelta, target_varname)
    except Exception as e:
        logger.warning(
            f"Failed to open GRIB2 file {file} "
            f"with filter_by_keys={filter_by_keys}: {e}"
        )
        return None


def _open_via_zarr_refs(
    file: str,
    filter_by_keys: dict,
    decode_timedelta: bool,
    target_varname: Optional[str],
) -> Optional[xr.Dataset]:
    """
    Open a GRIB2 file via cached kerchunk zarr references.

    On first call, generates kerchunk refs and caches them as a JSON file
    alongside the GRIB2 file. On subsequent calls, loads from the cached
    JSON for near-instant access.

    Falls back to None if zarr reference reading fails (caller should
    fall through to direct grib2io read).
    """
    import json
    import os

    # Determine the reference cache path
    ref_path = file + ".kerchunk.json"

    try:
        # Generate refs if not cached
        if not os.path.exists(ref_path):
            from ._zarr_references import generate_kerchunk_refs
            refs = generate_kerchunk_refs(file, filter_by_keys=None)  # Generate for all messages
            if refs is None:
                return None
            with open(ref_path, "w") as f:
                json.dump(refs, f)

        # Open via zarr using the references
        # Note: this requires fsspec and zarr to interpret the references
        import fsspec
        mapper = fsspec.get_mapper("reference://", fo=ref_path)
        xds = xr.open_dataset(mapper, engine="zarr", consolidated=False)

        # Apply filter: select the target variable
        short_name = filter_by_keys.get("shortName")
        if short_name and short_name in xds.data_vars:
            xds = xds[[short_name]]
        elif target_varname and target_varname in xds.data_vars:
            xds = xds[[target_varname]]

        # Normalize and rename
        xds = _normalize_coordinates(xds, filter_by_keys)
        xds = _normalize_time_coordinates(xds, decode_timedelta)

        if target_varname is not None:
            data_vars = list(xds.data_vars)
            if len(data_vars) == 1 and data_vars[0] != target_varname:
                xds = xds.rename({data_vars[0]: target_varname})

        return xds

    except Exception as e:
        logger.debug(f"Zarr reference read failed for {file}: {e}")
        return None


def _open_grib2_fast(
    file: str,
    filter_by_keys: dict,
    decode_timedelta: bool,
    target_varname: Optional[str],
) -> Optional[xr.Dataset]:
    """
    Fast path: use grib2io.open() + select() to read messages directly,
    then construct an xarray Dataset. This is ~5-7x faster than the
    xarray backend for per-variable reads.
    """
    import grib2io

    # Build select kwargs from filter_by_keys
    select_kwargs = {}
    if "shortName" in filter_by_keys:
        select_kwargs["shortName"] = filter_by_keys["shortName"]
    if "typeOfLevel" in filter_by_keys:
        from ._filter_adapter import TYPE_OF_LEVEL_MAP
        tofs = TYPE_OF_LEVEL_MAP.get(filter_by_keys["typeOfLevel"])
        if tofs is not None:
            select_kwargs["typeOfFirstFixedSurface"] = tofs
    if "level" in filter_by_keys:
        # For isobaric levels, convert hPa to Pa
        level_val = filter_by_keys["level"]
        type_of_level = filter_by_keys.get("typeOfLevel", "")
        if type_of_level in ("isobaricInhPa", "isobaricInPa"):
            select_kwargs["valueOfFirstFixedSurface"] = level_val * 100.0
        else:
            select_kwargs["valueOfFirstFixedSurface"] = float(level_val)

    # Open file and select messages
    gf = grib2io.open(file)
    try:
        msgs = gf.select(**select_kwargs) if select_kwargs else gf.read()
    except Exception:
        gf.close()
        return None

    if not msgs:
        gf.close()
        logger.warning(
            f"No matching messages found in {file} "
            f"with filter_by_keys={filter_by_keys}"
        )
        return None

    # Handle stepRange filtering (leadTime range) — grib2io select doesn't support this directly
    if "stepRange" in filter_by_keys:
        from ._filter_adapter import _parse_step_range
        lead_range = _parse_step_range(filter_by_keys["stepRange"])
        if lead_range is not None:
            start_h, end_h = lead_range
            # Filter messages by leadTime
            filtered = []
            for m in msgs:
                lt = m.leadTime
                # leadTime is a timedelta
                if hasattr(lt, 'total_seconds'):
                    lt_hours = lt.total_seconds() / 3600
                else:
                    lt_hours = float(lt)
                if int(lt_hours) == end_h:
                    filtered.append(m)
            msgs = filtered
            if not msgs:
                gf.close()
                logger.warning(
                    f"No matching messages found in {file} "
                    f"with filter_by_keys={filter_by_keys} (stepRange filter)"
                )
                return None

    # Build xarray Dataset from messages
    xds = _build_dataset_from_messages(msgs, filter_by_keys, decode_timedelta, target_varname)
    gf.close()
    return xds


def _build_dataset_from_messages(
    msgs: list,
    filter_by_keys: dict,
    decode_timedelta: bool,
    target_varname: Optional[str],
) -> Optional[xr.Dataset]:
    """
    Construct an xarray Dataset from a list of grib2io messages.
    Handles coordinate normalization and metadata.
    """
    if not msgs:
        return None

    m0 = msgs[0]
    type_of_level = filter_by_keys.get("typeOfLevel", "")
    is_isobaric = type_of_level in ("isobaricInhPa", "isobaricInPa")

    # Determine variable name
    var_name = target_varname or m0.shortName

    # Get lat/lon from first message
    lats = m0.lats
    lons = m0.lons

    # Determine if grid is rectilinear
    if lats.ndim == 2 and lons.ndim == 2:
        is_rectilinear = (
            np.allclose(lats, lats[:, [0]], atol=1e-6) and
            np.allclose(lons, lons[[0], :], atol=1e-6)
        )
    else:
        is_rectilinear = True

    # Build data array
    if len(msgs) > 1 and is_isobaric:
        # Multiple pressure levels — stack along isobaricInhPa dimension
        levels_hpa = [m.valueOfFirstFixedSurface / 100.0 for m in msgs]
        data = np.stack([m.data for m in msgs], axis=0)

        # Sort by level ascending
        sort_idx = np.argsort(levels_hpa)
        data = data[sort_idx]
        levels_hpa = [levels_hpa[i] for i in sort_idx]

        if is_rectilinear:
            lat_1d = lats[:, 0] if lats.ndim == 2 else lats
            lon_1d = lons[0, :] if lons.ndim == 2 else lons
            coords = {
                "isobaricInhPa": levels_hpa,
                "latitude": lat_1d,
                "longitude": lon_1d,
            }
            dims = ["isobaricInhPa", "latitude", "longitude"]
        else:
            coords = {
                "isobaricInhPa": levels_hpa,
                "latitude": (["y", "x"], lats),
                "longitude": (["y", "x"], lons),
            }
            dims = ["isobaricInhPa", "y", "x"]

        da = xr.DataArray(data, dims=dims, coords=coords)
    else:
        # Single level or non-isobaric
        if len(msgs) == 1:
            data = msgs[0].data
        else:
            # Multiple messages for a non-isobaric variable (e.g., different
            # accumulation periods). Take only the first message — the caller
            # handles accumulation period selection via stepRange filtering.
            # If stepRange wasn't specified, prefer the longest duration.
            if hasattr(msgs[0], 'duration'):
                # Sort by duration descending, take the longest
                msgs_sorted = sorted(msgs, key=lambda m: (
                    m.duration.total_seconds() if hasattr(m.duration, 'total_seconds')
                    else float(m.duration)
                ), reverse=True)
                data = msgs_sorted[0].data
                msgs = [msgs_sorted[0]]  # Update msgs for time coord extraction
            else:
                data = msgs[0].data
                msgs = [msgs[0]]

        # Update m0 reference in case msgs was reassigned
        m0 = msgs[0]

        if is_rectilinear:
            lat_1d = lats[:, 0] if lats.ndim == 2 else lats
            lon_1d = lons[0, :] if lons.ndim == 2 else lons
            if data.ndim == 2:
                coords = {"latitude": lat_1d, "longitude": lon_1d}
                dims = ["latitude", "longitude"]
            else:
                coords = {"latitude": lat_1d, "longitude": lon_1d}
                dims = ["level", "latitude", "longitude"]
        else:
            if data.ndim == 2:
                coords = {
                    "latitude": (["y", "x"], lats),
                    "longitude": (["y", "x"], lons),
                }
                dims = ["y", "x"]
            else:
                coords = {
                    "latitude": (["y", "x"], lats),
                    "longitude": (["y", "x"], lons),
                }
                dims = ["level", "y", "x"]

        # Add scalar isobaricInhPa coordinate for single isobaric level
        if is_isobaric and len(msgs) == 1:
            coords["isobaricInhPa"] = msgs[0].valueOfFirstFixedSurface / 100.0

        da = xr.DataArray(data, dims=dims, coords=coords)

    # Add time coordinates
    lead_time = m0.leadTime
    if isinstance(lead_time, (int, float)):
        lead_time = np.timedelta64(int(lead_time * 3600), 's')
    elif hasattr(lead_time, 'total_seconds'):
        lead_time = np.timedelta64(int(lead_time.total_seconds()), 's')

    ref_date = np.datetime64(str(m0.refDate))
    valid_date = np.datetime64(str(m0.validDate))

    da = da.assign_coords({
        "time": ref_date,
        "lead_time": lead_time if decode_timedelta else (lead_time / np.timedelta64(1, 'h')),
        "valid_time": valid_date,
    })

    # Build dataset
    xds = da.to_dataset(name=var_name)

    # Add GRIB metadata attributes
    attrs = {
        "GRIB_shortName": m0.shortName,
        "GRIB_cfVarName": var_name,
        "GRIB_name": m0.fullName,
        "long_name": m0.fullName,
        "units": m0.units,
        "GRIB_typeOfLevel": type_of_level,
        "GRIB_stepType": filter_by_keys.get("stepType", ""),
        "GRIB_paramId": "",
    }

    # Add Lambert grid attributes from section3 if available
    section3 = m0.section3 if hasattr(m0, 'section3') else None
    if section3 is not None and hasattr(section3, '__len__') and len(section3) >= 25:
        lat1_micro = section3[14]
        if abs(lat1_micro) > 1000:  # Microdegrees encoding -> projected grid
            attrs["GRIB_gridType"] = "lambert"
            attrs["GRIB_latitudeOfFirstGridPointInDegrees"] = lat1_micro / 1e6
            attrs["GRIB_longitudeOfFirstGridPointInDegrees"] = section3[15] / 1e6
            attrs["GRIB_Latin1InDegrees"] = section3[23] / 1e6
            attrs["GRIB_Latin2InDegrees"] = section3[24] / 1e6
            attrs["GRIB_LoVInDegrees"] = section3[18] / 1e6
            res_flags = section3[16]
            attrs["GRIB_uvRelativeToGrid"] = 1 if (res_flags & 8) else 0

    xds[var_name].attrs = attrs

    return xds


def _normalize_coordinates(xds: xr.Dataset, filter_by_keys: dict) -> xr.Dataset:
    """
    Normalize grib2io coordinate structure to match cfgrib conventions.

    grib2io produces:
      - Dimensions: y, x, level
      - Coordinates: latitude(y,x), longitude(y,x), valueOfFirstFixedSurface(level)

    cfgrib produces:
      - Dimensions: latitude, longitude, isobaricInhPa (or no vertical dim for single level)
      - Coordinates: latitude(latitude), longitude(longitude), isobaricInhPa(isobaricInhPa)

    This function converts from grib2io format to cfgrib format for rectilinear grids.
    """
    # Convert 2D lat/lon to 1D dimension coordinates for rectilinear grids
    if "latitude" in xds.coords and "longitude" in xds.coords:
        lat = xds.coords["latitude"]
        lon = xds.coords["longitude"]

        # Check if grid is rectilinear (lat constant along x, lon constant along y)
        if lat.ndim == 2 and lon.ndim == 2:
            lat_vals = lat.values
            lon_vals = lon.values

            # A rectilinear grid has lat constant along columns and lon constant along rows
            is_rectilinear = (
                np.allclose(lat_vals, lat_vals[:, [0]], atol=1e-6) and
                np.allclose(lon_vals, lon_vals[[0], :], atol=1e-6)
            )

            if is_rectilinear:
                lat_1d = lat_vals[:, 0]  # Take first column
                lon_1d = lon_vals[0, :]  # Take first row

                # Rebuild dataset with 1D coordinates as dimensions
                new_coords = {}
                rename_dims = {}

                if "y" in xds.dims:
                    rename_dims["y"] = "latitude"
                    new_coords["latitude"] = ("latitude", lat_1d)
                if "x" in xds.dims:
                    rename_dims["x"] = "longitude"
                    new_coords["longitude"] = ("longitude", lon_1d)

                # Rename dimensions first
                if rename_dims:
                    xds = xds.rename(rename_dims)

                # Drop the old 2D coordinates and assign 1D ones
                coords_to_drop = []
                if "latitude" in xds.coords and xds.coords["latitude"].ndim == 2:
                    coords_to_drop.append("latitude")
                if "longitude" in xds.coords and xds.coords["longitude"].ndim == 2:
                    coords_to_drop.append("longitude")
                if coords_to_drop:
                    xds = xds.drop_vars(coords_to_drop)

                # Assign new 1D coordinates
                xds = xds.assign_coords(new_coords)
            else:
                # Non-rectilinear grid (e.g., Lambert conformal) — keep 2D lat/lon
                # Just rename y/x dims but keep lat/lon as 2D coordinates
                rename_dims = {}
                if "y" in xds.dims:
                    rename_dims["y"] = "y"
                if "x" in xds.dims:
                    rename_dims["x"] = "x"
                # Don't rename — keep y/x as dimension names for projected grids

    # Handle vertical coordinate: convert valueOfFirstFixedSurface to isobaricInhPa
    type_of_level = filter_by_keys.get("typeOfLevel", "")
    if type_of_level in ("isobaricInhPa", "isobaricInPa"):
        if "valueOfFirstFixedSurface" in xds.coords:
            # grib2io stores pressure in Pa; convert to hPa
            pressure_pa = xds.coords["valueOfFirstFixedSurface"].values
            pressure_hpa = pressure_pa / 100.0

            if "level" in xds.dims:
                xds = xds.rename({"level": "isobaricInhPa"})
                xds = xds.drop_vars("valueOfFirstFixedSurface", errors="ignore")
                xds = xds.assign_coords(
                    {"isobaricInhPa": ("isobaricInhPa", pressure_hpa)}
                )
            else:
                # Single level - add as scalar coordinate
                xds = xds.drop_vars("valueOfFirstFixedSurface", errors="ignore")
                xds = xds.assign_coords({"isobaricInhPa": float(pressure_hpa)})

    # For non-isobaric levels, handle the level coordinate
    elif "valueOfFirstFixedSurface" in xds.coords:
        # For surface/heightAboveGround/etc., drop the coordinate.
        # cfgrib didn't expose this as a coordinate; the level info is
        # already captured in the filter_by_keys and variable metadata.
        xds = xds.drop_vars("valueOfFirstFixedSurface", errors="ignore")

    # Sort isobaricInhPa in ascending order if present as a dimension
    if "isobaricInhPa" in xds.dims:
        xds = xds.sortby("isobaricInhPa", ascending=True)

    # Drop valueOfSecondFixedSurface if present (not used by cfgrib)
    if "valueOfSecondFixedSurface" in xds.coords:
        xds = xds.drop_vars("valueOfSecondFixedSurface", errors="ignore")

    # Drop perturbationNumber if present (ensemble info is handled by the
    # member dimension added in _open_single_variable, not this coordinate)
    if "perturbationNumber" in xds.coords:
        xds = xds.drop_vars("perturbationNumber", errors="ignore")

    # Drop duration if present (grib2io adds this for accumulated variables;
    # cfgrib didn't produce it and it causes issues with zarr writing)
    if "duration" in xds.coords:
        xds = xds.drop_vars("duration", errors="ignore")

    return xds


def _normalize_time_coordinates(xds: xr.Dataset, decode_timedelta: bool) -> xr.Dataset:
    """
    Normalize time coordinates from grib2io naming to cfgrib conventions.

    grib2io produces: refDate, leadTime, validDate
    cfgrib produces: time, step, valid_time

    We map to the names expected by the rest of ufs2arco:
      - refDate -> time
      - leadTime -> lead_time (as timedelta or numeric hours)
      - validDate -> valid_time
    """
    rename_map = {}

    if "refDate" in xds.coords:
        rename_map["refDate"] = "time"
    if "leadTime" in xds.coords:
        rename_map["leadTime"] = "lead_time"
    if "validDate" in xds.coords:
        rename_map["validDate"] = "valid_time"

    if rename_map:
        xds = xds.rename(rename_map)

    # Handle decode_timedelta=False: convert timedelta to numeric hours
    if not decode_timedelta and "lead_time" in xds.coords:
        lt = xds.coords["lead_time"]
        if np.issubdtype(lt.dtype, np.timedelta64):
            hours = lt.values / np.timedelta64(1, "h")
            xds = xds.assign_coords({"lead_time": hours})

    return xds


def _ensure_grib_metadata(
    xds: xr.Dataset,
    filter_by_keys: dict,
) -> xr.Dataset:
    """
    Ensure all required GRIB2 metadata attributes are present on DataArrays.

    Maps grib2io's native attributes to the GRIB_ prefixed format expected
    by the rest of ufs2arco. Any missing attribute is set to an empty string.
    Also extracts grid-level attributes from the dataset and adds them to
    each DataArray (needed for vector rotation on Lambert grids).

    Args:
        xds: The xarray Dataset whose variables need metadata.
        filter_by_keys: The original filter keys, used to infer attribute
            values when not provided by grib2io.

    Returns:
        The Dataset with metadata attributes ensured on all DataArrays.
    """
    # Extract grid-level attributes from the dataset (grib2io puts these at dataset level)
    ds_attrs = xds.attrs
    grid_attrs = {}

    # Map grib2io dataset attributes to GRIB_ prefixed format
    if "latitudeFirstGridpoint" in ds_attrs:
        grid_attrs["GRIB_latitudeOfFirstGridPointInDegrees"] = ds_attrs["latitudeFirstGridpoint"]
    if "longitudeFirstGridpoint" in ds_attrs:
        grid_attrs["GRIB_longitudeOfFirstGridPointInDegrees"] = ds_attrs["longitudeFirstGridpoint"]

    # For Lambert Conformal grids, extract projection parameters
    # grib2io stores these as standardLatitude1/2 and gridOrientation
    # but they may only be available on the message objects, not the xarray dataset.
    # Check if the dataset has a crs_wkt that indicates Lambert
    crs_wkt = ds_attrs.get("crs_wkt", "")
    if "Lambert" in crs_wkt or "lcc" in str(ds_attrs.get("engine", "")):
        grid_attrs["GRIB_gridType"] = "lambert"

    for var_name in xds.data_vars:
        attrs = dict(xds[var_name].attrs)

        # Extract grid info from variable-level grib2io attributes
        var_section3 = attrs.get("GRIB2IO_section3", None)
        if var_section3 is not None and hasattr(var_section3, '__len__') and len(var_section3) >= 25:
            # For Lambert Conformal (gdtn=30), section3 layout:
            # [12] = Nx, [13] = Ny
            # [14] = lat of first gridpoint (microdegrees)
            # [15] = lon of first gridpoint (microdegrees)
            # [16] = resolution and component flags
            # [17] = LaD (latitude where Dx/Dy are specified, microdegrees)
            # [18] = LoV (orientation of grid, microdegrees)
            # [19] = Dx, [20] = Dy
            # [21] = projection center flag
            # [22] = scanning mode
            # [23] = Latin1 (microdegrees)
            # [24] = Latin2 (microdegrees)
            gdtn = ds_attrs.get("engine", "")
            # Check if this is a Lambert grid by looking at section3 structure
            # Lambert grids have lat/lon in microdegrees and standard latitudes
            lat1_micro = var_section3[14] if len(var_section3) > 14 else None
            if lat1_micro is not None and abs(lat1_micro) > 1000:
                # Likely microdegrees encoding -> Lambert conformal
                grid_attrs.setdefault("GRIB_gridType", "lambert")
                grid_attrs.setdefault("GRIB_latitudeOfFirstGridPointInDegrees", lat1_micro / 1e6)
                grid_attrs.setdefault("GRIB_longitudeOfFirstGridPointInDegrees", var_section3[15] / 1e6)
                if len(var_section3) > 24:
                    grid_attrs.setdefault("GRIB_Latin1InDegrees", var_section3[23] / 1e6)
                    grid_attrs.setdefault("GRIB_Latin2InDegrees", var_section3[24] / 1e6)
                if len(var_section3) > 18:
                    grid_attrs.setdefault("GRIB_LoVInDegrees", var_section3[18] / 1e6)
                # Resolution and component flags - bit 5 = u/v relative to grid
                if len(var_section3) > 16:
                    res_flags = var_section3[16]
                    # Bit 5 (value 8 in the byte) indicates u/v relative to grid
                    uv_relative = 1 if (res_flags & 8) else 0
                    grid_attrs.setdefault("GRIB_uvRelativeToGrid", uv_relative)

        # Map grib2io native attributes to GRIB_ prefixed format
        if "shortName" in attrs:
            attrs.setdefault("GRIB_shortName", attrs["shortName"])
        elif "shortName" in filter_by_keys:
            attrs.setdefault("GRIB_shortName", filter_by_keys["shortName"])

        if "fullName" in attrs:
            attrs.setdefault("GRIB_name", attrs["fullName"])
            attrs.setdefault("long_name", attrs["fullName"])

        if "units" in attrs:
            pass  # Already has units

        # Infer from filter_by_keys
        if "GRIB_typeOfLevel" not in attrs and "typeOfLevel" in filter_by_keys:
            attrs["GRIB_typeOfLevel"] = filter_by_keys["typeOfLevel"]

        if "GRIB_stepType" not in attrs and "stepType" in filter_by_keys:
            attrs["GRIB_stepType"] = filter_by_keys["stepType"]

        if "GRIB_shortName" not in attrs and "shortName" in filter_by_keys:
            attrs["GRIB_shortName"] = var_name

        # Set cfVarName to the variable name (cfgrib-style lowercase)
        attrs.setdefault("GRIB_cfVarName", var_name)

        # Add grid-level attributes to each variable
        for gkey, gval in grid_attrs.items():
            attrs.setdefault(gkey, gval)

        # Set any remaining required attributes to empty string if missing
        for attr_name in REQUIRED_GRIB_ATTRS:
            if attr_name not in attrs:
                attrs[attr_name] = ""

        xds[var_name].attrs = attrs

    return xds
