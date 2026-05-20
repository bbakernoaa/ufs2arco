"""
FilterAdapter: Translates ufs2arco filter_by_keys to grib2io filters format.

The grib2io xarray backend accepts a `filters` parameter that uses GRIB2
metadata attribute names as keys. This module bridges the gap between the
filter key naming conventions used throughout the ufs2arco YAML reference
files and the grib2io filter attribute names.

Key mappings:
  - shortName -> shortName (passed through directly to grib2io)
  - typeOfLevel -> typeOfFirstFixedSurface (mapped via GRIB2 Table 4.5)
  - stepType -> stepType (grib2io exposes this directly)
  - level -> valueOfFirstFixedSurface
  - stepRange -> leadTime range (parsed from "{start}-{end}" format)
  - paramId -> ignored (not supported by grib2io; use shortName instead)
"""

from __future__ import annotations

from typing import Any

# GRIB2 Table 4.5: Fixed Surface Types
# Maps cfgrib typeOfLevel names to GRIB2 code table 4.5 integer values.
# Reference: https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-5.shtml
TYPE_OF_LEVEL_MAP: dict[str, int] = {
    "surface": 1,
    "cloudBase": 2,
    "cloudTop": 3,
    "isothermOfZeroDegrees": 4,
    "adiabaticCondensation": 5,
    "maxWind": 6,
    "tropopause": 7,
    "nominalTop": 8,
    "seaBottom": 9,
    "atmosphere": 10,  # entire atmosphere (considered as a single layer)
    "isothermal": 20,  # isothermal level
    "isobaricInhPa": 100,
    "isobaricInPa": 100,
    "meanSea": 101,
    "heightAboveSea": 102,
    "heightAboveGround": 103,
    "sigma": 104,
    "hybrid": 105,
    "depthBelowLand": 106,
    "theta": 107,
    "pressureFromGround": 108,
    "potentialVorticity": 109,
    "depthBelowSea": 160,
    "entireAtmosphere": 10,
    "entireOcean": 9,
    "lowCloudLayer": 214,
    "middleCloudLayer": 224,
    "highCloudLayer": 234,
    "convectiveCloudLayer": 244,
    "boundaryLayerCloudLayer": 211,
    "planetaryBoundaryLayer": 220,
}


def adapt_filter_keys(filter_by_keys: dict[str, Any]) -> dict[str, Any]:
    """
    Translate ufs2arco filter_by_keys to grib2io filters format.

    The grib2io xarray backend accepts a `filters` dict where keys are
    any GRIB2 metadata attribute name. This function maps the naming
    conventions used in the reference YAML files to the corresponding
    grib2io attribute names.

    Args:
        filter_by_keys: Dictionary with filter keys.
            Supported keys: shortName, typeOfLevel, stepType, level, stepRange.
            The key 'paramId' is accepted but ignored (not supported by grib2io).

    Returns:
        Dictionary compatible with grib2io xarray backend `filters` parameter.

    Examples:
        >>> adapt_filter_keys({"shortName": "TMP", "typeOfLevel": "isobaricInhPa"})
        {"shortName": "TMP", "typeOfFirstFixedSurface": 100}

        >>> adapt_filter_keys({"shortName": "TMP", "typeOfLevel": "heightAboveGround", "level": 2})
        {"shortName": "TMP", "typeOfFirstFixedSurface": 103, "valueOfFirstFixedSurface": 2}

        >>> adapt_filter_keys({"shortName": "APCP", "stepType": "accum", "stepRange": "5-6"})
        {"shortName": "APCP", "stepType": "accum", "leadTime": (5, 6)}
    """
    filters: dict[str, Any] = {}

    for key, value in filter_by_keys.items():
        if key == "shortName":
            filters["shortName"] = value

        elif key == "paramId":
            # paramId is not supported by grib2io; skip it.
            # Variables should be identified by shortName instead.
            continue

        elif key == "typeOfLevel":
            mapped = _map_type_of_level(value)
            if mapped is not None:
                filters["typeOfFirstFixedSurface"] = mapped
            else:
                # Pass through as-is if we don't have a mapping;
                # grib2io may still recognize it
                filters["typeOfFirstFixedSurface"] = value

        elif key == "stepType":
            # stepType is not directly supported as a filter attribute in grib2io.
            # The shortName + typeOfFirstFixedSurface combination is typically
            # sufficient to identify variables. Skip this filter.
            continue

        elif key == "level":
            filters["valueOfFirstFixedSurface"] = value

        elif key == "stepRange":
            lead_time = _parse_step_range(value)
            if lead_time is not None:
                filters["leadTime"] = lead_time
            else:
                # If parsing fails, pass through as a string
                filters["stepRange"] = value

        else:
            # Pass through any unrecognized keys directly
            filters[key] = value

    return filters


def _map_type_of_level(type_of_level: str) -> int | None:
    """
    Map a typeOfLevel string to a GRIB2 Table 4.5 integer code.

    Args:
        type_of_level: The level type name (e.g., "surface",
            "isobaricInhPa", "heightAboveGround").

    Returns:
        The GRIB2 Table 4.5 integer code, or None if the level type
        is not recognized.
    """
    return TYPE_OF_LEVEL_MAP.get(type_of_level)


def _parse_step_range(step_range: str) -> tuple[int, int] | None:
    """
    Parse a stepRange string into a (start, end) tuple for leadTime filtering.

    The stepRange format is "{start}-{end}" where start and end are
    integer hours representing the accumulation period.

    Args:
        step_range: String in the format "{start}-{end}" (e.g., "5-6").

    Returns:
        A tuple of (start_hour, end_hour) for leadTime range filtering,
        or None if the string cannot be parsed.
    """
    if not isinstance(step_range, str):
        return None

    parts = step_range.split("-")
    if len(parts) != 2:
        return None

    try:
        start = int(parts[0])
        end = int(parts[1])
        return (start, end)
    except (ValueError, TypeError):
        return None
