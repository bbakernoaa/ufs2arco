"""
Property-based test for pressure level ordering.

**Feature: grib2io-xregrid-migration, Property 2: Pressure level ordering**

**Validates: Requirements 1.4**

For any GRIB2 file containing isobaric level data, the "isobaricInhPa"
coordinate in the returned Dataset SHALL be sorted in ascending numeric order.
"""

import os
import sys
import importlib.util

import numpy as np
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

# Load the _grib2io_reader module directly to access _normalize_coordinates
_sources_dir = os.path.join(os.path.dirname(__file__), "..", "ufs2arco", "sources")

_fa_path = os.path.join(_sources_dir, "_filter_adapter.py")
_fa_spec = importlib.util.spec_from_file_location("_filter_adapter", _fa_path)
_filter_adapter = importlib.util.module_from_spec(_fa_spec)
sys.modules["_filter_adapter"] = _filter_adapter
_fa_spec.loader.exec_module(_filter_adapter)

_module_path = os.path.join(_sources_dir, "_grib2io_reader.py")
_spec = importlib.util.spec_from_file_location("_grib2io_reader", _module_path)
_grib2io_reader = importlib.util.module_from_spec(_spec)
sys.modules["_grib2io_reader"] = _grib2io_reader

with open(_module_path) as f:
    _source = f.read().replace(
        "from ._filter_adapter import adapt_filter_keys",
        "from _filter_adapter import adapt_filter_keys",
    )
exec(compile(_source, _module_path, "exec"), _grib2io_reader.__dict__)

_normalize_coordinates = _grib2io_reader._normalize_coordinates


# Strategy: generate lists of unique positive pressure levels (floats or ints)
# Pressure levels are positive values in hectopascals, typically 1-1100 hPa
pressure_levels_strategy = st.lists(
    st.floats(min_value=0.1, max_value=1100.0, allow_nan=False, allow_infinity=False),
    min_size=1,
    max_size=50,
    unique=True,
)


@given(levels=pressure_levels_strategy)
@settings(max_examples=100, deadline=None)
def test_pressure_levels_always_sorted_ascending(levels):
    """
    Property 2: Pressure level ordering

    For any set of pressure levels assigned to the isobaricInhPa coordinate,
    after _normalize_coordinates is applied, the coordinate values SHALL be
    sorted in ascending numeric order.

    **Validates: Requirements 1.4**
    """
    # Create an xarray Dataset with the generated pressure levels
    # Use deterministic data that is unique per level so we can verify sort correctness
    data = np.arange(len(levels) * 3 * 3, dtype=np.float64).reshape(
        (len(levels), 3, 3)
    )
    ds = xr.Dataset(
        {
            "temperature": xr.DataArray(
                data,
                dims=["isobaricInhPa", "latitude", "longitude"],
                coords={"isobaricInhPa": levels},
            )
        }
    )

    # Apply normalization
    result = _normalize_coordinates(ds, {"typeOfLevel": "isobaricInhPa"})

    # Verify the isobaricInhPa coordinate is sorted in ascending order
    coord_values = result.coords["isobaricInhPa"].values
    assert len(coord_values) == len(levels)
    for i in range(len(coord_values) - 1):
        assert coord_values[i] < coord_values[i + 1], (
            f"isobaricInhPa not sorted ascending at index {i}: "
            f"{coord_values[i]} >= {coord_values[i + 1]}"
        )

    # Verify data values follow the sort correctly:
    # The data slice at each position in the result should correspond to the
    # original data slice for that pressure level's original position.
    sorted_indices = np.argsort(levels)
    expected_data = data[sorted_indices]
    np.testing.assert_array_equal(
        result["temperature"].values,
        expected_data,
        err_msg="Data values did not follow the pressure level sort correctly",
    )


@given(levels=st.lists(
    st.integers(min_value=1, max_value=1100),
    min_size=1,
    max_size=50,
    unique=True,
))
@settings(max_examples=100, deadline=None)
def test_pressure_levels_integer_values_sorted_ascending(levels):
    """
    Property 2: Pressure level ordering (integer variant)

    For any set of integer pressure levels assigned to the isobaricInhPa
    coordinate, after _normalize_coordinates is applied, the coordinate
    values SHALL be sorted in ascending numeric order.

    **Validates: Requirements 1.4**
    """
    # Create an xarray Dataset with integer pressure levels
    # Use unique data per level to verify data follows the sort
    data = np.arange(len(levels) * 2 * 2, dtype=np.float64).reshape(
        (len(levels), 2, 2)
    )
    ds = xr.Dataset(
        {
            "geopotential": xr.DataArray(
                data,
                dims=["isobaricInhPa", "latitude", "longitude"],
                coords={"isobaricInhPa": levels},
            )
        }
    )

    # Apply normalization
    result = _normalize_coordinates(ds, {"typeOfLevel": "isobaricInhPa"})

    # Verify the isobaricInhPa coordinate is sorted in ascending order
    coord_values = result.coords["isobaricInhPa"].values
    assert len(coord_values) == len(levels)
    assert list(coord_values) == sorted(levels), (
        f"isobaricInhPa not sorted ascending: {list(coord_values)}"
    )

    # Verify data values follow the sort correctly:
    # After sorting, the data at index i should be the original data
    # that was associated with the level now at position i.
    sorted_indices = np.argsort(levels)
    expected_data = data[sorted_indices]
    np.testing.assert_array_equal(
        result["geopotential"].values,
        expected_data,
        err_msg="Data values did not follow the pressure level sort correctly",
    )
