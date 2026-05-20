"""
Property-based test for multi-level combination.

**Feature: grib2io-xregrid-migration, Property 4: Multi-level combination**

**Validates: Requirements 1.9**

For any set of GRIB2 messages matching a filter that span multiple pressure
levels, the returned Dataset SHALL combine them into a single DataArray with
an "isobaricInhPa" dimension whose length equals the number of distinct levels.

This test validates the `_normalize_coordinates` function correctly handles
multi-level datasets by verifying:
  - The isobaricInhPa dimension length equals the number of distinct levels
  - Data values are correctly associated with their levels after sorting
"""

import os
import sys
import importlib.util

import numpy as np
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

# Load the _filter_adapter module so it's available as a parent-less import
_sources_dir = os.path.join(os.path.dirname(__file__), "..", "ufs2arco", "sources")

_fa_path = os.path.join(_sources_dir, "_filter_adapter.py")
_fa_spec = importlib.util.spec_from_file_location("_filter_adapter", _fa_path)
_filter_adapter = importlib.util.module_from_spec(_fa_spec)
sys.modules.setdefault("_filter_adapter", _filter_adapter)
_fa_spec.loader.exec_module(_filter_adapter)

# Load _grib2io_reader with the relative import patched
_module_path = os.path.join(_sources_dir, "_grib2io_reader.py")
_spec = importlib.util.spec_from_file_location("_grib2io_reader", _module_path)
_grib2io_reader = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("_grib2io_reader", _grib2io_reader)

with open(_module_path) as f:
    _source = f.read().replace(
        "from ._filter_adapter import adapt_filter_keys",
        "from _filter_adapter import adapt_filter_keys",
    )
exec(compile(_source, _module_path, "exec"), _grib2io_reader.__dict__)

_normalize_coordinates = _grib2io_reader._normalize_coordinates


# Strategy: generate a list of distinct positive pressure levels (2-50 levels)
# Pressure levels are positive floats, typically between 1 and 1100 hPa
distinct_pressure_levels = st.lists(
    st.floats(min_value=1.0, max_value=1100.0, allow_nan=False, allow_infinity=False),
    min_size=2,
    max_size=50,
    unique=True,
)


@given(levels=distinct_pressure_levels)
@settings(max_examples=100, deadline=None)
def test_multi_level_combination_preserves_dimension_length(levels):
    """
    **Validates: Requirements 1.9**

    For any set of distinct pressure levels, after normalization the
    isobaricInhPa dimension length SHALL equal the number of distinct levels
    and all original level values SHALL be present in the output coordinate.
    """
    n_levels = len(levels)
    # Create a dataset with data along the isobaricInhPa dimension
    data = np.random.default_rng(42).random((n_levels, 4, 4))
    ds = xr.Dataset(
        {
            "temperature": xr.DataArray(
                data,
                dims=["isobaricInhPa", "latitude", "longitude"],
                coords={"isobaricInhPa": levels},
            )
        }
    )

    result = _normalize_coordinates(ds, {"typeOfLevel": "isobaricInhPa"})

    # The isobaricInhPa dimension length must equal the number of distinct levels
    assert result.sizes["isobaricInhPa"] == n_levels
    assert len(result.coords["isobaricInhPa"]) == n_levels

    # All original level values must be present in the output coordinate
    output_levels = set(result.coords["isobaricInhPa"].values)
    for level in levels:
        assert level in output_levels, (
            f"Original level {level} not found in output coordinate. "
            f"Output levels: {sorted(output_levels)}"
        )


@given(levels=distinct_pressure_levels)
@settings(max_examples=100)
def test_multi_level_combination_data_correctly_associated_after_sort(levels):
    """
    **Validates: Requirements 1.9**

    For any set of distinct pressure levels, after normalization the data
    values SHALL be correctly associated with their respective levels
    (i.e., sorting the coordinate also reorders the data consistently).
    """
    n_levels = len(levels)
    # Use level index as data value so we can verify association
    # Each level i gets data value = levels[i] (the pressure value itself)
    data = np.array(levels, dtype=np.float64).reshape(n_levels, 1, 1)
    data = np.broadcast_to(data, (n_levels, 3, 3)).copy()

    ds = xr.Dataset(
        {
            "temperature": xr.DataArray(
                data,
                dims=["isobaricInhPa", "latitude", "longitude"],
                coords={"isobaricInhPa": levels},
            )
        }
    )

    result = _normalize_coordinates(ds, {"typeOfLevel": "isobaricInhPa"})

    # After sorting, the coordinate should be in ascending order
    sorted_levels = sorted(levels)
    np.testing.assert_array_almost_equal(
        result.coords["isobaricInhPa"].values, sorted_levels
    )

    # Each level's data should match its pressure value (verifying correct association)
    for i, level in enumerate(sorted_levels):
        # The data at position i should equal the level value at position i
        expected_value = level
        actual_values = result["temperature"].values[i, :, :]
        np.testing.assert_array_almost_equal(
            actual_values, np.full((3, 3), expected_value)
        )
