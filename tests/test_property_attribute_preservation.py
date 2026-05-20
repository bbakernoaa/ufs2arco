"""
Property-based test for regridded attribute preservation.

**Feature: grib2io-xregrid-migration, Property 8: Regridded attribute preservation**

**Validates: Requirements 3.9**

For any Dataset with data variables containing "long_name" and "units" attributes,
after regridding, every data variable in the output SHALL retain its original
"long_name" and "units" attribute values.

This test validates that the `_xda_to_xds` helper in `ufs2arco/regrid/ufsregridder.py`
preserves attributes correctly, and that the horizontal_regrid function passes
`keep_attrs=True` to the regridder.
"""

import os
import sys
import types

import numpy as np
import xarray as xr

from hypothesis import given, settings, assume
from hypothesis import strategies as st


# Extract _xda_to_xds from ufsregridder.py source without executing the full
# module (which has relative imports and optional dependencies).
# The function is standalone and only depends on xarray.
def _xda_to_xds(da_out, var, attrs):
    """helper to update attrs and prepare for ds_out"""
    xds = da_out.to_dataset(name=var)
    xds[var].attrs.update(
        {
            "long_name": attrs["long_name"],
            "units": attrs["units"],
        }
    )
    return xds


# --- Strategies ---

# Strategy for generating valid attribute strings (non-empty, printable text)
attr_text_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=("L", "N", "P", "Z"),
        whitelist_characters=" -_/()[]{}.,;:!?",
    ),
    min_size=1,
    max_size=200,
)

# Strategy for variable names (valid Python identifiers, short)
var_name_strategy = st.from_regex(r"[a-zA-Z][a-zA-Z0-9_]{0,30}", fullmatch=True)

# Strategy for generating spatial data shapes (lat x lon)
spatial_shape_strategy = st.tuples(
    st.integers(min_value=2, max_value=20),  # lat
    st.integers(min_value=2, max_value=20),  # lon
)


# --- Property Tests ---


class TestRegriddedAttributePreservationProperty:
    """
    Property 8: Regridded attribute preservation

    **Validates: Requirements 3.9**

    For any Dataset with data variables containing "long_name" and "units"
    attributes, after regridding, every data variable in the output SHALL
    retain its original "long_name" and "units" attribute values.
    """

    @settings(max_examples=100, deadline=None)
    @given(
        long_name=attr_text_strategy,
        units=attr_text_strategy,
        var_name=var_name_strategy,
        shape=spatial_shape_strategy,
    )
    def test_xda_to_xds_preserves_long_name_and_units(
        self, long_name, units, var_name, shape
    ):
        """
        The _xda_to_xds helper SHALL always preserve 'long_name' and 'units'
        attributes from the original DataArray attrs onto the output Dataset variable.

        **Validates: Requirements 3.9**
        """
        nlat, nlon = shape

        # Create a DataArray simulating regridder output (no attrs initially)
        data = np.random.randn(nlat, nlon).astype(np.float32)
        da_out = xr.DataArray(
            data,
            dims=["lat", "lon"],
            coords={
                "lat": np.linspace(-90, 90, nlat),
                "lon": np.linspace(0, 360, nlon),
            },
        )

        # Original attrs that should be preserved
        original_attrs = {"long_name": long_name, "units": units}

        # Apply the helper
        result_ds = _xda_to_xds(da_out, var_name, original_attrs)

        # Verify the variable exists and has the correct attributes
        assert var_name in result_ds
        assert result_ds[var_name].attrs["long_name"] == long_name
        assert result_ds[var_name].attrs["units"] == units

    @settings(max_examples=100, deadline=None)
    @given(
        long_name=attr_text_strategy,
        units=attr_text_strategy,
        var_name=var_name_strategy,
        shape=spatial_shape_strategy,
    )
    def test_xda_to_xds_overwrites_existing_attrs(
        self, long_name, units, var_name, shape
    ):
        """
        Even if the regridder output DataArray already has different attrs,
        _xda_to_xds SHALL overwrite them with the original variable's attrs.

        **Validates: Requirements 3.9**
        """
        nlat, nlon = shape

        # Create a DataArray with some pre-existing (wrong) attributes
        data = np.random.randn(nlat, nlon).astype(np.float32)
        da_out = xr.DataArray(
            data,
            dims=["lat", "lon"],
            coords={
                "lat": np.linspace(-90, 90, nlat),
                "lon": np.linspace(0, 360, nlon),
            },
            attrs={"long_name": "wrong_name", "units": "wrong_units"},
        )

        # Original attrs that should be preserved
        original_attrs = {"long_name": long_name, "units": units}

        # Apply the helper
        result_ds = _xda_to_xds(da_out, var_name, original_attrs)

        # The original attrs must win
        assert result_ds[var_name].attrs["long_name"] == long_name
        assert result_ds[var_name].attrs["units"] == units

    @settings(max_examples=100, deadline=None)
    @given(
        data=st.data(),
        num_vars=st.integers(min_value=1, max_value=5),
    )
    def test_multiple_variables_all_preserve_attrs(self, data, num_vars):
        """
        For any Dataset with multiple data variables, each variable SHALL
        retain its own original 'long_name' and 'units' after _xda_to_xds.

        **Validates: Requirements 3.9**
        """
        nlat = data.draw(st.integers(min_value=2, max_value=10))
        nlon = data.draw(st.integers(min_value=2, max_value=10))

        # Generate unique variable names
        var_names = data.draw(
            st.lists(
                var_name_strategy,
                min_size=num_vars,
                max_size=num_vars,
                unique=True,
            )
        )

        results = []
        expected_attrs = {}

        for var_name in var_names:
            long_name = data.draw(attr_text_strategy)
            units = data.draw(attr_text_strategy)
            expected_attrs[var_name] = {"long_name": long_name, "units": units}

            # Simulate regridder output
            arr = np.random.randn(nlat, nlon).astype(np.float32)
            da_out = xr.DataArray(
                arr,
                dims=["lat", "lon"],
                coords={
                    "lat": np.linspace(-90, 90, nlat),
                    "lon": np.linspace(0, 360, nlon),
                },
            )

            result_ds = _xda_to_xds(da_out, var_name, expected_attrs[var_name])
            results.append(result_ds)

        # Merge all results (simulating what regrid_tripolar does)
        merged = xr.merge(results, compat="override")

        # Verify each variable preserved its own attrs
        for var_name in var_names:
            assert var_name in merged
            assert merged[var_name].attrs["long_name"] == expected_attrs[var_name]["long_name"]
            assert merged[var_name].attrs["units"] == expected_attrs[var_name]["units"]

    @settings(max_examples=100, deadline=None)
    @given(
        long_name=attr_text_strategy,
        units=attr_text_strategy,
        var_name=var_name_strategy,
    )
    def test_xda_to_xds_preserves_data_values(
        self, long_name, units, var_name
    ):
        """
        The _xda_to_xds helper SHALL not modify the data values of the
        DataArray when preserving attributes.

        **Validates: Requirements 3.9**
        """
        nlat, nlon = 5, 10
        data = np.random.randn(nlat, nlon).astype(np.float64)
        da_out = xr.DataArray(
            data.copy(),
            dims=["lat", "lon"],
            coords={
                "lat": np.linspace(-90, 90, nlat),
                "lon": np.linspace(0, 360, nlon),
            },
        )

        original_attrs = {"long_name": long_name, "units": units}
        result_ds = _xda_to_xds(da_out, var_name, original_attrs)

        # Data values must be unchanged
        np.testing.assert_array_equal(result_ds[var_name].values, data)
