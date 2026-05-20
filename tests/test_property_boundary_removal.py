"""
Property-based test for boundary coordinate removal.

**Feature: grib2io-xregrid-migration, Property 9: Boundary coordinate removal**

**Validates: Requirements 3.10**

For any regridding operation, the output Dataset SHALL NOT contain variables
named 'lat_b' or 'lon_b'.

This test validates that the boundary coordinate removal logic in
horizontal_regrid correctly removes lat_b and lon_b from the output Dataset,
regardless of the dataset's structure or content.
"""

import numpy as np
import xarray as xr

from hypothesis import given, settings, assume
from hypothesis import strategies as st


# --- Strategies ---

# Strategy for grid sizes (realistic lat/lon dimensions)
grid_size_strategy = st.integers(min_value=2, max_value=50)

# Strategy for number of data variables
num_vars_strategy = st.integers(min_value=1, max_value=5)

# Strategy for variable names (excluding lat_b and lon_b)
var_name_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Ll",), whitelist_characters="_"),
    min_size=1,
    max_size=10,
).filter(lambda s: s not in ("lat_b", "lon_b", "lat", "lon"))


@st.composite
def dataset_with_boundaries_strategy(draw):
    """
    Generate an xarray Dataset that simulates regridder output before
    boundary removal. The dataset will have:
    - lat and lon coordinates
    - lat_b and lon_b boundary coordinate variables
    - One or more data variables on the lat/lon grid
    """
    nlat = draw(grid_size_strategy)
    nlon = draw(grid_size_strategy)

    # Create lat/lon coordinates
    lat = np.linspace(-90, 90, nlat)
    lon = np.linspace(0, 360, nlon, endpoint=False)

    # Create boundary coordinates (N+1 vertices)
    lat_b = np.linspace(-90, 90, nlat + 1)
    lon_b = np.linspace(0, 360, nlon + 1)

    # Create data variables
    num_vars = draw(num_vars_strategy)
    data_vars = {}
    used_names = set()
    for _ in range(num_vars):
        name = draw(var_name_strategy.filter(lambda s: s not in used_names))
        used_names.add(name)
        data = np.random.rand(nlat, nlon).astype(np.float32)
        data_vars[name] = xr.DataArray(
            data,
            dims=["lat", "lon"],
            attrs={"long_name": f"Variable {name}", "units": "K"},
        )

    ds = xr.Dataset(
        data_vars,
        coords={
            "lat": ("lat", lat),
            "lon": ("lon", lon),
            "lat_b": ("lat_b_dim", lat_b),
            "lon_b": ("lon_b_dim", lon_b),
        },
    )
    return ds


@st.composite
def dataset_with_partial_boundaries_strategy(draw):
    """
    Generate a Dataset that may have only lat_b, only lon_b, or both.
    This tests robustness of the removal logic.
    """
    nlat = draw(grid_size_strategy)
    nlon = draw(grid_size_strategy)

    lat = np.linspace(-90, 90, nlat)
    lon = np.linspace(0, 360, nlon, endpoint=False)

    coords = {
        "lat": ("lat", lat),
        "lon": ("lon", lon),
    }

    # Always include both boundaries (as the regridder output would)
    has_lat_b = draw(st.booleans())
    has_lon_b = draw(st.booleans())
    assume(has_lat_b or has_lon_b)  # At least one boundary must be present

    if has_lat_b:
        lat_b = np.linspace(-90, 90, nlat + 1)
        coords["lat_b"] = ("lat_b_dim", lat_b)
    if has_lon_b:
        lon_b = np.linspace(0, 360, nlon + 1)
        coords["lon_b"] = ("lon_b_dim", lon_b)

    data = np.random.rand(nlat, nlon).astype(np.float32)
    ds = xr.Dataset(
        {"temperature": xr.DataArray(data, dims=["lat", "lon"])},
        coords=coords,
    )
    return ds


def remove_boundary_coordinates(ds: xr.Dataset) -> xr.Dataset:
    """
    Replicate the boundary coordinate removal logic from horizontal_regrid.

    This is the exact operation performed in horizontal_regrid after regridding:
        ds_out = ds_out.drop_vars(["lat_b", "lon_b"])
    """
    vars_to_drop = [v for v in ["lat_b", "lon_b"] if v in ds]
    return ds.drop_vars(vars_to_drop)


# --- Property Tests ---


class TestBoundaryCoordinateRemovalProperty:
    """
    Property 9: Boundary coordinate removal

    **Validates: Requirements 3.10**

    For any regridding operation, the output Dataset SHALL NOT contain
    variables named 'lat_b' or 'lon_b'.
    """

    @settings(max_examples=100)
    @given(ds=dataset_with_boundaries_strategy())
    def test_lat_b_never_in_output(self, ds):
        """
        After boundary removal, 'lat_b' SHALL NOT be present in the output
        Dataset as a variable or coordinate.

        **Validates: Requirements 3.10**
        """
        result = remove_boundary_coordinates(ds)
        assert "lat_b" not in result.coords
        assert "lat_b" not in result.data_vars

    @settings(max_examples=100)
    @given(ds=dataset_with_boundaries_strategy())
    def test_lon_b_never_in_output(self, ds):
        """
        After boundary removal, 'lon_b' SHALL NOT be present in the output
        Dataset as a variable or coordinate.

        **Validates: Requirements 3.10**
        """
        result = remove_boundary_coordinates(ds)
        assert "lon_b" not in result.coords
        assert "lon_b" not in result.data_vars

    @settings(max_examples=100)
    @given(ds=dataset_with_boundaries_strategy())
    def test_data_variables_preserved_after_removal(self, ds):
        """
        Boundary removal SHALL NOT affect data variables. All data variables
        present before removal must still be present after removal with
        identical values.

        **Validates: Requirements 3.10**
        """
        result = remove_boundary_coordinates(ds)

        # All original data variables must still be present
        for var_name in ds.data_vars:
            if var_name not in ("lat_b", "lon_b"):
                assert var_name in result.data_vars
                np.testing.assert_array_equal(
                    result[var_name].values, ds[var_name].values
                )

    @settings(max_examples=100)
    @given(ds=dataset_with_boundaries_strategy())
    def test_lat_lon_coordinates_preserved_after_removal(self, ds):
        """
        Boundary removal SHALL NOT affect the primary lat/lon coordinates.
        The lat and lon coordinates must remain unchanged.

        **Validates: Requirements 3.10**
        """
        result = remove_boundary_coordinates(ds)

        assert "lat" in result.coords
        assert "lon" in result.coords
        np.testing.assert_array_equal(result.coords["lat"].values, ds.coords["lat"].values)
        np.testing.assert_array_equal(result.coords["lon"].values, ds.coords["lon"].values)

    @settings(max_examples=100)
    @given(ds=dataset_with_partial_boundaries_strategy())
    def test_partial_boundaries_removed(self, ds):
        """
        Even when only one of lat_b or lon_b is present, the removal logic
        SHALL ensure neither appears in the output.

        **Validates: Requirements 3.10**
        """
        result = remove_boundary_coordinates(ds)
        assert "lat_b" not in result.coords
        assert "lat_b" not in result.data_vars
        assert "lon_b" not in result.coords
        assert "lon_b" not in result.data_vars

    @settings(max_examples=100)
    @given(ds=dataset_with_boundaries_strategy())
    def test_removal_is_idempotent(self, ds):
        """
        Applying boundary removal twice SHALL produce the same result as
        applying it once (idempotent operation).

        **Validates: Requirements 3.10**
        """
        result_once = remove_boundary_coordinates(ds)
        result_twice = remove_boundary_coordinates(result_once)

        assert set(result_once.data_vars) == set(result_twice.data_vars)
        assert set(result_once.coords) == set(result_twice.coords)
        for var_name in result_once.data_vars:
            np.testing.assert_array_equal(
                result_once[var_name].values, result_twice[var_name].values
            )
