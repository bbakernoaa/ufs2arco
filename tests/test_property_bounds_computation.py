"""
Property-based test for bounds computation correctness.

**Feature: grib2io-xregrid-migration, Property 7: Bounds computation correctness**

**Validates: Requirements 3.7, 3.8**

For any 1D latitude array of length N and 1D longitude array of length M,
the computed bounds SHALL have length N+1 and M+1 respectively. For Gaussian
grids, the latitude bounds SHALL match the Gaussian quadrature-derived bounds.
"""

import numpy as np
import xarray as xr
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from ufs2arco.transforms.horizontal_regrid import get_bounds
from ufs2arco.regrid.gaussian_grid import gaussian_latitudes


# Strategy: generate strictly monotonic latitude arrays (ascending or descending)
# within [-90, 90] with at least 3 points (needed for cf_xarray bounds computation)
@st.composite
def lat_lon_arrays(draw):
    """Generate valid 1D latitude and longitude arrays for rectilinear grids."""
    # Latitude: sorted unique values in [-89, 89] (avoid exact poles for bounds)
    n_lat = draw(st.integers(min_value=3, max_value=50))
    n_lon = draw(st.integers(min_value=3, max_value=72))

    # Generate sorted unique latitudes
    lat_values = draw(
        st.lists(
            st.floats(min_value=-89.0, max_value=89.0, allow_nan=False, allow_infinity=False),
            min_size=n_lat,
            max_size=n_lat,
            unique_by=lambda x: round(x, 4),
        )
    )
    lat_values = sorted(lat_values)

    # Optionally reverse (descending, like GFS north->south)
    descending = draw(st.booleans())
    if descending:
        lat_values = lat_values[::-1]

    # Generate sorted unique longitudes in [0, 360)
    lon_values = draw(
        st.lists(
            st.floats(min_value=0.0, max_value=359.5, allow_nan=False, allow_infinity=False),
            min_size=n_lon,
            max_size=n_lon,
            unique_by=lambda x: round(x, 4),
        )
    )
    lon_values = sorted(lon_values)

    return np.array(lat_values), np.array(lon_values)


@given(arrays=lat_lon_arrays())
@settings(max_examples=100, deadline=None)
def test_bounds_length_is_n_plus_1(arrays):
    """
    Property 7: Bounds computation correctness (length property)

    For any 1D latitude array of length N and 1D longitude array of length M,
    the computed bounds SHALL have length N+1 and M+1 respectively.

    **Validates: Requirements 3.7, 3.8**
    """
    lat_values, lon_values = arrays
    n_lat = len(lat_values)
    n_lon = len(lon_values)

    # Ensure values are sufficiently spaced for cf_xarray bounds computation
    lat_diffs = np.diff(np.sort(lat_values))
    lon_diffs = np.diff(lon_values)
    assume(np.all(lat_diffs > 0.01))
    assume(np.all(lon_diffs > 0.01))

    # Create dataset with lat/lon coordinates
    xds = xr.Dataset(
        coords={
            "lat": ("lat", lat_values),
            "lon": ("lon", lon_values),
        }
    )

    # Compute bounds
    result = get_bounds(xds, is_gaussian=False)

    # Verify lat_b has length N+1
    lat_b = result["lat_b"].values
    assert len(lat_b) == n_lat + 1, (
        f"Expected lat_b length {n_lat + 1}, got {len(lat_b)}. "
        f"Input lat length was {n_lat}."
    )

    # Verify lon_b has length M+1
    lon_b = result["lon_b"].values
    assert len(lon_b) == n_lon + 1, (
        f"Expected lon_b length {n_lon + 1}, got {len(lon_b)}. "
        f"Input lon length was {n_lon}."
    )


# Strategy for Gaussian grid sizes: n must be a positive integer (Gaussian grid number)
# The total number of latitudes is 2*n, and longitudes can be any reasonable size
@st.composite
def gaussian_grid_params(draw):
    """Generate valid Gaussian grid parameters."""
    # Gaussian grid number (half the number of latitudes)
    # Keep small for performance (Gaussian latitude computation is expensive for large n)
    n = draw(st.integers(min_value=2, max_value=48))
    n_lon = draw(st.integers(min_value=3, max_value=72))

    # Generate sorted unique longitudes in [0, 360)
    lon_values = np.linspace(0.0, 360.0 - (360.0 / n_lon), n_lon)

    # Descending latitudes (like GFS: north to south)
    descending = draw(st.booleans())

    return n, lon_values, descending


@given(params=gaussian_grid_params())
@settings(max_examples=100, deadline=None)
def test_gaussian_bounds_match_quadrature(params):
    """
    Property 7: Bounds computation correctness (Gaussian grid property)

    For Gaussian grids, the latitude bounds SHALL match the Gaussian
    quadrature-derived bounds.

    **Validates: Requirements 3.7, 3.8**
    """
    n, lon_values, descending = params
    n_lat = 2 * n
    n_lon = len(lon_values)

    # Compute Gaussian latitudes and expected bounds
    gauss_lats, gauss_bounds_2d = gaussian_latitudes(n)

    # gauss_lats is ascending (south to north); optionally reverse
    lat_values = gauss_lats
    if descending:
        lat_values = lat_values[::-1]

    # Create dataset
    xds = xr.Dataset(
        coords={
            "lat": ("lat", lat_values),
            "lon": ("lon", lon_values),
        }
    )

    # Compute bounds with Gaussian flag
    result = get_bounds(xds, is_gaussian=True)

    # Verify lat_b has length N+1
    lat_b = result["lat_b"].values
    assert len(lat_b) == n_lat + 1, (
        f"Expected lat_b length {n_lat + 1}, got {len(lat_b)}. "
        f"Gaussian grid number n={n}, total lats={n_lat}."
    )

    # Verify lon_b has length M+1
    lon_b = result["lon_b"].values
    assert len(lon_b) == n_lon + 1, (
        f"Expected lon_b length {n_lon + 1}, got {len(lon_b)}. "
        f"Input lon length was {n_lon}."
    )

    # Verify Gaussian lat bounds match the quadrature-derived bounds
    # The expected bounds are: concatenation of bounds_2d[:,0] and the last bounds_2d[-1,1]
    expected_lat_b = np.concatenate([gauss_bounds_2d[:, 0], [gauss_bounds_2d[-1, 1]]])
    if descending:
        expected_lat_b = expected_lat_b[::-1]

    np.testing.assert_allclose(
        lat_b,
        expected_lat_b,
        rtol=1e-10,
        err_msg=(
            f"Gaussian lat bounds do not match quadrature-derived bounds. "
            f"Gaussian grid number n={n}, descending={descending}."
        ),
    )
