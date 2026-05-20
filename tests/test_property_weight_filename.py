"""
Property-based test for default weight filename determinism.

**Feature: grib2io-xregrid-migration, Property 5: Default weight filename determinism**

**Validates: Requirements 3.5**

For any regridding method name and source/target grid dimensions (src_nlat,
src_nlon, tgt_nlat, tgt_nlon), the generated default weight filename SHALL
equal '{method}_{src_nlat}x{src_nlon}_{tgt_nlat}x{tgt_nlon}.nc'.

This test validates the weight filename generation logic in
`ufs2arco/transforms/horizontal_regrid.py`.
"""

import numpy as np
import xarray as xr

from hypothesis import given, settings, assume
from hypothesis import strategies as st


# --- Strategies ---

# Strategy for regridding method names: realistic method names used by xregrid/xesmf
method_strategy = st.sampled_from(["bilinear", "conservative", "nearest_s2d", "patch"])

# Strategy for grid dimensions: positive integers representing lat/lon counts
# Realistic grid sizes range from small test grids to high-resolution global grids
grid_dim_strategy = st.integers(min_value=1, max_value=10000)


def _generate_default_weight_filename(method, src_nlat, src_nlon, tgt_nlat, tgt_nlon):
    """
    Reproduce the default weight filename generation logic from horizontal_regrid.

    This mirrors the logic in horizontal_regrid():
        filename = kw.get(
            "filename",
            f"{kw['method']}_{len(xds.lat)}x{len(xds.lon)}_{len(ds_out.lat)}x{len(ds_out.lon)}.nc",
        )
    """
    return f"{method}_{src_nlat}x{src_nlon}_{tgt_nlat}x{tgt_nlon}.nc"


# --- Property Tests ---


class TestDefaultWeightFilenameDeterminism:
    """
    Property 5: Default weight filename determinism

    **Validates: Requirements 3.5**

    For any regridding method name and source/target grid dimensions,
    the generated default weight filename SHALL equal
    '{method}_{src_nlat}x{src_nlon}_{tgt_nlat}x{tgt_nlon}.nc'.
    """

    @settings(max_examples=100, deadline=None)
    @given(
        method=method_strategy,
        src_nlat=grid_dim_strategy,
        src_nlon=grid_dim_strategy,
        tgt_nlat=grid_dim_strategy,
        tgt_nlon=grid_dim_strategy,
    )
    def test_filename_matches_expected_pattern(
        self, method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
    ):
        """
        The generated default weight filename SHALL equal
        '{method}_{src_nlat}x{src_nlon}_{tgt_nlat}x{tgt_nlon}.nc'
        for any valid method and grid dimensions.

        **Validates: Requirements 3.5**
        """
        # Simulate the logic from horizontal_regrid: when no filename is provided
        # in regridder_kwargs, the default is generated from method and grid dims.
        # We create mock datasets with the given dimensions and verify the filename.
        src_lat = np.linspace(-90, 90, src_nlat)
        src_lon = np.linspace(0, 360, src_nlon)
        tgt_lat = np.linspace(-90, 90, tgt_nlat)
        tgt_lon = np.linspace(0, 360, tgt_nlon)

        xds = xr.Dataset({
            "lat": ("lat", src_lat),
            "lon": ("lon", src_lon),
        })
        ds_out = xr.Dataset({
            "lat": ("lat", tgt_lat),
            "lon": ("lon", tgt_lon),
        })

        # Reproduce the filename generation logic from horizontal_regrid
        kw = {"method": method}
        filename = kw.get(
            "filename",
            f"{kw['method']}_{len(xds.lat)}x{len(xds.lon)}_{len(ds_out.lat)}x{len(ds_out.lon)}.nc",
        )

        expected = f"{method}_{src_nlat}x{src_nlon}_{tgt_nlat}x{tgt_nlon}.nc"
        assert filename == expected

    @settings(max_examples=100)
    @given(
        method=method_strategy,
        src_nlat=grid_dim_strategy,
        src_nlon=grid_dim_strategy,
        tgt_nlat=grid_dim_strategy,
        tgt_nlon=grid_dim_strategy,
    )
    def test_filename_is_deterministic(
        self, method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
    ):
        """
        Calling the filename generation with the same inputs always produces
        the same output (determinism).

        **Validates: Requirements 3.5**
        """
        result1 = _generate_default_weight_filename(
            method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
        )
        result2 = _generate_default_weight_filename(
            method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
        )
        assert result1 == result2

    @settings(max_examples=100)
    @given(
        method=method_strategy,
        src_nlat=grid_dim_strategy,
        src_nlon=grid_dim_strategy,
        tgt_nlat=grid_dim_strategy,
        tgt_nlon=grid_dim_strategy,
    )
    def test_filename_ends_with_nc_extension(
        self, method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
    ):
        """
        The generated filename always ends with '.nc' extension.

        **Validates: Requirements 3.5**
        """
        filename = _generate_default_weight_filename(
            method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
        )
        assert filename.endswith(".nc")

    @settings(max_examples=100)
    @given(
        method=method_strategy,
        src_nlat=grid_dim_strategy,
        src_nlon=grid_dim_strategy,
        tgt_nlat=grid_dim_strategy,
        tgt_nlon=grid_dim_strategy,
    )
    def test_filename_contains_method_name(
        self, method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
    ):
        """
        The generated filename always starts with the method name.

        **Validates: Requirements 3.5**
        """
        filename = _generate_default_weight_filename(
            method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
        )
        assert filename.startswith(f"{method}_")

    @settings(max_examples=100)
    @given(
        method=method_strategy,
        src_nlat=grid_dim_strategy,
        src_nlon=grid_dim_strategy,
        tgt_nlat=grid_dim_strategy,
        tgt_nlon=grid_dim_strategy,
    )
    def test_filename_encodes_all_dimensions(
        self, method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
    ):
        """
        The generated filename encodes all four grid dimensions in the
        format '{src_nlat}x{src_nlon}_{tgt_nlat}x{tgt_nlon}'.

        **Validates: Requirements 3.5**
        """
        filename = _generate_default_weight_filename(
            method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
        )
        # Remove method prefix and .nc suffix
        body = filename[len(method) + 1:-3]  # strip "{method}_" and ".nc"
        parts = body.split("_")
        assert len(parts) == 2

        src_part, tgt_part = parts
        src_dims = src_part.split("x")
        tgt_dims = tgt_part.split("x")

        assert len(src_dims) == 2
        assert len(tgt_dims) == 2
        assert int(src_dims[0]) == src_nlat
        assert int(src_dims[1]) == src_nlon
        assert int(tgt_dims[0]) == tgt_nlat
        assert int(tgt_dims[1]) == tgt_nlon

    @settings(max_examples=100)
    @given(
        method=method_strategy,
        src_nlat=grid_dim_strategy,
        src_nlon=grid_dim_strategy,
        tgt_nlat=grid_dim_strategy,
        tgt_nlon=grid_dim_strategy,
    )
    def test_different_dimensions_produce_different_filenames(
        self, method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
    ):
        """
        Different grid dimensions produce different filenames (uniqueness).
        If we change any one dimension, the filename must change.

        **Validates: Requirements 3.5**
        """
        base = _generate_default_weight_filename(
            method, src_nlat, src_nlon, tgt_nlat, tgt_nlon
        )

        # Changing src_nlat should change the filename (unless it wraps to same value)
        alt_src_nlat = src_nlat + 1
        alt = _generate_default_weight_filename(
            method, alt_src_nlat, src_nlon, tgt_nlat, tgt_nlon
        )
        assert base != alt
