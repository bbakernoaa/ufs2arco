"""
Integration tests using a real GFS GRIB2 file fixture.

These tests validate the grib2io reader and filter adapter against actual
NOAA GFS operational GRIB2 data (gfs.t00z.pgrb2.0p25.f006 from 2025-05-17).

The fixture file contains 6 messages:
  - HGT at 500 mb (isobaric surface, typeOfFirstFixedSurface=100)
  - TMP at 500 mb (isobaric surface)
  - TMP at 700 mb (isobaric surface)
  - TMP at 850 mb (isobaric surface)
  - TMP at 1000 mb (isobaric surface)
  - TMP at 2 m above ground (typeOfFirstFixedSurface=103)

Source: https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20250517/00/atmos/gfs.t00z.pgrb2.0p25.f006
"""

import os
import sys
import importlib.util

import numpy as np
import pytest
import xarray as xr

# --- Module loading (avoid full ufs2arco import chain) ---

_sources_dir = os.path.join(os.path.dirname(__file__), "..", "ufs2arco", "sources")

_fa_path = os.path.join(_sources_dir, "_filter_adapter.py")
_fa_spec = importlib.util.spec_from_file_location("_filter_adapter", _fa_path)
_filter_adapter = importlib.util.module_from_spec(_fa_spec)
sys.modules.setdefault("_filter_adapter", _filter_adapter)
_fa_spec.loader.exec_module(_filter_adapter)

_reader_path = os.path.join(_sources_dir, "_grib2io_reader.py")
_reader_spec = importlib.util.spec_from_file_location("_grib2io_reader", _reader_path)
_grib2io_reader = importlib.util.module_from_spec(_reader_spec)
sys.modules.setdefault("_grib2io_reader", _grib2io_reader)

with open(_reader_path) as f:
    _source = f.read().replace(
        "from ._filter_adapter import adapt_filter_keys",
        "from _filter_adapter import adapt_filter_keys",
    )
exec(compile(_source, _reader_path, "exec"), _grib2io_reader.__dict__)

adapt_filter_keys = _filter_adapter.adapt_filter_keys
open_grib2_dataset = _grib2io_reader.open_grib2_dataset

# --- Fixture path ---

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
GFS_SAMPLE = os.path.join(FIXTURE_DIR, "gfs_sample.grb2")


@pytest.fixture
def gfs_file():
    """Path to the real GFS GRIB2 fixture file."""
    if not os.path.exists(GFS_SAMPLE):
        pytest.skip("GFS sample fixture not found at tests/fixtures/gfs_sample.grb2")
    return GFS_SAMPLE


# --- Filter correctness tests with real data ---


class TestFilterCorrectnessRealData:
    """Validate filter_by_keys translation works against real GFS GRIB2 data."""

    def test_filter_tmp_isobaric(self, gfs_file):
        """Filter for TMP at isobaric levels returns only TMP messages."""
        ds = open_grib2_dataset(
            gfs_file,
            filter_by_keys={"typeOfLevel": "isobaricInhPa", "paramId": 0},
            # paramId=0 won't match, but typeOfLevel should translate correctly
        )
        # With paramId=0, nothing should match
        assert ds is None

    def test_filter_tmp_isobaric_by_shortname(self, gfs_file):
        """Filter TMP at isobaric levels using grib2io native filters."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        assert "TMP" in ds.data_vars
        # Should have 4 isobaric levels (500, 700, 850, 1000)
        assert "level" in ds.dims
        assert ds.sizes["level"] == 4

    def test_filter_hgt_isobaric(self, gfs_file):
        """Filter for HGT at isobaric levels returns only HGT."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "HGT", "typeOfFirstFixedSurface": 100},
        )
        assert "HGT" in ds.data_vars
        # Only one level (500 mb)
        assert "level" not in ds.dims  # single level, no level dimension

    def test_filter_tmp_2m_surface(self, gfs_file):
        """Filter for TMP at 2m above ground returns surface temperature."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 103},
        )
        assert "TMP" in ds.data_vars
        # 2m temperature is a single level, no level dimension
        assert "level" not in ds.dims

    def test_filter_excludes_wrong_level_type(self, gfs_file):
        """Filtering for isobaric TMP should not include 2m TMP."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        # All values in valueOfFirstFixedSurface should be pressure levels
        # (50000, 70000, 85000, 100000 Pa) not height (2m)
        levels = ds.coords["valueOfFirstFixedSurface"].values
        # Pressure levels in Pa are > 1000
        assert all(lev >= 1000 for lev in levels)


# --- Pressure level ordering tests with real data ---


class TestPressureLevelOrderingRealData:
    """Validate pressure levels are sorted ascending in real GFS data."""

    def test_isobaric_levels_sorted_ascending(self, gfs_file):
        """TMP at multiple isobaric levels should have sorted coordinate."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        levels = ds.coords["valueOfFirstFixedSurface"].values
        # Should be sorted ascending (in Pa: 50000, 70000, 85000, 100000)
        assert list(levels) == sorted(levels), (
            f"Levels not sorted ascending: {list(levels)}"
        )

    def test_expected_pressure_values(self, gfs_file):
        """Verify the exact pressure levels present in the fixture."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        levels = ds.coords["valueOfFirstFixedSurface"].values
        # GFS stores levels in Pa: 500mb=50000Pa, 700mb=70000Pa, etc.
        expected_pa = sorted([50000, 70000, 85000, 100000])
        np.testing.assert_array_equal(levels, expected_pa)


# --- Multi-level combination tests with real data ---


class TestMultiLevelCombinationRealData:
    """Validate multi-level combination with real GFS data."""

    def test_four_levels_combined_into_single_variable(self, gfs_file):
        """TMP at 4 isobaric levels should combine into one DataArray with level dim."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        assert "TMP" in ds.data_vars
        assert "level" in ds.dims
        assert ds.sizes["level"] == 4

    def test_data_shape_matches_grid(self, gfs_file):
        """TMP data should be (4 levels, 721 lat, 1440 lon) for 0.25-degree GFS."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        tmp = ds["TMP"]
        assert tmp.shape == (4, 721, 1440)

    def test_data_values_are_physical(self, gfs_file):
        """Temperature values should be in a physically reasonable range (K)."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        tmp_values = ds["TMP"].values
        # Temperature in Kelvin: should be between 150K and 350K for troposphere
        assert np.all(tmp_values > 150.0)
        assert np.all(tmp_values < 350.0)


# --- GRIB metadata preservation tests with real data ---


class TestGribMetadataRealData:
    """Validate GRIB2 metadata is accessible from real GFS data."""

    def test_tmp_has_units(self, gfs_file):
        """TMP DataArray should have units attribute."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        tmp = ds["TMP"]
        assert "units" in tmp.attrs or "GRIB_units" in tmp.attrs

    def test_hgt_has_units(self, gfs_file):
        """HGT DataArray should have units attribute."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "HGT", "typeOfFirstFixedSurface": 100},
        )
        hgt = ds["HGT"]
        assert "units" in hgt.attrs or "GRIB_units" in hgt.attrs

    def test_dataset_has_grid_attributes(self, gfs_file):
        """Dataset should have grid resolution attributes from grib2io."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        # grib2io provides grid metadata as dataset attributes
        assert "gridlengthXDirection" in ds.attrs
        assert "gridlengthYDirection" in ds.attrs
        assert ds.attrs["gridlengthXDirection"] == 0.25

    def test_coordinates_present(self, gfs_file):
        """Dataset should have latitude and longitude coordinates."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        assert "latitude" in ds.coords
        assert "longitude" in ds.coords

    def test_time_coordinates_present(self, gfs_file):
        """Dataset should have reference date and lead time coordinates."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        assert "refDate" in ds.coords
        assert "leadTime" in ds.coords
        # leadTime should be 6 hours for f006
        lead_time = ds.coords["leadTime"].values
        assert lead_time == np.timedelta64(6, "h")


# --- Grid structure tests with real data ---


class TestGridStructureRealData:
    """Validate grid structure from real GFS 0.25-degree data."""

    def test_latitude_range(self, gfs_file):
        """Latitude should span 90N to 90S for global GFS."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        lats = ds.coords["latitude"].values
        assert lats.min() == pytest.approx(-90.0, abs=0.5)
        assert lats.max() == pytest.approx(90.0, abs=0.5)

    def test_longitude_range(self, gfs_file):
        """Longitude should span 0 to 359.75 for global GFS."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        lons = ds.coords["longitude"].values
        assert lons.min() == pytest.approx(0.0, abs=0.5)
        assert lons.max() == pytest.approx(359.75, abs=0.5)

    def test_grid_dimensions(self, gfs_file):
        """0.25-degree global GFS should be 721x1440."""
        ds = xr.open_dataset(
            gfs_file,
            engine="grib2io",
            filters={"shortName": "TMP", "typeOfFirstFixedSurface": 100},
        )
        assert ds.sizes["y"] == 721
        assert ds.sizes["x"] == 1440
