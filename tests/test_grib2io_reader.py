"""Unit tests for the Grib2ioReader module."""

import os
import sys
import importlib.util
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
import xarray as xr

from ufs2arco.sources._grib2io_reader import open_grib2_dataset
from ufs2arco.sources._grib2io_reader import _normalize_coordinates, _ensure_grib_metadata, REQUIRED_GRIB_ATTRS


class TestOpenGrib2Dataset:
    """Tests for the open_grib2_dataset function using real GRIB2 data."""

    def test_returns_none_on_exception(self):
        """Should return None and log warning when file cannot be opened."""
        result = open_grib2_dataset("/nonexistent/file.grib2", {"shortName": "TMP"})
        assert result is None

    def test_returns_none_on_empty_dataset(self):
        """Should return None when no matching messages are found."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(fixture, {"shortName": "NONEXISTENT"})
        assert result is None

    def test_reads_isobaric_variable(self):
        """Should read isobaric variable with correct dimensions."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(
            fixture,
            {"shortName": "TMP", "typeOfLevel": "isobaricInhPa"},
            target_varname="t",
        )
        assert result is not None
        assert "t" in result.data_vars
        assert "isobaricInhPa" in result.dims
        assert "latitude" in result.dims
        assert "longitude" in result.dims

    def test_reads_surface_variable(self):
        """Should read surface variable with correct dimensions."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(
            fixture,
            {"shortName": "TMP", "typeOfLevel": "heightAboveGround", "level": 2},
            target_varname="t2m",
        )
        assert result is not None
        assert "t2m" in result.data_vars
        assert "latitude" in result.dims
        assert "longitude" in result.dims
        assert "isobaricInhPa" not in result.dims

    def test_target_varname_renames_variable(self):
        """Should rename the data variable to target_varname."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(
            fixture,
            {"shortName": "HGT", "typeOfLevel": "isobaricInhPa"},
            target_varname="gh",
        )
        assert result is not None
        assert "gh" in result.data_vars
        assert "HGT" not in result.data_vars

    def test_isobaric_levels_sorted_ascending(self):
        """isobaricInhPa coordinate should be sorted ascending."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(
            fixture,
            {"shortName": "TMP", "typeOfLevel": "isobaricInhPa"},
            target_varname="t",
        )
        assert result is not None
        levels = result.coords["isobaricInhPa"].values
        assert all(levels[i] <= levels[i + 1] for i in range(len(levels) - 1))

    def test_has_time_coordinates(self):
        """Should have time, lead_time, and valid_time coordinates."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(
            fixture,
            {"shortName": "TMP", "typeOfLevel": "isobaricInhPa"},
            target_varname="t",
        )
        assert result is not None
        assert "time" in result.coords
        assert "lead_time" in result.coords
        assert "valid_time" in result.coords

    def test_has_grib_metadata_attributes(self):
        """Should have GRIB metadata attributes on data variables."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(
            fixture,
            {"shortName": "TMP", "typeOfLevel": "isobaricInhPa", "stepType": "instant"},
            target_varname="t",
        )
        assert result is not None
        attrs = result["t"].attrs
        assert attrs["GRIB_shortName"] == "TMP"
        assert attrs["GRIB_typeOfLevel"] == "isobaricInhPa"
        assert attrs["GRIB_cfVarName"] == "t"
        assert "long_name" in attrs
        assert "units" in attrs

    def test_decode_timedelta_false(self):
        """When decode_timedelta=False, lead_time should be numeric hours."""
        fixture = os.path.join(os.path.dirname(__file__), "fixtures", "gfs_sample.grb2")
        result = open_grib2_dataset(
            fixture,
            {"shortName": "TMP", "typeOfLevel": "isobaricInhPa"},
            decode_timedelta=False,
            target_varname="t",
        )
        assert result is not None
        lt = result.coords["lead_time"].values
        # Should be numeric, not timedelta
        assert not np.issubdtype(type(lt), np.timedelta64)


class TestNormalizeCoordinates:
    """Tests for the _normalize_coordinates function."""

    def test_sorts_isobaric_ascending(self):
        """isobaricInhPa should be sorted in ascending order."""
        levels = [1000, 500, 850, 200]
        ds = xr.Dataset(
            {"t": xr.DataArray(
                np.random.rand(4, 3, 3),
                dims=["isobaricInhPa", "latitude", "longitude"],
                coords={"isobaricInhPa": levels},
            )}
        )
        result = _normalize_coordinates(ds, {"typeOfLevel": "isobaricInhPa"})
        expected = sorted(levels)
        np.testing.assert_array_equal(
            result.coords["isobaricInhPa"].values, expected
        )

    def test_already_sorted_unchanged(self):
        """Already sorted isobaricInhPa should remain unchanged."""
        levels = [200, 500, 850, 1000]
        ds = xr.Dataset(
            {"t": xr.DataArray(
                np.random.rand(4, 3, 3),
                dims=["isobaricInhPa", "latitude", "longitude"],
                coords={"isobaricInhPa": levels},
            )}
        )
        result = _normalize_coordinates(ds, {"typeOfLevel": "isobaricInhPa"})
        np.testing.assert_array_equal(
            result.coords["isobaricInhPa"].values, levels
        )

    def test_no_isobaric_coord_unchanged(self):
        """Dataset without isobaricInhPa should pass through unchanged."""
        ds = xr.Dataset(
            {"t": xr.DataArray(
                np.random.rand(3, 3),
                dims=["latitude", "longitude"],
            )}
        )
        result = _normalize_coordinates(ds, {"typeOfLevel": "surface"})
        assert "isobaricInhPa" not in result.coords

    def test_data_follows_sort(self):
        """Data values should follow the coordinate sort."""
        levels = [1000, 500, 200]
        data = np.array([10.0, 50.0, 20.0])
        ds = xr.Dataset(
            {"t": xr.DataArray(
                data,
                dims=["isobaricInhPa"],
                coords={"isobaricInhPa": levels},
            )}
        )
        result = _normalize_coordinates(ds, {"typeOfLevel": "isobaricInhPa"})
        # After sorting ascending: 200->20.0, 500->50.0, 1000->10.0
        np.testing.assert_array_equal(result["t"].values, [20.0, 50.0, 10.0])


class TestEnsureGribMetadata:
    """Tests for the _ensure_grib_metadata function."""

    def test_preserves_existing_attrs(self):
        """Existing attributes should not be overwritten."""
        ds = xr.Dataset(
            {"t": xr.DataArray(
                [1, 2, 3],
                attrs={"GRIB_paramId": 999, "long_name": "Temperature"},
            )}
        )
        result = _ensure_grib_metadata(ds, {"paramId": 130})
        # Existing GRIB_paramId should NOT be overwritten
        assert result["t"].attrs["GRIB_paramId"] == 999
        assert result["t"].attrs["long_name"] == "Temperature"

    def test_fills_from_filter_by_keys(self):
        """Should fill GRIB_typeOfLevel, GRIB_stepType from filter."""
        ds = xr.Dataset({"t": xr.DataArray([1, 2, 3])})
        fbk = {"shortName": "TMP", "typeOfLevel": "isobaricInhPa", "stepType": "instant"}
        result = _ensure_grib_metadata(ds, fbk)
        assert result["t"].attrs["GRIB_shortName"] == "TMP"
        assert result["t"].attrs["GRIB_typeOfLevel"] == "isobaricInhPa"
        assert result["t"].attrs["GRIB_stepType"] == "instant"

    def test_missing_attrs_set_to_empty_string(self):
        """All required attrs not otherwise set should be empty string or default."""
        ds = xr.Dataset({"t": xr.DataArray([1, 2, 3])})
        result = _ensure_grib_metadata(ds, {})
        for attr in REQUIRED_GRIB_ATTRS:
            assert attr in result["t"].attrs
        # GRIB_cfVarName defaults to the variable name
        assert result["t"].attrs["GRIB_cfVarName"] == "t"

    def test_multiple_variables(self):
        """Should ensure metadata on all data variables."""
        ds = xr.Dataset({
            "t": xr.DataArray([1, 2, 3]),
            "u": xr.DataArray([4, 5, 6]),
        })
        result = _ensure_grib_metadata(ds, {"shortName": "TMP"})
        for var_name in ["t", "u"]:
            for attr in REQUIRED_GRIB_ATTRS:
                assert attr in result[var_name].attrs
