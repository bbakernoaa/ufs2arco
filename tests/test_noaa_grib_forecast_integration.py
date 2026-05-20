"""
Unit tests for NOAAGribForecastData grib2io integration.

Tests error handling (invalid file returns None, missing variable returns None)
and import guard behavior (raises ImportError with correct message).

Requirements: 5.2, 6.7
"""

import sys
from unittest.mock import patch, MagicMock, PropertyMock

import numpy as np
import pandas as pd
import pytest
import xarray as xr


class TestImportGuard:
    """Test that ImportError is raised with correct message when grib2io is not installed.

    Validates: Requirement 5.2 - WHEN grib2io is not installed and the open_grib or
    open_sample_dataset method is called, THE GRIB2_Reader SHALL raise an ImportError
    with a message that includes the package name "grib2io" and a command to install it.
    """

    def _make_noaa_grib_instance(self):
        """Create a minimal NOAAGribForecastData subclass instance for testing."""
        from ufs2arco.sources import AWSGEFSArchive

        gefs = AWSGEFSArchive(
            t0={"start": "2020-01-01T00", "end": "2020-01-01T00", "freq": "6h"},
            fhr={"start": 0, "end": 0, "step": 6},
            member={"start": 0, "end": 0, "step": 1},
            variables=["t"],
            levels=[500],
        )
        return gefs

    def test_open_sample_dataset_raises_importerror_when_grib2io_missing(self):
        """open_sample_dataset should raise ImportError when grib2io is not installed."""
        gefs = self._make_noaa_grib_instance()

        # Patch the module-level _has_grib2io flag to simulate missing grib2io
        with patch(
            "ufs2arco.sources.noaa_grib_forecast._has_grib2io", False
        ):
            with pytest.raises(ImportError) as exc_info:
                gefs.open_sample_dataset(
                    dims={"t0": pd.Timestamp("2020-01-01T00"), "fhr": 0, "member": 0},
                    open_static_vars=True,
                    cache_dir="/tmp/test_cache",
                )

            error_msg = str(exc_info.value)
            assert "grib2io" in error_msg
            assert "pip install" in error_msg or "install" in error_msg.lower()

    def test_open_grib_raises_importerror_when_grib2io_missing(self):
        """open_grib should raise ImportError when grib2io is not installed."""
        gefs = self._make_noaa_grib_instance()

        with patch(
            "ufs2arco.sources.noaa_grib_forecast._has_grib2io", False
        ):
            with pytest.raises(ImportError) as exc_info:
                gefs.open_grib(
                    dims={"t0": pd.Timestamp("2020-01-01T00"), "fhr": 0, "member": 0},
                    file_suffix="a",
                    cache_dir="/tmp/test_cache",
                )

            error_msg = str(exc_info.value)
            assert "grib2io" in error_msg
            assert "pip install" in error_msg or "install" in error_msg.lower()

    def test_importerror_raised_before_data_processing(self):
        """ImportError should be raised before any data processing occurs.

        Validates: Requirement 5.4 - WHEN an ImportError is raised due to a missing
        dependency, THE system SHALL raise the error before performing any data
        processing for that operation.
        """
        gefs = self._make_noaa_grib_instance()

        # Patch _has_grib2io and also _open_local to verify it's never called
        with patch(
            "ufs2arco.sources.noaa_grib_forecast._has_grib2io", False
        ):
            with patch.object(gefs, "_open_local") as mock_open_local:
                with pytest.raises(ImportError):
                    gefs.open_sample_dataset(
                        dims={
                            "t0": pd.Timestamp("2020-01-01T00"),
                            "fhr": 0,
                            "member": 0,
                        },
                        open_static_vars=True,
                        cache_dir="/tmp/test_cache",
                    )
                # _open_local should never be called since ImportError is raised first
                mock_open_local.assert_not_called()

    def test_importerror_message_includes_install_command(self):
        """The ImportError message should include a pip install command."""
        gefs = self._make_noaa_grib_instance()

        with patch(
            "ufs2arco.sources.noaa_grib_forecast._has_grib2io", False
        ):
            with pytest.raises(ImportError, match=r"pip install grib2io"):
                gefs.open_sample_dataset(
                    dims={"t0": pd.Timestamp("2020-01-01T00"), "fhr": 0, "member": 0},
                    open_static_vars=True,
                )


class TestErrorHandling:
    """Test that invalid files and missing variables return None.

    Validates: Requirement 6.7 - IF a GRIB2 file cannot be read or a requested
    variable is not found, THEN THE GRIB2_Reader SHALL return None, matching the
    current error-handling behavior.
    """

    def _make_noaa_grib_instance(self):
        """Create a minimal NOAAGribForecastData subclass instance for testing."""
        from ufs2arco.sources import AWSGEFSArchive

        gefs = AWSGEFSArchive(
            t0={"start": "2020-01-01T00", "end": "2020-01-01T00", "freq": "6h"},
            fhr={"start": 0, "end": 0, "step": 6},
            member={"start": 0, "end": 0, "step": 1},
            variables=["t"],
            levels=[500],
        )
        return gefs

    def test_open_single_variable_returns_none_for_invalid_file(self):
        """_open_single_variable should return None when file cannot be read."""
        gefs = self._make_noaa_grib_instance()

        # Patch open_grib2_dataset to simulate a file read failure
        with patch(
            "ufs2arco.sources.noaa_grib_forecast.open_grib2_dataset",
            side_effect=Exception("Cannot read file"),
        ):
            result = gefs._open_single_variable(
                dims={"t0": pd.Timestamp("2020-01-01T00"), "fhr": 0, "member": 0},
                varname="t",
                file="/nonexistent/file.grib2",
            )
            assert result is None

    def test_open_single_variable_returns_none_when_dataset_is_none(self):
        """_open_single_variable should return None when open_grib2_dataset returns None."""
        gefs = self._make_noaa_grib_instance()

        # Patch open_grib2_dataset to return None (no matching messages)
        with patch(
            "ufs2arco.sources.noaa_grib_forecast.open_grib2_dataset",
            return_value=None,
        ):
            result = gefs._open_single_variable(
                dims={"t0": pd.Timestamp("2020-01-01T00"), "fhr": 0, "member": 0},
                varname="t",
                file="/some/file.grib2",
            )
            assert result is None

    def test_open_grib_returns_none_for_invalid_file(self):
        """open_grib should return None when the file cannot be located."""
        gefs = self._make_noaa_grib_instance()

        # Patch _open_local to return None (file not found)
        with patch.object(gefs, "_open_local", return_value=None):
            result = gefs.open_grib(
                dims={"t0": pd.Timestamp("2020-01-01T00"), "fhr": 0, "member": 0},
                file_suffix="a",
                cache_dir="/tmp/test_cache",
            )
            assert result is None

    def test_open_grib_returns_none_when_grib2io_reader_fails(self):
        """open_grib should return None when grib2io reader returns None."""
        gefs = self._make_noaa_grib_instance()

        # Patch _open_local to return a fake file path
        with patch.object(gefs, "_open_local", return_value="/tmp/fake.grib2"):
            # Patch open_grib2_dataset to return None
            with patch(
                "ufs2arco.sources.noaa_grib_forecast.open_grib2_dataset",
                return_value=None,
            ):
                result = gefs.open_grib(
                    dims={
                        "t0": pd.Timestamp("2020-01-01T00"),
                        "fhr": 0,
                        "member": 0,
                    },
                    file_suffix="a",
                    cache_dir="/tmp/test_cache",
                    filter_by_keys={"paramId": 130, "typeOfLevel": "isobaricInhPa"},
                )
                assert result is None

    def test_open_grib_returns_none_when_xr_open_dataset_fails(self):
        """open_grib should return None when xr.open_dataset raises an exception."""
        gefs = self._make_noaa_grib_instance()

        # Patch _open_local to return a fake file path
        with patch.object(gefs, "_open_local", return_value="/tmp/fake.grib2"):
            # Patch xr.open_dataset to raise an exception (no filter_by_keys path)
            with patch(
                "xarray.open_dataset",
                side_effect=Exception("Cannot open file"),
            ):
                result = gefs.open_grib(
                    dims={
                        "t0": pd.Timestamp("2020-01-01T00"),
                        "fhr": 0,
                        "member": 0,
                    },
                    file_suffix="a",
                    cache_dir="/tmp/test_cache",
                )
                assert result is None

    def test_open_sample_dataset_returns_empty_when_all_files_missing(self):
        """open_sample_dataset should return empty Dataset when files can't be found."""
        gefs = self._make_noaa_grib_instance()

        # Patch _open_local to return None for all files
        with patch.object(gefs, "_open_local", return_value=None):
            result = gefs.open_sample_dataset(
                dims={"t0": pd.Timestamp("2020-01-01T00"), "fhr": 0, "member": 0},
                open_static_vars=True,
                cache_dir="/tmp/test_cache",
            )
            # When files can't be found, we_got_the_data is False, returns empty Dataset
            assert isinstance(result, xr.Dataset)
            assert len(result.data_vars) == 0

    def test_open_sample_dataset_returns_empty_when_variable_not_found(self):
        """open_sample_dataset should return empty Dataset when variable not found in file."""
        gefs = self._make_noaa_grib_instance()

        # Patch _open_local to return a fake file path
        with patch.object(gefs, "_open_local", return_value="/tmp/fake.grib2"):
            # Patch _open_single_variable to return None (variable not found)
            with patch.object(gefs, "_open_single_variable", return_value=None):
                result = gefs.open_sample_dataset(
                    dims={
                        "t0": pd.Timestamp("2020-01-01T00"),
                        "fhr": 0,
                        "member": 0,
                    },
                    open_static_vars=True,
                    cache_dir="/tmp/test_cache",
                )
                # When variable not found, dsdict is cleared, returns empty Dataset
                assert isinstance(result, xr.Dataset)
                assert len(result.data_vars) == 0
