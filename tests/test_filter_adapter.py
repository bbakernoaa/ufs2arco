"""Unit tests for the FilterAdapter module."""

import sys
import os
import importlib.util

import pytest

# Import the module directly to avoid triggering the full ufs2arco package
# import chain which requires dependencies like cf_xarray
_module_path = os.path.join(
    os.path.dirname(__file__), "..", "ufs2arco", "sources", "_filter_adapter.py"
)
_spec = importlib.util.spec_from_file_location("_filter_adapter", _module_path)
_filter_adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_filter_adapter)

adapt_filter_keys = _filter_adapter.adapt_filter_keys
TYPE_OF_LEVEL_MAP = _filter_adapter.TYPE_OF_LEVEL_MAP
_map_type_of_level = _filter_adapter._map_type_of_level
_parse_step_range = _filter_adapter._parse_step_range


class TestAdaptFilterKeys:
    """Tests for the adapt_filter_keys function."""

    def test_paramid_ignored(self):
        """paramId should be ignored (not supported by grib2io)."""
        result = adapt_filter_keys({"paramId": 130})
        assert result == {}

    def test_type_of_level_surface(self):
        """typeOfLevel 'surface' maps to typeOfFirstFixedSurface=1."""
        result = adapt_filter_keys({"typeOfLevel": "surface"})
        assert result == {"typeOfFirstFixedSurface": 1}

    def test_type_of_level_isobaric(self):
        """typeOfLevel 'isobaricInhPa' maps to typeOfFirstFixedSurface=100."""
        result = adapt_filter_keys({"typeOfLevel": "isobaricInhPa"})
        assert result == {"typeOfFirstFixedSurface": 100}

    def test_type_of_level_height_above_ground(self):
        """typeOfLevel 'heightAboveGround' maps to typeOfFirstFixedSurface=103."""
        result = adapt_filter_keys({"typeOfLevel": "heightAboveGround"})
        assert result == {"typeOfFirstFixedSurface": 103}

    def test_type_of_level_mean_sea(self):
        """typeOfLevel 'meanSea' maps to typeOfFirstFixedSurface=101."""
        result = adapt_filter_keys({"typeOfLevel": "meanSea"})
        assert result == {"typeOfFirstFixedSurface": 101}

    def test_type_of_level_atmosphere(self):
        """typeOfLevel 'atmosphere' maps to typeOfFirstFixedSurface=10."""
        result = adapt_filter_keys({"typeOfLevel": "atmosphere"})
        assert result == {"typeOfFirstFixedSurface": 10}

    def test_type_of_level_cloud_layers(self):
        """Cloud layer typeOfLevel values map correctly."""
        assert adapt_filter_keys({"typeOfLevel": "lowCloudLayer"}) == {"typeOfFirstFixedSurface": 214}
        assert adapt_filter_keys({"typeOfLevel": "middleCloudLayer"}) == {"typeOfFirstFixedSurface": 224}
        assert adapt_filter_keys({"typeOfLevel": "highCloudLayer"}) == {"typeOfFirstFixedSurface": 234}

    def test_step_type_ignored(self):
        """stepType should be ignored (not supported by grib2io)."""
        result = adapt_filter_keys({"stepType": "instant"})
        assert result == {}

    def test_level_to_value_of_first_fixed_surface(self):
        """level maps to valueOfFirstFixedSurface."""
        result = adapt_filter_keys({"level": 2})
        assert result == {"valueOfFirstFixedSurface": 2}

    def test_step_range_parsing(self):
        """stepRange '5-6' maps to leadTime=(5, 6)."""
        result = adapt_filter_keys({"stepRange": "5-6"})
        assert result == {"leadTime": (5, 6)}

    def test_step_range_zero_start(self):
        """stepRange '0-3' maps to leadTime=(0, 3)."""
        result = adapt_filter_keys({"stepRange": "0-3"})
        assert result == {"leadTime": (0, 3)}

    def test_combined_filter_surface_accum(self):
        """Combined filter for accumulated surface variable."""
        fbk = {
            "shortName": "APCP",
            "stepType": "accum",
            "typeOfLevel": "surface",
            "stepRange": "5-6",
        }
        result = adapt_filter_keys(fbk)
        assert result == {
            "shortName": "APCP",
            "typeOfFirstFixedSurface": 1,
            "leadTime": (5, 6),
        }

    def test_combined_filter_height_above_ground_with_level(self):
        """Combined filter for height above ground with level."""
        fbk = {
            "shortName": "TMP",
            "typeOfLevel": "heightAboveGround",
            "level": 2,
        }
        result = adapt_filter_keys(fbk)
        assert result == {
            "shortName": "TMP",
            "typeOfFirstFixedSurface": 103,
            "valueOfFirstFixedSurface": 2,
        }

    def test_combined_filter_isobaric(self):
        """Combined filter for isobaric level variable."""
        fbk = {
            "shortName": "TMP",
            "typeOfLevel": "isobaricInhPa",
        }
        result = adapt_filter_keys(fbk)
        assert result == {
            "shortName": "TMP",
            "typeOfFirstFixedSurface": 100,
        }

    def test_empty_filter(self):
        """Empty filter_by_keys returns empty dict."""
        result = adapt_filter_keys({})
        assert result == {}

    def test_unknown_keys_passthrough(self):
        """Unknown keys are passed through directly."""
        result = adapt_filter_keys({"shortName": "t", "unknownKey": "value"})
        assert result == {"shortName": "t", "unknownKey": "value"}

    def test_unknown_type_of_level_passthrough(self):
        """Unknown typeOfLevel values are passed through to typeOfFirstFixedSurface."""
        result = adapt_filter_keys({"typeOfLevel": "unknownLevel"})
        assert result == {"typeOfFirstFixedSurface": "unknownLevel"}


class TestMapTypeOfLevel:
    """Tests for the _map_type_of_level helper."""

    def test_known_levels(self):
        """All known level types should return integer codes."""
        assert _map_type_of_level("surface") == 1
        assert _map_type_of_level("isobaricInhPa") == 100
        assert _map_type_of_level("heightAboveGround") == 103
        assert _map_type_of_level("meanSea") == 101
        assert _map_type_of_level("atmosphere") == 10
        assert _map_type_of_level("hybrid") == 105
        assert _map_type_of_level("depthBelowLand") == 106

    def test_unknown_level_returns_none(self):
        """Unknown level type should return None."""
        assert _map_type_of_level("nonExistentLevel") is None


class TestParseStepRange:
    """Tests for the _parse_step_range helper."""

    def test_valid_range(self):
        """Valid step range string should parse correctly."""
        assert _parse_step_range("5-6") == (5, 6)
        assert _parse_step_range("0-3") == (0, 3)
        assert _parse_step_range("12-24") == (12, 24)

    def test_invalid_format_no_dash(self):
        """String without dash should return None."""
        assert _parse_step_range("5") is None

    def test_invalid_format_multiple_dashes(self):
        """String with multiple dashes should return None."""
        assert _parse_step_range("1-2-3") is None

    def test_invalid_non_numeric(self):
        """Non-numeric parts should return None."""
        assert _parse_step_range("a-b") is None
        assert _parse_step_range("5-b") is None

    def test_non_string_input(self):
        """Non-string input should return None."""
        assert _parse_step_range(5) is None
        assert _parse_step_range(None) is None
