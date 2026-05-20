"""
Property-based test for FilterAdapter filter correctness.

**Feature: grib2io-xregrid-migration, Property 1: Filter correctness**

**Validates: Requirements 1.2, 1.3**

For any valid GRIB2 file and any filter_by_keys dictionary (including stepRange
filters), all GRIB2 messages in the returned Dataset SHALL have metadata matching
every key-value pair in the filter.

This test validates that the FilterAdapter's `adapt_filter_keys` function correctly
translates all cfgrib-style filter keys to grib2io format.
"""

import os
import importlib.util

from hypothesis import given, settings, assume
from hypothesis import strategies as st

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
_parse_step_range = _filter_adapter._parse_step_range


# --- Strategies ---

# Strategy for paramId: valid WMO parameter IDs (positive integers)
param_id_strategy = st.integers(min_value=1, max_value=999999)

# Strategy for typeOfLevel: draw from known level type names
type_of_level_strategy = st.sampled_from(list(TYPE_OF_LEVEL_MAP.keys()))

# Strategy for stepType: common cfgrib step types
step_type_strategy = st.sampled_from([
    "instant", "accum", "avg", "max", "min", "diff",
])

# Strategy for level: non-negative integers representing level values
level_strategy = st.integers(min_value=0, max_value=100000)

# Strategy for stepRange: "{start}-{end}" format with valid non-negative integers
# where start <= end (realistic accumulation periods)
step_range_strategy = st.tuples(
    st.integers(min_value=0, max_value=999),
    st.integers(min_value=0, max_value=999),
).map(lambda t: f"{min(t[0], t[1])}-{max(t[0], t[1])}")


# Strategy for generating random filter_by_keys dictionaries with various
# combinations of the supported keys
def filter_by_keys_strategy():
    """Generate random filter_by_keys dictionaries with various key combinations."""
    return st.fixed_dictionaries({}, optional={
        "paramId": param_id_strategy,
        "typeOfLevel": type_of_level_strategy,
        "stepType": step_type_strategy,
        "level": level_strategy,
        "stepRange": step_range_strategy,
    }).filter(lambda d: len(d) > 0)  # Ensure at least one key is present


# --- Property Tests ---


class TestFilterCorrectnessProperty:
    """
    Property 1: Filter correctness

    **Validates: Requirements 1.2, 1.3**

    For any valid filter_by_keys dictionary, adapt_filter_keys SHALL produce
    a grib2io-compatible filters dict with correctly translated keys.
    """

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_paramid_always_ignored(self, filter_dict):
        """paramId in input is always ignored (not supported by grib2io)."""
        result = adapt_filter_keys(filter_dict)

        # paramId should never appear in the output
        assert "paramId" not in result

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_type_of_level_always_maps_to_type_of_first_fixed_surface(self, filter_dict):
        """typeOfLevel in input always maps to typeOfFirstFixedSurface in output."""
        result = adapt_filter_keys(filter_dict)

        if "typeOfLevel" in filter_dict:
            assert "typeOfFirstFixedSurface" in result
            # The mapped value should be the integer from TYPE_OF_LEVEL_MAP
            expected_code = TYPE_OF_LEVEL_MAP[filter_dict["typeOfLevel"]]
            assert result["typeOfFirstFixedSurface"] == expected_code

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_step_type_always_ignored(self, filter_dict):
        """stepType in input is always ignored (not supported by grib2io)."""
        result = adapt_filter_keys(filter_dict)

        # stepType should never appear in the output
        assert "stepType" not in result

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_level_always_maps_to_value_of_first_fixed_surface(self, filter_dict):
        """level in input always maps to valueOfFirstFixedSurface in output."""
        result = adapt_filter_keys(filter_dict)

        if "level" in filter_dict:
            assert "valueOfFirstFixedSurface" in result
            assert result["valueOfFirstFixedSurface"] == filter_dict["level"]

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_step_range_always_parsed_to_lead_time_tuple(self, filter_dict):
        """
        stepRange in input always maps to leadTime as a (start, end) tuple.

        **Validates: Requirements 1.3**

        The stepRange format "{start}-{end}" SHALL always be parsed into a
        valid (start, end) integer tuple for leadTime filtering.
        """
        result = adapt_filter_keys(filter_dict)

        if "stepRange" in filter_dict:
            assert "leadTime" in result
            lead_time = result["leadTime"]
            # Must be a tuple of two integers
            assert isinstance(lead_time, tuple)
            assert len(lead_time) == 2
            assert isinstance(lead_time[0], int)
            assert isinstance(lead_time[1], int)
            # Both values must be non-negative
            assert lead_time[0] >= 0
            assert lead_time[1] >= 0

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_step_range_values_match_input(self, filter_dict):
        """
        The leadTime tuple values match the parsed start and end from stepRange.

        **Validates: Requirements 1.3**
        """
        result = adapt_filter_keys(filter_dict)

        if "stepRange" in filter_dict:
            step_range = filter_dict["stepRange"]
            parts = step_range.split("-")
            expected_start = int(parts[0])
            expected_end = int(parts[1])
            assert result["leadTime"] == (expected_start, expected_end)

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_output_contains_only_grib2io_keys(self, filter_dict):
        """
        The output dict never contains cfgrib-style keys that should have
        been translated. It should only contain grib2io-compatible keys.
        """
        result = adapt_filter_keys(filter_dict)

        # These cfgrib keys should never appear in the output
        assert "typeOfLevel" not in result
        assert "level" not in result
        # stepRange should not appear if it was successfully parsed
        if "stepRange" in filter_dict:
            assert "stepRange" not in result

    @settings(max_examples=100)
    @given(filter_dict=filter_by_keys_strategy())
    def test_output_key_count_matches_input(self, filter_dict):
        """
        Each input key produces exactly one output key (1:1 mapping),
        except paramId and stepType which are ignored.
        """
        result = adapt_filter_keys(filter_dict)
        # paramId and stepType are ignored
        ignored_count = sum(1 for k in filter_dict if k in ("paramId", "stepType"))
        expected_count = len(filter_dict) - ignored_count
        assert len(result) == expected_count

    @settings(max_examples=100)
    @given(
        type_of_level=type_of_level_strategy,
        level=level_strategy,
        step_range=step_range_strategy,
    )
    def test_full_filter_dict_translation(
        self, type_of_level, level, step_range
    ):
        """
        A complete filter_by_keys dict with all supported keys always
        produces a valid grib2io filters dict with all expected keys present.
        paramId and stepType are ignored since grib2io doesn't support them.

        **Validates: Requirements 1.2, 1.3**
        """
        filter_dict = {
            "shortName": "TMP",
            "typeOfLevel": type_of_level,
            "level": level,
            "stepRange": step_range,
        }
        result = adapt_filter_keys(filter_dict)

        # All expected grib2io keys must be present
        assert "shortName" in result
        assert "typeOfFirstFixedSurface" in result
        assert "valueOfFirstFixedSurface" in result
        assert "leadTime" in result

        # Values are correct
        assert result["shortName"] == "TMP"
        assert result["typeOfFirstFixedSurface"] == TYPE_OF_LEVEL_MAP[type_of_level]
        assert result["valueOfFirstFixedSurface"] == level
        assert isinstance(result["leadTime"], tuple)
        assert len(result["leadTime"]) == 2
