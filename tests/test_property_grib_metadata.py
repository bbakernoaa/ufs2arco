"""
Property-based test for GRIB metadata preservation.

**Feature: grib2io-xregrid-migration, Property 3: GRIB metadata preservation**

**Validates: Requirements 1.7**

For any GRIB2 message successfully read, the returned DataArray SHALL contain all
required metadata attributes (GRIB_paramId, GRIB_shortName, GRIB_cfVarName,
GRIB_name, GRIB_stepType, GRIB_typeOfLevel, long_name, units), with unavailable
attributes set to empty string.

This test validates that the _ensure_grib_metadata function always ensures all
required attributes are present on every DataArray in the Dataset.
"""

import os
import sys
import importlib.util

import numpy as np
import xarray as xr
from hypothesis import given, settings, assume
from hypothesis import strategies as st

# First, load the _filter_adapter module so it's available as a parent-less import
_sources_dir = os.path.join(os.path.dirname(__file__), "..", "ufs2arco", "sources")

_fa_path = os.path.join(_sources_dir, "_filter_adapter.py")
_fa_spec = importlib.util.spec_from_file_location("_filter_adapter", _fa_path)
_filter_adapter = importlib.util.module_from_spec(_fa_spec)
sys.modules["_filter_adapter"] = _filter_adapter
_fa_spec.loader.exec_module(_filter_adapter)

# Now load _grib2io_reader, patching the relative import to use our loaded module
_module_path = os.path.join(_sources_dir, "_grib2io_reader.py")
_spec = importlib.util.spec_from_file_location("_grib2io_reader", _module_path)
_grib2io_reader = importlib.util.module_from_spec(_spec)
sys.modules["_grib2io_reader"] = _grib2io_reader

# Read and exec the module source with the relative import replaced
with open(_module_path) as f:
    _source = f.read().replace(
        "from ._filter_adapter import adapt_filter_keys",
        "from _filter_adapter import adapt_filter_keys",
    )
exec(compile(_source, _module_path, "exec"), _grib2io_reader.__dict__)

_ensure_grib_metadata = _grib2io_reader._ensure_grib_metadata
REQUIRED_GRIB_ATTRS = _grib2io_reader.REQUIRED_GRIB_ATTRS


# --- Strategies ---

# Strategy for variable names: valid Python identifiers that look like GRIB variable names
variable_name_strategy = st.from_regex(r"[a-z][a-z0-9_]{0,15}", fullmatch=True)

# Strategy for attribute values: strings or integers (common GRIB metadata types)
attr_value_strategy = st.one_of(
    st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("L", "N", "P"))),
    st.integers(min_value=0, max_value=999999),
)

# Strategy for generating a subset of REQUIRED_GRIB_ATTRS to pre-populate
# (simulates grib2io providing some but not all attributes)
existing_attrs_strategy = st.dictionaries(
    keys=st.sampled_from(list(REQUIRED_GRIB_ATTRS)),
    values=attr_value_strategy,
    min_size=0,
    max_size=len(REQUIRED_GRIB_ATTRS),
)

# Strategy for extra (non-required) attributes that should be preserved
extra_attrs_strategy = st.dictionaries(
    keys=st.from_regex(r"extra_[a-z]{1,10}", fullmatch=True),
    values=attr_value_strategy,
    min_size=0,
    max_size=5,
)

# Strategy for filter_by_keys dictionaries
filter_by_keys_strategy = st.fixed_dictionaries({}, optional={
    "paramId": st.integers(min_value=1, max_value=999999),
    "typeOfLevel": st.sampled_from([
        "isobaricInhPa", "surface", "heightAboveGround",
        "meanSea", "depthBelowLandLayer", "tropopause",
    ]),
    "stepType": st.sampled_from([
        "instant", "accum", "avg", "max", "min", "diff",
    ]),
})


def build_dataset(var_names, attrs_per_var):
    """Build an xarray Dataset with given variable names and attributes."""
    data_vars = {}
    for var_name, attrs in zip(var_names, attrs_per_var):
        da = xr.DataArray(
            data=np.random.rand(3, 4),
            dims=["latitude", "longitude"],
            attrs=attrs,
        )
        data_vars[var_name] = da
    return xr.Dataset(data_vars)


# Strategy for generating a complete Dataset with 1-4 variables
@st.composite
def dataset_strategy(draw):
    """Generate a random xarray Dataset with various variable names and attributes."""
    num_vars = draw(st.integers(min_value=1, max_value=4))
    var_names = draw(
        st.lists(
            variable_name_strategy,
            min_size=num_vars,
            max_size=num_vars,
            unique=True,
        )
    )
    attrs_per_var = []
    for _ in range(num_vars):
        existing = draw(existing_attrs_strategy)
        extra = draw(extra_attrs_strategy)
        combined = {**existing, **extra}
        attrs_per_var.append(combined)

    return build_dataset(var_names, attrs_per_var), attrs_per_var


# --- Property Tests ---


class TestGribMetadataPreservationProperty:
    """
    Property 3: GRIB metadata preservation

    **Validates: Requirements 1.7**

    For any GRIB2 message successfully read, the returned DataArray SHALL contain
    all required metadata attributes (GRIB_paramId, GRIB_shortName, GRIB_cfVarName,
    GRIB_name, GRIB_stepType, GRIB_typeOfLevel, long_name, units), with unavailable
    attributes set to empty string.
    """

    @settings(max_examples=100)
    @given(
        ds_and_attrs=dataset_strategy(),
        filter_by_keys=filter_by_keys_strategy,
    )
    def test_all_required_attrs_present_after_ensure(self, ds_and_attrs, filter_by_keys):
        """
        After _ensure_grib_metadata, every DataArray in the Dataset SHALL
        contain all REQUIRED_GRIB_ATTRS.

        **Validates: Requirements 1.7**
        """
        xds, _ = ds_and_attrs
        result = _ensure_grib_metadata(xds, filter_by_keys)

        for var_name in result.data_vars:
            attrs = result[var_name].attrs
            for required_attr in REQUIRED_GRIB_ATTRS:
                assert required_attr in attrs, (
                    f"Required attribute '{required_attr}' missing from "
                    f"variable '{var_name}' after _ensure_grib_metadata"
                )

    @settings(max_examples=100)
    @given(
        ds_and_attrs=dataset_strategy(),
        filter_by_keys=filter_by_keys_strategy,
    )
    def test_existing_attrs_not_overwritten(self, ds_and_attrs, filter_by_keys):
        """
        Existing attributes on DataArrays SHALL NOT be overwritten by
        _ensure_grib_metadata. Pre-existing values must be preserved.

        **Validates: Requirements 1.7**
        """
        xds, original_attrs_list = ds_and_attrs

        # Record original attribute values before calling _ensure_grib_metadata
        original_values = {}
        for var_name, orig_attrs in zip(xds.data_vars, original_attrs_list):
            original_values[var_name] = dict(orig_attrs)

        result = _ensure_grib_metadata(xds, filter_by_keys)

        for var_name in result.data_vars:
            result_attrs = result[var_name].attrs
            for attr_key, attr_val in original_values[var_name].items():
                assert attr_key in result_attrs, (
                    f"Original attribute '{attr_key}' was removed from "
                    f"variable '{var_name}'"
                )
                assert result_attrs[attr_key] == attr_val, (
                    f"Original attribute '{attr_key}' on variable '{var_name}' "
                    f"was overwritten: expected {attr_val!r}, got {result_attrs[attr_key]!r}"
                )

    @settings(max_examples=100)
    @given(
        ds_and_attrs=dataset_strategy(),
        filter_by_keys=filter_by_keys_strategy,
    )
    def test_missing_attrs_set_to_empty_string(self, ds_and_attrs, filter_by_keys):
        """
        Any required attribute that was NOT present before calling
        _ensure_grib_metadata (and cannot be inferred from filter_by_keys)
        SHALL be set to an empty string.

        **Validates: Requirements 1.7**
        """
        xds, original_attrs_list = ds_and_attrs

        # Determine which attrs were originally missing per variable
        originally_missing = {}
        for var_name, orig_attrs in zip(xds.data_vars, original_attrs_list):
            missing = set()
            for attr_name in REQUIRED_GRIB_ATTRS:
                if attr_name not in orig_attrs:
                    missing.add(attr_name)
            originally_missing[var_name] = missing

        result = _ensure_grib_metadata(xds, filter_by_keys)

        for var_name in result.data_vars:
            result_attrs = result[var_name].attrs
            for attr_name in originally_missing[var_name]:
                # Attribute may have been inferred from filter_by_keys or defaults
                # GRIB_typeOfLevel from typeOfLevel, GRIB_stepType from stepType,
                # GRIB_shortName from shortName, GRIB_cfVarName defaults to var_name
                inferred_from_filter = (
                    (attr_name == "GRIB_typeOfLevel" and "typeOfLevel" in filter_by_keys)
                    or (attr_name == "GRIB_stepType" and "stepType" in filter_by_keys)
                    or (attr_name == "GRIB_shortName" and "shortName" in filter_by_keys)
                    or (attr_name == "GRIB_cfVarName")  # always defaults to var_name
                    or (attr_name == "GRIB_shortName")  # defaults to var_name when no shortName
                )
                if not inferred_from_filter:
                    assert result_attrs[attr_name] == "", (
                        f"Missing attribute '{attr_name}' on variable '{var_name}' "
                        f"should be empty string, got {result_attrs[attr_name]!r}"
                    )

    @settings(max_examples=100)
    @given(
        ds_and_attrs=dataset_strategy(),
        filter_by_keys=filter_by_keys_strategy,
    )
    def test_filter_by_keys_inferred_attrs_have_correct_values(self, ds_and_attrs, filter_by_keys):
        """
        When filter_by_keys contains paramId, typeOfLevel, or stepType, and
        the corresponding GRIB attribute was not already present, the function
        SHALL set the attribute to the value from filter_by_keys.

        **Validates: Requirements 1.7**
        """
        xds, original_attrs_list = ds_and_attrs

        result = _ensure_grib_metadata(xds, filter_by_keys)

        for var_name, orig_attrs in zip(result.data_vars, original_attrs_list):
            result_attrs = result[var_name].attrs

            # GRIB_typeOfLevel inferred from filter_by_keys["typeOfLevel"]
            if "typeOfLevel" in filter_by_keys and "GRIB_typeOfLevel" not in orig_attrs:
                assert result_attrs["GRIB_typeOfLevel"] == filter_by_keys["typeOfLevel"]

            # GRIB_stepType inferred from filter_by_keys["stepType"]
            if "stepType" in filter_by_keys and "GRIB_stepType" not in orig_attrs:
                assert result_attrs["GRIB_stepType"] == filter_by_keys["stepType"]

            # GRIB_shortName inferred from filter_by_keys["shortName"]
            if "shortName" in filter_by_keys and "GRIB_shortName" not in orig_attrs:
                assert result_attrs["GRIB_shortName"] == filter_by_keys["shortName"]

    @settings(max_examples=100)
    @given(
        ds_and_attrs=dataset_strategy(),
        filter_by_keys=filter_by_keys_strategy,
    )
    def test_extra_attrs_preserved(self, ds_and_attrs, filter_by_keys):
        """
        Non-required attributes (extra_* attributes) that exist on DataArrays
        SHALL be preserved unchanged after _ensure_grib_metadata.

        **Validates: Requirements 1.7**
        """
        xds, original_attrs_list = ds_and_attrs

        result = _ensure_grib_metadata(xds, filter_by_keys)

        for var_name, orig_attrs in zip(result.data_vars, original_attrs_list):
            result_attrs = result[var_name].attrs
            for attr_key, attr_val in orig_attrs.items():
                if attr_key.startswith("extra_"):
                    assert attr_key in result_attrs, (
                        f"Extra attribute '{attr_key}' was removed from "
                        f"variable '{var_name}'"
                    )
                    assert result_attrs[attr_key] == attr_val, (
                        f"Extra attribute '{attr_key}' on variable '{var_name}' "
                        f"was modified: expected {attr_val!r}, got {result_attrs[attr_key]!r}"
                    )
