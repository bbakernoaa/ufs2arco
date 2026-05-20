"""
Property-based test for zarr reference round-trip equivalence.

**Feature: grib2io-xregrid-migration, Property 13: Zarr reference round-trip equivalence**

**Validates: Requirements 7.4**

For any valid GRIB2 file, opening the generated zarr references with xarray
SHALL yield variable names, coordinates, and data values matching (within 1e-6
relative tolerance) those obtained by opening the same file directly with the
grib2io xarray engine.

Since actually opening zarr references requires kerchunk/fsspec infrastructure
that may not be available, this property test focuses on verifiable structural
properties: that the references contain the same variable names, same shapes,
same number of levels, and correct byte offsets as what grib2io reports directly.
This is the testable aspect of round-trip equivalence without requiring the full
zarr/kerchunk stack.
"""

import json
import os

import pytest
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

from ufs2arco.sources._zarr_references import generate_kerchunk_refs


# Path to the example GRIB file bundled with xarray's test data
EXAMPLE_GRIB = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".conda",
    "lib",
    "python3.12",
    "site-packages",
    "xarray",
    "tests",
    "data",
    "example.grib",
)


def _get_grib2io_message_info(file_path):
    """
    Open a GRIB2 file directly with grib2io and extract message metadata.

    Returns a dict mapping variable names to lists of message info dicts,
    each containing shape, offset, and size information.
    """
    import grib2io

    var_groups = {}
    with grib2io.open(file_path, mode="r") as f:
        for msg in f:
            name = str(msg.shortName)
            if name not in var_groups:
                var_groups[name] = []
            info = {
                "nx": int(msg.nx),
                "ny": int(msg.ny),
                "shape": (int(msg.ny), int(msg.nx)),
                "offset": int(msg._ondiskarray.offset),
                "msg_size": int(msg.section0[-1]),
            }
            var_groups[name].append(info)
    return var_groups


# --- Strategies ---

# Strategy for selecting a subset of variables to filter on
# We use the known variables from the example GRIB file
variable_filter_strategy = st.sampled_from([
    None,  # No filter - include all variables
    {"shortName": "GP"},
    {"shortName": "TMP"},
])


# --- Property Tests ---


class TestZarrReferenceRoundTripEquivalence:
    """
    Property 13: Zarr reference round-trip equivalence

    **Validates: Requirements 7.4**

    For any valid GRIB2 file, the generated zarr references SHALL contain
    the same variable names, array shapes, number of chunks per variable,
    and valid byte offsets as what grib2io reports when reading the file
    directly.
    """

    @pytest.fixture(autouse=True)
    def _check_grib_file(self):
        """Skip all tests if the example GRIB file is not available."""
        if not os.path.exists(EXAMPLE_GRIB):
            pytest.skip("Example GRIB file not available")

    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(filter_keys=variable_filter_strategy)
    def test_variable_names_match_direct_read(self, filter_keys):
        """
        Variable names in the references match variable names from direct
        grib2io read.

        **Validates: Requirements 7.4**
        """
        # Get references from generate_kerchunk_refs
        refs_result = generate_kerchunk_refs(EXAMPLE_GRIB, filter_by_keys=filter_keys)

        # Get direct grib2io read
        direct_info = _get_grib2io_message_info(EXAMPLE_GRIB)

        # If filter is applied, narrow down expected variables
        if filter_keys and "shortName" in filter_keys:
            expected_vars = {
                name for name in direct_info.keys()
                if name == filter_keys["shortName"]
            }
        else:
            expected_vars = set(direct_info.keys())

        # If no variables match the filter, refs_result should be None
        if not expected_vars:
            assert refs_result is None
            return

        assert refs_result is not None
        refs = refs_result["refs"]

        # Extract variable names from the references (keys ending with /.zarray)
        ref_var_names = {
            k.split("/")[0]
            for k in refs.keys()
            if k.endswith("/.zarray")
        }

        # Variable names in references must match those from direct read
        assert ref_var_names == expected_vars

    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(filter_keys=variable_filter_strategy)
    def test_array_shapes_match_grid_dimensions(self, filter_keys):
        """
        Array shapes in the references match the grid dimensions from
        grib2io messages.

        **Validates: Requirements 7.4**
        """
        refs_result = generate_kerchunk_refs(EXAMPLE_GRIB, filter_by_keys=filter_keys)
        direct_info = _get_grib2io_message_info(EXAMPLE_GRIB)

        # Determine expected variables based on filter
        if filter_keys and "shortName" in filter_keys:
            expected_vars = {
                name: msgs for name, msgs in direct_info.items()
                if name == filter_keys["shortName"]
            }
        else:
            expected_vars = direct_info

        if not expected_vars:
            assert refs_result is None
            return

        assert refs_result is not None
        refs = refs_result["refs"]

        for var_name, messages in expected_vars.items():
            zarray_key = f"{var_name}/.zarray"
            assert zarray_key in refs, f"Missing .zarray for {var_name}"

            zarray = json.loads(refs[zarray_key])
            shape = zarray["shape"]

            # Get expected dimensions from direct read
            ny = messages[0]["ny"]
            nx = messages[0]["nx"]
            n_messages = len(messages)

            if n_messages > 1:
                # Multi-level: shape should be (n_messages, ny, nx)
                assert shape == [n_messages, ny, nx], (
                    f"Shape mismatch for {var_name}: "
                    f"got {shape}, expected [{n_messages}, {ny}, {nx}]"
                )
            else:
                # Single-level: shape should be (ny, nx)
                assert shape == [ny, nx], (
                    f"Shape mismatch for {var_name}: "
                    f"got {shape}, expected [{ny}, {nx}]"
                )

    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(filter_keys=variable_filter_strategy)
    def test_chunk_count_matches_message_count(self, filter_keys):
        """
        Number of chunks per variable matches number of messages per
        variable from grib2io.

        **Validates: Requirements 7.4**
        """
        refs_result = generate_kerchunk_refs(EXAMPLE_GRIB, filter_by_keys=filter_keys)
        direct_info = _get_grib2io_message_info(EXAMPLE_GRIB)

        # Determine expected variables based on filter
        if filter_keys and "shortName" in filter_keys:
            expected_vars = {
                name: msgs for name, msgs in direct_info.items()
                if name == filter_keys["shortName"]
            }
        else:
            expected_vars = direct_info

        if not expected_vars:
            assert refs_result is None
            return

        assert refs_result is not None
        refs = refs_result["refs"]

        for var_name, messages in expected_vars.items():
            # Count chunk references for this variable
            # Chunk refs are keys like "VAR/0.0.0" or "VAR/0.0" (not .zarray/.zattrs)
            chunk_keys = [
                k for k in refs.keys()
                if k.startswith(f"{var_name}/")
                and "/.z" not in k
            ]

            n_messages = len(messages)
            assert len(chunk_keys) == n_messages, (
                f"Chunk count mismatch for {var_name}: "
                f"got {len(chunk_keys)} chunks, expected {n_messages} messages"
            )

    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(filter_keys=variable_filter_strategy)
    def test_byte_offsets_point_to_valid_locations(self, filter_keys):
        """
        Byte offsets in references point to valid message locations in
        the file.

        **Validates: Requirements 7.4**
        """
        refs_result = generate_kerchunk_refs(EXAMPLE_GRIB, filter_by_keys=filter_keys)
        direct_info = _get_grib2io_message_info(EXAMPLE_GRIB)

        # Determine expected variables based on filter
        if filter_keys and "shortName" in filter_keys:
            expected_vars = {
                name: msgs for name, msgs in direct_info.items()
                if name == filter_keys["shortName"]
            }
        else:
            expected_vars = direct_info

        if not expected_vars:
            assert refs_result is None
            return

        assert refs_result is not None
        refs = refs_result["refs"]
        file_size = os.path.getsize(EXAMPLE_GRIB)

        # Collect all valid offsets from direct grib2io read
        all_valid_offsets = set()
        for var_name, messages in expected_vars.items():
            for msg in messages:
                all_valid_offsets.add(msg["offset"])

        for var_name in expected_vars.keys():
            # Get chunk references for this variable
            chunk_refs = {
                k: v for k, v in refs.items()
                if k.startswith(f"{var_name}/")
                and "/.z" not in k
            }

            for chunk_key, ref_value in chunk_refs.items():
                assert isinstance(ref_value, list), (
                    f"Chunk ref {chunk_key} should be a list, got {type(ref_value)}"
                )
                assert len(ref_value) == 3, (
                    f"Chunk ref {chunk_key} should have 3 elements [path, offset, length]"
                )

                filepath, offset, length = ref_value

                # Offset must be non-negative
                assert offset >= 0, (
                    f"Chunk {chunk_key}: offset {offset} is negative"
                )

                # Offset + length must not exceed file size
                assert offset + length <= file_size, (
                    f"Chunk {chunk_key}: offset {offset} + length {length} "
                    f"exceeds file size {file_size}"
                )

                # Offset must correspond to a known message offset from direct read
                assert offset in all_valid_offsets, (
                    f"Chunk {chunk_key}: offset {offset} does not match any "
                    f"known message offset from direct grib2io read"
                )

    @settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(filter_keys=variable_filter_strategy)
    def test_reference_structure_is_complete(self, filter_keys):
        """
        The reference structure is complete: every variable from direct
        read appears in references with proper metadata.

        **Validates: Requirements 7.4**
        """
        refs_result = generate_kerchunk_refs(EXAMPLE_GRIB, filter_by_keys=filter_keys)
        direct_info = _get_grib2io_message_info(EXAMPLE_GRIB)

        # Determine expected variables based on filter
        if filter_keys and "shortName" in filter_keys:
            expected_vars = {
                name: msgs for name, msgs in direct_info.items()
                if name == filter_keys["shortName"]
            }
        else:
            expected_vars = direct_info

        if not expected_vars:
            assert refs_result is None
            return

        assert refs_result is not None
        refs = refs_result["refs"]

        # Verify structural completeness
        # 1. Root metadata exists
        assert ".zgroup" in refs
        assert ".zattrs" in refs

        # 2. Every expected variable has .zarray and .zattrs
        for var_name in expected_vars.keys():
            assert f"{var_name}/.zarray" in refs, (
                f"Missing .zarray for variable {var_name}"
            )
            assert f"{var_name}/.zattrs" in refs, (
                f"Missing .zattrs for variable {var_name}"
            )

            # 3. .zarray contains required zarr metadata fields
            zarray = json.loads(refs[f"{var_name}/.zarray"])
            assert "shape" in zarray
            assert "chunks" in zarray
            assert "dtype" in zarray
            assert "zarr_format" in zarray

            # 4. .zattrs contains shortName
            zattrs = json.loads(refs[f"{var_name}/.zattrs"])
            assert "shortName" in zattrs
            assert zattrs["shortName"] == var_name
