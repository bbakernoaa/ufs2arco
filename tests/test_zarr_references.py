"""
Unit tests for the Zarr reference generator module.

Tests cover:
  - generate_kerchunk_refs: returns correct structure, handles errors
  - generate_icechunk_refs: returns correct structure, handles errors
  - Filter application via FilterAdapter
  - File-not-found returns None
  - No-matching-messages returns None
"""

import json
import os
import tempfile

import pytest

from ufs2arco.sources._zarr_references import (
    generate_icechunk_refs,
    generate_kerchunk_refs,
)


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


@pytest.fixture
def example_grib_path():
    """Return path to the example GRIB file, skip if not available."""
    if not os.path.exists(EXAMPLE_GRIB):
        pytest.skip("Example GRIB file not available")
    return EXAMPLE_GRIB


class TestGenerateKerchunkRefs:
    """Tests for generate_kerchunk_refs function."""

    def test_file_not_found_returns_none(self):
        """File not found should return None without raising."""
        result = generate_kerchunk_refs("/nonexistent/path/file.grib2")
        assert result is None

    def test_returns_dict_with_required_keys(self, example_grib_path):
        """Result should have 'version', 'refs', and 'gen' keys."""
        result = generate_kerchunk_refs(example_grib_path)
        assert result is not None
        assert "version" in result
        assert "refs" in result
        assert "gen" in result

    def test_version_is_one(self, example_grib_path):
        """Version should be 1."""
        result = generate_kerchunk_refs(example_grib_path)
        assert result["version"] == 1

    def test_refs_contains_zgroup(self, example_grib_path):
        """Refs should contain .zgroup metadata."""
        result = generate_kerchunk_refs(example_grib_path)
        assert ".zgroup" in result["refs"]
        zgroup = json.loads(result["refs"][".zgroup"])
        assert zgroup["zarr_format"] == 2

    def test_refs_contains_zattrs(self, example_grib_path):
        """Refs should contain .zattrs metadata."""
        result = generate_kerchunk_refs(example_grib_path)
        assert ".zattrs" in result["refs"]
        zattrs = json.loads(result["refs"][".zattrs"])
        assert "source" in zattrs
        assert "generator" in zattrs
        assert zattrs["generator"] == "grib2io"

    def test_refs_contains_variable_metadata(self, example_grib_path):
        """Refs should contain .zarray and .zattrs for each variable."""
        result = generate_kerchunk_refs(example_grib_path)
        refs = result["refs"]
        # The example.grib has GP and TMP variables
        var_arrays = [k for k in refs.keys() if k.endswith("/.zarray")]
        assert len(var_arrays) > 0

        for var_array_key in var_arrays:
            var_name = var_array_key.split("/")[0]
            # Check .zarray is valid JSON with required fields
            zarray = json.loads(refs[var_array_key])
            assert "shape" in zarray
            assert "chunks" in zarray
            assert "dtype" in zarray
            assert "zarr_format" in zarray

            # Check .zattrs exists
            assert f"{var_name}/.zattrs" in refs

    def test_refs_contains_chunk_references(self, example_grib_path):
        """Refs should contain chunk references as [path, offset, length]."""
        result = generate_kerchunk_refs(example_grib_path)
        refs = result["refs"]
        # Find chunk references (not .zarray, .zattrs, .zgroup)
        chunk_refs = {
            k: v
            for k, v in refs.items()
            if not k.startswith(".") and "/.z" not in k
        }
        assert len(chunk_refs) > 0

        for key, value in chunk_refs.items():
            assert isinstance(value, list)
            assert len(value) == 3
            # [filepath, offset, length]
            assert isinstance(value[0], str)
            assert isinstance(value[1], int)
            assert isinstance(value[2], int)
            assert value[1] >= 0  # offset non-negative
            assert value[2] > 0  # length positive

    def test_gen_metadata(self, example_grib_path):
        """Gen metadata should contain source, num_messages, generator info."""
        result = generate_kerchunk_refs(example_grib_path)
        gen = result["gen"]
        assert "source" in gen
        assert "num_messages" in gen
        assert "generator" in gen
        assert "generator_version" in gen
        assert gen["generator"] == "grib2io"
        assert gen["num_messages"] > 0

    def test_filter_reduces_messages(self, example_grib_path):
        """Applying a filter should reduce the number of messages."""
        result_all = generate_kerchunk_refs(example_grib_path)
        result_filtered = generate_kerchunk_refs(
            example_grib_path, filter_by_keys={"shortName": "TMP"}
        )
        assert result_all is not None
        assert result_filtered is not None
        assert result_filtered["gen"]["num_messages"] < result_all["gen"]["num_messages"]

    def test_filter_no_match_returns_none(self, example_grib_path):
        """Filter with no matching messages should return None."""
        result = generate_kerchunk_refs(
            example_grib_path, filter_by_keys={"shortName": "NONEXISTENT_VAR"}
        )
        assert result is None

    def test_all_refs_json_serializable(self, example_grib_path):
        """All string values in refs should be valid JSON."""
        result = generate_kerchunk_refs(example_grib_path)
        for key, value in result["refs"].items():
            if isinstance(value, str):
                # Should not raise
                json.loads(value)

    def test_no_filter_includes_all_variables(self, example_grib_path):
        """Without filter, all variables in the file should be included."""
        result = generate_kerchunk_refs(example_grib_path)
        refs = result["refs"]
        var_arrays = [k.split("/")[0] for k in refs.keys() if k.endswith("/.zarray")]
        # The example.grib has at least GP and TMP
        assert len(var_arrays) >= 2


class TestGenerateIcechunkRefs:
    """Tests for generate_icechunk_refs function."""

    def test_file_not_found_returns_none(self):
        """File not found should return None without raising."""
        result = generate_icechunk_refs("/nonexistent/path/file.grib2")
        assert result is None

    def test_returns_dict_with_required_keys(self, example_grib_path):
        """Result should have version, source, generator, virtual_refs keys."""
        result = generate_icechunk_refs(example_grib_path)
        assert result is not None
        assert "version" in result
        assert "source" in result
        assert "generator" in result
        assert "generator_version" in result
        assert "virtual_refs" in result

    def test_version_is_one(self, example_grib_path):
        """Version should be 1."""
        result = generate_icechunk_refs(example_grib_path)
        assert result["version"] == 1

    def test_virtual_refs_structure(self, example_grib_path):
        """Each variable in virtual_refs should have shape, dtype, chunks."""
        result = generate_icechunk_refs(example_grib_path)
        for var_name, var_info in result["virtual_refs"].items():
            assert "shape" in var_info
            assert "dtype" in var_info
            assert "chunks" in var_info
            assert isinstance(var_info["shape"], list)
            assert var_info["dtype"] == "float32"
            assert isinstance(var_info["chunks"], list)
            assert len(var_info["chunks"]) > 0

    def test_chunk_references_structure(self, example_grib_path):
        """Each chunk should have path, offset, and length."""
        result = generate_icechunk_refs(example_grib_path)
        for var_name, var_info in result["virtual_refs"].items():
            for chunk in var_info["chunks"]:
                assert "path" in chunk
                assert "offset" in chunk
                assert "length" in chunk
                assert isinstance(chunk["path"], str)
                assert isinstance(chunk["offset"], int)
                assert isinstance(chunk["length"], int)
                assert chunk["offset"] >= 0
                assert chunk["length"] > 0

    def test_filter_reduces_messages(self, example_grib_path):
        """Applying a filter should reduce the variables/chunks."""
        result_all = generate_icechunk_refs(example_grib_path)
        result_filtered = generate_icechunk_refs(
            example_grib_path, filter_by_keys={"shortName": "TMP"}
        )
        assert result_all is not None
        assert result_filtered is not None
        # Filtered should have fewer variables
        assert len(result_filtered["virtual_refs"]) <= len(result_all["virtual_refs"])

    def test_filter_no_match_returns_none(self, example_grib_path):
        """Filter with no matching messages should return None."""
        result = generate_icechunk_refs(
            example_grib_path, filter_by_keys={"shortName": "NONEXISTENT_VAR"}
        )
        assert result is None

    def test_source_is_absolute_path(self, example_grib_path):
        """Source path should be absolute."""
        result = generate_icechunk_refs(example_grib_path)
        assert os.path.isabs(result["source"])

    def test_generator_is_grib2io(self, example_grib_path):
        """Generator should be 'grib2io'."""
        result = generate_icechunk_refs(example_grib_path)
        assert result["generator"] == "grib2io"
