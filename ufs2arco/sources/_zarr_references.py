"""
Zarr Reference Generator: Generates kerchunk and icechunk zarr references
from GRIB2 files using grib2io's native indexing capabilities.

This module leverages grib2io's `build_index` function to extract byte offsets
and section metadata for each GRIB2 message, then constructs zarr-compatible
reference dictionaries (kerchunk format) or icechunk-compatible reference
objects.

Key behaviors:
  - Uses grib2io.open to read and filter GRIB2 messages
  - Applies filter_by_keys via FilterAdapter to select specific messages
  - Generates kerchunk references with "version", "refs", "gen" keys
  - Generates icechunk-compatible reference objects
  - Returns None on file-not-found or no-matching-messages errors
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import numpy as np

from ._filter_adapter import adapt_filter_keys

logger = logging.getLogger("ufs2arco")


def generate_kerchunk_refs(
    file: str,
    filter_by_keys: Optional[dict] = None,
) -> Optional[dict]:
    """
    Generate kerchunk-compatible zarr reference metadata from a GRIB2 file.

    Uses grib2io's native indexing to extract byte offsets and metadata for
    each GRIB2 message, then constructs a kerchunk reference dictionary that
    maps zarr keys to byte ranges in the original GRIB2 file.

    Args:
        file: Path to the GRIB2 file.
        filter_by_keys: Optional cfgrib-style filter dictionary to select
            specific messages. If None, all messages are included.

    Returns:
        Dictionary conforming to the kerchunk reference specification with
        "version", "refs", and "gen" keys, or None if the file cannot be
        read or no messages match the filter.
    """
    try:
        import grib2io
    except ImportError:
        logger.warning(
            "grib2io is not installed. Install it with: "
            "pip install grib2io"
        )
        return None

    # Check file existence
    if not os.path.exists(file):
        logger.warning(f"GRIB2 file not found: {file}")
        return None

    try:
        # Open the GRIB2 file and get messages
        messages = _get_filtered_messages(file, filter_by_keys)

        if messages is None or len(messages) == 0:
            logger.warning(
                f"No matching messages found in {file} "
                f"with filter_by_keys={filter_by_keys}"
            )
            return None

        # Build kerchunk references from the filtered messages
        refs = _build_kerchunk_refs(file, messages)

        return {
            "version": 1,
            "refs": refs,
            "gen": _build_gen_metadata(file, messages),
        }

    except Exception as e:
        logger.warning(
            f"Failed to generate kerchunk references for {file}: {e}"
        )
        return None


def generate_icechunk_refs(
    file: str,
    filter_by_keys: Optional[dict] = None,
) -> Optional[Any]:
    """
    Generate icechunk-compatible zarr references from a GRIB2 file.

    Uses grib2io's native indexing to extract byte offsets and metadata for
    each GRIB2 message, then constructs icechunk-compatible virtual reference
    objects suitable for ingestion into an icechunk store.

    Args:
        file: Path to the GRIB2 file.
        filter_by_keys: Optional cfgrib-style filter dictionary to select
            specific messages. If None, all messages are included.

    Returns:
        Icechunk-compatible reference object containing virtual chunk
        references, or None if the file cannot be read or no messages
        match the filter.
    """
    try:
        import grib2io
    except ImportError:
        logger.warning(
            "grib2io is not installed. Install it with: "
            "pip install grib2io"
        )
        return None

    # Check file existence
    if not os.path.exists(file):
        logger.warning(f"GRIB2 file not found: {file}")
        return None

    try:
        # Open the GRIB2 file and get messages
        messages = _get_filtered_messages(file, filter_by_keys)

        if messages is None or len(messages) == 0:
            logger.warning(
                f"No matching messages found in {file} "
                f"with filter_by_keys={filter_by_keys}"
            )
            return None

        # Build icechunk-compatible references
        return _build_icechunk_refs(file, messages)

    except Exception as e:
        logger.warning(
            f"Failed to generate icechunk references for {file}: {e}"
        )
        return None


def _get_filtered_messages(
    file: str,
    filter_by_keys: Optional[dict] = None,
) -> Optional[list]:
    """
    Open a GRIB2 file and return filtered messages.

    Uses grib2io.open to read the file and applies filter_by_keys
    (translated via FilterAdapter) to select specific messages.

    Args:
        file: Path to the GRIB2 file.
        filter_by_keys: Optional cfgrib-style filter dictionary.

    Returns:
        List of grib2io Grib2Message objects matching the filter,
        or None on failure.
    """
    import grib2io

    with grib2io.open(file, mode="r") as grib_file:
        if filter_by_keys:
            adapted_filters = adapt_filter_keys(filter_by_keys)
            messages = grib_file.select(**adapted_filters)
        else:
            messages = list(grib_file)

        if not messages:
            return None

        # We need to extract the index info while the file is still open.
        # Collect message metadata and offset information.
        message_info = []
        for msg in messages:
            info = _extract_message_info(msg, grib_file)
            if info is not None:
                message_info.append(info)

        return message_info if message_info else None


def _extract_message_info(msg, grib_file) -> Optional[dict]:
    """
    Extract metadata and byte offset information from a GRIB2 message.

    Args:
        msg: A grib2io Grib2Message object.
        grib_file: The open grib2io file object.

    Returns:
        Dictionary with message metadata and offset information,
        or None if extraction fails.
    """
    try:
        info = {
            "shortName": str(getattr(msg, "shortName", "unknown")),
            "nx": int(msg.nx),
            "ny": int(msg.ny),
            "shape": (int(msg.ny), int(msg.nx)),
            "dtype": "float32",
        }

        # Extract offset information from the on-disk array
        if hasattr(msg, "_ondiskarray") and msg._ondiskarray is not None:
            oda = msg._ondiskarray
            info["offset"] = int(oda.offset)
            info["data_offset"] = int(oda.data_offset)
            info["bitmap_offset"] = int(oda.bitmap_offset) if oda.bitmap_offset is not None else 0
        else:
            # Fallback: no on-disk array info available
            return None

        # Extract additional metadata for reference generation
        info["discipline"] = int(msg.section0[1]) if msg.section0 is not None else 0
        info["msg_size"] = int(msg.section0[-1]) if msg.section0 is not None else 0

        # Level/surface info
        if hasattr(msg, "typeOfFirstFixedSurface"):
            tofs = msg.typeOfFirstFixedSurface
            info["typeOfFirstFixedSurface"] = (
                int(tofs.value) if hasattr(tofs, "value") else str(tofs)
            )
        if hasattr(msg, "valueOfFirstFixedSurface"):
            vofs = msg.valueOfFirstFixedSurface
            info["level"] = float(vofs) if vofs is not None else None

        # Time info
        if hasattr(msg, "refDate"):
            info["refDate"] = str(msg.refDate)
        if hasattr(msg, "leadTime"):
            info["leadTime"] = str(msg.leadTime)

        return info

    except Exception as e:
        logger.debug(f"Failed to extract message info: {e}")
        return None


def _build_kerchunk_refs(file: str, messages: list) -> dict:
    """
    Build kerchunk reference dictionary from message info.

    Constructs a mapping from zarr chunk keys to [file, offset, length]
    tuples that describe where each chunk's data lives in the GRIB2 file.

    The reference format follows the kerchunk specification:
      - ".zgroup": JSON string for zarr group metadata
      - ".zattrs": JSON string for zarr attributes
      - "{var}/.zarray": JSON string for zarr array metadata
      - "{var}/.zattrs": JSON string for zarr variable attributes
      - "{var}/{chunk_key}": [filepath, offset, length] for data chunks

    Args:
        file: Absolute path to the GRIB2 file.
        messages: List of message info dictionaries from _extract_message_info.

    Returns:
        Dictionary mapping zarr keys to their reference values.
    """
    import json

    refs = {}
    file_path = os.path.abspath(file)

    # Group messages by variable name
    var_groups: dict[str, list] = {}
    for msg_info in messages:
        var_name = msg_info["shortName"]
        if var_name not in var_groups:
            var_groups[var_name] = []
        var_groups[var_name].append(msg_info)

    # Add zarr group metadata
    refs[".zgroup"] = json.dumps({"zarr_format": 2})
    refs[".zattrs"] = json.dumps({
        "source": file_path,
        "generator": "grib2io",
    })

    # Build references for each variable
    for var_name, var_messages in var_groups.items():
        _add_variable_refs(refs, file_path, var_name, var_messages)

    return refs


def _add_variable_refs(
    refs: dict,
    file_path: str,
    var_name: str,
    var_messages: list,
) -> None:
    """
    Add zarr references for a single variable to the refs dictionary.

    Args:
        refs: The reference dictionary to update.
        file_path: Absolute path to the GRIB2 file.
        var_name: Name of the variable.
        var_messages: List of message info dicts for this variable.
    """
    import json

    # Determine array shape and chunks
    ny = int(var_messages[0]["ny"])
    nx = int(var_messages[0]["nx"])
    n_levels = len(var_messages)

    if n_levels > 1:
        # Multi-level variable: shape is (n_levels, ny, nx)
        shape = [n_levels, ny, nx]
        chunks = [1, ny, nx]
        dims = 3
    else:
        # Single-level variable: shape is (ny, nx)
        shape = [ny, nx]
        chunks = [ny, nx]
        dims = 2

    # .zarray metadata
    refs[f"{var_name}/.zarray"] = json.dumps({
        "zarr_format": 2,
        "shape": shape,
        "chunks": chunks,
        "dtype": "<f4",
        "compressor": None,
        "fill_value": "NaN",
        "order": "C",
        "filters": [
            {"id": "grib2", "var": var_name}
        ],
    })

    # .zattrs metadata
    attrs: dict[str, Any] = {
        "shortName": var_name,
        "_ARRAY_DIMENSIONS": (
            ["level", "y", "x"] if dims == 3 else ["y", "x"]
        ),
    }
    # Add level info if available
    if "level" in var_messages[0]:
        attrs["typeOfFirstFixedSurface"] = _to_json_serializable(
            var_messages[0].get("typeOfFirstFixedSurface", "")
        )
    if "refDate" in var_messages[0]:
        attrs["refDate"] = var_messages[0]["refDate"]
    if "leadTime" in var_messages[0]:
        attrs["leadTime"] = var_messages[0]["leadTime"]

    refs[f"{var_name}/.zattrs"] = json.dumps(attrs)

    # Add chunk references pointing to byte ranges in the GRIB2 file
    for i, msg_info in enumerate(var_messages):
        offset = int(msg_info["offset"])
        msg_size = int(msg_info["msg_size"])

        if dims == 3:
            chunk_key = f"{var_name}/{i}.0.0"
        else:
            chunk_key = f"{var_name}/0.0"

        # Reference: [filepath, byte_offset, byte_length]
        refs[chunk_key] = [file_path, offset, msg_size]

    return


def _build_gen_metadata(file: str, messages: list) -> dict:
    """
    Build generation metadata for the kerchunk reference.

    Args:
        file: Path to the source GRIB2 file.
        messages: List of message info dictionaries.

    Returns:
        Dictionary with generation metadata.
    """
    return {
        "source": os.path.abspath(file),
        "num_messages": int(len(messages)),
        "generator": "grib2io",
        "generator_version": _get_grib2io_version(),
    }


def _build_icechunk_refs(file: str, messages: list) -> dict:
    """
    Build icechunk-compatible virtual reference objects from message info.

    Icechunk references describe virtual chunks that point to byte ranges
    in existing files. The format includes the file path, byte offset,
    and byte length for each chunk.

    Args:
        file: Absolute path to the GRIB2 file.
        messages: List of message info dictionaries from _extract_message_info.

    Returns:
        Dictionary with icechunk-compatible virtual reference structure.
    """
    file_path = os.path.abspath(file)

    # Group messages by variable name
    var_groups: dict[str, list] = {}
    for msg_info in messages:
        var_name = msg_info["shortName"]
        if var_name not in var_groups:
            var_groups[var_name] = []
        var_groups[var_name].append(msg_info)

    # Build icechunk virtual references
    virtual_refs = {}
    for var_name, var_messages in var_groups.items():
        ny = int(var_messages[0]["ny"])
        nx = int(var_messages[0]["nx"])
        n_levels = len(var_messages)

        chunks = []
        for i, msg_info in enumerate(var_messages):
            chunks.append({
                "path": file_path,
                "offset": int(msg_info["offset"]),
                "length": int(msg_info["msg_size"]),
            })

        virtual_refs[var_name] = {
            "shape": (
                [n_levels, ny, nx] if n_levels > 1 else [ny, nx]
            ),
            "dtype": "float32",
            "chunks": chunks,
        }

    return {
        "version": 1,
        "source": file_path,
        "generator": "grib2io",
        "generator_version": _get_grib2io_version(),
        "virtual_refs": virtual_refs,
    }


def _to_json_serializable(value: Any) -> Any:
    """
    Convert a value to a JSON-serializable type.

    Handles numpy integers, floats, and other non-serializable types.

    Args:
        value: The value to convert.

    Returns:
        A JSON-serializable version of the value.
    """
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _get_grib2io_version() -> str:
    """Get the installed grib2io version string."""
    try:
        import grib2io
        return getattr(grib2io, "__version__", "unknown")
    except ImportError:
        return "unknown"
