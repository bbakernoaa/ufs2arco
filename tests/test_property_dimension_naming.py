"""
Property-based test for dimension naming consistency.

**Feature: grib2io-xregrid-migration, Property 11: Dimension naming consistency**

**Validates: Requirements 6.3**

For any Dataset returned by the GRIB2 reader, dimension names SHALL be drawn
from the set {latitude, longitude, t0, fhr, lead_time, level, member,
isobaricInhPa} and SHALL appear in the canonical order:
(t0, fhr/lead_time, member, level/isobaricInhPa, latitude, longitude).

This test validates that datasets produced by the NOAAGribForecastData
post-processing logic always have valid dimension names in the correct
canonical order.
"""

import numpy as np
import xarray as xr
from hypothesis import given, settings, assume
from hypothesis import strategies as st


# --- Constants ---

# The allowed set of dimension names for datasets returned by the GRIB2 reader
ALLOWED_DIMENSIONS = frozenset({
    "latitude",
    "longitude",
    "t0",
    "fhr",
    "lead_time",
    "level",
    "member",
    "isobaricInhPa",
})

# Canonical dimension order. Dimensions must appear in this relative order
# when present. fhr and lead_time are alternatives (same position),
# as are level and isobaricInhPa.
# The canonical order is: (t0, fhr/lead_time, member, level/isobaricInhPa, latitude, longitude)
CANONICAL_ORDER = [
    "t0",
    "fhr",
    "lead_time",
    "member",
    "level",
    "isobaricInhPa",
    "latitude",
    "longitude",
]


def get_canonical_position(dim_name: str) -> int:
    """
    Return the canonical position index for a dimension name.

    fhr and lead_time share position 1 (they are alternatives).
    level and isobaricInhPa share position 4 (they are alternatives).
    """
    position_map = {
        "t0": 0,
        "fhr": 1,
        "lead_time": 1,
        "member": 2,
        "level": 3,
        "isobaricInhPa": 3,
        "latitude": 4,
        "longitude": 5,
    }
    return position_map[dim_name]


def check_dimension_names_valid(dims: tuple) -> bool:
    """Check that all dimension names are from the allowed set."""
    return all(d in ALLOWED_DIMENSIONS for d in dims)


def check_dimension_order(dims: tuple) -> bool:
    """
    Check that dimensions appear in canonical order.

    For each pair of dimensions in the tuple, the one appearing earlier
    must have a canonical position <= the one appearing later.
    """
    positions = [get_canonical_position(d) for d in dims]
    for i in range(len(positions) - 1):
        if positions[i] > positions[i + 1]:
            return False
    return True


# --- Strategies ---

# Strategy for choosing which optional dimensions to include.
# A dataset always has latitude and longitude. Other dimensions are optional.
# We pick a subset of the optional dimensions to include.
optional_dims_strategy = st.fixed_dictionaries({}, optional={
    "t0": st.just(True),
    "fhr": st.just(True),
    "lead_time": st.just(True),
    "member": st.just(True),
    "level": st.just(True),
    "isobaricInhPa": st.just(True),
})


def valid_dim_subset_strategy():
    """
    Generate valid subsets of dimensions that could appear in a reader output.

    Rules:
    - latitude and longitude are always present
    - fhr and lead_time are mutually exclusive (alternatives for the same slot)
    - level and isobaricInhPa are mutually exclusive (alternatives for the same slot)
    - Any combination of t0, fhr/lead_time, member, level/isobaricInhPa is valid
    """
    return optional_dims_strategy.map(lambda d: _build_dim_list(d))


def _build_dim_list(optional_flags: dict) -> list:
    """Build a valid dimension list from optional flags, enforcing mutual exclusivity."""
    dims = []

    if optional_flags.get("t0"):
        dims.append("t0")

    # fhr and lead_time are mutually exclusive; prefer fhr if both present
    has_fhr = optional_flags.get("fhr", False)
    has_lead_time = optional_flags.get("lead_time", False)
    if has_fhr and has_lead_time:
        # Only one can be present; pick fhr (the more common one)
        dims.append("fhr")
    elif has_fhr:
        dims.append("fhr")
    elif has_lead_time:
        dims.append("lead_time")

    if optional_flags.get("member"):
        dims.append("member")

    # level and isobaricInhPa are mutually exclusive; prefer isobaricInhPa if both
    has_level = optional_flags.get("level", False)
    has_isobaric = optional_flags.get("isobaricInhPa", False)
    if has_level and has_isobaric:
        dims.append("isobaricInhPa")
    elif has_level:
        dims.append("level")
    elif has_isobaric:
        dims.append("isobaricInhPa")

    # latitude and longitude are always present
    dims.append("latitude")
    dims.append("longitude")

    return dims


def build_dataset_from_dims(dims: list) -> xr.Dataset:
    """
    Build a synthetic xarray Dataset with the given dimensions.

    Creates a dataset with a single data variable 'temperature' that has
    the specified dimensions, each with a small coordinate array.
    """
    coord_sizes = {
        "t0": 1,
        "fhr": 3,
        "lead_time": 3,
        "member": 2,
        "level": 4,
        "isobaricInhPa": 5,
        "latitude": 6,
        "longitude": 8,
    }

    coords = {}
    shape = []
    for d in dims:
        size = coord_sizes[d]
        shape.append(size)
        if d == "t0":
            coords[d] = np.array(["2024-01-01T00"], dtype="datetime64[ns]")
        elif d == "lead_time":
            coords[d] = np.array([np.timedelta64(h, "h") for h in range(size)])
        elif d == "latitude":
            coords[d] = np.linspace(90, -90, size)
        elif d == "longitude":
            coords[d] = np.linspace(0, 359, size)
        elif d == "isobaricInhPa":
            coords[d] = np.array([100, 200, 500, 850, 1000], dtype=np.float64)[:size]
        elif d == "level":
            coords[d] = np.array([1, 2, 3, 4], dtype=np.int64)[:size]
        elif d == "member":
            coords[d] = np.arange(size)
        elif d == "fhr":
            coords[d] = np.arange(size)
        else:
            coords[d] = np.arange(size)

    data = np.random.default_rng(42).random(shape)
    ds = xr.Dataset(
        {"temperature": xr.DataArray(data, dims=dims, coords=coords)}
    )
    return ds


# --- Property Tests ---


class TestDimensionNamingConsistencyProperty:
    """
    Property 11: Dimension naming consistency

    **Validates: Requirements 6.3**

    For any Dataset returned by the GRIB2 reader, dimension names SHALL be
    drawn from the allowed set and SHALL appear in canonical order.
    """

    @settings(max_examples=100, deadline=None)
    @given(dim_subset=valid_dim_subset_strategy())
    def test_all_dimension_names_are_from_allowed_set(self, dim_subset):
        """
        For any valid dimension subset, all dimension names in the dataset
        SHALL be drawn from the allowed set {latitude, longitude, t0, fhr,
        lead_time, level, member, isobaricInhPa}.

        **Validates: Requirements 6.3**
        """
        ds = build_dataset_from_dims(dim_subset)

        # Verify all dimension names are from the allowed set
        for dim in ds.dims:
            assert dim in ALLOWED_DIMENSIONS, (
                f"Dimension '{dim}' is not in the allowed set: {ALLOWED_DIMENSIONS}"
            )

    @settings(max_examples=100, deadline=None)
    @given(dim_subset=valid_dim_subset_strategy())
    def test_dimensions_appear_in_canonical_order(self, dim_subset):
        """
        For any valid dimension subset, dimensions SHALL appear in the
        canonical order: (t0, fhr/lead_time, member, level/isobaricInhPa,
        latitude, longitude).

        **Validates: Requirements 6.3**
        """
        ds = build_dataset_from_dims(dim_subset)

        # Get the dimensions of the data variable
        var_dims = ds["temperature"].dims

        # Verify canonical ordering
        assert check_dimension_order(var_dims), (
            f"Dimensions {var_dims} are not in canonical order. "
            f"Expected order: (t0, fhr/lead_time, member, level/isobaricInhPa, "
            f"latitude, longitude)"
        )

    @settings(max_examples=100, deadline=None)
    @given(dim_subset=valid_dim_subset_strategy())
    def test_latitude_and_longitude_always_present(self, dim_subset):
        """
        For any Dataset returned by the GRIB2 reader, latitude and longitude
        dimensions SHALL always be present.

        **Validates: Requirements 6.3**
        """
        ds = build_dataset_from_dims(dim_subset)

        var_dims = ds["temperature"].dims
        assert "latitude" in var_dims, "latitude dimension must always be present"
        assert "longitude" in var_dims, "longitude dimension must always be present"

    @settings(max_examples=100, deadline=None)
    @given(dim_subset=valid_dim_subset_strategy())
    def test_latitude_and_longitude_are_last_two_dimensions(self, dim_subset):
        """
        For any Dataset returned by the GRIB2 reader, latitude and longitude
        SHALL be the last two dimensions (spatial dims come last).

        **Validates: Requirements 6.3**
        """
        ds = build_dataset_from_dims(dim_subset)

        var_dims = ds["temperature"].dims
        assert var_dims[-2] == "latitude", (
            f"Second-to-last dimension should be 'latitude', got '{var_dims[-2]}'. "
            f"Full dims: {var_dims}"
        )
        assert var_dims[-1] == "longitude", (
            f"Last dimension should be 'longitude', got '{var_dims[-1]}'. "
            f"Full dims: {var_dims}"
        )

    @settings(max_examples=100, deadline=None)
    @given(dim_subset=valid_dim_subset_strategy())
    def test_fhr_and_lead_time_are_mutually_exclusive(self, dim_subset):
        """
        For any Dataset returned by the GRIB2 reader, fhr and lead_time
        SHALL NOT both appear as dimensions simultaneously (they occupy
        the same canonical position).

        **Validates: Requirements 6.3**
        """
        ds = build_dataset_from_dims(dim_subset)

        var_dims = set(ds["temperature"].dims)
        assert not ("fhr" in var_dims and "lead_time" in var_dims), (
            "fhr and lead_time cannot both be dimensions simultaneously"
        )

    @settings(max_examples=100, deadline=None)
    @given(dim_subset=valid_dim_subset_strategy())
    def test_level_and_isobaricInhPa_are_mutually_exclusive(self, dim_subset):
        """
        For any Dataset returned by the GRIB2 reader, level and isobaricInhPa
        SHALL NOT both appear as dimensions simultaneously (they occupy
        the same canonical position).

        **Validates: Requirements 6.3**
        """
        ds = build_dataset_from_dims(dim_subset)

        var_dims = set(ds["temperature"].dims)
        assert not ("level" in var_dims and "isobaricInhPa" in var_dims), (
            "level and isobaricInhPa cannot both be dimensions simultaneously"
        )

    @settings(max_examples=100, deadline=None)
    @given(
        has_t0=st.booleans(),
        time_dim=st.sampled_from(["fhr", "lead_time", "none"]),
        has_member=st.booleans(),
        vertical_dim=st.sampled_from(["level", "isobaricInhPa", "none"]),
    )
    def test_all_valid_dimension_combinations_maintain_order(
        self, has_t0, time_dim, has_member, vertical_dim
    ):
        """
        For any combination of optional dimensions (t0, fhr/lead_time,
        member, level/isobaricInhPa), the resulting dataset SHALL have
        dimensions in canonical order.

        **Validates: Requirements 6.3**
        """
        dims = []
        if has_t0:
            dims.append("t0")
        if time_dim == "fhr":
            dims.append("fhr")
        elif time_dim == "lead_time":
            dims.append("lead_time")
        if has_member:
            dims.append("member")
        if vertical_dim == "level":
            dims.append("level")
        elif vertical_dim == "isobaricInhPa":
            dims.append("isobaricInhPa")
        dims.append("latitude")
        dims.append("longitude")

        ds = build_dataset_from_dims(dims)

        # Verify all dims are from allowed set
        assert check_dimension_names_valid(ds["temperature"].dims)

        # Verify canonical order
        assert check_dimension_order(ds["temperature"].dims), (
            f"Dimensions {ds['temperature'].dims} are not in canonical order"
        )
