"""
Property-based test for C-contiguous conversion preserves data.

**Feature: grib2io-xregrid-migration, Property 6: C-contiguous conversion preserves data**

**Validates: Requirements 3.6**

For any numpy array (including F-contiguous arrays), after conversion to
C-contiguous layout, the data values SHALL be identical to the original
(element-wise equality).
"""

import numpy as np
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st

from ufs2arco.transforms.horizontal_regrid import maybe_make_dataset_c_contiguous


# Strategy: generate array shapes (2D or 3D) with reasonable sizes
array_shapes_2d = st.tuples(
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
)

array_shapes_3d = st.tuples(
    st.integers(min_value=1, max_value=10),
    st.integers(min_value=1, max_value=20),
    st.integers(min_value=1, max_value=20),
)

# Strategy: choose between C-contiguous and F-contiguous memory order
memory_order = st.sampled_from(["C", "F"])


@given(shape=array_shapes_2d, order=memory_order)
@settings(max_examples=100, deadline=None)
def test_c_contiguous_conversion_preserves_2d_data(shape, order):
    """
    Property 6: C-contiguous conversion preserves data (2D arrays)

    For any 2D numpy array (including F-contiguous arrays), after conversion
    to C-contiguous layout via maybe_make_dataset_c_contiguous, the data
    values SHALL be identical to the original (element-wise equality).

    **Validates: Requirements 3.6**
    """
    # Create array with specified memory order
    data = np.asarray(
        np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape),
        order=order,
    )

    # Build an xarray Dataset with this data
    ds = xr.Dataset(
        {
            "temperature": xr.DataArray(
                data,
                dims=["lat", "lon"],
            )
        }
    )

    # Apply C-contiguous conversion
    result = maybe_make_dataset_c_contiguous(ds)

    # Verify data values are identical element-wise
    np.testing.assert_array_equal(
        result["temperature"].values,
        data,
        err_msg=(
            f"C-contiguous conversion altered data values for "
            f"shape={shape}, order={order}"
        ),
    )

    # Verify the result is C-contiguous
    result_data = result["temperature"].values
    assert result_data.flags["C_CONTIGUOUS"], (
        f"Result array is not C-contiguous for shape={shape}, order={order}"
    )


@given(shape=array_shapes_3d, order=memory_order)
@settings(max_examples=100, deadline=None)
def test_c_contiguous_conversion_preserves_3d_data(shape, order):
    """
    Property 6: C-contiguous conversion preserves data (3D arrays)

    For any 3D numpy array (including F-contiguous arrays), after conversion
    to C-contiguous layout via maybe_make_dataset_c_contiguous, the data
    values SHALL be identical to the original (element-wise equality).

    **Validates: Requirements 3.6**
    """
    # Create array with specified memory order
    total_elements = shape[0] * shape[1] * shape[2]
    data = np.asarray(
        np.arange(total_elements, dtype=np.float64).reshape(shape),
        order=order,
    )

    # Build an xarray Dataset with this data
    ds = xr.Dataset(
        {
            "wind_speed": xr.DataArray(
                data,
                dims=["level", "lat", "lon"],
            )
        }
    )

    # Apply C-contiguous conversion
    result = maybe_make_dataset_c_contiguous(ds)

    # Verify data values are identical element-wise
    np.testing.assert_array_equal(
        result["wind_speed"].values,
        data,
        err_msg=(
            f"C-contiguous conversion altered data values for "
            f"shape={shape}, order={order}"
        ),
    )

    # Verify the result is C-contiguous
    result_data = result["wind_speed"].values
    assert result_data.flags["C_CONTIGUOUS"], (
        f"Result array is not C-contiguous for shape={shape}, order={order}"
    )


@given(
    shape=array_shapes_2d,
    order=memory_order,
    num_vars=st.integers(min_value=1, max_value=5),
)
@settings(max_examples=100, deadline=None)
def test_c_contiguous_conversion_preserves_multi_var_data(shape, order, num_vars):
    """
    Property 6: C-contiguous conversion preserves data (multiple variables)

    For any Dataset with multiple data variables (including F-contiguous arrays),
    after conversion to C-contiguous layout via maybe_make_dataset_c_contiguous,
    ALL data variables SHALL have values identical to the original (element-wise
    equality).

    **Validates: Requirements 3.6**
    """
    # Create a Dataset with multiple variables, each with the specified memory order
    var_names = [f"var_{i}" for i in range(num_vars)]
    data_vars = {}
    original_data = {}

    for i, name in enumerate(var_names):
        arr = np.asarray(
            (np.arange(shape[0] * shape[1], dtype=np.float64) + i * 100).reshape(shape),
            order=order,
        )
        original_data[name] = arr.copy()
        data_vars[name] = xr.DataArray(arr, dims=["lat", "lon"])

    ds = xr.Dataset(data_vars)

    # Apply C-contiguous conversion
    result = maybe_make_dataset_c_contiguous(ds)

    # Verify all variables have identical data values
    for name in var_names:
        np.testing.assert_array_equal(
            result[name].values,
            original_data[name],
            err_msg=(
                f"C-contiguous conversion altered data for variable '{name}' "
                f"with shape={shape}, order={order}"
            ),
        )

        # Verify the result is C-contiguous
        result_data = result[name].values
        assert result_data.flags["C_CONTIGUOUS"], (
            f"Result array for '{name}' is not C-contiguous "
            f"for shape={shape}, order={order}"
        )
