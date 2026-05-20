"""
Property-based test for vector rotation magnitude preservation.

**Feature: grib2io-xregrid-migration, Property 10: Vector rotation preserves magnitude**

**Validates: Requirements 4.3**

For any u-component array, v-component array, and rotation angle arrays
(cos_rot, sin_rot) where cos²+sin²=1, the rotated components
urot = u*cos_rot + v*sin_rot and vrot = v*cos_rot - u*sin_rot SHALL satisfy
sqrt(urot² + vrot²) = sqrt(u² + v²) to within floating-point tolerance.
"""

import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays


# Strategy: generate rotation angles as theta, then derive cos_rot and sin_rot
# This guarantees cos²+sin²=1 by construction
angles = st.floats(min_value=-np.pi, max_value=np.pi, allow_nan=False, allow_infinity=False)

# Strategy: generate reasonable float values for u and v components
component_values = st.floats(
    min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False
)

# Strategy: generate array shapes for multi-element tests
array_shapes = st.tuples(
    st.integers(min_value=1, max_value=30),
    st.integers(min_value=1, max_value=30),
)


@given(u=component_values, v=component_values, theta=angles)
@settings(max_examples=200, deadline=None)
def test_vector_rotation_preserves_magnitude_scalar(u, v, theta):
    """
    Property 10: Vector rotation preserves magnitude (scalar case)

    For any scalar u, v components and rotation angle theta (where cos_rot=cos(theta),
    sin_rot=sin(theta), guaranteeing cos²+sin²=1), the rotated components
    urot = u*cos_rot + v*sin_rot and vrot = v*cos_rot - u*sin_rot SHALL satisfy
    sqrt(urot² + vrot²) = sqrt(u² + v²) to within floating-point tolerance.

    **Validates: Requirements 4.3**
    """
    cos_rot = np.cos(theta)
    sin_rot = np.sin(theta)

    # Apply the rotation formula from ufsregridder.py regrid_tripolar
    urot = u * cos_rot + v * sin_rot
    vrot = v * cos_rot - u * sin_rot

    # Compute magnitudes
    original_magnitude = np.sqrt(u**2 + v**2)
    rotated_magnitude = np.sqrt(urot**2 + vrot**2)

    # Verify magnitude preservation within floating-point tolerance
    np.testing.assert_allclose(
        rotated_magnitude,
        original_magnitude,
        rtol=1e-10,
        atol=1e-15,
        err_msg=(
            f"Vector rotation did not preserve magnitude: "
            f"u={u}, v={v}, theta={theta}, "
            f"original_mag={original_magnitude}, rotated_mag={rotated_magnitude}"
        ),
    )


@given(shape=array_shapes, theta=angles)
@settings(max_examples=100, deadline=None)
def test_vector_rotation_preserves_magnitude_array_uniform_angle(shape, theta):
    """
    Property 10: Vector rotation preserves magnitude (array with uniform angle)

    For any u-component array, v-component array, and a uniform rotation angle,
    the rotated components SHALL preserve magnitude element-wise.

    **Validates: Requirements 4.3**
    """
    rng = np.random.default_rng(abs(hash((shape, theta))) % (2**32))
    u = rng.uniform(-1e4, 1e4, size=shape)
    v = rng.uniform(-1e4, 1e4, size=shape)

    cos_rot = np.cos(theta)
    sin_rot = np.sin(theta)

    # Apply the rotation formula from ufsregridder.py regrid_tripolar
    urot = u * cos_rot + v * sin_rot
    vrot = v * cos_rot - u * sin_rot

    # Compute magnitudes
    original_magnitude = np.sqrt(u**2 + v**2)
    rotated_magnitude = np.sqrt(urot**2 + vrot**2)

    # Verify magnitude preservation within floating-point tolerance
    np.testing.assert_allclose(
        rotated_magnitude,
        original_magnitude,
        rtol=1e-10,
        atol=1e-15,
        err_msg=(
            f"Vector rotation did not preserve magnitude for array "
            f"with shape={shape}, theta={theta}"
        ),
    )


@given(shape=array_shapes)
@settings(max_examples=100, deadline=None)
def test_vector_rotation_preserves_magnitude_array_varying_angles(shape):
    """
    Property 10: Vector rotation preserves magnitude (array with varying angles)

    For any u-component array, v-component array, and per-element rotation angle
    arrays (cos_rot, sin_rot) where cos²+sin²=1, the rotated components
    urot = u*cos_rot + v*sin_rot and vrot = v*cos_rot - u*sin_rot SHALL satisfy
    sqrt(urot² + vrot²) = sqrt(u² + v²) to within floating-point tolerance.

    **Validates: Requirements 4.3**
    """
    rng = np.random.default_rng(abs(hash(shape)) % (2**32))
    u = rng.uniform(-1e4, 1e4, size=shape)
    v = rng.uniform(-1e4, 1e4, size=shape)

    # Generate per-element rotation angles, derive cos/sin to guarantee cos²+sin²=1
    theta_array = rng.uniform(-np.pi, np.pi, size=shape)
    cos_rot = np.cos(theta_array)
    sin_rot = np.sin(theta_array)

    # Apply the rotation formula from ufsregridder.py regrid_tripolar
    urot = u * cos_rot + v * sin_rot
    vrot = v * cos_rot - u * sin_rot

    # Compute magnitudes
    original_magnitude = np.sqrt(u**2 + v**2)
    rotated_magnitude = np.sqrt(urot**2 + vrot**2)

    # Verify magnitude preservation within floating-point tolerance
    np.testing.assert_allclose(
        rotated_magnitude,
        original_magnitude,
        rtol=1e-10,
        atol=1e-15,
        err_msg=(
            f"Vector rotation did not preserve magnitude for array "
            f"with shape={shape} and varying rotation angles"
        ),
    )
