"""Core unit tests for velocity-derived front-view and side-view instant centers."""

from __future__ import annotations

import numpy as np
import pytest

from kinematics.core.capabilities.reference import reference_configurations
from kinematics.core.enums import (
    ArbType,
    Axis,
    HeaveLinkType,
    SuspensionType,
)
from kinematics.core.instant_center import (
    compute_velocity_instant_centers_from_twist,
)
from kinematics.core.primitives.geometry import Point3, Vector3
from kinematics.core.primitives.point_ref import Side
from kinematics.core.screw_axis import RigidBodyTwist, ScrewAxisStatus
from kinematics.core.suspensions.axle import AxleSuspension


def _synthetic_twist(
    *,
    reference_point: tuple[float, float, float],
    reference_rate: tuple[float, float, float],
    omega: tuple[float, float, float],
    geometry_scale: float = 100.0,
    fit_max: float = 0.0,
    status: ScrewAxisStatus = ScrewAxisStatus.VALID,
) -> RigidBodyTwist:
    rate_scale = float(np.linalg.norm(reference_rate))
    return RigidBodyTwist(
        reference_point=Point3(reference_point),
        reference_point_rate=Vector3(reference_rate),
        rotation_rate_vector=Vector3(omega),
        fit_rms=fit_max,
        fit_max=fit_max,
        fit_rank=6,
        point_count=4,
        rate_scale=rate_scale,
        geometry_scale=geometry_scale,
        status=status,
    )


def test_synthetic_twist_left_and_right_camber_gain_signs() -> None:
    """Negative camber gain in bump places FVIC inboard on both sides."""
    # Left corner at Y = +800, Z = 300. Pivot 1000 mm inboard (Y = -200) and
    # 100 mm below (Z = 200). Positive roll rate wx = +0.001 rad/mm produces
    # vz = wx * (800 - (-200)) = +1.0 and vy = -wx * (300 - 200) = -0.1.
    left_wc = Point3((25.0, 800.0, 300.0))
    left_twist = _synthetic_twist(
        reference_point=(25.0, 800.0, 300.0),
        reference_rate=(0.0, -0.1, 1.0),
        omega=(0.001, 0.0, 0.0),
    )
    left_fvic, left_svic = compute_velocity_instant_centers_from_twist(
        left_wc, left_twist
    )
    assert left_fvic is not None
    assert left_svic is None
    np.testing.assert_allclose(left_fvic.data, [25.0, -200.0, 200.0], atol=1e-12)
    assert float(left_fvic[Axis.Y]) < float(left_wc[Axis.Y])

    # Mirrored right corner at Y = -800, Z = 300: negative wx = -0.001 rad/mm
    # gives negative camber gain and mirrored inboard FVIC at Y = +200, Z = 200.
    right_wc = Point3((25.0, -800.0, 300.0))
    right_twist = _synthetic_twist(
        reference_point=(25.0, -800.0, 300.0),
        reference_rate=(0.0, 0.1, 1.0),
        omega=(-0.001, 0.0, 0.0),
    )
    right_fvic, right_svic = compute_velocity_instant_centers_from_twist(
        right_wc, right_twist
    )
    assert right_fvic is not None
    assert right_svic is None
    np.testing.assert_allclose(right_fvic.data, [25.0, 200.0, 200.0], atol=1e-12)
    assert float(right_fvic[Axis.Y]) > float(right_wc[Axis.Y])
    assert float(right_fvic[Axis.Y]) == pytest.approx(-float(left_fvic[Axis.Y]))
    assert float(right_fvic[Axis.Z]) == pytest.approx(float(left_fvic[Axis.Z]))


def test_synthetic_twist_anti_dive_sign_and_offset_reference_point() -> None:
    """Front anti-dive pitch rate places SVIC rearward and above wheel center."""
    # Target SVIC at (-1500, 800, 450) relative to WC at (0, 800, 300):
    # dx = WC_x - SVIC_x = +1500, dz = WC_z - SVIC_z = -150.
    # For vz = +1, wy = -vz / dx = -1/1500, vx = wy * dz = +0.1.
    wc = Point3((0.0, 800.0, 300.0))
    p_ref = np.array([40.0, 740.0, 360.0])
    omega = np.array([0.0, -1.0 / 1500.0, 0.0])
    v_wc = np.array([0.1, 0.0, 1.0])
    # Rigid-body transfer: v_ref = v_wc + omega x (p_ref - wc).
    v_ref = v_wc + np.cross(omega, p_ref - wc.data)

    twist = _synthetic_twist(
        reference_point=(float(p_ref[0]), float(p_ref[1]), float(p_ref[2])),
        reference_rate=(float(v_ref[0]), float(v_ref[1]), float(v_ref[2])),
        omega=(float(omega[0]), float(omega[1]), float(omega[2])),
    )
    fvic, svic = compute_velocity_instant_centers_from_twist(wc, twist)
    assert fvic is None
    assert svic is not None
    np.testing.assert_allclose(svic.data, [-1500.0, 800.0, 450.0], atol=1e-10)
    assert float(svic[Axis.X]) < float(wc[Axis.X])
    assert float(svic[Axis.Z]) > float(wc[Axis.Z])


def test_synthetic_twist_near_zero_angular_rates_return_none() -> None:
    """Near-pure translation (parallel links) cleanly returns None ICs."""
    wc = Point3((0.0, 800.0, 300.0))
    # rate_scale = 1.0, geometry_scale = 100.0 -> scale_rate = 0.01,
    # threshold = 1e-8 * 0.01 = 1e-10 rad/mm. Both wx and wy below threshold.
    twist = _synthetic_twist(
        reference_point=(0.0, 800.0, 300.0),
        reference_rate=(0.0, 0.0, 1.0),
        omega=(1e-12, -1e-12, 0.0),
        geometry_scale=100.0,
    )
    fvic, svic = compute_velocity_instant_centers_from_twist(wc, twist)
    assert fvic is None
    assert svic is None


def test_synthetic_twist_invalid_or_poor_fit_returns_none() -> None:
    """Invalid status or excessive fit residual rejects both instant centers."""
    wc = Point3((0.0, 800.0, 300.0))
    invalid = _synthetic_twist(
        reference_point=(0.0, 800.0, 300.0),
        reference_rate=(0.0, 0.0, 1.0),
        omega=(0.001, -0.001, 0.0),
        status=ScrewAxisStatus.RANK_DEFICIENT,
    )
    assert compute_velocity_instant_centers_from_twist(wc, invalid) == (None, None)

    noisy = _synthetic_twist(
        reference_point=(0.0, 800.0, 300.0),
        reference_rate=(0.0, 0.0, 1.0),
        omega=(0.001, -0.001, 0.0),
        fit_max=1e-2,
    )
    assert compute_velocity_instant_centers_from_twist(wc, noisy) == (None, None)

    with pytest.raises(ValueError, match="angular_tolerance"):
        compute_velocity_instant_centers_from_twist(wc, noisy, angular_tolerance=-1.0)
    with pytest.raises(ValueError, match="fit_tolerance"):
        compute_velocity_instant_centers_from_twist(wc, noisy, fit_tolerance=-1.0)


def test_multi_link_axle_with_t_bar_and_heave_link_computes_corner_ics() -> None:
    """Shared axle ARB/heave free points do not break corner velocity IC solves."""
    target = next(
        suspension
        for selectors, suspension in reference_configurations()
        if selectors.architecture is SuspensionType.MULTI_LINK
        and selectors.anti_roll is ArbType.T_BAR
        and selectors.heave_link is HeaveLinkType.ROCKER_TO_ROCKER
    )
    assert isinstance(target, AxleSuspension)
    state = target.initial_state()
    rows = target.compute_state_metrics(state)
    assert rows.axle["roll_center_y"] == pytest.approx(0.0, abs=1e-6)
    assert rows.axle["roll_center_z"] is not None
    for side in (Side.LEFT, Side.RIGHT):
        corner_row = rows.corners[side]
        assert corner_row["fvic_y"] is not None
        assert corner_row["fvic_z"] is not None
        assert corner_row["svic_x"] is not None
        assert corner_row["svic_z"] is not None
