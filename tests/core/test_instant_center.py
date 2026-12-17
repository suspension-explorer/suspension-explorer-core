"""Tests for velocity-derived front-view and side-view instant centers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import yaml

from kinematics.cli.io.loaders import load_geometry
from kinematics.cli.io.sweep_loader import load_sweep
from kinematics.core.capabilities.reference import reference_configurations
from kinematics.core.coordinates import CoordinateAxis, PointCoordinate
from kinematics.core.enums import (
    ArbType,
    Axis,
    HeaveLinkType,
    PointID,
    Scope,
    SuspensionType,
)
from kinematics.core.input import build_suspension
from kinematics.core.instant_center import (
    InstantCenterStatus,
    compute_velocity_instant_centers,
    compute_velocity_instant_centers_from_twist,
)
from kinematics.core.metrics.main import AxleMetricRows, MetricRow
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.geometry import Point3, Vector3
from kinematics.core.primitives.point_ref import Side
from kinematics.core.screw_axis import RigidBodyTwist, ScrewAxisStatus
from kinematics.core.sensitivity import compute_state_tangents
from kinematics.core.suspensions.axle import AxleSuspension
from kinematics.core.suspensions.corner import (
    DoubleWishboneSuspension,
    MacPhersonSuspension,
    MultiLinkSuspension,
    TrailingArmSuspension,
)
from kinematics.core.sweep import compute_sweep_metrics, solve_sweep
from kinematics.core.targeting import SweepConfig

TEST_DATA = Path(__file__).parent.parent / "data"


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


def test_trailing_arm_velocity_ics_match_oblique_axis_across_sweep() -> None:
    """Velocity-derived ICs match the exact trailing-arm oblique axis to < 1e-6 mm."""
    suspension = load_geometry(TEST_DATA / "trailing_arm_coilover_geometry.yaml")
    assert isinstance(suspension, TrailingArmSuspension)
    sweep = load_sweep(TEST_DATA / "trailing_arm_sweep.yaml", suspension)
    states, infos = solve_sweep(suspension, sweep)
    assert all(info.converged for info in infos)

    constraints = suspension.constraints()
    derived_manager = DerivedPointsManager(suspension.derived_spec())

    for state in states:
        result = compute_velocity_instant_centers(
            suspension,
            state,
            constraints=constraints,
            derived_manager=derived_manager,
        )
        assert result.valid
        assert result.status is InstantCenterStatus.VALID
        assert result.front_view_ic is not None
        assert result.side_view_ic is not None

        exact_fvic = suspension.compute_front_view_instant_center(state)
        exact_svic = suspension.compute_side_view_instant_center(state)
        assert exact_fvic is not None
        assert exact_svic is not None
        assert float((result.front_view_ic - exact_fvic).norm()) < 1e-6
        assert float((result.side_view_ic - exact_svic).norm()) < 1e-6


def test_double_wishbone_zero_bump_steer_matches_plane_ics_and_camber_gain() -> None:
    """Zero-bump-steer double wishbone matches plane ICs and camber gain."""
    data = yaml.safe_load((TEST_DATA / "geometry.yaml").read_text(encoding="utf-8"))
    # Tilt the upper wishbone plane so it intersects the lower wishbone plane in
    # both front and side views, and drop the camber shim to test pure hardpoints.
    data["hardpoints"]["upper_wishbone_inboard_front"]["z"] = 470.0
    data["hardpoints"]["upper_wishbone_inboard_rear"]["z"] = 490.0
    data["config"].pop("camber_shim", None)

    # First build to locate the exact 3D wishbone-plane instant axis, then align
    # the track rod line through that axis so bump steer vanishes at design.
    baseline = build_suspension(data)
    assert isinstance(baseline, DoubleWishboneSuspension)
    instant_axis = baseline.compute_instant_axis(baseline.initial_state())
    assert instant_axis is not None
    axis_point, _axis_dir = instant_axis
    tr_out = baseline.hardpoints[PointID.TRACKROD_OUTBOARD].data
    tr_in = tr_out + 0.3 * (axis_point.data - tr_out)
    data["hardpoints"]["trackrod_inboard"] = {
        "x": float(tr_in[0]),
        "y": float(tr_in[1]),
        "z": float(tr_in[2]),
    }

    suspension = build_suspension(data)
    assert isinstance(suspension, DoubleWishboneSuspension)
    state = suspension.initial_state()

    result = compute_velocity_instant_centers(suspension, state)
    assert result.valid
    assert result.front_view_ic is not None
    assert result.side_view_ic is not None
    assert result.angular_rate is not None

    plane_fvic = suspension.compute_front_view_instant_center(state)
    plane_svic = suspension.compute_side_view_instant_center(state)
    assert plane_fvic is not None
    assert plane_svic is not None
    assert float((result.front_view_ic - plane_fvic).norm()) < 1e-6
    assert float((result.side_view_ic - plane_svic).norm()) < 1e-6

    # Verify exact agreement with analytical deriv_camber_wrt_hub_z on a
    # zero-toe pure-bump state (rack held).
    wc = state.get(PointID.WHEEL_CENTER)
    steering_actuator = suspension.steering_actuator_coordinate()
    assert steering_actuator is not None
    bump_targets = [
        PointCoordinate(
            point=PointID.WHEEL_CENTER,
            direction=CoordinateAxis(Axis.Z),
            scope=Scope.CORNER,
            side=suspension.side,
        ).current_value_target(state.positions),
        steering_actuator.current_value_target(state.positions),
    ]
    tangents, solve_info = compute_state_tangents(
        state,
        suspension.constraints(),
        DerivedPointsManager(suspension.derived_spec()),
        bump_targets,
    )
    assert solve_info.full_column_rank
    row = suspension.compute_state_metrics(state, tangents)
    camber_deriv = row["deriv_camber_wrt_hub_z"]
    assert camber_deriv is not None
    fvsa_lateral = float(wc[Axis.Y]) - float(result.front_view_ic[Axis.Y])
    expected_camber_deriv = -180.0 / (math.pi * fvsa_lateral)
    assert camber_deriv == pytest.approx(expected_camber_deriv, abs=1e-6)


def test_double_wishbone_parallel_links_return_none_with_valid_status() -> None:
    """Parallel wishbones with zero bump steer report None ICs and VALID status."""
    data = yaml.safe_load((TEST_DATA / "geometry.yaml").read_text(encoding="utf-8"))
    data["config"].pop("camber_shim", None)
    # In geometry.yaml both wishbone planes are horizontal (Z=200 and Z=500), so
    # pure bump is vertical translation; place trackrod horizontally at Z=275
    # to eliminate bump steer as well.
    data["hardpoints"]["trackrod_inboard"]["z"] = 275.0
    suspension = build_suspension(data)
    assert isinstance(suspension, DoubleWishboneSuspension)
    state = suspension.initial_state()

    result = compute_velocity_instant_centers(suspension, state)
    assert result.valid
    assert result.status is InstantCenterStatus.VALID
    assert result.front_view_ic is None
    assert result.side_view_ic is None


def test_macpherson_zero_bump_steer_matches_plane_intersection() -> None:
    """Zero-bump-steer MacPherson strut matches plane-intersection ICs to < 1e-6 mm."""
    data = yaml.safe_load(
        (TEST_DATA / "macpherson_geometry.yaml").read_text(encoding="utf-8")
    )
    baseline = build_suspension(data)
    assert isinstance(baseline, MacPhersonSuspension)
    instant_axis = baseline.compute_instant_axis(baseline.initial_state())
    assert instant_axis is not None
    axis_point, _axis_dir = instant_axis
    tr_out = baseline.hardpoints[PointID.TRACKROD_OUTBOARD].data
    tr_in = tr_out + 0.3 * (axis_point.data - tr_out)
    data["hardpoints"]["trackrod_inboard"] = {
        "x": float(tr_in[0]),
        "y": float(tr_in[1]),
        "z": float(tr_in[2]),
    }

    suspension = build_suspension(data)
    assert isinstance(suspension, MacPhersonSuspension)
    state = suspension.initial_state()

    result = compute_velocity_instant_centers(suspension, state)
    assert result.valid
    assert result.front_view_ic is not None
    assert result.side_view_ic is not None

    plane_fvic = suspension.compute_front_view_instant_center(state)
    plane_svic = suspension.compute_side_view_instant_center(state)
    assert plane_fvic is not None
    assert plane_svic is not None
    assert float((result.front_view_ic - plane_fvic).norm()) < 1e-6
    assert float((result.side_view_ic - plane_svic).norm()) < 1e-6


def test_multi_link_exact_kinematic_identities_and_precomputed_tangent() -> None:
    """Multi-link FVIC and SVIC satisfy exact camber-gain and recession identities."""
    suspension = load_geometry(TEST_DATA / "multi_link_geometry.yaml")
    assert isinstance(suspension, MultiLinkSuspension)
    sweep = load_sweep(TEST_DATA / "corner_steer_bump_sweep.yaml", suspension)
    states, infos = solve_sweep(suspension, sweep)
    assert all(info.converged for info in infos)
    evaluated = compute_sweep_metrics(suspension, sweep, states)

    # Middle step is the straight-ahead (zero-steer, zero-toe) state where the
    # wheel spin axis lies strictly in chassis YZ.
    mid = len(states) // 2
    state = states[mid]
    row = cast("MetricRow", evaluated.rows[mid])
    wc = state.get(PointID.WHEEL_CENTER)

    result = compute_velocity_instant_centers(suspension, state)
    assert result.valid
    assert result.front_view_ic is not None
    assert result.side_view_ic is not None
    assert result.wheel_center_rate is not None
    assert result.angular_rate is not None

    # Method hooks on MultiLinkSuspension agree with compute_velocity_instant_centers.
    fvic_hook = suspension.compute_front_view_instant_center(state)
    svic_hook = suspension.compute_side_view_instant_center(state)
    assert fvic_hook is not None and svic_hook is not None
    np.testing.assert_allclose(fvic_hook.data, result.front_view_ic.data, atol=1e-12)
    np.testing.assert_allclose(svic_hook.data, result.side_view_ic.data, atol=1e-12)

    # Exact front-view camber-gain identity:
    # d(camber_deg)/dz = -180 / (pi * (WC_y - FVIC_y)) on left side (axle_x = 0).
    camber_deriv = row["deriv_camber_wrt_hub_z"]
    assert camber_deriv is not None
    fvsa_lateral = float(wc[Axis.Y]) - float(result.front_view_ic[Axis.Y])
    expected_camber_deriv = -180.0 / (math.pi * fvsa_lateral)
    assert camber_deriv == pytest.approx(expected_camber_deriv, abs=1e-6)
    # Also verify wx = 1 / (WC_y - FVIC_y) with unit vz = 1.
    assert float(result.wheel_center_rate[Axis.Z]) == pytest.approx(1.0, abs=1e-12)
    assert float(result.front_view_ic[Axis.Y]) == pytest.approx(
        float(wc[Axis.Y]) - 1.0 / float(result.angular_rate[Axis.X]),
        rel=1e-9,
    )

    # Exact side-view longitudinal-rate identity:
    # deriv_wheel_center_x_wrt_hub_z == vx/vz == (WC_z - SVIC_z) / (SVIC_x - WC_x).
    wc_x_deriv = row["deriv_wheel_center_x_wrt_hub_z"]
    assert wc_x_deriv is not None
    expected_wc_x_deriv = (float(wc[Axis.Z]) - float(result.side_view_ic[Axis.Z])) / (
        float(result.side_view_ic[Axis.X]) - float(wc[Axis.X])
    )
    assert wc_x_deriv == pytest.approx(expected_wc_x_deriv, abs=1e-6)

    # Passing a precomputed bump_tangent directly yields the identical result.
    steering_actuator = suspension.steering_actuator_coordinate()
    assert steering_actuator is not None
    tangents, _ = compute_state_tangents(
        state,
        suspension.constraints(),
        DerivedPointsManager(suspension.derived_spec()),
        [
            PointCoordinate(
                point=PointID.WHEEL_CENTER,
                direction=CoordinateAxis(Axis.Z),
                scope=Scope.CORNER,
                side=suspension.side,
            ).current_value_target(state.positions),
            steering_actuator.current_value_target(state.positions),
        ],
    )
    reused = compute_velocity_instant_centers(
        suspension,
        state,
        bump_tangent=tangents[0],
    )
    assert reused.valid
    assert reused.front_view_ic is not None and reused.side_view_ic is not None
    np.testing.assert_allclose(
        reused.front_view_ic.data, result.front_view_ic.data, atol=1e-12
    )
    np.testing.assert_allclose(
        reused.side_view_ic.data, result.side_view_ic.data, atol=1e-12
    )


def test_unsteered_multi_link_corner_computes_velocity_ics() -> None:
    """An unsteered multi-link corner (1-DOF toe link) computes valid FVIC and SVIC."""
    data = yaml.safe_load(
        (TEST_DATA / "multi_link_geometry.yaml").read_text(encoding="utf-8")
    )
    data["config"]["steering"] = {"type": "none"}
    data["hardpoints"]["toe_link_inboard"] = data["hardpoints"].pop("trackrod_inboard")
    data["hardpoints"]["toe_link_outboard"] = data["hardpoints"].pop(
        "trackrod_outboard"
    )
    suspension = build_suspension(data)
    assert isinstance(suspension, MultiLinkSuspension)
    state = suspension.initial_state()

    result = compute_velocity_instant_centers(suspension, state)
    assert result.valid
    assert result.front_view_ic is not None
    assert result.side_view_ic is not None


def test_multi_link_axle_symmetry_roll_center_and_anti_geometry() -> None:
    """Mirrored multi-link axle preserves IC symmetry, zero RC_y, and anti-geometry."""
    data = yaml.safe_load(
        (TEST_DATA / "multi_link_axle_geometry.yaml").read_text(encoding="utf-8")
    )
    data["vehicle_config"]["front_brake_bias"] = 0.65
    suspension = build_suspension(data)
    assert isinstance(suspension, AxleSuspension)

    # Solve a symmetric heave sweep (-20 mm, 0 mm, +20 mm) with rack held.
    steering_actuator = suspension.steering_actuator_coordinate()
    assert steering_actuator is not None
    left_z = PointCoordinate(
        point=suspension.resolve_target_key(PointID.WHEEL_CENTER, Side.LEFT),
        direction=CoordinateAxis(Axis.Z),
        scope=Scope.AXLE,
        side=Side.LEFT,
    )
    right_z = PointCoordinate(
        point=suspension.resolve_target_key(PointID.WHEEL_CENTER, Side.RIGHT),
        direction=CoordinateAxis(Axis.Z),
        scope=Scope.AXLE,
        side=Side.RIGHT,
    )
    heave_values = (-20.0, 0.0, 20.0)
    sweep = SweepConfig(
        target_sweeps=[
            [left_z.target(v) for v in heave_values],
            [right_z.target(v) for v in heave_values],
            [steering_actuator.target(0.0) for _ in heave_values],
        ]
    )
    states, infos = solve_sweep(suspension, sweep)
    assert all(info.converged for info in infos)
    evaluated = compute_sweep_metrics(suspension, sweep, states)

    for raw_row in evaluated.rows:
        axle_rows = cast("AxleMetricRows", raw_row)
        left_row = axle_rows.corners[Side.LEFT]
        right_row = axle_rows.corners[Side.RIGHT]

        assert left_row["fvic_y"] is not None and right_row["fvic_y"] is not None
        assert left_row["fvic_z"] is not None and right_row["fvic_z"] is not None
        assert left_row["svic_x"] is not None and right_row["svic_x"] is not None
        assert left_row["svic_z"] is not None and right_row["svic_z"] is not None

        assert left_row["fvic_y"] == pytest.approx(-right_row["fvic_y"], rel=1e-6)
        assert left_row["fvic_z"] == pytest.approx(right_row["fvic_z"], rel=1e-6)
        assert left_row["svic_x"] == pytest.approx(right_row["svic_x"], rel=1e-6)
        assert left_row["svic_z"] == pytest.approx(right_row["svic_z"], rel=1e-6)

        assert axle_rows.axle["roll_center_y"] == pytest.approx(0.0, abs=1e-4)
        rc_z = axle_rows.axle["roll_center_z"]
        assert rc_z is not None and math.isfinite(rc_z)

        # Front axle with front_brake_bias and driven_axle=front reports both
        # anti_dive and anti_squat symmetrically across left and right.
        for key in ("anti_dive", "anti_squat"):
            left_val = left_row[key]
            right_val = right_row[key]
            assert left_val is not None and math.isfinite(left_val)
            assert right_val is not None and math.isfinite(right_val)
            assert left_val == pytest.approx(right_val, rel=1e-6)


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
