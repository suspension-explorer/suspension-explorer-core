"""Motion-derived instant centers, checked against geometry and finite motion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import yaml

import kinematics.core.instant_centers as instant_centers_module
from kinematics.cli.io.loaders import load_geometry
from kinematics.core.capabilities.reference import reference_configurations
from kinematics.core.coordinates import (
    CoordinateAxis,
    PointCoordinate,
    TargetValueMode,
)
from kinematics.core.diagnostics import DiagnosticCategory
from kinematics.core.elements import UprightElement
from kinematics.core.enums import Axis, PointID, Scope
from kinematics.core.input import build_suspension
from kinematics.core.instant_centers import (
    InstantCenters,
    compute_motion_instant_centers,
    instant_centers_from_twist,
)
from kinematics.core.metrics.catalog import (
    geometric_instant_center_metric_keys,
    get_motion_instant_center_metrics,
)
from kinematics.core.metrics.main import AxleMetricRows, MetricRow
from kinematics.core.metrics.registry import metric_specs_for_suspension
from kinematics.core.primitives.geometry import Point3, Vector3
from kinematics.core.primitives.point_ref import Side
from kinematics.core.screw_axis import RigidBodyTwist, fit_rigid_body_twist
from kinematics.core.suspensions.axle import AxleSuspension
from kinematics.core.suspensions.base import Suspension
from kinematics.core.suspensions.corner import (
    CornerSuspension,
    DoubleWishboneSuspension,
    MacPhersonSuspension,
)
from kinematics.core.sweep import EvaluatedSweep, solve_evaluated_sweep, solve_sweep
from kinematics.core.targeting import SweepConfig

TEST_DATA = Path(__file__).parent / "data"
MOTION_KEYS = {metric.column_name for metric in get_motion_instant_center_metrics()}


def _document(filename: str) -> dict:
    return yaml.safe_load((TEST_DATA / filename).read_text(encoding="utf-8"))


def _with_anti_inputs(document: dict, position: str = "front") -> dict:
    vehicle = document.get("vehicle_config", document.get("config"))
    vehicle["front_brake_bias"] = 0.6
    vehicle["driven_axle"] = position
    if "config" in document:
        document["config"]["axle_position"] = position
    return document


def _bump_sweep(
    suspension: Suspension, travels: dict[Side, list[float]]
) -> SweepConfig:
    """Move the given wheel centers relative to design with steering held."""
    targets = [
        [
            PointCoordinate(
                point=suspension.resolve_target_key(PointID.WHEEL_CENTER, side),
                direction=CoordinateAxis(Axis.Z),
                scope=Scope.CORNER,
                side=side,
            ).target(travel, TargetValueMode.RELATIVE)
            for travel in side_travels
        ]
        for side, side_travels in travels.items()
    ]
    n_steps = len(targets[0])
    targets.extend(
        [actuator.target(0.0, TargetValueMode.RELATIVE)] * n_steps
        for actuator in suspension.required_actuator_coordinates()
    )
    return SweepConfig(targets)


def _evaluate_corner(
    suspension: Suspension, travels: list[float]
) -> tuple[EvaluatedSweep, list[MetricRow]]:
    evaluated = solve_evaluated_sweep(
        suspension, _bump_sweep(suspension, {suspension.side: travels})
    )
    return evaluated, cast("list[MetricRow]", evaluated.metrics.rows)


def _centers(suspension: Suspension, state, side: Side) -> InstantCenters:
    result = compute_motion_instant_centers(suspension, state)[side]
    assert result.centers is not None, result.message
    return result.centers


def _twist(rate_at_reference, rotation_rate, reference) -> RigidBodyTwist:
    return RigidBodyTwist(
        reference_point=Point3(reference),
        reference_point_rate=Vector3(rate_at_reference),
        rotation_rate_vector=Vector3(rotation_rate),
        fit_rms=0.0,
        fit_max=0.0,
        fit_rank=6,
        point_count=4,
        rate_scale=1.0,
        geometry_scale=100.0,
    )


@pytest.mark.parametrize("side_sign", [1.0, -1.0])
def test_front_view_center_is_inboard_for_negative_camber_gain(side_sign):
    # The upright pivots 1000 mm inboard of and 100 mm below the wheel center.
    wheel_center = Point3((25.0, side_sign * 800.0, 300.0))
    twist = _twist(
        (0.0, -side_sign * 0.1, 1.0), (side_sign * 0.001, 0.0, 0.0), wheel_center.data
    )
    centers = instant_centers_from_twist(twist, wheel_center)
    assert centers.side_view is None
    assert centers.front_view is not None
    np.testing.assert_allclose(
        centers.front_view.data, [25.0, -side_sign * 200.0, 200.0], atol=1e-9
    )


def test_side_view_center_uses_the_wheel_center_rate_not_the_fit_reference():
    # A pivot at (-1500, 800, 450) turning about Y, fitted about another point.
    wheel_center = Point3((0.0, 800.0, 300.0))
    pivot = np.array([-1500.0, 800.0, 450.0])
    reference = np.array([40.0, 740.0, 360.0])
    rotation_rate = np.array([0.0, -1.0 / 1500.0, 0.0])
    twist = _twist(np.cross(rotation_rate, reference - pivot), rotation_rate, reference)
    centers = instant_centers_from_twist(twist, wheel_center)
    assert centers.front_view is None
    assert centers.side_view is not None
    np.testing.assert_allclose(centers.side_view.data, pivot, atol=1e-9)


def test_trailing_arm_motion_metrics_equal_the_exact_pivot_axis_metrics():
    # The arm turns about a fixed pivot, so the geometric family is exact.
    suspension = build_suspension(
        _with_anti_inputs(_document("trailing_arm_coilover_geometry.yaml"), "rear")
    )
    evaluated, rows = _evaluate_corner(suspension, [-30.0, 0.0, 30.0])
    assert not evaluated.diagnostics
    for row in rows:
        assert row["anti_lift"] is not None
        assert row["anti_squat"] is not None
        for key in geometric_instant_center_metric_keys():
            assert row[f"{key}_motion"] == pytest.approx(row[key], rel=1e-7, abs=1e-7)


def _aim_track_rod_at_instant_axis(document: dict) -> Suspension:
    """Make the design-state motion follow the geometric instant axis."""
    baseline = build_suspension(document)
    assert isinstance(baseline, DoubleWishboneSuspension | MacPhersonSuspension)
    instant_axis = baseline.compute_instant_axis(baseline.initial_state())
    assert instant_axis is not None
    outboard = baseline.hardpoints[PointID.TRACKROD_OUTBOARD].data
    inboard = outboard + 0.3 * (instant_axis[0].data - outboard)
    document["hardpoints"]["trackrod_inboard"] = dict(
        zip("xyz", map(float, inboard), strict=True)
    )
    return build_suspension(document)


@pytest.mark.parametrize("filename", ["geometry.yaml", "macpherson_geometry.yaml"])
def test_centers_match_when_the_track_rod_meets_the_instant_axis(filename):
    document = _document(filename)
    if filename == "geometry.yaml":
        # Tilt the upper wishbone so its plane meets the lower one in both views.
        document["hardpoints"]["upper_wishbone_inboard_front"]["z"] = 470.0
        document["hardpoints"]["upper_wishbone_inboard_rear"]["z"] = 490.0
        document["config"].pop("camber_shim", None)
    suspension = _aim_track_rod_at_instant_axis(document)
    state = suspension.initial_state()
    centers = _centers(suspension, state, suspension.side)
    geometric_side = suspension.compute_side_view_instant_center(state)
    geometric_front = suspension.compute_front_view_instant_center(state)
    assert geometric_side is not None and centers.side_view is not None
    assert geometric_front is not None and centers.front_view is not None
    np.testing.assert_allclose(centers.side_view.data, geometric_side.data, atol=1e-6)
    np.testing.assert_allclose(centers.front_view.data, geometric_front.data, atol=1e-6)


def test_zero_heading_change_does_not_imply_equal_centers():
    # This track rod keeps the wheel heading constant in bump, but still turns the
    # upright about its steering axis relative to the wishbone-plane motion.
    document = _document("geometry.yaml")
    points = document["hardpoints"]
    points["upper_wishbone_inboard_front"]["z"] = 530.0
    points["upper_wishbone_inboard_rear"]["z"] = 480.0
    points["trackrod_inboard"] = {
        "x": 49.35739384854372,
        "y": 199.58900184632466,
        "z": 273.3570991660548,
    }
    suspension = build_suspension(document)
    evaluated, rows = _evaluate_corner(suspension, [0.0])
    assert rows[0]["deriv_steer_angle_wrt_hub_z"] == pytest.approx(0.0, abs=1e-9)
    state = evaluated.states[0]
    geometric = suspension.compute_front_view_instant_center(state)
    motion = _centers(suspension, state, suspension.side).front_view
    assert geometric is not None and motion is not None
    np.testing.assert_allclose(geometric.data[1:], [24790.0, 200.0], rtol=1e-6)
    np.testing.assert_allclose(motion.data[1:], [25326.53631, 194.63687], rtol=1e-6)


def test_raising_the_track_rod_separates_the_centers():
    document = _document("geometry.yaml")
    document["hardpoints"]["upper_wishbone_inboard_front"]["z"] = 470.0
    document["hardpoints"]["upper_wishbone_inboard_rear"]["z"] = 490.0
    document["config"].pop("camber_shim", None)
    _aim_track_rod_at_instant_axis(document)
    document["hardpoints"]["trackrod_inboard"]["z"] += 20.0
    suspension = build_suspension(document)
    state = suspension.initial_state()
    centers = _centers(suspension, state, suspension.side)
    geometric_side = suspension.compute_side_view_instant_center(state)
    assert geometric_side is not None and centers.side_view is not None
    assert (centers.side_view - geometric_side).norm() > 1.0


def test_parallel_links_put_both_centers_at_infinity_without_a_warning():
    document = _document("geometry.yaml")
    document["config"].pop("camber_shim", None)
    document["hardpoints"]["trackrod_inboard"]["z"] = document["hardpoints"][
        "trackrod_outboard"
    ]["z"]
    suspension = build_suspension(document)
    evaluated, rows = _evaluate_corner(suspension, [0.0])
    centers = _centers(suspension, evaluated.states[0], suspension.side)
    assert centers == InstantCenters(side_view=None, front_view=None)
    assert all(rows[0][key] is None for key in MOTION_KEYS)
    assert not evaluated.diagnostics


@pytest.mark.parametrize(
    "filename",
    [
        "geometry.yaml",
        "macpherson_geometry.yaml",
        "multi_link_geometry.yaml",
        "trailing_arm_coilover_geometry.yaml",
    ],
)
def test_centers_match_finite_wheel_travel(filename):
    # Refitting the twist to positions solved either side of the state checks the
    # analytical tangent and its held coordinates independently.
    suspension = load_geometry(TEST_DATA / filename)
    step = 0.5
    states, _ = solve_sweep(
        suspension, _bump_sweep(suspension, {suspension.side: [-step, 0.0, step]})
    )
    below, state, above = states
    keys = next(
        element.point_keys
        for element in suspension.assembly().elements
        if isinstance(element, UprightElement)
    )
    rates = {
        key: (above.get(key).data - below.get(key).data) / (2.0 * step) for key in keys
    }
    twist = fit_rigid_body_twist(state.positions, rates, keys)
    wheel_center = state.get(PointID.WHEEL_CENTER)
    expected = instant_centers_from_twist(twist, wheel_center)
    actual = _centers(suspension, state, suspension.side)
    for name, axis in (("side_view", Axis.X), ("front_view", Axis.Y)):
        expected_center, center = getattr(expected, name), getattr(actual, name)
        assert expected_center is not None and center is not None
        # Compare curvature, which stays well scaled for distant centers.
        assert 1.0 / (center[axis] - wheel_center[axis]) == pytest.approx(
            1.0 / (expected_center[axis] - wheel_center[axis]), rel=1e-3, abs=1e-8
        )


def test_multi_link_front_center_gives_the_exact_camber_gain():
    suspension = load_geometry(TEST_DATA / "multi_link_geometry.yaml")
    evaluated, rows = _evaluate_corner(suspension, [0.0])
    row = rows[0]
    wheel_center = evaluated.states[0].get(PointID.WHEEL_CENTER)
    camber_gain = row["deriv_camber_wrt_hub_z"]
    recession_gain = row["deriv_wheel_center_x_wrt_hub_z"]
    fvic_y, svic_x, svic_z = (
        row["fvic_y_motion"],
        row["svic_x_motion"],
        row["svic_z_motion"],
    )
    assert camber_gain is not None and recession_gain is not None
    assert fvic_y is not None and svic_x is not None and svic_z is not None
    assert camber_gain == pytest.approx(
        -math.degrees(1.0 / (wheel_center[Axis.Y] - fvic_y)), abs=1e-6
    )
    assert recession_gain == pytest.approx(
        (wheel_center[Axis.Z] - svic_z) / (svic_x - wheel_center[Axis.X]), abs=1e-9
    )


def test_axle_corner_centers_match_the_corner_alone_in_roll():
    # Each wheel's response holds the other wheel, so it equals the lone corner's.
    axle = load_geometry(TEST_DATA / "macpherson_axle_geometry.yaml")
    assert isinstance(axle, AxleSuspension)
    states, _ = solve_sweep(
        axle, _bump_sweep(axle, {Side.LEFT: [15.0], Side.RIGHT: [-10.0]})
    )
    for side, corner in axle.corners.items():
        paired = _centers(axle, states[0], side)
        alone = _centers(corner, axle.corner_state(states[0], side), side)
        for name in ("side_view", "front_view"):
            np.testing.assert_allclose(
                getattr(paired, name).data, getattr(alone, name).data, rtol=1e-6
            )


def test_multi_link_axle_reports_symmetric_motion_metrics():
    axle = build_suspension(
        _with_anti_inputs(_document("multi_link_axle_geometry.yaml"))
    )
    travels = [-20.0, 0.0, 20.0]
    evaluated = solve_evaluated_sweep(
        axle, _bump_sweep(axle, {Side.LEFT: travels, Side.RIGHT: travels})
    )
    rows = cast("list[AxleMetricRows]", evaluated.metrics.rows)
    for row in rows:
        left, right = row.corners[Side.LEFT], row.corners[Side.RIGHT]
        for key in ("svic_x", "svic_z", "fvic_z", "anti_dive", "anti_squat"):
            left_value = left[f"{key}_motion"]
            assert left_value is not None
            assert left_value == pytest.approx(right[f"{key}_motion"], rel=1e-6)
        assert row.axle["roll_center_y_motion"] == pytest.approx(0.0, abs=1e-4)
        assert row.axle["roll_center_z_motion"] is not None
        assert "roll_center_z" not in row.axle

    emitted = set(rows[0].flat_row())
    assert "svic_x_left" not in emitted
    assert "roll_center_y" not in metric_specs_for_suspension(axle)


def test_every_supported_configuration_has_motion_centers():
    checked = set()
    for selectors, suspension in reference_configurations():
        results = compute_motion_instant_centers(suspension, suspension.initial_state())
        for side, result in results.items():
            assert result.centers is not None, (selectors, side, result.message)
        specs = metric_specs_for_suspension(suspension)
        assert specs.keys() >= MOTION_KEYS
        checked.add((selectors.architecture, isinstance(suspension, CornerSuspension)))
    assert len(checked) == 8


def test_failed_bump_solve_leaves_other_metrics_and_reports_once(monkeypatch):
    def fail(*_args, **_kwargs):
        raise np.linalg.LinAlgError("synthetic failure")

    monkeypatch.setattr(instant_centers_module, "compute_state_tangents", fail)
    suspension = load_geometry(TEST_DATA / "macpherson_geometry.yaml")
    evaluated, rows = _evaluate_corner(suspension, [0.0, 10.0])
    for row in rows:
        assert row["svic_x"] is not None
        assert row["deriv_camber_wrt_hub_z"] is not None
        assert all(row[key] is None for key in MOTION_KEYS)
    issues = [
        issue
        for issue in evaluated.diagnostics
        if issue.category is DiagnosticCategory.INSTANT_CENTERS
    ]
    assert len(issues) == 1
    assert "2 upright frame(s)" in issues[0].message
    assert "synthetic failure" in issues[0].message
