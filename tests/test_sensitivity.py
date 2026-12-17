"""Focused tests for solution-manifold tangent computation."""

from pathlib import Path

import numpy as np
import pytest

from kinematics.cli.io.loaders import load_geometry
from kinematics.cli.io.sweep_loader import load_sweep
from kinematics.core.constraints import Constraint, FixedAxisConstraint
from kinematics.core.coordinates import (
    ActuatorCoordinate,
    CoordinateAxis,
    CoordinateTarget,
    CoordinateVector,
    PointCoordinate,
)
from kinematics.core.enums import Axis, PointID, Scope, TargetValueMode
from kinematics.core.points.derived.manager import (
    DerivedPointsManager,
    DerivedPointsSpec,
)
from kinematics.core.primitives.geometry import Direction3, Point3, extract_array
from kinematics.core.sensitivity import (
    TangentField,
    combine_tangents,
    compute_constraint_tangent_spaces,
    compute_state_tangents,
)
from kinematics.core.solver import convert_targets_to_absolute
from kinematics.core.state import SuspensionState
from kinematics.core.steering_axis import (
    compute_steering_response_axes,
    compute_steering_response_axes_for_states,
)
from kinematics.core.sweep import compute_sweep_tangents, solve_sweep
from kinematics.core.targeting import SweepConfig

DATA_DIR = Path(__file__).parent / "data"
FD_STEP = 0.25


def _bump_target(value: float) -> CoordinateTarget:
    return PointCoordinate(
        PointID.WHEEL_CENTER, CoordinateAxis(Axis.Z), Scope.CORNER
    ).target(value, TargetValueMode.ABSOLUTE)


def test_corner_tangent_matches_finite_difference(
    double_wishbone_geometry_file,
) -> None:
    corner = load_geometry(double_wishbone_geometry_file)
    initial = corner.initial_state()
    design_z = float(initial.positions[PointID.WHEEL_CENTER][Axis.Z])
    trackrod_inboard_y = float(initial.positions[PointID.TRACKROD_INBOARD][Axis.Y])
    target_z = design_z + 10.0
    rack_coordinate = next(
        coordinate
        for coordinate in corner.drive_coordinates()
        if coordinate.id == "rack"
    )
    assert isinstance(rack_coordinate, ActuatorCoordinate)
    rack_target = rack_coordinate.with_direction(CoordinateAxis(Axis.Y)).target(
        trackrod_inboard_y, TargetValueMode.ABSOLUTE
    )
    targets = [_bump_target(target_z), rack_target]

    state = solve_sweep(corner, SweepConfig([[targets[0]], [targets[1]]]))[0][0]
    fields, solve_info = compute_state_tangents(
        state,
        corner.constraints(),
        DerivedPointsManager(corner.derived_spec()),
        targets,
    )

    states = solve_sweep(
        corner,
        SweepConfig(
            [
                [_bump_target(target_z - FD_STEP), _bump_target(target_z + FD_STEP)],
                [
                    rack_target,
                    rack_target,
                ],
            ]
        ),
    )[0]
    field = fields[0]
    for point_id in state.positions:
        finite_difference = (
            extract_array(states[1].positions[point_id])
            - extract_array(states[0].positions[point_id])
        ) / (2.0 * FD_STEP)
        np.testing.assert_allclose(
            field.rate(point_id),
            finite_difference,
            rtol=1e-3,
            atol=1e-5,
        )

    assert not solve_info.rank_deficient
    assert solve_info.rank == solve_info.n_variables
    assert solve_info.smallest_singular_value > 0.0
    assert np.isfinite(solve_info.condition_number)
    assert solve_info.full_column_rank
    assert solve_info.nullity == 0
    assert solve_info.rate_consistent
    assert solve_info.response_for_target(0).unique
    assert solve_info.response_for_target(1).unique
    assert field.rate(PointID.WHEEL_CENTER)[Axis.Z] == pytest.approx(1.0)


def test_full_rank_inconsistent_tangent_is_not_reported_as_unique() -> None:
    point = PointID.WHEEL_CENTER
    state = SuspensionState(
        positions={point: Point3([1.0, 2.0, 3.0])},
        free_points={point},
    )
    constraints: list[Constraint] = [
        FixedAxisConstraint(point, axis, float(state.positions[point][axis]))
        for axis in Axis
    ]
    target = PointCoordinate(point, CoordinateAxis(Axis.X), Scope.CORNER).target(
        1.0, TargetValueMode.ABSOLUTE
    )

    _fields, info = compute_state_tangents(
        state,
        constraints,
        DerivedPointsManager(DerivedPointsSpec({}, {})),
        [target],
    )

    response = info.response_for_target(0)
    assert info.full_column_rank
    assert info.nullity == 0
    assert info.mobility == 0
    assert info.target_rank == 0
    assert not info.rate_consistent
    # The reduced solve never compromises permanent constraints to partially
    # satisfy an impossible target request.
    assert response.max_constraint_rate_residual == pytest.approx(0.0)
    assert response.selected_target_rate_residual == pytest.approx(1.0)
    assert response.max_other_target_rate_residual == 0.0
    assert response.max_rate_residual > response.consistency_tolerance
    assert not response.rate_consistent
    assert not response.unique


def test_consistent_but_underconstrained_tangent_is_not_unique() -> None:
    point = PointID.WHEEL_CENTER
    state = SuspensionState(
        positions={point: Point3([1.0, 2.0, 3.0])},
        free_points={point},
    )
    target = PointCoordinate(point, CoordinateAxis(Axis.X), Scope.CORNER).target(
        1.0, TargetValueMode.ABSOLUTE
    )

    _fields, info = compute_state_tangents(
        state,
        [],
        DerivedPointsManager(DerivedPointsSpec({}, {})),
        [target],
    )

    response = info.response_for_target(0)
    assert info.rank == 1
    assert info.nullity == 2
    assert not info.full_column_rank
    assert info.rank_deficient
    assert response.rate_consistent
    assert not response.unique


def test_one_dof_mechanism_needs_no_hold_beyond_its_driver() -> None:
    point = PointID.WHEEL_CENTER
    state = SuspensionState(
        positions={point: Point3([1.0, 2.0, 3.0])},
        free_points={point},
    )
    constraints: list[Constraint] = [
        FixedAxisConstraint(point, Axis.Y, 2.0),
        FixedAxisConstraint(point, Axis.Z, 3.0),
    ]
    target = PointCoordinate(point, CoordinateAxis(Axis.X), Scope.CORNER).target(
        1.0, TargetValueMode.ABSOLUTE
    )

    fields, info = compute_state_tangents(
        state,
        constraints,
        DerivedPointsManager(DerivedPointsSpec({}, {})),
        [target],
    )

    assert info.constraint_rank == 2
    assert info.mobility == 1
    assert info.target_rank == 1
    assert info.nullity == 0
    assert info.response_for_target(0).unique
    assert fields[0].rate(point) == pytest.approx([1.0, 0.0, 0.0])


def test_ill_conditioning_cannot_hide_an_inconsistent_target_basis() -> None:
    point = PointID.WHEEL_CENTER
    state = SuspensionState(
        positions={point: Point3([1.0, 2.0, 3.0])},
        free_points={point},
    )
    constraints: list[Constraint] = [FixedAxisConstraint(point, Axis.Z, 3.0)]
    targets = [
        PointCoordinate(
            point,
            CoordinateVector(Direction3([1.0, y_component, 0.0])),
            Scope.CORNER,
        ).target(1.0, TargetValueMode.ABSOLUTE)
        for y_component in (0.0, 1e-12, 2e-12)
    ]

    _fields, info = compute_state_tangents(
        state,
        constraints,
        DerivedPointsManager(DerivedPointsSpec({}, {})),
        targets,
    )

    response = info.response_for_target(0)
    assert info.full_column_rank
    assert info.condition_number > 1e11
    assert response.max_rate_residual > 0.3
    assert response.max_rate_residual > response.consistency_tolerance
    assert not response.rate_consistent
    assert not response.unique


def test_target_rate_diagnostics_cover_selected_and_held_targets() -> None:
    point = PointID.WHEEL_CENTER
    state = SuspensionState(
        positions={point: Point3([1.0, 2.0, 3.0])},
        free_points={point},
    )
    targets = [
        PointCoordinate(point, CoordinateAxis(axis), Scope.CORNER).target(
            float(state.positions[point][axis]), TargetValueMode.ABSOLUTE
        )
        for axis in Axis
    ]

    _fields, info = compute_state_tangents(
        state,
        [],
        DerivedPointsManager(DerivedPointsSpec({}, {})),
        targets,
    )

    for target_index in range(3):
        response = info.response_for_target(target_index)
        assert response.target_rate_residuals == pytest.approx((0.0, 0.0, 0.0))
        assert response.selected_target_rate_residual == pytest.approx(0.0)
        assert response.max_other_target_rate_residual == pytest.approx(0.0)
        assert response.unique

    with pytest.raises(KeyError, match="target index 3"):
        info.response_for_target(3)


def test_combine_tangents_is_linear() -> None:
    target = _bump_target(0.0)
    field_a = TangentField(
        target_index=0,
        target=target,
        rates={PointID.WHEEL_CENTER: np.array([1.0, 0.0, 0.0])},
    )
    field_b = TangentField(
        target_index=1,
        target=target,
        rates={PointID.WHEEL_CENTER: np.array([0.0, 2.0, 0.0])},
    )

    combined = combine_tangents([field_a, field_b], [2.0, -1.0])

    np.testing.assert_allclose(combined[PointID.WHEEL_CENTER], [2.0, -2.0, 0.0])


def test_shared_constraint_tangent_space_matches_independent_computation() -> None:
    suspension = load_geometry(DATA_DIR / "axle_geometry_rocker.yaml")
    sweep_config = load_sweep(DATA_DIR / "axle_rocker_sweep.yaml", suspension)
    states, _stats = solve_sweep(suspension, sweep_config)

    constraints = suspension.constraints()
    derived_manager = DerivedPointsManager(suspension.derived_spec())
    shared_spaces = compute_constraint_tangent_spaces(
        states,
        constraints,
        derived_manager,
    )

    shared_tangents = compute_sweep_tangents(
        suspension,
        sweep_config,
        states,
        constraint_tangent_spaces=shared_spaces,
    )
    shared_axes = compute_steering_response_axes_for_states(
        suspension,
        states,
        requested_option_id=sweep_config.suspension_hold_id,
        constraint_tangent_spaces=shared_spaces,
    )

    initial_state = suspension.initial_state()
    held_targets = list(sweep_config.hold.materialize(initial_state.positions))
    for step_index, state in enumerate(states):
        step_targets = convert_targets_to_absolute(
            [target_sweep[step_index] for target_sweep in sweep_config.target_sweeps],
            initial_state,
        )
        step_targets.extend(held_targets)

        independent_fields, independent_info = compute_state_tangents(
            state,
            constraints,
            derived_manager,
            step_targets,
            post_derived_update=suspension.apply_ground_closure,
        )
        shared_fields = shared_tangents.per_step[step_index]
        shared_info = shared_tangents.solve_infos[step_index]

        assert shared_info == independent_info
        assert len(shared_fields) == len(independent_fields)
        for shared_field, independent_field in zip(
            shared_fields,
            independent_fields,
            strict=True,
        ):
            assert shared_field.target_index == independent_field.target_index
            assert shared_field.rates.keys() == independent_field.rates.keys()
            for point_id in independent_field.rates:
                np.testing.assert_allclose(
                    shared_field.rates[point_id],
                    independent_field.rates[point_id],
                    rtol=0.0,
                    atol=1e-14,
                )

        partial_fields, partial_info = compute_state_tangents(
            state,
            constraints,
            derived_manager,
            step_targets,
            post_derived_update=suspension.apply_ground_closure,
            constraint_tangent_space=shared_spaces[step_index],
            propagate_target_indices=(0,),
        )
        assert partial_info == independent_info
        assert len(partial_fields) == 1
        for point_id in independent_fields[0].rates:
            np.testing.assert_allclose(
                partial_fields[0].rates[point_id],
                independent_fields[0].rates[point_id],
                rtol=0.0,
                atol=1e-14,
            )

        independent_axes = compute_steering_response_axes(
            suspension,
            state,
            requested_option_id=sweep_config.suspension_hold_id,
        )
        assert len(shared_axes[step_index]) == len(independent_axes)
        for shared_axis, independent_axis in zip(
            shared_axes[step_index],
            independent_axes,
            strict=True,
        ):
            assert shared_axis.upright_label == independent_axis.upright_label
            assert shared_axis.status is independent_axis.status
            assert shared_axis.screw_axis_status is independent_axis.screw_axis_status
            assert shared_axis.axis is not None and independent_axis.axis is not None
            np.testing.assert_allclose(
                shared_axis.axis.point.data,
                independent_axis.axis.point.data,
                rtol=0.0,
                atol=1e-13,
            )
            np.testing.assert_allclose(
                shared_axis.axis.direction.data,
                independent_axis.axis.direction.data,
                rtol=0.0,
                atol=1e-13,
            )
            assert shared_axis.axis.pitch == pytest.approx(
                independent_axis.axis.pitch,
                rel=0.0,
                abs=1e-13,
            )
            assert shared_axis.axis.angular_rate == pytest.approx(
                independent_axis.axis.angular_rate,
                rel=0.0,
                abs=1e-13,
            )
