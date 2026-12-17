from pathlib import Path

import numpy as np
import pytest

from kinematics.cli.io.loaders import load_geometry
from kinematics.cli.io.sweep_loader import load_sweep
from kinematics.core.constraints import DistanceConstraint
from kinematics.core.coordinates import CoordinateAxis, PointCoordinate
from kinematics.core.enums import Axis, PointID, Scope, TargetValueMode
from kinematics.core.points.derived.manager import (
    DerivedPointsManager,
    DerivedPointsSpec,
)
from kinematics.core.primitives.constants import TEST_TOLERANCE
from kinematics.core.primitives.geometry import Point3
from kinematics.core.solver import (
    ResidualComputer,
    SolverConfig,
    solve_least_squares_problem,
    solve_suspension_sweep,
)
from kinematics.core.state import SuspensionState
from kinematics.core.sweep import solve_sweep
from kinematics.core.targeting import SweepConfig

DATA_DIR = Path(__file__).parent.parent / "data"


@pytest.fixture
def simple_positions():
    return {
        PointID.LOWER_WISHBONE_INBOARD_FRONT: Point3([-1.0, 0.0, 0.0]),
        PointID.LOWER_WISHBONE_INBOARD_REAR: Point3([1.0, 0.0, 0.0]),
        PointID.LOWER_WISHBONE_OUTBOARD: Point3([0.0, 1.0, 0.0]),
    }


@pytest.fixture
def length_forward_leg(simple_positions):
    return np.linalg.norm(
        simple_positions[PointID.LOWER_WISHBONE_INBOARD_FRONT]
        - simple_positions[PointID.LOWER_WISHBONE_OUTBOARD],
    )


@pytest.fixture
def length_rearward_leg(simple_positions):
    return np.linalg.norm(
        simple_positions[PointID.LOWER_WISHBONE_INBOARD_REAR]
        - simple_positions[PointID.LOWER_WISHBONE_OUTBOARD]
    )


@pytest.fixture
def simple_constraints(simple_positions, length_forward_leg, length_rearward_leg):
    return [
        DistanceConstraint(
            p1=PointID.LOWER_WISHBONE_INBOARD_FRONT,
            p2=PointID.LOWER_WISHBONE_OUTBOARD,
            target_distance=length_forward_leg,
        ),
        DistanceConstraint(
            p1=PointID.LOWER_WISHBONE_INBOARD_REAR,
            p2=PointID.LOWER_WISHBONE_OUTBOARD,
            target_distance=length_rearward_leg,
        ),
    ]


@pytest.fixture
def simple_sweep_config():
    displacements = [0.0, 0.5, 1.0]
    point_targets = [
        PointCoordinate(
            PointID.LOWER_WISHBONE_OUTBOARD, CoordinateAxis(Axis.Z), Scope.CORNER
        ).target(d, TargetValueMode.RELATIVE)
        for d in displacements
    ]
    return SweepConfig([point_targets])


def make_noop_derived_manager():
    # No derived points -> empty spec
    spec = DerivedPointsSpec(functions={}, dependencies={})
    return DerivedPointsManager(spec)


def test_constraint_jacobian_propagates_through_derived_point():
    positions = {
        PointID.AXLE_INBOARD: Point3([0.0, 0.0, 0.0]),
        PointID.AXLE_OUTBOARD: Point3([2.0, 0.0, 0.0]),
        PointID.AXLE_MIDPOINT: Point3([1.0, 0.0, 0.0]),
        PointID.LOWER_WISHBONE_OUTBOARD: Point3([0.0, 1.0, 0.0]),
    }

    def axle_midpoint(current_positions):
        inboard = current_positions[PointID.AXLE_INBOARD]
        outboard = current_positions[PointID.AXLE_OUTBOARD]
        return inboard + (outboard - inboard) / 2.0

    derived_manager = DerivedPointsManager(
        DerivedPointsSpec(
            functions={PointID.AXLE_MIDPOINT: axle_midpoint},
            dependencies={
                PointID.AXLE_MIDPOINT: {
                    PointID.AXLE_INBOARD,
                    PointID.AXLE_OUTBOARD,
                }
            },
        )
    )
    state = SuspensionState(
        positions=positions,
        free_points={PointID.AXLE_OUTBOARD},
    )
    constraint = DistanceConstraint(
        PointID.AXLE_MIDPOINT,
        PointID.LOWER_WISHBONE_OUTBOARD,
        target_distance=np.sqrt(2.0),
    )
    computer = ResidualComputer(
        constraints=[constraint],
        derived_manager=derived_manager,
        state_buffer=state,
        n_target_variables=0,
    )

    free_array = state.get_free_array()
    analytical = computer.compute_jacobian(free_array, [])[0]
    finite_difference = np.empty(3)
    step = 1e-6
    for dimension in range(3):
        low = free_array.copy()
        high = free_array.copy()
        low[dimension] -= step
        high[dimension] += step
        finite_difference[dimension] = (
            computer.compute(high, [])[0] - computer.compute(low, [])[0]
        ) / (2.0 * step)

    np.testing.assert_allclose(analytical, finite_difference, rtol=1e-6, atol=1e-8)


def test_solve_sweep(
    simple_positions,
    simple_constraints,
    simple_sweep_config,
    length_forward_leg,
    length_rearward_leg,
):
    free_points = {PointID.LOWER_WISHBONE_OUTBOARD}

    # Create SuspensionState instead of separate positions and free_points
    initial_state = SuspensionState(positions=simple_positions, free_points=free_points)

    # Extract displacement values for assertions
    displacement_values = [
        target.value for target in simple_sweep_config.target_sweeps[0]
    ]

    states, solver_stats = solve_suspension_sweep(
        initial_state=initial_state,
        constraints=simple_constraints,
        sweep_config=simple_sweep_config,
        derived_manager=make_noop_derived_manager(),
        solver_config=SolverConfig(ftol=1e-6, xtol=1e-6, verbose=0),
        finalize_state=lambda positions: None,
    )

    assert len(states) == len(displacement_values)
    assert len(solver_stats) == len(displacement_values)

    # Check solver infos have expected structure
    for stat in solver_stats:
        assert hasattr(stat, "converged")
        assert hasattr(stat, "nfev")
        assert hasattr(stat, "max_residual")
        assert stat.converged is True  # Should converge for this simple test

    # Check each state maintains constraints
    for i, state in enumerate(states):
        p_front = state.positions[PointID.LOWER_WISHBONE_INBOARD_FRONT]
        p_rear = state.positions[PointID.LOWER_WISHBONE_INBOARD_REAR]
        p_outboard = state.positions[PointID.LOWER_WISHBONE_OUTBOARD]

        # Distance constraints
        assert np.linalg.norm(p_outboard - p_front) == pytest.approx(
            length_forward_leg, rel=TEST_TOLERANCE
        )
        assert np.linalg.norm(p_outboard - p_rear) == pytest.approx(
            length_rearward_leg, rel=TEST_TOLERANCE
        )

        # Target displacement
        assert p_outboard[2] == pytest.approx(
            displacement_values[i], rel=TEST_TOLERANCE
        )


def test_solve_least_squares_problem_rejects_underdetermined_lm():
    def residual_function(x: np.ndarray) -> np.ndarray:
        return np.array([x[0] + x[1]])

    with pytest.raises(ValueError, match=r"System is underdetermined"):
        solve_least_squares_problem(
            residual_function=residual_function,
            x_0=np.zeros(2),
            n_residuals=1,
        )


def test_solve_sweep_rejects_converged_infeasible_target(
    simple_positions,
    simple_constraints,
):
    initial_state = SuspensionState(
        positions=simple_positions,
        free_points={PointID.LOWER_WISHBONE_OUTBOARD},
    )
    infeasible_target = PointCoordinate(
        PointID.LOWER_WISHBONE_OUTBOARD, CoordinateAxis(Axis.Z), Scope.CORNER
    ).target(10.0, TargetValueMode.ABSOLUTE)

    with pytest.raises(RuntimeError, match=r"sweep step 0.*Worst residual row"):
        solve_suspension_sweep(
            initial_state=initial_state,
            constraints=simple_constraints,
            sweep_config=SweepConfig([[infeasible_target]]),
            derived_manager=make_noop_derived_manager(),
            finalize_state=lambda positions: None,
        )


@pytest.mark.parametrize(
    ("geometry_file", "sweep_file"),
    [
        ("axle_geometry_rocker.yaml", "axle_rocker_sweep.yaml"),
        ("geometry.yaml", "sweep.yaml"),
        ("corner_rocker_damper_geometry.yaml", "corner_steer_bump_sweep.yaml"),
    ],
)
def test_predictor_warm_start_reduces_nfev_and_preserves_states(
    monkeypatch: pytest.MonkeyPatch,
    geometry_file: str,
    sweep_file: str,
) -> None:
    import kinematics.core.solver as solver_module

    suspension = load_geometry(DATA_DIR / geometry_file)
    sweep_config = load_sweep(DATA_DIR / sweep_file, suspension)

    predicted_states, predicted_stats = solve_sweep(suspension, sweep_config)

    monkeypatch.setattr(
        solver_module,
        "_predict_initial_guess",
        lambda _computer, _x_prev2, x_prev1, *_rest: x_prev1,
    )
    baseline_states, baseline_stats = solve_sweep(suspension, sweep_config)

    assert sum(stat.nfev for stat in predicted_stats) <= sum(
        stat.nfev for stat in baseline_stats
    )
    assert len(predicted_states) == len(baseline_states)
    for predicted_state, baseline_state in zip(
        predicted_states,
        baseline_states,
        strict=True,
    ):
        for point_id in baseline_state.positions:
            np.testing.assert_allclose(
                predicted_state.positions[point_id].data,
                baseline_state.positions[point_id].data,
                rtol=0.0,
                atol=1e-9,
            )


def test_predictor_warm_start_handles_direction_reversal_and_nonuniform_steps(
    simple_positions,
    simple_constraints,
) -> None:
    initial_state = SuspensionState(
        positions=simple_positions,
        free_points={PointID.LOWER_WISHBONE_OUTBOARD},
    )
    displacements = [0.0, 0.25, 0.75, 0.75, -0.5, -0.75]
    targets = [
        PointCoordinate(
            PointID.LOWER_WISHBONE_OUTBOARD, CoordinateAxis(Axis.Z), Scope.CORNER
        ).target(displacement, TargetValueMode.RELATIVE)
        for displacement in displacements
    ]

    states, stats = solve_suspension_sweep(
        initial_state=initial_state,
        constraints=simple_constraints,
        sweep_config=SweepConfig([targets]),
        derived_manager=make_noop_derived_manager(),
        finalize_state=lambda positions: None,
    )

    assert all(stat.converged for stat in stats)
    for state, displacement in zip(states, displacements, strict=True):
        assert state.positions[PointID.LOWER_WISHBONE_OUTBOARD][Axis.Z] == (
            pytest.approx(displacement, abs=1e-9)
        )
