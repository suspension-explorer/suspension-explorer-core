"""Solve suspension sweeps and coordinate their analytical products.

Authored sweep targets have two jobs here: they define the nonlinear states
that are actually solved, and their per-state analytical tangent basis supplies
ordinary derivative metrics.  A partial derivative holds every other
coordinate in that authored basis at zero rate, so it necessarily inherits the
sweep's boundary conditions.

An authored ``hold: true`` control uses the same scalar-coordinate machinery
but captures its value once from the sweep reference state.  Its absolute
target is then appended to every nonlinear solve and every authored tangent
basis.  This is distinct from the steering-response hold below, which captures
the selected suspension coordinate afresh at each already-solved state.

The motion-derived steering axis is intentionally calculated through a second,
semantically separate derivative product.  At every accepted state the
suspension topology provides a steering actuator and an independent set of
suspension-travel holds.  The steering-response module solves that analytical
derivative at the current state and fits each upright's screw axis.  This keeps
virtual steering metrics independent of wheel-center, damper, heave, or roll
targets used to reach the state while still avoiding nonlinear perturbation or
finite differences.

The orchestration below therefore keeps authored :class:`SweepTangents` and
isolated steering-response axes as separate values and passes each only to its
intended consumers.  A future complete sweep-path screw axis would be a third
product formed from coordinated authored target rates, not another name for
either of these two.
"""

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from kinematics.core.coordinates import validate_sweep_controls
from kinematics.core.diagnostics import (
    DiagnosticCategory,
    DiagnosticIssue,
    DiagnosticSeverity,
    diagnose_sweep,
)
from kinematics.core.instant_centers import (
    MotionInstantCenterResult,
    compute_motion_instant_centers_for_states,
)
from kinematics.core.metrics.main import AxleMetricRows, MetricRow
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.point_ref import PointKey, Side
from kinematics.core.screw_axis import ScrewAxisStatus
from kinematics.core.sensitivity import (
    StateConstraintTangentSpace,
    TangentField,
    TangentSolveInfo,
    compute_constraint_tangent_spaces,
    compute_state_tangents,
)
from kinematics.core.solver import (
    GridSolution,
    SolverInfo,
    SweepStepError,
    SweepStepFailure,
    convert_targets_to_absolute,
    grid_root_indices,
    solve_grid_sweep,
    solve_suspension_sweep,
)
from kinematics.core.state import SuspensionState
from kinematics.core.steering_axis import (
    SteeringResponseAxisResult,
    SteeringResponseStatus,
    compute_steering_response_axes_for_states,
)
from kinematics.core.suspensions.base import Suspension
from kinematics.core.targeting import SweepConfig


def solve_sweep(
    suspension: Suspension,
    sweep_config: SweepConfig,
) -> tuple[list[SuspensionState], list[SolverInfo]]:
    """
    Orchestrates the solving of suspension kinematics for a parametric sweep.

    This function coordinates the complete process of solving suspension kinematics
    by setting up derived point calculations and running the solver across target
    configurations.

    Args:
        suspension: The Suspension instance containing geometry and behavior.
        sweep_config: Configuration for the parametric sweep.

    Returns:
        Tuple containing the list of solved suspension states and corresponding
        solver information for each step in the sweep. A grid sweep is returned in
        canonical row-major order.

    Raises:
        SweepStepError: If any step, or any grid cell, has no acceptable
            solution. Use :func:`solve_evaluated_sweep` to keep the solved part
            of a grid with infeasible cells.
    """
    if sweep_config.grid is not None:
        solution = _solve_grid(suspension, sweep_config)
        if solution.failures:
            failure = solution.failures[0]
            raise SweepStepError(
                f"{len(solution.failures)} of {sweep_config.n_steps} grid cells "
                f"have no acceptable solution. {failure.message}",
                failure.solver_info,
            )
        return solution.states, solution.solver_stats

    _validate_sweep(suspension, sweep_config)
    return solve_suspension_sweep(
        initial_state=suspension.initial_state(),
        constraints=suspension.constraints(),
        sweep_config=sweep_config,
        derived_manager=DerivedPointsManager(suspension.derived_spec()),
        finalize_state=_ground_closure_finalizer(suspension),
    )


def _solve_grid(suspension: Suspension, sweep_config: SweepConfig) -> GridSolution:
    """Validate and solve a grid sweep, keeping infeasible cells as failures."""
    _validate_sweep(suspension, sweep_config)
    return solve_grid_sweep(
        initial_state=suspension.initial_state(),
        constraints=suspension.constraints(),
        sweep_config=sweep_config,
        derived_manager=DerivedPointsManager(suspension.derived_spec()),
        finalize_step=_grid_ground_closure_finalizer(suspension),
    )


def _validate_sweep(suspension: Suspension, sweep_config: SweepConfig) -> None:
    """Reject targets the suspension cannot drive and uncontrolled actuators."""
    suspension.validate_sweep_targets(
        (
            target
            for target_sweep in sweep_config.target_sweeps
            for target in target_sweep
        ),
        held_targets=sweep_config.hold.materialize(
            suspension.initial_state().positions
        ),
    )
    validate_sweep_controls(
        sweep_config,
        suspension.required_actuator_coordinates(),
    )


def _ground_closure_finalizer(
    suspension: Suspension,
) -> Callable[[dict[PointKey, Any]], None]:
    """Build the accepted-state finaliser that applies the ground closure.

    The coupled wheel contact centers are pure outputs, solved once per
    accepted state inside the solver's accept path, so no state can leave the
    solver with stale closure values. Each solved root seeds the next state's
    closure, keeping a multi-root geometry on one continuous branch.
    """
    ground_seed: float | None = None

    def finalize(positions: dict[PointKey, Any]) -> None:
        nonlocal ground_seed
        solved_seed = suspension.apply_ground_closure(positions, ground_seed)
        if solved_seed is not None:
            ground_seed = solved_seed

    return finalize


def _grid_ground_closure_finalizer(
    suspension: Suspension,
) -> Callable[[int, int | None, dict[PointKey, Any]], None]:
    """Build a ground-closure finalizer seeded from each cell's solved neighbor.

    Every cell seeds its closure from the cell that supplied its first guess, so
    a multi-root axle closure stays on one continuous branch across the grid.
    """
    ground_seeds: dict[int, float] = {}

    def finalize(
        step: int, seed_step: int | None, positions: dict[PointKey, Any]
    ) -> None:
        seed = None if seed_step is None else ground_seeds.get(seed_step)
        solved_seed = suspension.apply_ground_closure(positions, seed)
        if solved_seed is not None:
            ground_seeds[step] = solved_seed

    return finalize


@dataclass(frozen=True)
class SweepTangents:
    """
    Per-state tangent fields and their numerical solve health.
    """

    per_step: list[list[TangentField]]
    solve_infos: list[TangentSolveInfo]


@dataclass(frozen=True)
class SweepMetricsResult:
    """
    Metric rows plus visible derivative-computation status.
    """

    rows: list[MetricRow | AxleMetricRows]
    derivative_error: str | None = None
    tangent_solve_infos: list[TangentSolveInfo] | None = None


@dataclass(frozen=True)
class EvaluatedSweep:
    """
    Lean solved sweep result shared by transport and presentation adapters.

    Per-state sequences are aligned with ``steps``, the sweep step index of each
    solved state. Only a grid sweep can have ``failures``: cells without an
    acceptable solution, whose indices are absent from ``steps``.
    """

    states: list[SuspensionState]
    solver_stats: list[SolverInfo]
    metrics: SweepMetricsResult
    diagnostics: list[DiagnosticIssue]
    steps: Sequence[int]
    failures: list[SweepStepFailure] = field(default_factory=list)
    steering_response_axes: tuple[tuple[SteeringResponseAxisResult, ...], ...] = ()

    def __post_init__(self) -> None:
        """
        Reject partial results that would truncate adapter output.
        """
        if not self.steering_response_axes and self.states:
            object.__setattr__(
                self,
                "steering_response_axes",
                tuple(() for _ in self.states),
            )
        lengths = (len(self.states), len(self.solver_stats), len(self.metrics.rows))
        if len(set(lengths)) != 1:
            raise ValueError(
                "Evaluated sweep state, solver-stat, and metric counts must match: "
                f"{lengths[0]} states, {lengths[1]} solver stats, "
                f"{lengths[2]} metric rows."
            )
        if len(self.steps) != len(self.states):
            raise ValueError(
                "Evaluated sweep step-index and state counts must match: "
                f"{len(self.steps)} steps, {len(self.states)} states."
            )
        if len(self.steering_response_axes) != len(self.states):
            raise ValueError(
                "Evaluated sweep steering-response-axis and state counts must match: "
                f"{len(self.steering_response_axes)} axis frames, "
                f"{len(self.states)} states."
            )


def compute_sweep_tangents(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
    *,
    constraint_tangent_spaces: Sequence[StateConstraintTangentSpace] | None = None,
) -> SweepTangents:
    """
    Compute solution-manifold tangents for every solved sweep state.
    """
    if constraint_tangent_spaces is not None and len(constraint_tangent_spaces) != len(
        states
    ):
        raise ValueError(
            "Constraint-tangent-space and state counts must match: "
            f"{len(constraint_tangent_spaces)} spaces, {len(states)} states."
        )

    if constraint_tangent_spaces:
        first_computer = constraint_tangent_spaces[0].computer
        constraints = first_computer.constraints
        derived_manager = first_computer.derived_manager
        spaces: Sequence[StateConstraintTangentSpace] = constraint_tangent_spaces
    else:
        derived_manager = DerivedPointsManager(suspension.derived_spec())
        constraints = suspension.constraints()
        spaces = compute_constraint_tangent_spaces(
            states,
            constraints,
            derived_manager,
        )

    initial_state = suspension.initial_state()
    held_targets = list(sweep_config.hold.materialize(initial_state.positions))
    tangents_per_step: list[list[TangentField]] = []
    solve_infos: list[TangentSolveInfo] = []

    for step_index, (state, constraint_space) in enumerate(
        zip(states, spaces, strict=True)
    ):
        step_targets = convert_targets_to_absolute(
            [target_sweep[step_index] for target_sweep in sweep_config.target_sweeps],
            initial_state,
        )
        step_targets.extend(held_targets)
        fields, solve_info = compute_state_tangents(
            state,
            constraints,
            derived_manager,
            step_targets,
            post_derived_update=suspension.apply_ground_closure,
            constraint_tangent_space=constraint_space,
        )
        tangents_per_step.append(fields)
        solve_infos.append(solve_info)

    return SweepTangents(per_step=tangents_per_step, solve_infos=solve_infos)


def _shared_constraint_tangent_spaces(
    suspension: Suspension,
    states: Sequence[SuspensionState],
) -> list[StateConstraintTangentSpace] | None:
    """Compute per-state permanent-constraint null spaces once for sweep consumers.

    Returns None on failure. Sweep tangents and steering axes then each compute
    their own space, so either can fail and report its own diagnostic without
    aborting the other.
    """
    if not states:
        return []
    try:
        constraints = suspension.constraints()
        derived_manager = DerivedPointsManager(suspension.derived_spec())
        return compute_constraint_tangent_spaces(
            states,
            constraints,
            derived_manager,
        )
    except Exception:
        return None


def compute_sweep_metrics(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
) -> SweepMetricsResult:
    """
    Compute all sweep metrics, reporting derivative failures explicitly.
    """
    if suspension.config is None:
        return SweepMetricsResult(rows=[OrderedDict() for _ in states])

    constraint_spaces = _shared_constraint_tangent_spaces(suspension, states)
    tangents, derivative_error = _compute_sweep_tangents_safely(
        suspension,
        sweep_config,
        states,
        constraint_tangent_spaces=constraint_spaces,
    )
    steering_response_axes = _compute_steering_axes(
        suspension,
        sweep_config,
        states,
        constraint_tangent_spaces=constraint_spaces,
    )
    motion_instant_centers = compute_motion_instant_centers_for_states(
        suspension,
        states,
        constraint_tangent_spaces=constraint_spaces,
    )
    return _compute_sweep_metrics_from_tangents(
        suspension,
        states,
        tangents,
        derivative_error,
        steering_response_axes,
        motion_instant_centers,
    )


def _compute_steering_axes(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
    *,
    constraint_tangent_spaces: Sequence[StateConstraintTangentSpace] | None = None,
) -> tuple[tuple[SteeringResponseAxisResult, ...], ...]:
    """Compute topology-isolated response axes independently of sweep tangents."""
    return compute_steering_response_axes_for_states(
        suspension,
        states,
        requested_option_id=sweep_config.suspension_hold_id,
        constraint_tangent_spaces=constraint_tangent_spaces,
    )


def _compute_sweep_tangents_safely(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
    *,
    constraint_tangent_spaces: Sequence[StateConstraintTangentSpace] | None = None,
) -> tuple[SweepTangents | None, str | None]:
    """Compute one shared tangent bundle, degrading advisory outputs on failure."""
    try:
        return (
            compute_sweep_tangents(
                suspension,
                sweep_config,
                states,
                constraint_tangent_spaces=constraint_tangent_spaces,
            ),
            None,
        )
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def _compute_sweep_metrics_from_tangents(
    suspension: Suspension,
    states: list[SuspensionState],
    tangents: SweepTangents | None,
    derivative_error: str | None,
    steering_response_axes: tuple[tuple[SteeringResponseAxisResult, ...], ...]
    | None = None,
    motion_instant_centers: Sequence[Mapping[Side, MotionInstantCenterResult]]
    | None = None,
) -> SweepMetricsResult:
    """Evaluate metrics from an already-computed tangent bundle."""
    if suspension.config is None:
        return SweepMetricsResult(rows=[OrderedDict() for _ in states])

    if steering_response_axes is not None and len(steering_response_axes) != len(
        states
    ):
        raise ValueError("State/steering-response-axis row count mismatch")

    rows = [
        suspension.compute_state_metrics(
            state,
            tangents.per_step[index] if tangents is not None else None,
            (
                steering_response_axes[index]
                if steering_response_axes is not None
                else None
            ),
            (
                motion_instant_centers[index]
                if motion_instant_centers is not None
                else None
            ),
        )
        for index, state in enumerate(states)
    ]
    return SweepMetricsResult(
        rows=rows,
        derivative_error=derivative_error,
        tangent_solve_infos=tangents.solve_infos if tangents is not None else None,
    )


def _derivative_issues(
    result: SweepMetricsResult, steps: Sequence[int]
) -> list[DiagnosticIssue]:
    """
    Turn tangent-computation health into visible advisory diagnostics.
    """
    issues: list[DiagnosticIssue] = []
    if result.derivative_error is not None:
        issues.append(
            DiagnosticIssue(
                step=None,
                category=DiagnosticCategory.DERIVATIVES,
                severity=DiagnosticSeverity.WARNING,
                message=(
                    "Derivative metrics unavailable: tangent computation failed "
                    f"({result.derivative_error}); derivative columns are omitted."
                ),
                value=None,
            )
        )
    infos = result.tangent_solve_infos or []
    deficient = [step for step, info in enumerate(infos) if info.rank_deficient]
    if deficient:
        first = deficient[0]
        min_sv = min(infos[step].smallest_singular_value for step in deficient)
        issues.append(
            DiagnosticIssue(
                step=steps[first],
                category=DiagnosticCategory.DERIVATIVES,
                severity=DiagnosticSeverity.WARNING,
                message=(
                    f"Tangent system rank-deficient at {len(deficient)} of "
                    f"{len(infos)} steps (first at step {steps[first]}, rank "
                    f"{infos[first].rank}/{infos[first].n_variables}, smallest "
                    f"singular value {min_sv:.3g}); derivative values may not "
                    "be unique."
                ),
                value=min_sv,
            )
        )
    return issues


def _steering_axis_issues(
    per_frame: tuple[tuple[SteeringResponseAxisResult, ...], ...],
    steps: Sequence[int],
) -> list[DiagnosticIssue]:
    """Summarize unavailable instantaneous axes without flooding diagnostics."""
    grouped: dict[
        tuple[SteeringResponseStatus, ScrewAxisStatus | None],
        list[tuple[int, SteeringResponseAxisResult]],
    ] = {}
    for step, results in zip(steps, per_frame, strict=True):
        for result in results:
            if result.status is SteeringResponseStatus.VALID:
                continue
            key = (result.status, result.screw_axis_status)
            grouped.setdefault(key, []).append((step, result))

    issues: list[DiagnosticIssue] = []
    for (status, screw_axis_status), occurrences in grouped.items():
        first_step, first_result = occurrences[0]
        status_description = status.value
        if screw_axis_status is not None:
            status_description += f" ({screw_axis_status.value})"
        message = (
            f"Steering-response axis status '{status_description}' occurred for "
            f"{len(occurrences)} upright frame(s); first at step {first_step} "
            f"for '{first_result.upright_label}'."
        )
        if first_result.message:
            message = f"{message} {first_result.message}"
        issues.append(
            DiagnosticIssue(
                step=first_step,
                category=DiagnosticCategory.STEERING_AXIS,
                severity=DiagnosticSeverity.WARNING,
                message=message,
                value=(
                    first_result.twist.fit_max
                    if first_result.twist is not None
                    and first_result.screw_axis_status
                    is ScrewAxisStatus.EXCESSIVE_FIT_ERROR
                    else None
                ),
            )
        )
    return issues


def _instant_center_issues(
    per_state: Sequence[Mapping[Side, MotionInstantCenterResult]],
    steps: Sequence[int],
) -> list[DiagnosticIssue]:
    """Summarize states without motion-derived instant centers in one diagnostic."""
    unavailable = [
        (step, side, result)
        for step, results in zip(steps, per_state, strict=True)
        for side, result in results.items()
        if result.centers is None
    ]
    if not unavailable:
        return []
    first_step, first_side, first_result = unavailable[0]
    return [
        DiagnosticIssue(
            step=first_step,
            category=DiagnosticCategory.INSTANT_CENTERS,
            severity=DiagnosticSeverity.WARNING,
            message=(
                f"Motion-derived instant centers unavailable for {len(unavailable)} "
                f"upright frame(s); first at step {first_step} for the "
                f"{first_side.name.lower()} upright. {first_result.message}"
            ),
            value=None,
        )
    ]


def _failure_issues(
    failures: Sequence[SweepStepFailure], n_steps: int
) -> list[DiagnosticIssue]:
    """Summarize grid cells without a solution in one diagnostic."""
    if not failures:
        return []
    first = failures[0]
    return [
        DiagnosticIssue(
            step=first.step,
            category=DiagnosticCategory.CONVERGENCE,
            severity=DiagnosticSeverity.WARNING,
            message=(
                f"{len(failures)} of {n_steps} grid cells have no acceptable "
                f"solution and are left empty. First failure: {first.message}"
            ),
            value=first.solver_info.max_residual,
        )
    ]


def _select_steps(sweep_config: SweepConfig, steps: Sequence[int]) -> SweepConfig:
    """Return the ungridded sweep formed by a subset of steps."""
    return SweepConfig(
        [
            [target_sweep[step] for step in steps]
            for target_sweep in sweep_config.target_sweeps
        ],
        hold=sweep_config.hold,
        suspension_hold_id=sweep_config.suspension_hold_id,
    )


def evaluate_solved_sweep(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
    solver_stats: list[SolverInfo],
) -> EvaluatedSweep:
    """
    Compute metrics and diagnostics for an already solved sweep.

    Supplied states are copied and the copies are finalized through the
    suspension's ground closure, so externally produced states cannot carry
    stale closure outputs into metrics and the caller's states are never
    mutated. The returned :class:`EvaluatedSweep` holds the finalized copies.
    Seeds thread exactly as they do during solving: the first state recovers
    its seed from its stored contact-center values and each solved root seeds the
    next state, so already-finalized states reproduce their stored values. A grid
    sweep requires one state per cell, in canonical row-major order.
    """
    if len(states) != len(solver_stats):
        raise ValueError(
            "Solved state and solver-stat counts must match: "
            f"{len(states)} states, {len(solver_stats)} solver stats."
        )

    finalized_states = [state.copy() for state in states]
    if sweep_config.grid is None:
        finalize = _ground_closure_finalizer(suspension)
        for state in finalized_states:
            finalize(state.positions)
    else:
        _finalize_grid_states(suspension, sweep_config, finalized_states)

    return _evaluate_finalized_sweep(
        suspension,
        sweep_config,
        finalized_states,
        solver_stats,
        steps=range(len(states)),
    )


def _finalize_grid_states(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
) -> None:
    """Apply the ground closure in place, following the grid's solve order."""
    grid = sweep_config.grid
    if grid is None or len(states) != grid.n_steps:
        raise ValueError(
            f"Solved state count ({len(states)}) must match the sweep grid size."
        )
    initial_state = suspension.initial_state()
    sweep_targets = [
        convert_targets_to_absolute(
            [sweep[step] for sweep in sweep_config.target_sweeps], initial_state
        )
        for step in range(grid.n_steps)
    ]
    root_indices = grid_root_indices(
        grid, sweep_targets, initial_state, len(sweep_config.target_sweeps)
    )
    finalize_step = _grid_ground_closure_finalizer(suspension)
    for step, parent_step in grid.solve_order_and_parents(root_indices):
        finalize_step(step, parent_step, states[step].positions)


def _evaluate_finalized_sweep(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
    solver_stats: list[SolverInfo],
    *,
    steps: Sequence[int],
    failures: Sequence[SweepStepFailure] = (),
) -> EvaluatedSweep:
    """
    Evaluate states that are already finalized at the solver accept boundary.

    :func:`solve_evaluated_sweep` comes here directly so the sweep is closed
    exactly once, at solving time; only externally supplied states pay the
    copy-and-finalize pass in :func:`evaluate_solved_sweep`. ``steps`` gives the
    sweep step index of each state; it skips the grid cells in ``failures``.
    """
    constraint_spaces = _shared_constraint_tangent_spaces(suspension, states)
    solved_config = _select_steps(sweep_config, steps) if failures else sweep_config
    tangents, derivative_error = _compute_sweep_tangents_safely(
        suspension,
        solved_config,
        states,
        constraint_tangent_spaces=constraint_spaces,
    )
    steering_response_axes = _compute_steering_axes(
        suspension,
        sweep_config,
        states,
        constraint_tangent_spaces=constraint_spaces,
    )
    motion_instant_centers = compute_motion_instant_centers_for_states(
        suspension,
        states,
        constraint_tangent_spaces=constraint_spaces,
    )
    metrics = _compute_sweep_metrics_from_tangents(
        suspension,
        states,
        tangents,
        derivative_error,
        steering_response_axes,
        motion_instant_centers,
    )
    try:
        diagnostics = list(
            diagnose_sweep(
                suspension,
                states,
                solver_stats,
                steps=steps,
                grid=sweep_config.grid,
            ).issues
        )
    except Exception as error:
        diagnostics = [
            DiagnosticIssue(
                step=None,
                category=DiagnosticCategory.DIAGNOSTICS,
                severity=DiagnosticSeverity.WARNING,
                message=(
                    "Sweep diagnostics unavailable: diagnostic evaluation failed "
                    f"({type(error).__name__}: {error})."
                ),
                value=None,
            )
        ]
    diagnostics.extend(_failure_issues(failures, sweep_config.n_steps))
    diagnostics.extend(_derivative_issues(metrics, steps))
    diagnostics.extend(_steering_axis_issues(steering_response_axes, steps))
    diagnostics.extend(_instant_center_issues(motion_instant_centers, steps))
    return EvaluatedSweep(
        states=states,
        solver_stats=solver_stats,
        metrics=metrics,
        diagnostics=diagnostics,
        steps=steps,
        failures=list(failures),
        steering_response_axes=steering_response_axes,
    )


def solve_evaluated_sweep(
    suspension: Suspension,
    sweep_config: SweepConfig,
) -> EvaluatedSweep:
    """
    Solve one sweep and compute its metrics and advisory diagnostics.

    States from :func:`solve_sweep` are finalized at the solver's accept
    boundary, so they are evaluated directly without a second closure pass.

    A grid sweep keeps its solved cells when others are infeasible, and reports
    the rest in :attr:`EvaluatedSweep.failures`.
    """
    if sweep_config.grid is not None:
        solution = _solve_grid(suspension, sweep_config)
        return _evaluate_finalized_sweep(
            suspension,
            sweep_config,
            solution.states,
            solution.solver_stats,
            steps=solution.steps,
            failures=solution.failures,
        )
    states, solver_stats = solve_sweep(suspension, sweep_config)
    return _evaluate_finalized_sweep(
        suspension,
        sweep_config,
        states,
        solver_stats,
        steps=range(len(states)),
    )
