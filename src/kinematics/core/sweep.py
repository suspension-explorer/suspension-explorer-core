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
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kinematics.core.coordinates import validate_sweep_controls
from kinematics.core.diagnostics import (
    DiagnosticCategory,
    DiagnosticIssue,
    DiagnosticSeverity,
    diagnose_sweep,
)
from kinematics.core.metrics.main import AxleMetricRows, MetricRow
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.point_ref import PointKey
from kinematics.core.screw_axis import ScrewAxisStatus
from kinematics.core.sensitivity import (
    TangentField,
    TangentSolveInfo,
    compute_state_tangents,
)
from kinematics.core.solver import (
    SolverInfo,
    convert_targets_to_absolute,
    grid_root_indices,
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
        solver information for each step in the sweep.
    """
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
    derived_spec = suspension.derived_spec()
    derived_manager = DerivedPointsManager(derived_spec)

    if sweep_config.grid is not None:
        return solve_suspension_sweep(
            initial_state=suspension.initial_state(),
            constraints=suspension.constraints(),
            sweep_config=sweep_config,
            derived_manager=derived_manager,
            finalize_step=_grid_ground_closure_finalizer(suspension),
        )

    return solve_suspension_sweep(
        initial_state=suspension.initial_state(),
        constraints=suspension.constraints(),
        sweep_config=sweep_config,
        derived_manager=derived_manager,
        finalize_state=_ground_closure_finalizer(suspension),
    )


def _ground_closure_finalizer(
    suspension: Suspension,
) -> Callable[[dict[PointKey, Any]], None]:
    """Build the accepted-state finalizer that applies the ground closure.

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
) -> Callable[[dict[PointKey, Any], int, int | None], None]:
    """Build a parent-seeded ground-closure finalizer for grid sweeps.

    Each solved cell records its ground-normal angle under its canonical step
    index, and every child cell seeds its closure from its spanning-tree
    parent so multi-root axle closure stays branch-continuous across the grid.
    """
    ground_seeds: dict[int, float] = {}

    def finalize(
        positions: dict[PointKey, Any],
        step_index: int,
        parent_step: int | None,
    ) -> None:
        seed = ground_seeds.get(parent_step) if parent_step is not None else None
        solved_seed = suspension.apply_ground_closure(positions, seed)
        if solved_seed is not None:
            ground_seeds[step_index] = solved_seed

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
    """

    states: list[SuspensionState]
    solver_stats: list[SolverInfo]
    metrics: SweepMetricsResult
    diagnostics: list[DiagnosticIssue]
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
) -> SweepTangents:
    """
    Compute solution-manifold tangents for every solved sweep state.
    """
    derived_manager = DerivedPointsManager(suspension.derived_spec())
    constraints = suspension.constraints()
    initial_state = suspension.initial_state()
    held_targets = list(sweep_config.hold.materialize(initial_state.positions))
    tangents_per_step: list[list[TangentField]] = []
    solve_infos: list[TangentSolveInfo] = []

    for step_index, state in enumerate(states):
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
        )
        tangents_per_step.append(fields)
        solve_infos.append(solve_info)

    return SweepTangents(per_step=tangents_per_step, solve_infos=solve_infos)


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

    tangents, derivative_error = _compute_sweep_tangents_safely(
        suspension,
        sweep_config,
        states,
    )
    steering_response_axes = _compute_steering_axes(suspension, sweep_config, states)
    return _compute_sweep_metrics_from_tangents(
        suspension,
        states,
        tangents,
        derivative_error,
        steering_response_axes,
    )


def _compute_steering_axes(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
) -> tuple[tuple[SteeringResponseAxisResult, ...], ...]:
    """Compute topology-isolated response axes independently of sweep tangents."""
    return compute_steering_response_axes_for_states(
        suspension,
        states,
        requested_option_id=sweep_config.suspension_hold_id,
    )


def _compute_sweep_tangents_safely(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
) -> tuple[SweepTangents | None, str | None]:
    """Compute one shared tangent bundle, degrading advisory outputs on failure."""
    try:
        return compute_sweep_tangents(suspension, sweep_config, states), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def _compute_sweep_metrics_from_tangents(
    suspension: Suspension,
    states: list[SuspensionState],
    tangents: SweepTangents | None,
    derivative_error: str | None,
    steering_response_axes: tuple[tuple[SteeringResponseAxisResult, ...], ...]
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
        )
        for index, state in enumerate(states)
    ]
    return SweepMetricsResult(
        rows=rows,
        derivative_error=derivative_error,
        tangent_solve_infos=tangents.solve_infos if tangents is not None else None,
    )


def _derivative_issues(result: SweepMetricsResult) -> list[DiagnosticIssue]:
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
                step=first,
                category=DiagnosticCategory.DERIVATIVES,
                severity=DiagnosticSeverity.WARNING,
                message=(
                    f"Tangent system rank-deficient at {len(deficient)} of "
                    f"{len(infos)} steps (first at step {first}, rank "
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
) -> list[DiagnosticIssue]:
    """Summarize unavailable instantaneous axes without flooding diagnostics."""
    grouped: dict[
        tuple[SteeringResponseStatus, ScrewAxisStatus | None],
        list[tuple[int, SteeringResponseAxisResult]],
    ] = {}
    for step, results in enumerate(per_frame):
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
    next state, so already-finalized states reproduce their stored values.
    """
    if len(states) != len(solver_stats):
        raise ValueError(
            "Solved state and solver-stat counts must match: "
            f"{len(states)} states, {len(solver_stats)} solver stats."
        )

    if sweep_config.grid is not None:
        if len(states) != sweep_config.grid.n_steps:
            raise ValueError(
                f"Solved state count ({len(states)}) must match sweep grid size "
                f"({sweep_config.grid.n_steps} for shape {sweep_config.grid.shape})."
            )
        initial_state = suspension.initial_state()
        sweep_targets = [
            convert_targets_to_absolute(
                [sweep[i] for sweep in sweep_config.target_sweeps],
                initial_state,
            )
            for i in range(sweep_config.n_steps)
        ]
        root_indices = grid_root_indices(
            sweep_config.grid,
            sweep_targets,
            initial_state,
            len(sweep_config.target_sweeps),
        )
        finalize_step = _grid_ground_closure_finalizer(suspension)
        finalized_slots: list[SuspensionState | None] = [None] * len(states)
        for step_index, parent_step in sweep_config.grid.solve_order_and_parents(
            root_indices
        ):
            finalized = states[step_index].copy()
            finalize_step(finalized.positions, step_index, parent_step)
            finalized_slots[step_index] = finalized
        finalized_states = [state for state in finalized_slots if state is not None]
    else:
        finalize = _ground_closure_finalizer(suspension)
        finalized_states = []
        for state in states:
            finalized = state.copy()
            finalize(finalized.positions)
            finalized_states.append(finalized)

    return _evaluate_finalized_sweep(
        suspension, sweep_config, finalized_states, solver_stats
    )


def _evaluate_finalized_sweep(
    suspension: Suspension,
    sweep_config: SweepConfig,
    states: list[SuspensionState],
    solver_stats: list[SolverInfo],
) -> EvaluatedSweep:
    """
    Evaluate states that are already finalized at the solver accept boundary.

    :func:`solve_evaluated_sweep` comes here directly so the sweep is closed
    exactly once, at solving time; only externally supplied states pay the
    copy-and-finalize pass in :func:`evaluate_solved_sweep`.
    """
    tangents, derivative_error = _compute_sweep_tangents_safely(
        suspension,
        sweep_config,
        states,
    )
    steering_response_axes = _compute_steering_axes(suspension, sweep_config, states)
    metrics = _compute_sweep_metrics_from_tangents(
        suspension,
        states,
        tangents,
        derivative_error,
        steering_response_axes,
    )
    try:
        diagnostics = list(
            diagnose_sweep(
                suspension,
                states,
                solver_stats,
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
    diagnostics.extend(_derivative_issues(metrics))
    diagnostics.extend(_steering_axis_issues(steering_response_axes))
    return EvaluatedSweep(
        states=states,
        solver_stats=solver_stats,
        metrics=metrics,
        diagnostics=diagnostics,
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
    """
    states, solver_stats = solve_sweep(suspension, sweep_config)
    return _evaluate_finalized_sweep(
        suspension,
        sweep_config,
        states,
        solver_stats,
    )
