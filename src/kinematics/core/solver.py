"""
Kinematics solver using damped least squares.

This module provides functions to solve suspension kinematics by
satisfying geometric constraints and position targets using Levenberg-
Marquardt.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from kinematics.core.constraints import (
    AngleConstraint,
    Constraint,
    CoplanarPointsConstraint,
    DistanceConstraint,
    EqualDistanceConstraint,
    FixedAxisConstraint,
    MidpointOnPlaneConstraint,
    PointOnPlaneConstraint,
    ScalarTripleProductConstraint,
    SphericalJointConstraint,
    ThreePointAngleConstraint,
    VectorsParallelConstraint,
    VectorsPerpendicularConstraint,
)
from kinematics.core.coordinates import CoordinateTarget
from kinematics.core.enums import TargetValueMode
from kinematics.core.jacobians import (
    jac_angle,
    jac_coplanar,
    jac_distance,
    jac_equal_distance,
    jac_three_point_angle,
    jac_vectors_parallel,
    jac_vectors_perpendicular,
)
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.constants import (
    SOLVE_ACCEPT_RESIDUAL,
    SOLVE_TOLERANCE_GRAD,
    SOLVE_TOLERANCE_STEP,
    SOLVE_TOLERANCE_VALUE,
)
from kinematics.core.primitives.geometry import Point3
from kinematics.core.primitives.point_ref import PointKey
from kinematics.core.state import SuspensionState
from kinematics.core.targeting import SweepConfig, SweepGrid

# Levenberg-Marquardt: damped least squares that can deal with the system being
# overdetermined (m > n), as may be the case with any redundant (but consistent)
# constraints.
SOLVE_METHOD: str = "lm"


class SolverConfig(NamedTuple):
    """
    Configuration parameters for the kinematic solver.

    Attributes:
        ftol (float): Tolerance for the function value convergence.
        xtol (float): Tolerance for the solution vector convergence.
        gtol (float): Tolerance for the gradient convergence.
        verbose (int): Verbosity level for the solver output.
    """

    ftol: float = SOLVE_TOLERANCE_VALUE
    xtol: float = SOLVE_TOLERANCE_STEP
    gtol: float = SOLVE_TOLERANCE_GRAD
    verbose: int = 0
    residual_tolerance: float = SOLVE_ACCEPT_RESIDUAL


@dataclass
class SolverInfo:
    """
    Information about the solver's execution for a single solve step.

    Attributes:
        converged (bool): Whether the solver converged to a solution.
        nfev (int): Number of function evaluations performed.
        max_residual (float): Maximum residual value in the final solution.
    """

    converged: bool
    nfev: int
    max_residual: float


def validate_least_squares_dimensions(
    n_vars: int,
    n_residuals: int,
    *,
    method: str = SOLVE_METHOD,
) -> None:
    """
    Validate that the chosen least-squares method is compatible with the system size.

    Args:
        n_vars: Number of solver variables.
        n_residuals: Number of residual equations.
        method: Least-squares method passed to SciPy.

    Raises:
        ValueError: If the requested method cannot solve the given system size.
    """
    if method == "lm" and n_vars > n_residuals:
        raise ValueError(
            f"System is underdetermined (n_vars={n_vars} > m_res={n_residuals}). "
            "The solve method (Levenberg-Marquardt) requires at least as "
            "many residuals as variables."
        )


def solve_least_squares_problem(
    *,
    residual_function: Callable[..., np.ndarray],
    x_0: np.ndarray,
    args: tuple[Any, ...] = (),
    solver_config: SolverConfig = SolverConfig(),
    n_residuals: int | None = None,
    jacobian_function: Callable[..., np.ndarray] | str | None = None,
    method: str = SOLVE_METHOD,
) -> OptimizeResult:
    """
    Run a single least-squares solve with shared validation and tolerance handling.

    Args:
        residual_function: Residual callback passed to SciPy.
        x_0: Initial guess.
        args: Extra arguments forwarded to the residual function.
        solver_config: Shared solver tolerance and verbosity settings.
        n_residuals: Residual count for method-size validation. If omitted, no
            up-front dimension validation is performed.
        jacobian_function: Optional analytical Jacobian callback or SciPy Jacobian
            mode string.
        method: Least-squares method passed to SciPy.

    Returns:
        The raw SciPy optimize result.
    """
    if n_residuals is not None:
        validate_least_squares_dimensions(
            int(x_0.size),
            n_residuals,
            method=method,
        )

    least_squares_kwargs: dict[str, Any] = {
        "args": args,
        "method": method,
        "ftol": solver_config.ftol,
        "xtol": solver_config.xtol,
        "gtol": solver_config.gtol,
        "verbose": solver_config.verbose,
    }
    if jacobian_function is not None:
        least_squares_kwargs["jac"] = jacobian_function

    return least_squares(residual_function, x_0, **least_squares_kwargs)


class ResidualComputer:
    """
    Computes residuals for kinematic constraints and targets.

    This class holds buffers that are reused across multiple solver evaluations
    to minimize allocations. A single instance is used for an entire sweep,
    with different targets passed to compute() for each step.

    Attributes:
        constraints: Geometric constraints to evaluate.
        derived_manager: Manager for computing derived points in-place.
        state_buffer: Suspension state that is mutated during computation.
        residuals_buffer: Pre-allocated array for residuals (reused across calls).
    """

    def __init__(
        self,
        constraints: list[Constraint],
        derived_manager: DerivedPointsManager,
        state_buffer: SuspensionState,
        n_target_variables: int,
    ):
        self.constraints = constraints
        self.derived_manager = derived_manager
        self.state_buffer = state_buffer

        # Pre-allocate residuals buffer.
        # This is our constraint residuals + target residuals. Each target adds one
        # element to the residuals vector, so if we're sweeping wheel center Z and
        # steering at the same time, we need two extra slots.
        self.n_constraints = len(constraints)
        self.n_target_variables = n_target_variables
        self.n_residuals = self.n_constraints + self.n_target_variables
        self.residuals_buffer = np.empty(self.n_residuals, dtype=np.float64)

        # Jacobian infrastructure: map each free PointID to its column offset
        # in the flattened free_array, and pre-compute per-constraint plans.
        self.point_var_offsets = {
            pid: 3 * k for k, pid in enumerate(state_buffer.free_points_order)
        }
        self.n_vars = len(state_buffer.free_points_order) * 3
        self.jac_buffer = np.zeros((self.n_residuals, self.n_vars), dtype=np.float64)
        self.jac_plan = [self.build_jac_plan(c) for c in constraints]

        # The constraint contribution to the required-point set is fixed for this
        # object's lifetime, so it is resolved once rather than on every residual
        # and Jacobian evaluation.
        self.constraint_required_points = frozenset(
            point for constraint in constraints for point in constraint.involved_points
        )
        self._required_points_cache: dict[
            tuple[tuple[object, ...], ...], frozenset[PointKey]
        ] = {}

    def required_points(
        self,
        step_targets: Sequence[CoordinateTarget],
    ) -> frozenset[PointKey]:
        """
        Return every point whose derived chain must be refreshed for an evaluation.

        A solve step re-evaluates the same targets many times, so results are
        memoized against the step's target identifiers.
        """
        target_ids = tuple(
            target.coordinate.coordinate_identity for target in step_targets
        )
        required = self._required_points_cache.get(target_ids)
        if required is None:
            target_points = {
                point
                for target in step_targets
                for point in target.coordinate.required_points
            }
            required = self.constraint_required_points.union(target_points)
            self._required_points_cache[target_ids] = required
        return required

    def validate_target_count(self, step_targets: Sequence[CoordinateTarget]) -> None:
        """
        Ensure each evaluation uses the fixed target count configured at init time.
        """
        if len(step_targets) != self.n_target_variables:
            raise ValueError(
                "ResidualComputer requires a fixed number of targets per evaluation "
                f"(expected {self.n_target_variables}, got {len(step_targets)})."
            )

    def compute(
        self,
        free_array: np.ndarray,
        step_targets: Sequence[CoordinateTarget],
    ) -> np.ndarray:
        """
        Compute residuals for the given free point positions and targets.

        This method mutates state_buffer in-place and reuses residuals_buffer
        for performance. The number of targets is fixed for the lifetime of
        the residual computer, so the residual vector shape is constant across
        evaluations.

        Args:
            free_array: Flattened array of free point coordinates.
            step_targets: Target constraints for this solve step. Must match
                the fixed target count configured at initialization.

        Returns:
            Copy of the fixed-size residual array containing
            [constraint_residuals, target_residuals].

        Note:
            The returned array is a copy because SciPy's least-squares solver
            keeps references to past evaluations.
        """
        self.validate_target_count(step_targets)

        # Update state buffer in-place with current guess.
        self.state_buffer.update_from_array(free_array)

        self.derived_manager.update_required_in_place(
            self.state_buffer.positions, self.required_points(step_targets)
        )

        # Fill constraint residuals section: residuals[0:n_constraints].
        for i, constraint in enumerate(self.constraints):
            self.residuals_buffer[i] = constraint.residual(self.state_buffer.positions)

        # Fill target residuals: residuals[n_constraints:n_constraints+n_targets].
        offset = self.n_constraints
        for i, target in enumerate(step_targets):
            current_coordinate = target.coordinate.measure(self.state_buffer.positions)
            self.residuals_buffer[offset + i] = current_coordinate - target.value

        # Return a copy of the fixed-size residual vector. Note that we must return a
        # copy here because Scipy's least squares keeps references to the evaluated
        # arrays, so subsequent calls would overwrite previous values.
        return self.residuals_buffer.copy()

    # ------------------------------------------------------------------
    # Analytical Jacobian
    # ------------------------------------------------------------------

    def build_jac_plan(self, constraint: Constraint):  # noqa: PLR0915 - known long; split when next changed
        """
        Pre-compute the Jacobian function and distribution mapping for constraint.

        Returns `(compute_fn, point_ids)` where:
        - `compute_fn(positions_dict)` returns the partial-derivative array
          for all involved point coordinates (3 entries per point, in point order).
        - `point_ids` gives the point owning each consecutive 3-wide block.

        The final distribution to solver-variable columns happens during each
        Jacobian evaluation because a constraint may reference a derived point,
        whose chain-rule blocks depend on the current positions.

        Jacobian functions operate on raw ndarrays, so Point3 positions are
        unwrapped via .data before being passed.
        """
        compute_fn: Callable[[dict[PointKey, Point3]], np.ndarray]

        if isinstance(constraint, (DistanceConstraint, SphericalJointConstraint)):
            point_ids = (constraint.p1, constraint.p2)
            p1 = constraint.p1
            p2 = constraint.p2

            def compute_distance(pos: dict[PointKey, Point3]) -> np.ndarray:
                return jac_distance(pos[p1].data, pos[p2].data)

            compute_fn = compute_distance

        elif isinstance(constraint, AngleConstraint):
            point_ids = (
                constraint.v1_start,
                constraint.v1_end,
                constraint.v2_start,
                constraint.v2_end,
            )
            v1_start = constraint.v1_start
            v1_end = constraint.v1_end
            v2_start = constraint.v2_start
            v2_end = constraint.v2_end

            def compute_angle(pos: dict[PointKey, Point3]) -> np.ndarray:
                return jac_angle(
                    pos[v1_start].data,
                    pos[v1_end].data,
                    pos[v2_start].data,
                    pos[v2_end].data,
                )

            compute_fn = compute_angle

        elif isinstance(constraint, ThreePointAngleConstraint):
            point_ids = (constraint.p1, constraint.p2, constraint.p3)
            p1 = constraint.p1
            p2 = constraint.p2
            p3 = constraint.p3

            def compute_three_point_angle(pos: dict[PointKey, Point3]) -> np.ndarray:
                return jac_three_point_angle(pos[p1].data, pos[p2].data, pos[p3].data)

            compute_fn = compute_three_point_angle

        elif isinstance(constraint, VectorsParallelConstraint):
            point_ids = (
                constraint.v1_start,
                constraint.v1_end,
                constraint.v2_start,
                constraint.v2_end,
            )
            v1_start = constraint.v1_start
            v1_end = constraint.v1_end
            v2_start = constraint.v2_start
            v2_end = constraint.v2_end

            def compute_vectors_parallel(pos: dict[PointKey, Point3]) -> np.ndarray:
                return jac_vectors_parallel(
                    pos[v1_start].data,
                    pos[v1_end].data,
                    pos[v2_start].data,
                    pos[v2_end].data,
                )

            compute_fn = compute_vectors_parallel

        elif isinstance(constraint, VectorsPerpendicularConstraint):
            point_ids = (
                constraint.v1_start,
                constraint.v1_end,
                constraint.v2_start,
                constraint.v2_end,
            )
            v1_start = constraint.v1_start
            v1_end = constraint.v1_end
            v2_start = constraint.v2_start
            v2_end = constraint.v2_end

            def compute_vectors_perpendicular(
                pos: dict[PointKey, Point3],
            ) -> np.ndarray:
                return jac_vectors_perpendicular(
                    pos[v1_start].data,
                    pos[v1_end].data,
                    pos[v2_start].data,
                    pos[v2_end].data,
                )

            compute_fn = compute_vectors_perpendicular

        elif isinstance(constraint, EqualDistanceConstraint):
            point_ids = (
                constraint.p1,
                constraint.p2,
                constraint.p3,
                constraint.p4,
            )
            p1 = constraint.p1
            p2 = constraint.p2
            p3 = constraint.p3
            p4 = constraint.p4

            def compute_equal_distance(pos: dict[PointKey, Point3]) -> np.ndarray:
                return jac_equal_distance(
                    pos[p1].data, pos[p2].data, pos[p3].data, pos[p4].data
                )

            compute_fn = compute_equal_distance

        elif isinstance(constraint, FixedAxisConstraint):
            point_ids = (constraint.point_id,)
            fixed = np.zeros(3)
            fixed[constraint.axis.value] = 1.0

            def compute_fixed_axis(pos: dict[PointKey, Point3]) -> np.ndarray:
                _ = pos
                return fixed

            compute_fn = compute_fixed_axis

        elif isinstance(constraint, PointOnPlaneConstraint):
            point_ids = (constraint.point_id,)
            normal = constraint.plane_normal.data.copy()

            def compute_point_on_plane(pos: dict[PointKey, Point3]) -> np.ndarray:
                _ = pos
                return normal

            compute_fn = compute_point_on_plane

        elif isinstance(constraint, MidpointOnPlaneConstraint):
            point_ids = (constraint.point_a, constraint.point_b)
            normal = constraint.plane_normal.data * 0.5
            derivative = np.concatenate((normal, normal))

            def compute_midpoint_on_plane(pos: dict[PointKey, Point3]) -> np.ndarray:
                _ = pos
                return derivative

            compute_fn = compute_midpoint_on_plane

        elif isinstance(constraint, ScalarTripleProductConstraint):
            point_ids = (
                constraint.p1,
                constraint.p2,
                constraint.p3,
                constraint.p4,
            )
            p1 = constraint.p1
            p2 = constraint.p2
            p3 = constraint.p3
            p4 = constraint.p4
            scale = constraint.scale

            def compute_scalar_triple(pos: dict[PointKey, Point3]) -> np.ndarray:
                return (
                    jac_coplanar(
                        pos[p1].data,
                        pos[p2].data,
                        pos[p3].data,
                        pos[p4].data,
                    )
                    / scale
                )

            compute_fn = compute_scalar_triple

        elif isinstance(constraint, CoplanarPointsConstraint):
            point_ids = (
                constraint.p1,
                constraint.p2,
                constraint.p3,
                constraint.p4,
            )
            p1 = constraint.p1
            p2 = constraint.p2
            p3 = constraint.p3
            p4 = constraint.p4

            def compute_coplanar(pos: dict[PointKey, Point3]) -> np.ndarray:
                return jac_coplanar(
                    pos[p1].data, pos[p2].data, pos[p3].data, pos[p4].data
                )

            compute_fn = compute_coplanar

        else:
            raise TypeError(
                f"No Jacobian implementation for {type(constraint).__name__}"
            )

        return compute_fn, point_ids

    def compute_jacobian(
        self,
        free_array: np.ndarray,
        step_targets: Sequence[CoordinateTarget],
    ) -> np.ndarray:
        """
        Compute the analytical Jacobian matrix.

        Has the same calling convention as `compute` so it can be passed
        directly as `jac=` to `scipy.optimize.least_squares`.
        """
        self.validate_target_count(step_targets)

        self.state_buffer.update_from_array(free_array)
        self.derived_manager.update_required_in_place(
            self.state_buffer.positions, self.required_points(step_targets)
        )

        jac = self.jac_buffer
        jac[:] = 0.0

        positions = self.state_buffer.positions
        derived_jacobians: dict[PointKey, dict[PointKey, np.ndarray]] = {}

        def derived_point_jacobian(
            point_id: PointKey,
        ) -> dict[PointKey, np.ndarray]:
            blocks = derived_jacobians.get(point_id)
            if blocks is None:
                blocks = self.derived_manager.compute_point_jacobian(
                    point_id,
                    positions,
                    self.point_var_offsets.keys(),
                )
                derived_jacobians[point_id] = blocks
            return blocks

        # Constraint rows.
        for i, (compute_fn, point_ids) in enumerate(self.jac_plan):
            try:
                derivs = compute_fn(positions)
            except ZeroDivisionError:
                # Singularity at an exactly-satisfied constraint (e.g. point
                # already on the line).  The residual is zero so this row's
                # contribution to J^T r is zero -- safe to leave as zeros.
                continue

            for point_index, point_id in enumerate(point_ids):
                d_start = 3 * point_index
                point_partial = derivs[d_start : d_start + 3]
                direct_col = self.point_var_offsets.get(point_id)
                if direct_col is not None:
                    jac[i, direct_col : direct_col + 3] += point_partial
                    continue
                if point_id not in self.derived_manager.spec.functions:
                    continue
                for dependency, block in derived_point_jacobian(point_id).items():
                    dependency_col = self.point_var_offsets[dependency]
                    jac[i, dependency_col : dependency_col + 3] += point_partial @ block

        # Target rows: each scalar target supplies analytical point partials.
        offset = self.n_constraints
        for i, target in enumerate(step_targets):
            row = offset + i
            has_structural_dependency = False
            for point_id, point_partial in target.coordinate.point_partials(positions):
                direct_col = self.point_var_offsets.get(point_id)
                if direct_col is not None:
                    has_structural_dependency = True
                    jac[row, direct_col : direct_col + 3] += point_partial
                    continue
                if point_id not in self.derived_manager.spec.functions:
                    continue
                for dependency, block in derived_point_jacobian(point_id).items():
                    has_structural_dependency = True
                    dependency_col = self.point_var_offsets[dependency]
                    jac[row, dependency_col : dependency_col + 3] += (
                        point_partial @ block
                    )
            if not has_structural_dependency:
                raise ValueError(
                    f"{target.coordinate.coordinate_description.capitalize()} has "
                    "no free or "
                    "derived point dependency and cannot define a solver row."
                )

        return jac.copy()


def convert_targets_to_absolute(
    targets: Sequence[CoordinateTarget],
    initial_state: SuspensionState,
) -> list[CoordinateTarget]:
    """
    Convert all targets to absolute coordinates.

    This function implements the "convert early" pattern: all mode-specific
    logic is handled here, once, before solving begins. The solver then works
    exclusively with absolute coordinates.

    Args:
        targets: List of targets in mixed modes (RELATIVE or ABSOLUTE).
        initial_state: Reference state for resolving RELATIVE targets.

    Returns:
        List of targets with all modes converted to ABSOLUTE.
    """
    resolved: list[CoordinateTarget] = []

    for target_index, target in enumerate(targets):
        try:
            # Validate endpoint geometry even for already-absolute targets.
            target.coordinate.point_partials(initial_state.positions)
            if target.mode is TargetValueMode.ABSOLUTE:
                resolved.append(target)
                continue
            absolute_value = (
                target.coordinate.measure(initial_state.positions) + target.value
            )
            if not np.isfinite(absolute_value):
                raise ValueError(
                    f"Resolved value for '{target.coordinate.id}' must be finite, "
                    f"got {absolute_value}."
                )
            resolved.append(target.with_value(absolute_value, TargetValueMode.ABSOLUTE))
        except KeyError as error:
            missing = getattr(error.args[0], "name", str(error.args[0]))
            raise ValueError(
                f"Sweep target {target_index}: required point '{missing}' is "
                "missing from the initial state."
            ) from error
        except ValueError as error:
            raise ValueError(f"Sweep target {target_index}: {error}") from error

    return resolved


def describe_constraint(constraint: Constraint) -> str:
    """Return a compact description of a constraint and its points."""
    point_names = ", ".join(
        sorted(
            getattr(point, "name", str(point)) for point in constraint.involved_points
        )
    )
    return f"{type(constraint).__name__}({point_names})"


def describe_worst_residual(
    residuals: np.ndarray,
    constraints: list[Constraint],
    step_targets: Sequence[CoordinateTarget],
) -> str:
    """Describe the constraint or target owning the largest residual row."""
    worst_index = int(np.argmax(np.abs(residuals)))
    if worst_index < len(constraints):
        return f"constraint {describe_constraint(constraints[worst_index])}"
    target = step_targets[worst_index - len(constraints)]
    return f"target '{target.coordinate.id}' ({target.coordinate.type.value})"


def grid_root_indices(
    grid: SweepGrid,
    sweep_targets: Sequence[Sequence[CoordinateTarget]],
    initial_state: SuspensionState,
    n_swept: int,
) -> tuple[int, ...]:
    """Return the grid cell closest to ``initial_state`` in normalized target space.

    Starting a spanning-tree grid solve near the design state avoids jumping
    straight from the initial pose to an extreme corner of a multi-dimensional
    sweep range.
    """
    if n_swept == 0 or not sweep_targets:
        return (0,) * len(grid.shape)

    initial_values = [
        sweep_targets[0][dim].coordinate.measure(initial_state.positions)
        for dim in range(n_swept)
    ]
    spans: list[float] = []
    for dim in range(n_swept):
        dim_values = [targets[dim].value for targets in sweep_targets]
        span = max(dim_values) - min(dim_values)
        spans.append(span if span > 0.0 else 1.0)

    best_step = 0
    best_distance = float("inf")
    for step_index, targets in enumerate(sweep_targets):
        distance = sum(
            ((targets[dim].value - initial_values[dim]) / spans[dim]) ** 2
            for dim in range(n_swept)
        )
        if distance < best_distance:
            best_distance = distance
            best_step = step_index
    return grid.step_indices(best_step)


def solve_suspension_sweep(
    initial_state: SuspensionState,
    constraints: list[Constraint],
    sweep_config: SweepConfig,
    derived_manager: DerivedPointsManager,
    solver_config: SolverConfig = SolverConfig(),
    *,
    finalize_state: Callable[[dict[PointKey, Point3]], None] | None = None,
    finalize_step: (
        Callable[[dict[PointKey, Point3], int, int | None], None] | None
    ) = None,
) -> tuple[list[SuspensionState], list[SolverInfo]]:
    """
    Solves a series of kinematic states by sweeping through target
    configurations using damped non-linear least squares.

    For 1D sweeps, steps are solved sequentially from step 0, seeding each step
    from the previous solution. For structured multi-dimensional grid sweeps
    (``sweep_config.grid is not None``), steps are solved along a spanning tree
    rooted at the grid cell closest to ``initial_state`` so every cell is
    warm-started from an adjacent grid neighbor; results are returned in
    canonical row-major step order.

    Args:
        initial_state: The initial suspension state to start the sweep from.
        constraints: List of geometric constraints to satisfy.
        sweep_config: Configuration for the sweep, including step count and targets.
        derived_manager: Manager to compute derived points in-place.
        solver_config: Configuration parameters for the solver.
        finalize_state: Finalizer invoked on every accepted state's positions
            after the derived-point update and before the state is stored.
            Mutually exclusive with ``finalize_step``; exactly one must be
            supplied so no state can leave the solver carrying stale closure
            values.
        finalize_step: Step-aware finalizer receiving
            ``(positions, step_index, parent_step)`` so grid sweeps can thread
            ground-closure seeds from each cell's spanning-tree parent.

    Returns:
        Tuple of (solved_states, solver_stats) in canonical step order where:
        - solved_states: List of converged suspension states for each sweep step
        - solver_stats: List of solver diagnostics for each step

    Raises:
        ValueError: If finalizer arguments are invalid or the system is
            underdetermined (more variables than residuals).
        RuntimeError: If the solver fails to converge at any step.
    """
    if (finalize_state is None) == (finalize_step is None):
        raise ValueError("Specify exactly one of 'finalize_state' or 'finalize_step'.")

    # Capture path holds once at the sweep reference state, then reuse their
    # absolute values at every nonlinear solve step.
    held_targets = list(sweep_config.hold.materialize(initial_state.positions))
    sweep_targets = [
        [
            *convert_targets_to_absolute(
                [sweep[i] for sweep in sweep_config.target_sweeps], initial_state
            ),
            *held_targets,
        ]
        for i in range(sweep_config.n_steps)
    ]
    if not sweep_targets:
        return [], []

    # Working state reused across the sweep; mutated in-place for performance.
    working_state = initial_state.copy()

    # Pre-allocate canonical row-major output slots.
    n_steps = len(sweep_targets)
    solution_states: list[SuspensionState | None] = [None] * n_steps
    solver_stats: list[SolverInfo | None] = [None] * n_steps
    solved_free_arrays: list[np.ndarray | None] = [None] * n_steps

    # Create residual computer with pre-allocated buffers.
    # This single instance is reused across all solver evaluations in the sweep.
    residual_computer = ResidualComputer(
        constraints=constraints,
        derived_manager=derived_manager,
        state_buffer=working_state,
        n_target_variables=(
            len(sweep_config.target_sweeps) + len(sweep_config.hold.coordinates)
        ),
    )

    # Initial guess built from the working state's free points.
    initial_x_0 = working_state.get_free_array()

    # Both counts are fixed for the entire sweep, so pass the residual count through
    # the shared least-squares helper for LM dimension validation.
    n_residuals = residual_computer.n_residuals

    if sweep_config.grid is not None:
        root_indices = grid_root_indices(
            sweep_config.grid,
            sweep_targets,
            initial_state,
            len(sweep_config.target_sweeps),
        )
        traversal = sweep_config.grid.solve_order_and_parents(root_indices)
    else:
        traversal = [(i, i - 1 if i > 0 else None) for i in range(n_steps)]

    for step_index, parent_step in traversal:
        step_targets = sweep_targets[step_index]
        if parent_step is None:
            x_0 = initial_x_0
        else:
            parent_x = solved_free_arrays[parent_step]
            if parent_x is None:
                raise RuntimeError(
                    f"Grid solve order referenced unsolved parent step {parent_step} "
                    f"before step {step_index}."
                )
            x_0 = parent_x

        result = solve_least_squares_problem(
            residual_function=residual_computer.compute,
            x_0=x_0,
            args=(step_targets,),
            solver_config=solver_config,
            n_residuals=n_residuals,
            jacobian_function=residual_computer.compute_jacobian,  # pyright: ignore[reportArgumentType]
        )

        if not result.success:
            grid_note = (
                f" (grid indices {sweep_config.grid.step_indices(step_index)})"
                if sweep_config.grid is not None
                else ""
            )
            raise RuntimeError(
                f"Solver failed to converge at sweep step {step_index}{grid_note} "
                f"for targets: {step_targets}.\nMessage: {result.message}"
            )

        # Optimizer convergence does not prove feasibility: least squares can
        # converge to a compromise when the requested mechanism state is
        # unreachable. Reject that state before it enters the sweep history.
        step_max_residual = (
            float(np.max(np.abs(result.fun))) if len(result.fun) > 0 else 0.0
        )
        if step_max_residual > solver_config.residual_tolerance:
            worst = describe_worst_residual(result.fun, constraints, step_targets)
            grid_note = (
                f" (grid indices {sweep_config.grid.step_indices(step_index)})"
                if sweep_config.grid is not None
                else ""
            )
            raise RuntimeError(
                f"Solve at sweep step {step_index}{grid_note} did not reach an "
                f"acceptable residual: worst residual {step_max_residual:.6g} "
                f"exceeds the acceptance tolerance "
                f"{solver_config.residual_tolerance:.6g}. "
                f"Worst residual row: {worst}. The mechanism likely cannot reach "
                "the requested targets (kinematic lock-out / infeasible target "
                "combination)."
            )

        # Synchronize working_state with the accepted solution. The solver
        # evaluates residuals at many candidate positions during the solve,
        # mutating working_state each time. When it terminates, working_state
        # may be left at a position from gradient estimation (e.g., x* + epsilon)
        # rather than the actual solution x*. We must explicitly restore it to
        # result.x to ensure the stored state matches the returned solution.
        #
        # This synchronization is necessary because we reuse working_state across all
        # residual evaluations for performance (avoiding dict allocations on each call).
        # The tradeoff is this explicit sync requirement.
        working_state.update_from_array(result.x)
        derived_manager.update_in_place(working_state.positions)
        if finalize_step is not None:
            finalize_step(working_state.positions, step_index, parent_step)
        elif finalize_state is not None:
            finalize_state(working_state.positions)

        # Store finalized state and solver info in canonical row-major index order.
        solution_states[step_index] = working_state.copy()
        solver_stats[step_index] = SolverInfo(
            converged=result.success,
            nfev=result.nfev,
            max_residual=step_max_residual,
        )
        solved_free_arrays[step_index] = result.x.copy()

    return (
        [state for state in solution_states if state is not None],
        [info for info in solver_stats if info is not None],
    )
