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
from kinematics.core.targeting import SweepConfig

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

    def _derived_point_jacobian(
        self,
        point_id: PointKey,
        positions: dict[PointKey, Point3],
        derived_jacobians: dict[PointKey, dict[PointKey, np.ndarray]],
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

    def _populate_constraint_jacobian(
        self,
        positions: dict[PointKey, Point3],
        jac: np.ndarray,
        derived_jacobians: dict[PointKey, dict[PointKey, np.ndarray]],
    ) -> None:
        for i, (compute_fn, point_ids) in enumerate(self.jac_plan):
            try:
                derivs = compute_fn(positions)
            except ZeroDivisionError:
                # Singularity at an exactly-satisfied constraint (e.g. point
                # already on the line). The residual is zero so this row's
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
                for dependency, block in self._derived_point_jacobian(
                    point_id,
                    positions,
                    derived_jacobians,
                ).items():
                    dependency_col = self.point_var_offsets[dependency]
                    jac[i, dependency_col : dependency_col + 3] += point_partial @ block

    def _populate_target_jacobian(
        self,
        positions: dict[PointKey, Point3],
        step_targets: Sequence[CoordinateTarget],
        jac: np.ndarray,
        row_offset: int,
        derived_jacobians: dict[PointKey, dict[PointKey, np.ndarray]],
    ) -> None:
        for i, target in enumerate(step_targets):
            row = row_offset + i
            has_structural_dependency = False
            for point_id, point_partial in target.coordinate.point_partials(positions):
                direct_col = self.point_var_offsets.get(point_id)
                if direct_col is not None:
                    has_structural_dependency = True
                    jac[row, direct_col : direct_col + 3] += point_partial
                    continue
                if point_id not in self.derived_manager.spec.functions:
                    continue
                for dependency, block in self._derived_point_jacobian(
                    point_id,
                    positions,
                    derived_jacobians,
                ).items():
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

    def compute_constraint_jacobian(
        self,
        state: SuspensionState,
    ) -> tuple[np.ndarray, dict[PointKey, dict[PointKey, np.ndarray]]]:
        """
        Compute permanent-constraint Jacobian rows for a scratch state.

        Refreshes derived points required by the permanent constraints on
        ``state`` in-place and returns the constraint Jacobian along with the
        per-state derived-point Jacobian cache.
        """
        if state.free_points_order != self.state_buffer.free_points_order:
            raise ValueError(
                "ResidualComputer cannot evaluate a state with a different "
                "free-point variable ordering."
            )

        self.derived_manager.update_required_in_place(
            state.positions,
            self.constraint_required_points,
        )
        constraint_jac = np.zeros((self.n_constraints, self.n_vars), dtype=np.float64)
        derived_jacobians: dict[PointKey, dict[PointKey, np.ndarray]] = {}
        self._populate_constraint_jacobian(
            state.positions,
            constraint_jac,
            derived_jacobians,
        )
        return constraint_jac, derived_jacobians

    def compute_target_jacobian(
        self,
        state: SuspensionState,
        step_targets: Sequence[CoordinateTarget],
        *,
        derived_jacobians: dict[PointKey, dict[PointKey, np.ndarray]] | None = None,
        updated_points: set[PointKey] | None = None,
    ) -> np.ndarray:
        """
        Compute target Jacobian rows for a scratch state without rebuilding plans.

        Any derived points required by ``step_targets`` that are not yet tracked
        in ``updated_points`` are refreshed on ``state`` in-place.
        """
        if state.free_points_order != self.state_buffer.free_points_order:
            raise ValueError(
                "ResidualComputer cannot evaluate a state with a different "
                "free-point variable ordering."
            )

        target_points = {
            point
            for target in step_targets
            for point in target.coordinate.required_points
        }
        if updated_points is None:
            if target_points:
                self.derived_manager.update_required_in_place(
                    state.positions,
                    target_points,
                )
        else:
            missing_points = target_points - updated_points
            if missing_points:
                self.derived_manager.update_required_in_place(
                    state.positions,
                    missing_points,
                )
                updated_points.update(missing_points)

        target_jac = np.zeros((len(step_targets), self.n_vars), dtype=np.float64)
        active_derived_jacobians = (
            {} if derived_jacobians is None else derived_jacobians
        )
        self._populate_target_jacobian(
            state.positions,
            step_targets,
            target_jac,
            row_offset=0,
            derived_jacobians=active_derived_jacobians,
        )
        return target_jac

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
        self._populate_constraint_jacobian(positions, jac, derived_jacobians)
        self._populate_target_jacobian(
            positions,
            step_targets,
            jac,
            row_offset=self.n_constraints,
            derived_jacobians=derived_jacobians,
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


def _predict_initial_guess(
    residual_computer: ResidualComputer,
    x_prev2: np.ndarray,
    x_prev1: np.ndarray,
    t_prev2: np.ndarray,
    t_prev1: np.ndarray,
    t_curr: np.ndarray,
    step_targets: Sequence[CoordinateTarget],
) -> np.ndarray:
    """
    Predict a secant warm-start and accept it only when it lowers the residual.

    Extrapolates along the previous solved step scaled by the target-space
    step ratio. If the predicted guess fails evaluation, produces non-finite
    residuals, or does not strictly reduce the Euclidean residual norm relative
    to the previous solved state, falls back to ``x_prev1``.
    """
    dt_prev = t_prev1 - t_prev2
    prev_norm_sq = float(np.dot(dt_prev, dt_prev))
    if prev_norm_sq <= 0.0:
        return x_prev1

    dt_curr = t_curr - t_prev1
    step_ratio = float(np.dot(dt_curr, dt_prev) / prev_norm_sq)
    if not np.isfinite(step_ratio) or step_ratio == 0.0:
        return x_prev1

    x_pred = x_prev1 + (x_prev1 - x_prev2) * step_ratio
    try:
        r_pred = residual_computer.compute(x_pred, step_targets)
    except (ValueError, ZeroDivisionError):
        return x_prev1
    if not np.all(np.isfinite(r_pred)):
        return x_prev1

    r_prev = residual_computer.compute(x_prev1, step_targets)
    if float(np.dot(r_pred, r_pred)) < float(np.dot(r_prev, r_prev)):
        return x_pred
    return x_prev1


def solve_suspension_sweep(
    initial_state: SuspensionState,
    constraints: list[Constraint],
    sweep_config: SweepConfig,
    derived_manager: DerivedPointsManager,
    solver_config: SolverConfig = SolverConfig(),
    *,
    finalize_state: Callable[[dict[PointKey, Point3]], None],
) -> tuple[list[SuspensionState], list[SolverInfo]]:
    """
    Solves a series of kinematic states by sweeping through target
    configurations using damped non-linear least squares. This function
    performs a sweep where each step in the sweep corresponds to a set of
    targets, solving sequentially from the initial state. All state and
    residual buffers are reused across evaluations to minimize allocations.

    Args:
        initial_state: The initial suspension state to start the sweep from.
        constraints: List of geometric constraints to satisfy.
        sweep_config: Configuration for the sweep, including step count and targets.
        derived_manager: Manager to compute derived points in-place.
        solver_config: Configuration parameters for the solver.
        finalize_state: Required finaliser invoked on every accepted state's
            positions, after the derived-point update and before the state is
            stored. Suspensions with post-solve closure outputs (an axle's
            coupled wheel contact centers) pass their closure here so no state
            can leave the solver carrying stale closure values; suspensions
            without closure outputs pass `Suspension.apply_ground_closure`,
            which is a no-op for them. The parameter is deliberately required:
            a caller that skips finalization receives kinematic intermediates,
            never complete-looking solved states.

    Returns:
        Tuple of (solved_states, solver_stats) where:
        - solved_states: List of converged suspension states for each sweep step
        - solver_stats: List of solver diagnostics for each step

    Raises:
        ValueError: If the system is underdetermined (more variables than residuals).
        RuntimeError: If the solver fails to converge at any step.
    """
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

    # Working state reused across the sweep; mutated in-place for performance.
    working_state = initial_state.copy()

    # For each step in our sweep, we will keep a copy of the solved state. This is
    # our result dataset.
    solution_states: list[SuspensionState] = []
    solver_stats: list[SolverInfo] = []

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
    x_0 = working_state.get_free_array()
    x_prev2: np.ndarray | None = None
    x_prev1: np.ndarray | None = None
    t_prev2: np.ndarray | None = None
    t_prev1: np.ndarray | None = None

    # Both counts are fixed for the entire sweep, so pass the residual count through
    # the shared least-squares helper for LM dimension validation.
    n_residuals = residual_computer.n_residuals

    for step_index, step_targets in enumerate(sweep_targets):
        t_curr = np.fromiter(
            (target.value for target in step_targets),
            dtype=np.float64,
            count=len(step_targets),
        )
        if (
            x_prev2 is not None
            and x_prev1 is not None
            and t_prev2 is not None
            and t_prev1 is not None
        ):
            x_0 = _predict_initial_guess(
                residual_computer,
                x_prev2,
                x_prev1,
                t_prev2,
                t_prev1,
                t_curr,
                step_targets,
            )

        result = solve_least_squares_problem(
            residual_function=residual_computer.compute,
            x_0=x_0,
            args=(step_targets,),
            solver_config=solver_config,
            n_residuals=n_residuals,
            jacobian_function=residual_computer.compute_jacobian,  # pyright: ignore[reportArgumentType]
        )

        if not result.success:
            raise RuntimeError(
                f"Solver failed to converge for targets: {step_targets}."
                f"\nMessage: {result.message}"
            )

        # Optimizer convergence does not prove feasibility: least squares can
        # converge to a compromise when the requested mechanism state is
        # unreachable. Reject that state before it enters the sweep history.
        step_max_residual = (
            float(np.max(np.abs(result.fun))) if len(result.fun) > 0 else 0.0
        )
        if step_max_residual > solver_config.residual_tolerance:
            worst = describe_worst_residual(result.fun, constraints, step_targets)
            raise RuntimeError(
                f"Solve at sweep step {step_index} did not reach an acceptable "
                f"residual: worst residual {step_max_residual:.6g} exceeds the "
                f"acceptance tolerance {solver_config.residual_tolerance:.6g}. "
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
        finalize_state(working_state.positions)

        # Store finalized state for this step.
        solution_states.append(working_state.copy())

        # Collect solver information for this step.
        solver_info = SolverInfo(
            converged=result.success,
            nfev=result.nfev,
            max_residual=step_max_residual,
        )
        solver_stats.append(solver_info)

        # The result becomes our local first guess for the next step.
        x_prev2 = x_prev1
        x_prev1 = result.x
        t_prev2 = t_prev1
        t_prev1 = t_curr
        x_0 = result.x

    return solution_states, solver_stats
