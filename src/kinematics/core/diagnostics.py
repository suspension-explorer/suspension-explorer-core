"""
Post-sweep diagnostics for suspension solves.

Diagnostics are advisory and inspect a completed sweep without changing solver
behavior. The checks in this module are topology-independent; topology-specific
checks belong with the topology that defines them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

from kinematics.core.primitives.constants import SOLVE_ACCEPT_RESIDUAL
from kinematics.core.primitives.point_ref import PointKey

if TYPE_CHECKING:
    from kinematics.core.solver import SolverInfo
    from kinematics.core.state import SuspensionState
    from kinematics.core.suspensions.base import Suspension
    from kinematics.core.targeting import SweepGrid


# A jump must exceed both a physical floor and the point's typical step size.
# The floor suppresses numerical jitter while the relative threshold adapts to
# sweeps whose ordinary steps are larger.
CONTINUITY_ABS_FLOOR_MM: float = 5.0
CONTINUITY_MEDIAN_FACTOR: float = 4.0


class DiagnosticCategory(StrEnum):
    """
    Machine-readable class of advisory diagnostic.
    """

    CONVERGENCE = "convergence"
    RESIDUAL = "residual"
    JUMP = "jump"
    DERIVATIVES = "derivatives"
    STEERING_AXIS = "steering_axis"
    DIAGNOSTICS = "diagnostics"
    REFERENCE = "reference"
    CHIRALITY = "chirality"
    TRANSMISSION = "transmission"


class DiagnosticSeverity(StrEnum):
    """
    Severity assigned to an advisory diagnostic.
    """

    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class DiagnosticIssue:
    """
    A single diagnostic finding about a solved sweep.

    Attributes:
        step: Sweep step index, or ``None`` for a sweep-wide issue.
        category: Machine-readable issue category.
        severity: ``"error"`` or ``"warning"``.
        message: Human-readable description.
        value: Salient numeric value, when applicable.
    """

    step: int | None
    category: DiagnosticCategory
    severity: DiagnosticSeverity
    message: str
    value: float | None


@dataclass
class SweepDiagnostics:
    """
    Collected diagnostics for one solved sweep.
    """

    issues: list[DiagnosticIssue]

    @property
    def ok(self) -> bool:
        """
        Return whether the report contains no errors.
        """
        return not self.errors

    @property
    def warnings(self) -> list[DiagnosticIssue]:
        """
        Return warning-severity issues.
        """
        return [
            issue
            for issue in self.issues
            if issue.severity is DiagnosticSeverity.WARNING
        ]

    @property
    def errors(self) -> list[DiagnosticIssue]:
        """
        Return error-severity issues.
        """
        return [
            issue for issue in self.issues if issue.severity is DiagnosticSeverity.ERROR
        ]


def diagnose_sweep(
    suspension: Suspension,
    states: list[SuspensionState],
    stats: list[SolverInfo],
    *,
    grid: SweepGrid | None = None,
) -> SweepDiagnostics:
    """
    Run topology-independent checks over a completed sweep.

    Args:
        suspension: Suspension that produced the states.
        states: Solved states in sweep order.
        stats: Solver information aligned with the states.
        grid: Optional multi-dimensional grid metadata. When supplied, free-point
            continuity is evaluated along grid-adjacent axis edges rather than
            across row wraps.

    Returns:
        Aggregated diagnostic findings.
    """
    issues = _check_convergence_and_residual(stats)
    issues.extend(_check_continuity(suspension, states, grid=grid))
    issues.extend(suspension.topology_diagnostics(states))
    return SweepDiagnostics(issues=issues)


def _check_convergence_and_residual(
    stats: list[SolverInfo],
) -> list[DiagnosticIssue]:
    """
    Report non-convergence and residuals above the acceptance threshold.
    """
    issues: list[DiagnosticIssue] = []
    for step, info in enumerate(stats):
        if not info.converged:
            issues.append(
                DiagnosticIssue(
                    step=step,
                    category=DiagnosticCategory.CONVERGENCE,
                    severity=DiagnosticSeverity.ERROR,
                    message=f"Step {step} did not converge.",
                    value=None,
                )
            )
        if info.max_residual > SOLVE_ACCEPT_RESIDUAL:
            issues.append(
                DiagnosticIssue(
                    step=step,
                    category=DiagnosticCategory.RESIDUAL,
                    severity=DiagnosticSeverity.ERROR,
                    message=(
                        f"Step {step} residual {info.max_residual:.6g} exceeds the "
                        f"acceptance tolerance {SOLVE_ACCEPT_RESIDUAL:.6g}."
                    ),
                    value=info.max_residual,
                )
            )
    return issues


def _check_continuity(
    suspension: Suspension,
    states: list[SuspensionState],
    *,
    grid: SweepGrid | None = None,
) -> list[DiagnosticIssue]:
    """
    Report free-point jumps that are large relative to ordinary sweep steps.
    """
    if len(states) < 2:
        return []
    if grid is not None:
        return _check_grid_continuity(suspension, states, grid)

    issues: list[DiagnosticIssue] = []
    for key in suspension.free_points():
        displacements = _point_step_displacements(states, key)
        nonzero = [displacement for displacement in displacements if displacement > 0]
        typical_step = median(nonzero) if nonzero else 0.0
        threshold = max(
            CONTINUITY_ABS_FLOOR_MM,
            CONTINUITY_MEDIAN_FACTOR * typical_step,
        )
        for previous_step, displacement in enumerate(displacements):
            if displacement <= threshold:
                continue
            step = previous_step + 1
            name = getattr(key, "name", str(key))
            issues.append(
                DiagnosticIssue(
                    step=step,
                    category=DiagnosticCategory.JUMP,
                    severity=DiagnosticSeverity.WARNING,
                    message=(
                        f"Point '{name}' jumped {displacement:.3g} mm from step "
                        f"{previous_step} to step {step} (threshold "
                        f"{threshold:.3g} mm); possible branch snap."
                    ),
                    value=displacement,
                )
            )
    return issues


def _check_grid_continuity(
    suspension: Suspension,
    states: list[SuspensionState],
    grid: SweepGrid,
) -> list[DiagnosticIssue]:
    """
    Report free-point jumps across grid-adjacent cells along each axis.

    Evaluating thresholds per axis avoids both false-positive jump warnings at
    row wraps and cross-axis scale distortion when grid axes have different
    physical step sizes.
    """
    if len(states) != grid.n_steps:
        raise ValueError(
            f"Grid continuity check expected {grid.n_steps} states for shape "
            f"{grid.shape}, got {len(states)}."
        )

    issues: list[DiagnosticIssue] = []
    free_points = tuple(suspension.free_points())
    for axis_index, axis in enumerate(grid.axes):
        edges = grid.axis_edges(axis_index)
        if not edges:
            continue
        for key in free_points:
            edge_displacements = _point_edge_displacements(states, key, edges)
            nonzero = [
                displacement
                for _step_a, _step_b, displacement in edge_displacements
                if displacement > 0
            ]
            typical_step = median(nonzero) if nonzero else 0.0
            threshold = max(
                CONTINUITY_ABS_FLOOR_MM,
                CONTINUITY_MEDIAN_FACTOR * typical_step,
            )
            name = getattr(key, "name", str(key))
            for step_a, step_b, displacement in edge_displacements:
                if displacement <= threshold:
                    continue
                issues.append(
                    DiagnosticIssue(
                        step=step_b,
                        category=DiagnosticCategory.JUMP,
                        severity=DiagnosticSeverity.WARNING,
                        message=(
                            f"Point '{name}' jumped {displacement:.3g} mm along "
                            f"axis '{axis.name}' from step {step_a} to step {step_b} "
                            f"(threshold {threshold:.3g} mm); possible branch snap."
                        ),
                        value=displacement,
                    )
                )
    return issues


def _point_edge_displacements(
    states: list[SuspensionState],
    key: PointKey,
    edges: list[tuple[int, int]],
) -> list[tuple[int, int, float]]:
    """
    Return Euclidean displacements of one point across explicit state-index pairs.
    """
    displacements: list[tuple[int, int, float]] = []
    for step_a, step_b in edges:
        point_a = states[step_a].positions.get(key)
        point_b = states[step_b].positions.get(key)
        if point_a is None or point_b is None:
            displacements.append((step_a, step_b, 0.0))
        else:
            displacements.append(
                (step_a, step_b, float(np.linalg.norm(point_b.data - point_a.data)))
            )
    return displacements


def _point_step_displacements(
    states: list[SuspensionState],
    key: PointKey,
) -> list[float]:
    """
    Return Euclidean displacement of one point for each sweep transition.
    """
    displacements: list[float] = []
    previous = states[0].positions.get(key)
    for state in states[1:]:
        current = state.positions.get(key)
        if previous is None or current is None:
            displacements.append(0.0)
        else:
            displacements.append(float(np.linalg.norm(current.data - previous.data)))
        previous = current
    return displacements
