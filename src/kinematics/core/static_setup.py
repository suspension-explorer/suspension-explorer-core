"""Static setup pose: assemble length shims with the installed mechanism held."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from kinematics.core.coordinates import (
    CoordinateAxis,
    CoordinateTarget,
    ElementLengthCoordinate,
    PointCoordinate,
)
from kinematics.core.enums import (
    Axis,
    ElementLengthCoordinateID,
    PointID,
    Scope,
    TargetValueMode,
)
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.point_ref import PointRef, Side
from kinematics.core.solver import (
    SolverConfig,
    convert_targets_to_absolute,
    solve_suspension_sweep,
)
from kinematics.core.targeting import SweepConfig

if TYPE_CHECKING:
    from kinematics.core.primitives.geometry import Point3
    from kinematics.core.primitives.point_ref import PointKey
    from kinematics.core.state import SuspensionState
    from kinematics.core.suspensions.axle import AxleSuspension
    from kinematics.core.suspensions.base import Suspension


def _has_active_length_setup(suspension: Suspension) -> bool:
    """Return whether any corner has a non-identity pushrod or toe shim."""
    corners = (
        cast("AxleSuspension", suspension).corners.values()
        if suspension.is_axle
        else (suspension,)
    )
    return any(
        shim is not None and shim.length_adjustment != 0.0
        for corner in corners
        if corner.config is not None
        for shim in (corner.config.pushrod_shim, corner.config.toe_shim)
    )


def _static_setup_targets(suspension: Suspension) -> list[CoordinateTarget]:
    """Return the targets that fully constrain an assembled static pose.

    Installed mechanism coordinates preserve the authored spring/damper and
    actuator positions while setup link lengths are applied. A bare corner has
    no installed travel coordinate, so wheel-center height supplies the same
    fixed-travel boundary condition used by a conventional setup operation.
    """
    coordinates = list(suspension.drive_coordinates())
    damper_sides = {
        coordinate.side
        for coordinate in coordinates
        if isinstance(coordinate, ElementLengthCoordinate)
        and coordinate.id == ElementLengthCoordinateID.DAMPER.value
    }
    sides = (Side.LEFT, Side.RIGHT) if suspension.is_axle else (suspension.side,)
    for side in sides:
        if side in damper_sides:
            continue
        point = (
            PointRef(side, PointID.WHEEL_CENTER)
            if suspension.is_axle
            else PointID.WHEEL_CENTER
        )
        coordinates.append(
            PointCoordinate(
                point=point,
                direction=CoordinateAxis(Axis.Z),
                scope=Scope.CORNER,
                side=side,
            )
        )
    return [
        coordinate.target(0.0, TargetValueMode.RELATIVE) for coordinate in coordinates
    ]


def solve_static_setup(
    suspension: Suspension,
    *,
    seed: SuspensionState | None = None,
    solver_config: SolverConfig = SolverConfig(),
) -> SuspensionState:
    """Return the authored state or solve the active length-shim setup.

    Args:
        suspension: Suspension carrying the setup shims to assemble.
        seed: Optional solved state of the same suspension under a nearby setup,
            used only as the first guess.
        solver_config: Configuration parameters for the solver.

    Raises:
        RuntimeError: If the setup cannot be assembled.
    """
    initial_state = suspension.initial_state()
    if not _has_active_length_setup(suspension):
        return initial_state

    # Resolve targets against the authored state so a seed cannot shift them.
    targets = convert_targets_to_absolute(
        _static_setup_targets(suspension), initial_state
    )

    def finalize(positions: dict[PointKey, Point3]) -> None:
        suspension.apply_ground_closure(positions)

    def solve_from(start: SuspensionState) -> SuspensionState:
        states, _solver_stats = solve_suspension_sweep(
            initial_state=start,
            constraints=suspension.constraints(),
            sweep_config=SweepConfig([[target] for target in targets]),
            derived_manager=DerivedPointsManager(suspension.derived_spec()),
            solver_config=solver_config,
            finalize_state=finalize,
        )
        return states[0]

    if seed is not None:
        seeded_state = initial_state.copy()
        seeded_state.update_from_array(seed.get_free_array())
        try:
            return solve_from(seeded_state)
        except RuntimeError:
            # A distant seed can stall; the authored state is still worth trying.
            pass
    return solve_from(initial_state)
