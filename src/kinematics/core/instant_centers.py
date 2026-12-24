"""Motion-derived instant centers of each upright in isolated bump.

The geometric instant centers come from wishbone planes or a pivot axis. They
ignore the track rod, and a multi-link upright has none. The motion-derived
centers instead follow the solved mechanism: each wheel center in turn moves
along chassis Z while the other wheel center's height and the steering actuator
stay fixed, and a rigid-body twist is fitted to the upright's point rates. The
effect of the track rod is therefore included, and the same calculation applies to
every architecture.

Both kinds of center lie in the same planes through the wheel center: chassis XZ
for the side view and chassis YZ for the front view. They coincide when the
geometric construction describes the real motion: always for a trailing arm on a
fixed pivot, and for a double wishbone or strut when the line of the track rod
meets the geometric instant axis.

The rate of the contact center is kept alongside the centers, because the braking
antis follow the motion of the point where the brake force acts. A line to the
side-view center cannot give that motion exactly: the center lies in the plane
through the wheel center, and the contact center is laterally offset from it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kinematics.core.coordinates import (
    CoordinateAxis,
    PointCoordinate,
    ScalarCoordinate,
)
from kinematics.core.elements import UprightElement
from kinematics.core.enums import Axis, PointID, Scope
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.geometry import Point3, Vector3
from kinematics.core.primitives.point_ref import PointKey, PointRef, Side
from kinematics.core.screw_axis import (
    RigidBodyTwist,
    ScrewAxisStatus,
    compute_screw_axis,
)
from kinematics.core.sensitivity import (
    StateConstraintTangentSpace,
    compute_constraint_tangent_space,
    compute_state_tangents,
)
from kinematics.core.state import SuspensionState

if TYPE_CHECKING:
    from kinematics.core.suspensions.base import Suspension

# A view rotation rate below this fraction of the upright's rate scale puts the
# center at infinity. It matches the screw-axis pure-translation threshold.
_ROTATION_RATE_RELATIVE_TOLERANCE = 1e-8

# Pure translation is a valid bump motion whose centers are at infinity.
_USABLE_FIT_STATUSES = frozenset(
    {ScrewAxisStatus.VALID, ScrewAxisStatus.NEAR_PURE_TRANSLATION}
)


@dataclass(frozen=True)
class InstantCenters:
    """Side-view and front-view centers in chassis coordinates.

    A center is None when the upright does not rotate in that view, which puts
    the center at infinity. ``contact_center_rate`` is the rate, per unit of wheel
    travel, of the upright-fixed point at the wheel contact center. It is what the
    contact patch does with the brake locked, not the migration of the contact
    center over the tire.
    """

    side_view: Point3 | None
    front_view: Point3 | None
    contact_center_rate: Vector3


@dataclass(frozen=True)
class MotionInstantCenterResult:
    """One upright's centers at one state, or the reason they are unavailable."""

    centers: InstantCenters | None
    message: str | None = None


def instant_centers_from_twist(
    twist: RigidBodyTwist,
    wheel_center: Point3,
    contact_center: Point3,
) -> InstantCenters:
    """Locate the zero-velocity points in the wheel-center side and front planes.

    Only motion within each view plane is considered, so a center is the pole of
    the projected motion rather than a point on the three-dimensional screw axis.
    """
    if twist.rotation_rate_vector is None:
        raise ValueError("Instant centers require a valid rigid-body twist.")
    roll_rate, pitch_rate, _yaw_rate = map(float, twist.rotation_rate_vector.data)
    rate_x, rate_y, rate_z = map(float, twist.rate_at(wheel_center).data)
    x, y, z = map(float, wheel_center.data)
    threshold = (
        _ROTATION_RATE_RELATIVE_TOLERANCE * twist.rate_scale / twist.geometry_scale
    )
    return InstantCenters(
        side_view=(
            Point3((x + rate_z / pitch_rate, y, z - rate_x / pitch_rate))
            if abs(pitch_rate) > threshold
            else None
        ),
        front_view=(
            Point3((x, y - rate_z / roll_rate, z + rate_y / roll_rate))
            if abs(roll_rate) > threshold
            else None
        ),
        contact_center_rate=twist.rate_at(contact_center),
    )


def compute_motion_instant_centers(
    suspension: Suspension,
    state: SuspensionState,
    *,
    constraint_tangent_space: StateConstraintTangentSpace | None = None,
    upright_point_keys: Mapping[Side, tuple[PointKey, ...]] | None = None,
) -> dict[Side, MotionInstantCenterResult]:
    """Return the bump-motion instant centers of every upright at one state.

    One solve provides both sides of an axle: its targets are the two wheel-center
    heights and the steering actuator, so each wheel's response already holds the
    other targets fixed. A failure is returned as a message on each side instead of
    being raised, so one bad state does not abort a sweep.
    """
    if upright_point_keys is None:
        upright_point_keys = _upright_point_keys(suspension)
    sides = tuple(upright_point_keys)

    def side_key(point: PointID, side: Side) -> PointKey:
        return PointRef(side, point) if suspension.is_axle else point

    coordinates: list[ScalarCoordinate] = [
        PointCoordinate(
            point=side_key(PointID.WHEEL_CENTER, side),
            direction=CoordinateAxis(Axis.Z),
            scope=Scope.CORNER,
            side=side,
        )
        for side in sides
    ]
    coordinates.extend(suspension.required_actuator_coordinates())

    try:
        space = constraint_tangent_space or compute_constraint_tangent_space(
            state,
            suspension.constraints(),
            DerivedPointsManager(suspension.derived_spec()),
        )
        tangents, solve_info = compute_state_tangents(
            state,
            space.computer.constraints,
            space.computer.derived_manager,
            [
                coordinate.current_value_target(state.positions)
                for coordinate in coordinates
            ],
            constraint_tangent_space=space,
            propagate_target_indices=range(len(sides)),
        )
    except Exception as error:
        failure = MotionInstantCenterResult(
            None, f"Bump tangent failed: {type(error).__name__}: {error}."
        )
        return dict.fromkeys(sides, failure)

    results: dict[Side, MotionInstantCenterResult] = {}
    for side, tangent in zip(sides, tangents, strict=True):
        response = solve_info.response_for_target(tangent.target_index)
        if not response.unique:
            results[side] = MotionInstantCenterResult(
                None,
                "Bump motion is not uniquely determined: rank "
                f"{solve_info.rank}/{solve_info.n_variables}, maximum rate residual "
                f"{response.max_rate_residual:.6g}.",
            )
            continue
        fit = compute_screw_axis(state.positions, tangent, upright_point_keys[side])
        if fit.twist is None or fit.status not in _USABLE_FIT_STATUSES:
            results[side] = MotionInstantCenterResult(
                None, fit.message or f"Rigid-body fit status is '{fit.status.value}'."
            )
            continue
        results[side] = MotionInstantCenterResult(
            instant_centers_from_twist(
                fit.twist,
                state.get(side_key(PointID.WHEEL_CENTER, side)),
                state.get(side_key(PointID.WHEEL_CONTACT_CENTER, side)),
            )
        )
    return results


def compute_motion_instant_centers_for_states(
    suspension: Suspension,
    states: Sequence[SuspensionState],
    *,
    constraint_tangent_spaces: Sequence[StateConstraintTangentSpace] | None = None,
) -> tuple[dict[Side, MotionInstantCenterResult], ...]:
    """Return per-state motion instant centers, reusing shared tangent spaces."""
    spaces = (
        [None] * len(states)
        if constraint_tangent_spaces is None
        else constraint_tangent_spaces
    )
    upright_point_keys = _upright_point_keys(suspension)
    return tuple(
        compute_motion_instant_centers(
            suspension,
            state,
            constraint_tangent_space=space,
            upright_point_keys=upright_point_keys,
        )
        for state, space in zip(states, spaces, strict=True)
    )


def _upright_point_keys(suspension: Suspension) -> dict[Side, tuple[PointKey, ...]]:
    """Return the points fixed to each side's upright."""
    keys = tuple(
        key
        for element in suspension.assembly().elements
        if isinstance(element, UprightElement)
        for key in element.point_keys
    )
    if not suspension.is_axle:
        return {suspension.side: keys}
    return {
        side: tuple(
            key for key in keys if isinstance(key, PointRef) and key.side is side
        )
        for side in (Side.LEFT, Side.RIGHT)
    }
