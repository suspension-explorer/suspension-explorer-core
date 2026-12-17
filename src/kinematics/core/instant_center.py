"""Compute velocity-derived front-view and side-view instant centers.

At any solved corner state ``q_k`` in ISO 8855 chassis coordinates (+X forward,
+Y left, +Z up), an isolated pure-bump tangent ``q_b`` is obtained by solving
the permanent kinematic constraints with unit vertical wheel-center rate
(``d(WC_z)/dz = 1``) and, for steered corners, zero steering-rack rate
(``d(rack_y)/dz = 0``).

Fitting the upright's rigid-body twist ``(p_ref, v_ref, omega)`` to ``q_b``
yields the wheel-center rate ``v_wc = v_ref + omega x (WC - p_ref)`` and
angular rate ``omega = (wx, wy, wz)`` per unit wheel-center vertical travel.

In the front-view plane ``X = WC_x``, the unique point whose rigid-body YZ
rate vanishes is:

    FVIC = (WC_x, WC_y - vz / wx, WC_z + vy / wx)

In the side-view plane ``Y = WC_y``, the unique point whose rigid-body XZ rate
vanishes is:

    SVIC = (WC_x + vz / wy, WC_y, WC_z - vx / wy)

When the upright's pure-bump motion is a pure 3D rotation about an instant axis
(zero screw pitch), these planar velocity-derived instant centers coincide
identically with intersecting that 3D instant axis with ``X = WC_x`` and
``Y = WC_y``. For spatial linkages such as multi-link corners, or whenever
steering-linkage coupling introduces a helical screw component, they give the
exact instantaneous planar rotation centers of the constrained wheel carrier.
When ``|wx|`` or ``|wy|`` falls within the scale-aware translation tolerance
(for example parallel links), the corresponding instant center lies at infinity
and is reported as ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from kinematics.core.constraints import Constraint
from kinematics.core.coordinates import (
    CoordinateAxis,
    CoordinateTarget,
    PointCoordinate,
)
from kinematics.core.elements import UprightElement
from kinematics.core.enums import Axis, PointID, Scope
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.geometry import Point3, Vector3
from kinematics.core.primitives.point_ref import PointKey
from kinematics.core.screw_axis import (
    RigidBodyTwist,
    ScrewAxisStatus,
    fit_rigid_body_twist,
)
from kinematics.core.sensitivity import (
    TangentField,
    compute_state_tangents,
)
from kinematics.core.state import SuspensionState

if TYPE_CHECKING:
    from kinematics.core.suspensions.corner.base import CornerSuspension

# Keep angular-rate and fit-residual thresholds consistent with screw_axis.py.
_ANGULAR_RATE_RELATIVE_TOLERANCE = 1e-8
_FIT_RELATIVE_TOLERANCE = 1e-5
_FIT_ABSOLUTE_TOLERANCE = 1e-10


class InstantCenterStatus(StrEnum):
    """Validity outcome of velocity-derived instant-center evaluation."""

    VALID = "valid"
    RANK_DEFICIENT = "rank_deficient"
    INCONSISTENT_TANGENT = "inconsistent_tangent"
    NON_FINITE = "non_finite"
    FIT_UNAVAILABLE = "fit_unavailable"
    TANGENT_UNAVAILABLE = "tangent_unavailable"


@dataclass(frozen=True)
class VelocityInstantCenters:
    """Velocity-derived front-view and side-view instant centers for one state.

    ``front_view_ic`` lies in the chassis YZ plane at ``X = WC_x`` and
    ``side_view_ic`` lies in the chassis XZ plane at ``Y = WC_y``. Either entry
    may be ``None`` even when ``status`` is :attr:`InstantCenterStatus.VALID`,
    indicating that the corresponding angular-rate component is near zero
    (instant center at infinity, such as parallel links).
    """

    front_view_ic: Point3 | None
    side_view_ic: Point3 | None
    wheel_center_rate: Vector3 | None
    angular_rate: Vector3 | None
    twist: RigidBodyTwist | None
    status: InstantCenterStatus
    message: str | None = None

    @property
    def valid(self) -> bool:
        """Whether a finite, full-rank pure-bump twist was recovered."""
        return self.status is InstantCenterStatus.VALID


def compute_velocity_instant_centers_from_twist(
    wheel_center: Point3,
    twist: RigidBodyTwist,
    *,
    angular_tolerance: float | None = None,
    fit_tolerance: float | None = None,
) -> tuple[Point3 | None, Point3 | None]:
    """Compute ``(front_view_ic, side_view_ic)`` from a fitted upright twist.

    Returns ``(None, None)`` when ``twist`` is invalid, non-finite, or exceeds
    the scale-aware rigid-body fit tolerance. Individual entries are ``None``
    when the corresponding angular-rate component (``wx`` for FVIC, ``wy`` for
    SVIC) is within the scale-aware near-pure-translation threshold.
    """
    result = _instant_centers_from_twist(
        wheel_center,
        twist,
        angular_tolerance=angular_tolerance,
        fit_tolerance=fit_tolerance,
    )
    return result.front_view_ic, result.side_view_ic


def compute_velocity_instant_centers(
    corner: CornerSuspension,
    state: SuspensionState,
    *,
    constraints: list[Constraint] | None = None,
    derived_manager: DerivedPointsManager | None = None,
    bump_tangent: TangentField | None = None,
) -> VelocityInstantCenters:
    """Compute velocity-derived FVIC and SVIC at one solved corner state.

    When ``bump_tangent`` is omitted, an isolated pure-bump tangent is solved
    analytically at ``state`` with unit ``WHEEL_CENTER`` Z rate and, for
    steered corners, zero steering-rack rate. Optional prebuilt ``constraints``
    and ``derived_manager`` let callers reuse immutable corner topology work
    across states.
    """
    wheel_center = state.positions.get(PointID.WHEEL_CENTER)
    if wheel_center is None:
        return VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.TANGENT_UNAVAILABLE,
            message="State does not contain WHEEL_CENTER.",
        )

    uprights = tuple(
        element
        for element in corner.assembly().elements
        if isinstance(element, UprightElement)
    )
    if len(uprights) != 1:
        return VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.FIT_UNAVAILABLE,
            message=(
                f"Expected exactly one upright element on corner '{corner.name}', "
                f"found {len(uprights)}."
            ),
        )
    upright_point_keys = uprights[0].point_keys

    if bump_tangent is None:
        active_tangent, failure = _compute_pure_bump_tangent(
            corner,
            state,
            constraints=constraints,
            derived_manager=derived_manager,
        )
        if failure is not None:
            return failure
        assert active_tangent is not None
    else:
        active_tangent = bump_tangent

    twist = fit_rigid_body_twist(state.positions, active_tangent, upright_point_keys)
    return _instant_centers_from_twist(wheel_center, twist)


def _compute_pure_bump_tangent(
    corner: CornerSuspension,
    state: SuspensionState,
    *,
    constraints: list[Constraint] | None,
    derived_manager: DerivedPointsManager | None,
) -> tuple[TangentField | None, VelocityInstantCenters | None]:
    """Solve the isolated unit wheel-center Z tangent with rack held."""
    try:
        wheel_center_z = PointCoordinate(
            point=PointID.WHEEL_CENTER,
            direction=CoordinateAxis(Axis.Z),
            scope=Scope.CORNER,
            side=corner.side,
        ).current_value_target(state.positions)
        targets: list[CoordinateTarget] = [wheel_center_z]
        steering_actuator = corner.steering_actuator_coordinate()
        if steering_actuator is not None:
            targets.append(steering_actuator.current_value_target(state.positions))
    except Exception as error:
        return None, VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.TANGENT_UNAVAILABLE,
            message=(
                "Could not materialize pure-bump target basis: "
                f"{type(error).__name__}: {error}."
            ),
        )

    active_constraints = corner.constraints() if constraints is None else constraints
    active_derived_manager = (
        DerivedPointsManager(corner.derived_spec())
        if derived_manager is None
        else derived_manager
    )

    # Axle corner_state() can carry side-qualified axle mechanism free points
    # (such as U-bar or T-bar droplink ends) that are not constrained by the
    # standalone corner. Restrict the local tangent solve to the corner's own
    # free points so its Jacobian reflects only the corner mechanism.
    corner_free_points: set[PointKey] = set(corner.free_points())
    if state.free_points != corner_free_points:
        solve_state = SuspensionState(
            positions={key: pos.copy() for key, pos in state.positions.items()},
            free_points=corner_free_points & set(state.positions),
        )
    else:
        solve_state = state

    try:
        tangents, solve_info = compute_state_tangents(
            solve_state,
            active_constraints,
            active_derived_manager,
            targets,
            post_derived_update=corner.apply_ground_closure,
        )
    except Exception as error:
        return None, VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.TANGENT_UNAVAILABLE,
            message=(
                f"Pure-bump tangent solve failed: {type(error).__name__}: {error}."
            ),
        )

    if len(tangents) != len(targets):
        return None, VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.TANGENT_UNAVAILABLE,
            message=(
                f"Pure-bump tangent solve returned {len(tangents)} tangent fields "
                f"for {len(targets)} targets."
            ),
        )

    bump_field = tangents[0]
    try:
        response_info = solve_info.response_for_target(bump_field.target_index)
    except KeyError as error:
        return None, VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.TANGENT_UNAVAILABLE,
            message=f"Pure-bump tangent diagnostics are unavailable: {error}",
        )

    if not solve_info.full_column_rank:
        return None, VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.RANK_DEFICIENT,
            message=(
                "Pure-bump tangent system is underconstrained: rank "
                f"{solve_info.rank}/{solve_info.n_variables}, nullity "
                f"{solve_info.nullity}, mechanism mobility {solve_info.mobility}, "
                f"target rank {solve_info.target_rank}/{solve_info.mobility}."
            ),
        )
    if not response_info.finite:
        return None, VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.NON_FINITE,
            message="Pure-bump tangent solve produced non-finite values.",
        )
    if not response_info.rate_consistent:
        return None, VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=None,
            status=InstantCenterStatus.INCONSISTENT_TANGENT,
            message=(
                "Pure-bump tangent is rate-inconsistent: maximum constraint "
                f"residual {response_info.max_constraint_rate_residual:.6g}, "
                f"selected target residual "
                f"{response_info.selected_target_rate_residual:.6g}, maximum "
                f"other target residual "
                f"{response_info.max_other_target_rate_residual:.6g}, tolerance "
                f"{response_info.consistency_tolerance:.6g}."
            ),
        )

    return bump_field, None


def _instant_centers_from_twist(
    wheel_center: Point3,
    twist: RigidBodyTwist,
    *,
    angular_tolerance: float | None = None,
    fit_tolerance: float | None = None,
) -> VelocityInstantCenters:
    """Project a rigid-body twist into chassis front-view and side-view ICs."""
    absolute_fit_tolerance = (
        _FIT_ABSOLUTE_TOLERANCE if fit_tolerance is None else fit_tolerance
    )
    if absolute_fit_tolerance < 0.0:
        raise ValueError("fit_tolerance must be non-negative")

    absolute_angular_tolerance = 0.0 if angular_tolerance is None else angular_tolerance
    if absolute_angular_tolerance < 0.0:
        raise ValueError("angular_tolerance must be non-negative")

    if not twist.valid:
        status = (
            InstantCenterStatus.NON_FINITE
            if twist.status is ScrewAxisStatus.NON_FINITE
            else InstantCenterStatus.FIT_UNAVAILABLE
        )
        return VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=twist,
            status=status,
            message=twist.message,
        )

    if (
        twist.reference_point is None
        or twist.reference_point_rate is None
        or twist.rotation_rate_vector is None
    ):
        return VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=twist,
            status=InstantCenterStatus.NON_FINITE,
            message="Twist vectors are unavailable.",
        )

    wc = np.asarray(wheel_center.data, dtype=np.float64)
    p_ref = np.asarray(twist.reference_point.data, dtype=np.float64)
    v_ref = np.asarray(twist.reference_point_rate.data, dtype=np.float64)
    omega = np.asarray(twist.rotation_rate_vector.data, dtype=np.float64)
    if not (
        np.isfinite(wc).all()
        and np.isfinite(p_ref).all()
        and np.isfinite(v_ref).all()
        and np.isfinite(omega).all()
        and np.isfinite(twist.fit_max)
        and np.isfinite(twist.rate_scale)
        and np.isfinite(twist.geometry_scale)
    ):
        return VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=twist,
            status=InstantCenterStatus.NON_FINITE,
            message="Wheel center or rigid-body twist contains non-finite values.",
        )

    effective_fit_tolerance = max(
        absolute_fit_tolerance,
        _FIT_RELATIVE_TOLERANCE * max(twist.rate_scale, 0.0),
    )
    if twist.fit_max > effective_fit_tolerance:
        return VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=None,
            twist=twist,
            status=InstantCenterStatus.FIT_UNAVAILABLE,
            message=(
                "Rigid-body fit maximum residual "
                f"{twist.fit_max:.6g} exceeds scale-aware tolerance "
                f"{effective_fit_tolerance:.6g}."
            ),
        )

    v_wc = v_ref + np.cross(omega, wc - p_ref)
    if not np.isfinite(v_wc).all():
        return VelocityInstantCenters(
            front_view_ic=None,
            side_view_ic=None,
            wheel_center_rate=None,
            angular_rate=Vector3(omega),
            twist=twist,
            status=InstantCenterStatus.NON_FINITE,
            message="Wheel-center rate evaluation produced non-finite values.",
        )

    # Use the same scale-aware near-pure-translation criterion as screw_axis.py
    # so near-parallel links return None instead of exploding to huge distances.
    effective_geometry_scale = (
        twist.geometry_scale if twist.geometry_scale > 0.0 else 1.0
    )
    effective_rate_scale = max(twist.rate_scale, float(np.linalg.norm(v_wc)), 0.0)
    scale_rate = effective_rate_scale / max(effective_geometry_scale, 1e-15)
    effective_angular_tolerance = max(
        absolute_angular_tolerance,
        _ANGULAR_RATE_RELATIVE_TOLERANCE * scale_rate,
    )

    wc_x, wc_y, wc_z = float(wc[0]), float(wc[1]), float(wc[2])
    vx, vy, vz = float(v_wc[0]), float(v_wc[1]), float(v_wc[2])
    wx, wy = float(omega[0]), float(omega[1])

    front_view_ic: Point3 | None = None
    if abs(wx) > effective_angular_tolerance:
        fvic_coords = np.array(
            [wc_x, wc_y - vz / wx, wc_z + vy / wx],
            dtype=np.float64,
        )
        if not np.isfinite(fvic_coords).all():
            return VelocityInstantCenters(
                front_view_ic=None,
                side_view_ic=None,
                wheel_center_rate=Vector3(v_wc),
                angular_rate=Vector3(omega),
                twist=twist,
                status=InstantCenterStatus.NON_FINITE,
                message="Front-view instant center produced non-finite values.",
            )
        front_view_ic = Point3(fvic_coords)

    side_view_ic: Point3 | None = None
    if abs(wy) > effective_angular_tolerance:
        svic_coords = np.array(
            [wc_x + vz / wy, wc_y, wc_z - vx / wy],
            dtype=np.float64,
        )
        if not np.isfinite(svic_coords).all():
            return VelocityInstantCenters(
                front_view_ic=front_view_ic,
                side_view_ic=None,
                wheel_center_rate=Vector3(v_wc),
                angular_rate=Vector3(omega),
                twist=twist,
                status=InstantCenterStatus.NON_FINITE,
                message="Side-view instant center produced non-finite values.",
            )
        side_view_ic = Point3(svic_coords)

    return VelocityInstantCenters(
        front_view_ic=front_view_ic,
        side_view_ic=side_view_ic,
        wheel_center_rate=Vector3(v_wc),
        angular_rate=Vector3(omega),
        twist=twist,
        status=InstantCenterStatus.VALID,
    )
