"""Inverse static setup-shim solver for corner and axle suspensions.

Solves coupled setup shim stack thicknesses (outboard camber shim, pushrod
shim, and toe/track-rod shim) so that a suspension's static setup pose achieves
requested vehicle-relative camber, toe, and vertical wheel-center travel
simultaneously while holding installed damper length and steering rack position
at their static reference values.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

import numpy as np
from scipy.optimize import least_squares

from kinematics.core.coordinates import (
    CoordinateAxis,
    CoordinateTarget,
    ElementLengthCoordinate,
    PointCoordinate,
    ScalarCoordinate,
)
from kinematics.core.enums import (
    Axis,
    ElementLengthCoordinateID,
    PointID,
    Scope,
    ShimType,
    TargetValueMode,
)
from kinematics.core.metrics import kernels
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.constants import EPS_GEOMETRIC
from kinematics.core.primitives.geometry import Direction3, Point3
from kinematics.core.primitives.point_ref import PointKey, PointRef, Side
from kinematics.core.schema.config import (
    CornerConfig,
    LengthShimConfig,
    SuspensionConfig,
)
from kinematics.core.solver import (
    ResidualComputer,
    SolverConfig,
    convert_targets_to_absolute,
    describe_worst_residual,
    solve_least_squares_problem,
)
from kinematics.core.state import SuspensionState
from kinematics.core.suspensions.axle import AxleSuspension
from kinematics.core.suspensions.base import Suspension
from kinematics.core.suspensions.corner import (
    CornerSuspension,
    DoubleWishboneSuspension,
    MacPhersonSuspension,
    MultiLinkSuspension,
    TrailingArmSuspension,
)
from kinematics.core.suspensions.corner.mechanisms import (
    Actuation,
    ActuationPushrodRocker,
)

__all__ = [
    "AxleShimSolution",
    "CornerSetupTarget",
    "CornerShimResult",
    "InverseShimConfig",
    "QuantizedAxleShimSolution",
    "QuantizedShimSolution",
    "ShimBounds",
    "ShimSolution",
    "apply_axle_setup",
    "apply_corner_setup",
    "solve_axle_shim_setup",
    "solve_corner_shim_setup",
]

# Tight inner kinematic tolerances keep outer finite-difference Jacobians clean.
_INNER_SOLVER_CONFIG = SolverConfig(
    ftol=1e-12,
    xtol=1e-12,
    gtol=1e-12,
    residual_tolerance=1e-5,
)

# Step sizes well above EPS_GEOMETRIC (1e-6 mm) so camber-shim solves never
# fall inside the zero-delta short-circuit around design_thickness.
_OUTER_DIFF_STEP_MM = 1e-4
_SENSITIVITY_STEP_MM = 1e-3
_OUTER_TOLERANCE = 1e-12
_DEFAULT_METRIC_SCALE = 1e-4

_METRIC_CAMBER = "camber_deg"
_METRIC_TOE = "toe_deg"
_METRIC_WHEEL_TRAVEL = "wheel_travel_mm"
_ALL_METRICS = (_METRIC_CAMBER, _METRIC_TOE, _METRIC_WHEEL_TRAVEL)


class _ShimAxis(StrEnum):
    """Adjustable setup shim slots paired with static alignment targets."""

    CAMBER = "camber_shim"
    PUSHROD = "pushrod_shim"
    TOE = "toe_shim"


@dataclass(frozen=True)
class CornerSetupTarget:
    """Desired static setup metrics for one suspension corner.

    At least one target metric must be provided. Each requested target adjusts
    its paired setup shim while solving all requested targets simultaneously:

    - ``camber_deg`` adjusts ``camber_shim.setup_thickness``.
    - ``wheel_travel_mm`` adjusts ``pushrod_shim.setup_thickness``.
    - ``toe_deg`` adjusts ``toe_shim.setup_thickness``.

    Attributes:
        camber_deg: Desired static vehicle-relative camber angle in degrees.
            Negative tilts the top of the wheel inward.
        toe_deg: Desired static toe angle in degrees. Positive is toe-in.
        wheel_travel_mm: Desired static vertical wheel-center offset from the
            unshimmed design geometry in millimeters (positive bump, negative
            droop), while holding installed damper length and rack position.
    """

    camber_deg: float | None = None
    toe_deg: float | None = None
    wheel_travel_mm: float | None = None

    def __post_init__(self) -> None:
        """Validate that at least one finite target metric is requested."""
        entries = (
            ("camber_deg", self.camber_deg),
            ("toe_deg", self.toe_deg),
            ("wheel_travel_mm", self.wheel_travel_mm),
        )
        if all(value is None for _, value in entries):
            raise ValueError(
                "At least one setup target (camber_deg, toe_deg, or "
                "wheel_travel_mm) must be specified."
            )
        for name, value in entries:
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}.")


@dataclass(frozen=True)
class ShimBounds:
    """Allowable setup shim stack thickness interval in millimeters.

    Attributes:
        min_thickness: Lower thickness bound in millimeters (``-inf`` for
            unbounded below).
        max_thickness: Upper thickness bound in millimeters (``+inf`` for
            unbounded above).
    """

    min_thickness: float = -np.inf
    max_thickness: float = np.inf

    def __post_init__(self) -> None:
        """Require ordered, non-NaN bounds with a non-empty open interior."""
        if math.isnan(self.min_thickness) or math.isnan(self.max_thickness):
            raise ValueError("Shim bounds must not be NaN.")
        if self.min_thickness == np.inf:
            raise ValueError("min_thickness must not be +inf.")
        if self.max_thickness == -np.inf:
            raise ValueError("max_thickness must not be -inf.")
        if self.min_thickness >= self.max_thickness:
            raise ValueError(
                "min_thickness must be strictly less than max_thickness, "
                f"got [{self.min_thickness}, {self.max_thickness}]."
            )

    @property
    def is_bounded(self) -> bool:
        """Return whether either bound is finite."""
        return math.isfinite(self.min_thickness) or math.isfinite(self.max_thickness)

    def clamp(self, value: float) -> float:
        """Clamp a thickness into this bound interval."""
        return float(min(max(value, self.min_thickness), self.max_thickness))


@dataclass(frozen=True)
class InverseShimConfig:
    """Solver tolerances, optional shim bounds, and discretization settings.

    Attributes:
        metric_tolerance_deg: Acceptance tolerance for camber and toe residuals
            in degrees.
        metric_tolerance_mm: Acceptance tolerance for vertical wheel-travel
            residuals in millimeters.
        max_nfev: Maximum outer objective evaluations passed to SciPy.
        camber_bounds: Optional thickness bounds for ``camber_shim``.
        pushrod_bounds: Optional thickness bounds for ``pushrod_shim``.
        toe_bounds: Optional thickness bounds for ``toe_shim``.
        shim_increment_mm: Optional discrete shim step in millimeters. When
            set, solved thicknesses are rounded to the nearest increment inside
            bounds and re-evaluated with the forward static solver.
    """

    metric_tolerance_deg: float = 1e-4
    metric_tolerance_mm: float = 1e-4
    max_nfev: int = 100
    camber_bounds: ShimBounds = field(default_factory=ShimBounds)
    pushrod_bounds: ShimBounds = field(default_factory=ShimBounds)
    toe_bounds: ShimBounds = field(default_factory=ShimBounds)
    shim_increment_mm: float | None = None

    def __post_init__(self) -> None:
        """Validate positive tolerances, iteration budget, and increment."""
        if (
            not math.isfinite(self.metric_tolerance_deg)
            or self.metric_tolerance_deg <= 0.0
        ):
            raise ValueError(
                "metric_tolerance_deg must be finite and positive, "
                f"got {self.metric_tolerance_deg}."
            )
        if (
            not math.isfinite(self.metric_tolerance_mm)
            or self.metric_tolerance_mm <= 0.0
        ):
            raise ValueError(
                "metric_tolerance_mm must be finite and positive, "
                f"got {self.metric_tolerance_mm}."
            )
        if self.max_nfev < 1:
            raise ValueError(f"max_nfev must be at least 1, got {self.max_nfev}.")
        if self.shim_increment_mm is not None and (
            not math.isfinite(self.shim_increment_mm) or self.shim_increment_mm <= 0.0
        ):
            raise ValueError(
                "shim_increment_mm must be finite and positive, "
                f"got {self.shim_increment_mm}."
            )

    def bounds_for(self, axis: _ShimAxis) -> ShimBounds:
        """Return the configured thickness bounds for one shim slot."""
        if axis is _ShimAxis.CAMBER:
            return self.camber_bounds
        if axis is _ShimAxis.PUSHROD:
            return self.pushrod_bounds
        return self.toe_bounds


@dataclass(frozen=True)
class QuantizedShimSolution:
    """Nearest discrete shim stack and its forward-evaluated corner metrics."""

    increment_mm: float
    corner_config: CornerConfig
    camber_shim_thickness_mm: float | None
    pushrod_shim_thickness_mm: float | None
    toe_shim_thickness_mm: float | None
    achieved_camber_deg: float
    achieved_toe_deg: float
    achieved_wheel_travel_mm: float
    residuals: dict[str, float]
    state: SuspensionState


@dataclass(frozen=True)
class ShimSolution:
    """Solved continuous setup shim stack and static corner state."""

    corner_config: CornerConfig
    camber_shim_thickness_mm: float | None
    pushrod_shim_thickness_mm: float | None
    toe_shim_thickness_mm: float | None
    achieved_camber_deg: float
    achieved_toe_deg: float
    achieved_wheel_travel_mm: float
    residuals: dict[str, float]
    sensitivity_matrix: dict[str, dict[str, float]]
    state: SuspensionState
    converged: bool
    nfev: int
    max_residual: float
    quantized: QuantizedShimSolution | None = None


@dataclass(frozen=True)
class CornerShimResult:
    """Per-corner solved shim stack and static metrics inside an axle solve."""

    corner_config: CornerConfig
    camber_shim_thickness_mm: float | None
    pushrod_shim_thickness_mm: float | None
    toe_shim_thickness_mm: float | None
    achieved_camber_deg: float
    achieved_toe_deg: float
    achieved_wheel_travel_mm: float
    residuals: dict[str, float]


@dataclass(frozen=True)
class QuantizedAxleShimSolution:
    """Nearest discrete axle shim stacks and their forward-evaluated state."""

    increment_mm: float
    left: CornerShimResult
    right: CornerShimResult
    state: SuspensionState


@dataclass(frozen=True)
class AxleShimSolution:
    """Solved coupled setup shim stacks and static state for a full axle."""

    left: CornerShimResult
    right: CornerShimResult
    sensitivity_matrix: dict[str, dict[str, float]]
    state: SuspensionState
    converged: bool
    nfev: int
    max_residual: float
    quantized: QuantizedAxleShimSolution | None = None


@dataclass(frozen=True)
class _ActiveVariable:
    """One paired (shim, target metric) optimization variable."""

    side: Side | None
    axis: _ShimAxis
    metric_name: str
    target_value: float
    tolerance: float
    bounds: ShimBounds
    initial_thickness: float
    design_thickness: float

    @property
    def shim_key(self) -> str:
        """Return the sensitivity-matrix column label for this variable."""
        if self.side is None:
            return self.axis.value
        return f"{self.side.name.lower()}.{self.axis.value}"


@dataclass(frozen=True)
class _CornerStaticMetrics:
    """Evaluated static alignment and wheel-travel metrics for one corner."""

    camber_deg: float
    toe_deg: float
    wheel_travel_mm: float

    def value_for(self, metric_name: str) -> float:
        """Return one scalar metric by canonical key."""
        if metric_name == _METRIC_CAMBER:
            return self.camber_deg
        if metric_name == _METRIC_TOE:
            return self.toe_deg
        if metric_name == _METRIC_WHEEL_TRAVEL:
            return self.wheel_travel_mm
        raise KeyError(f"Unknown setup metric '{metric_name}'.")


def _mirror_point(point: Point3) -> Point3:
    """Reflect a point through the vehicle XZ symmetry plane."""
    x, y, z = point.data
    return Point3([float(x), -float(y), float(z)])


def _mirror_corner_config(config: CornerConfig) -> CornerConfig:
    """Mirror side-dependent camber-shim face geometry for the right corner."""
    if config.camber_shim is None:
        return config
    shim = config.camber_shim
    normal = shim.shim_face_normal.data
    mirrored_shim = shim.model_copy(
        update={
            "shim_face_point_a": _mirror_point(shim.shim_face_point_a),
            "shim_face_point_b": _mirror_point(shim.shim_face_point_b),
            "shim_face_normal": Direction3(
                [float(normal[0]), -float(normal[1]), float(normal[2])]
            ),
        }
    )
    return config.model_copy(update={"camber_shim": mirrored_shim})


def _validate_corner_shim_support(
    config: SuspensionConfig,
    cls: type[CornerSuspension],
) -> None:
    """Reject configured shims unsupported by the corner architecture."""
    configured_shims = (
        (ShimType.OUTBOARD_CAMBER, config.camber_shim),
        (ShimType.PUSHROD, config.pushrod_shim),
        (ShimType.TOE, config.toe_shim),
    )
    for shim_type, shim_config in configured_shims:
        if shim_config is not None and shim_type not in cls.SUPPORTED_SHIMS:
            shim_name = shim_type.value.replace("_", "-")
            raise ValueError(
                f"Suspension type '{cls.TYPE_KEY}' does not support {shim_name} shims."
            )


def _update_actuation_pushrod_shim(
    actuation: Actuation,
    pushrod_shim: LengthShimConfig | None,
) -> Actuation:
    """Return actuation updated with the requested pushrod length adjustment."""
    if pushrod_shim is None:
        if (
            isinstance(actuation, ActuationPushrodRocker)
            and actuation.pushrod_length_adjustment != 0.0
        ):
            return replace(actuation, pushrod_length_adjustment=0.0)
        return actuation
    if isinstance(actuation, ActuationPushrodRocker):
        return replace(
            actuation,
            pushrod_length_adjustment=pushrod_shim.length_adjustment,
        )
    raise ValueError(
        "A pushrod shim requires pushrod-rocker actuation; "
        "direct actuation has no pushrod or pullrod."
    )


def apply_corner_setup(
    suspension: CornerSuspension,
    corner_config: CornerConfig,
) -> CornerSuspension:
    """Return a cloned corner suspension with the given setup shims applied.

    The input suspension is never mutated. Shim architecture support and
    pushrod-rocker actuation requirements are validated before construction.

    Args:
        suspension: Existing built corner suspension.
        corner_config: Side-local shim configuration to install.

    Returns:
        A new corner suspension instance with updated shim configuration.

    Raises:
        TypeError: If ``suspension`` is not a supported corner architecture.
        ValueError: If the corner lacks configuration or does not support a
            configured shim.
    """
    if not isinstance(suspension, CornerSuspension):
        raise TypeError(
            "apply_corner_setup expects a CornerSuspension; "
            f"got {type(suspension).__name__}."
        )
    if suspension.config is None:
        raise ValueError(
            "Corner suspension requires configuration to apply setup shims."
        )

    new_config = suspension.config.model_copy(
        update={
            "camber_shim": corner_config.camber_shim,
            "pushrod_shim": corner_config.pushrod_shim,
            "toe_shim": corner_config.toe_shim,
        }
    )
    _validate_corner_shim_support(new_config, type(suspension))

    hardpoints = suspension.get_hardpoints_copy()
    if isinstance(suspension, DoubleWishboneSuspension):
        actuation = _update_actuation_pushrod_shim(
            suspension.actuation,
            corner_config.pushrod_shim,
        )
        return DoubleWishboneSuspension(
            name=suspension.name,
            version=suspension.version,
            units=suspension.units,
            side=suspension.side,
            hardpoints=hardpoints,
            config=new_config,
            actuation=actuation,
            spring=suspension.spring,
            damper=suspension.damper,
        )
    if isinstance(suspension, MultiLinkSuspension):
        actuation = _update_actuation_pushrod_shim(
            suspension.actuation,
            corner_config.pushrod_shim,
        )
        return MultiLinkSuspension(
            name=suspension.name,
            version=suspension.version,
            units=suspension.units,
            side=suspension.side,
            hardpoints=hardpoints,
            config=new_config,
            actuation=actuation,
            spring=suspension.spring,
            damper=suspension.damper,
        )
    if isinstance(suspension, MacPhersonSuspension):
        return MacPhersonSuspension(
            name=suspension.name,
            version=suspension.version,
            units=suspension.units,
            side=suspension.side,
            hardpoints=hardpoints,
            config=new_config,
        )
    if isinstance(suspension, TrailingArmSuspension):
        return TrailingArmSuspension(
            name=suspension.name,
            version=suspension.version,
            units=suspension.units,
            side=suspension.side,
            hardpoints=hardpoints,
            config=new_config,
            spring_type=suspension.spring_type,
        )
    raise TypeError(
        f"Unsupported corner suspension architecture: {type(suspension).__name__}."
    )


def apply_axle_setup(
    axle: AxleSuspension,
    left_config: CornerConfig,
    right_config: CornerConfig | None = None,
) -> AxleSuspension:
    """Return a cloned axle suspension with left and right setup shims applied.

    When ``right_config`` is omitted, ``left_config`` is mirrored across the
    vehicle XZ plane for the right corner (negating camber-shim face Y
    coordinates and normal Y while keeping length shims identical).

    Args:
        axle: Existing built axle suspension.
        left_config: Setup configuration for the left corner.
        right_config: Optional explicit setup configuration for the right
            corner.

    Returns:
        A new axle suspension instance with updated corner setups.
    """
    if not isinstance(axle, AxleSuspension):
        raise TypeError(
            f"apply_axle_setup expects an AxleSuspension; got {type(axle).__name__}."
        )
    resolved_right = (
        _mirror_corner_config(left_config) if right_config is None else right_config
    )
    left_corner = apply_corner_setup(axle.corners[Side.LEFT], left_config)
    right_corner = apply_corner_setup(axle.corners[Side.RIGHT], resolved_right)
    return AxleSuspension(
        type_key=axle.type_key,
        name=axle.name,
        version=axle.version,
        units=axle.units,
        side=axle.side,
        hardpoints={},
        config=left_corner.config,
        corners={Side.LEFT: left_corner, Side.RIGHT: right_corner},
        anti_roll=axle.anti_roll,
        heave_link=axle.heave_link,
    )


def _extract_corner_config(corner: CornerSuspension) -> CornerConfig:
    """Extract the current side-local shim configuration from a corner."""
    if corner.config is None:
        return CornerConfig()
    return CornerConfig(
        camber_shim=corner.config.camber_shim,
        pushrod_shim=corner.config.pushrod_shim,
        toe_shim=corner.config.toe_shim,
    )


def _design_wheel_center_z(corner: CornerSuspension) -> float:
    """Return the unshimmed design wheel-center chassis Z coordinate."""
    config = corner.config
    if (
        config is not None
        and config.camber_shim is not None
        and abs(
            config.camber_shim.setup_thickness - config.camber_shim.design_thickness
        )
        >= EPS_GEOMETRIC
    ):
        design_camber = config.camber_shim.model_copy(
            update={"setup_thickness": config.camber_shim.design_thickness}
        )
        design_corner = apply_corner_setup(
            corner,
            CornerConfig(camber_shim=design_camber),
        )
        return float(
            design_corner.initial_state().positions[PointID.WHEEL_CENTER][Axis.Z]
        )
    return float(corner.initial_state().positions[PointID.WHEEL_CENTER][Axis.Z])


def _validate_corner_target_and_build_vars(
    corner: CornerSuspension,
    target: CornerSetupTarget,
    config: InverseShimConfig,
    *,
    side: Side | None = None,
) -> list[_ActiveVariable]:
    """Validate requested corner targets and return paired optimization variables."""
    prefix = f"{side.name.title()} corner: " if side is not None else ""
    if corner.config is None:
        raise ValueError(
            f"{prefix}Corner suspension requires configuration to solve setup shims."
        )

    supported = type(corner).SUPPORTED_SHIMS
    variables: list[_ActiveVariable] = []

    if target.camber_deg is not None:
        if ShimType.OUTBOARD_CAMBER not in supported:
            raise ValueError(
                f"{prefix}Suspension type '{corner.reported_type_key().value}' "
                "does not support outboard camber shims."
            )
        if corner.config.camber_shim is None:
            raise ValueError(
                f"{prefix}Solving for camber_deg requires an existing camber_shim "
                "configuration defining the split-upright shim face geometry."
            )
        bounds = config.bounds_for(_ShimAxis.CAMBER)
        shim = corner.config.camber_shim
        variables.append(
            _ActiveVariable(
                side=side,
                axis=_ShimAxis.CAMBER,
                metric_name=_METRIC_CAMBER,
                target_value=target.camber_deg,
                tolerance=config.metric_tolerance_deg,
                bounds=bounds,
                initial_thickness=bounds.clamp(shim.setup_thickness),
                design_thickness=shim.design_thickness,
            )
        )

    if target.wheel_travel_mm is not None:
        if ShimType.PUSHROD not in supported:
            raise ValueError(
                f"{prefix}Suspension type '{corner.reported_type_key().value}' "
                "does not support pushrod shims."
            )
        actuation = getattr(corner, "actuation", None)
        if not isinstance(actuation, ActuationPushrodRocker):
            raise ValueError(
                f"{prefix}Solving for wheel_travel_mm with a pushrod shim requires "
                "pushrod-rocker actuation."
            )
        if corner.damper_points() is None:
            raise ValueError(
                f"{prefix}Solving for wheel_travel_mm with a pushrod shim requires "
                "an installed linear damper or coilover so static damper length "
                "locks rocker travel; configure a coilover spring or linear damper."
            )
        bounds = config.bounds_for(_ShimAxis.PUSHROD)
        existing_pushrod = corner.config.pushrod_shim
        design_thickness = (
            existing_pushrod.design_thickness if existing_pushrod is not None else 0.0
        )
        initial_thickness = (
            existing_pushrod.setup_thickness if existing_pushrod is not None else 0.0
        )
        variables.append(
            _ActiveVariable(
                side=side,
                axis=_ShimAxis.PUSHROD,
                metric_name=_METRIC_WHEEL_TRAVEL,
                target_value=target.wheel_travel_mm,
                tolerance=config.metric_tolerance_mm,
                bounds=bounds,
                initial_thickness=bounds.clamp(initial_thickness),
                design_thickness=design_thickness,
            )
        )

    if target.toe_deg is not None:
        if ShimType.TOE not in supported:
            raise ValueError(
                f"{prefix}Suspension type '{corner.reported_type_key().value}' "
                "does not support toe shims."
            )
        bounds = config.bounds_for(_ShimAxis.TOE)
        existing_toe = corner.config.toe_shim
        design_thickness = (
            existing_toe.design_thickness if existing_toe is not None else 0.0
        )
        initial_thickness = (
            existing_toe.setup_thickness if existing_toe is not None else 0.0
        )
        variables.append(
            _ActiveVariable(
                side=side,
                axis=_ShimAxis.TOE,
                metric_name=_METRIC_TOE,
                target_value=target.toe_deg,
                tolerance=config.metric_tolerance_deg,
                bounds=bounds,
                initial_thickness=bounds.clamp(initial_thickness),
                design_thickness=design_thickness,
            )
        )

    return variables


def _build_corner_config_from_values(
    base_config: CornerConfig,
    variables: Sequence[_ActiveVariable],
    values: np.ndarray | Sequence[float],
) -> CornerConfig:
    """Apply candidate variable values onto a base corner configuration."""
    camber_shim = base_config.camber_shim
    pushrod_shim = base_config.pushrod_shim
    toe_shim = base_config.toe_shim

    for variable, raw_value in zip(variables, values, strict=True):
        thickness = 0.0 if raw_value == 0.0 else float(raw_value)
        if variable.axis is _ShimAxis.CAMBER:
            assert camber_shim is not None
            camber_shim = camber_shim.model_copy(update={"setup_thickness": thickness})
        elif variable.axis is _ShimAxis.PUSHROD:
            pushrod_shim = LengthShimConfig(
                design_thickness=variable.design_thickness,
                setup_thickness=thickness,
            )
        else:
            toe_shim = LengthShimConfig(
                design_thickness=variable.design_thickness,
                setup_thickness=thickness,
            )

    return CornerConfig(
        camber_shim=camber_shim,
        pushrod_shim=pushrod_shim,
        toe_shim=toe_shim,
    )


def _has_active_length_setup(suspension: Suspension) -> bool:
    """Return whether any corner carries a non-zero pushrod or toe shim delta."""
    corners: Sequence[Suspension] = (
        tuple(suspension.corners.values())
        if isinstance(suspension, AxleSuspension)
        else (suspension,)
    )
    return any(
        shim is not None and shim.length_adjustment != 0.0
        for corner in corners
        if corner.config is not None
        for shim in (corner.config.pushrod_shim, corner.config.toe_shim)
    )


def _static_setup_targets(suspension: Suspension) -> list[CoordinateTarget]:
    """Build static setup boundary targets matching analysis._static_setup_sweep."""
    coordinates: list[ScalarCoordinate] = list(suspension.drive_coordinates())
    damper_coords = [
        coordinate
        for coordinate in coordinates
        if isinstance(coordinate, ElementLengthCoordinate)
        and coordinate.id == ElementLengthCoordinateID.DAMPER.value
    ]

    if isinstance(suspension, AxleSuspension):
        damper_sides = {coordinate.side for coordinate in damper_coords}
        for side in (Side.LEFT, Side.RIGHT):
            if side in damper_sides:
                continue
            coordinates.append(
                PointCoordinate(
                    point=PointRef(side, PointID.WHEEL_CENTER),
                    direction=CoordinateAxis(Axis.Z),
                    scope=Scope.CORNER,
                    side=side,
                )
            )
    elif not damper_coords:
        coordinates.append(
            PointCoordinate(
                point=PointID.WHEEL_CENTER,
                direction=CoordinateAxis(Axis.Z),
                scope=Scope.CORNER,
                side=suspension.side,
            )
        )

    return [
        coordinate.target(0.0, TargetValueMode.RELATIVE) for coordinate in coordinates
    ]


def _solve_static_setup_state(
    suspension: Suspension,
    *,
    seed_state: SuspensionState | None = None,
    solver_config: SolverConfig = _INNER_SOLVER_CONFIG,
) -> SuspensionState:
    """Solve one static setup state with optional warm-starting."""
    initial_state = suspension.initial_state()
    if not _has_active_length_setup(suspension):
        return initial_state.copy()

    step_targets = convert_targets_to_absolute(
        _static_setup_targets(suspension),
        initial_state,
    )
    constraints = suspension.constraints()
    derived_manager = DerivedPointsManager(suspension.derived_spec())
    working_state = initial_state.copy()
    residual_computer = ResidualComputer(
        constraints=constraints,
        derived_manager=derived_manager,
        state_buffer=working_state,
        n_target_variables=len(step_targets),
    )

    candidate_seeds: list[np.ndarray] = []
    if (
        seed_state is not None
        and seed_state.free_points_order == working_state.free_points_order
    ):
        candidate_seeds.append(seed_state.get_free_array())
    candidate_seeds.append(initial_state.get_free_array())

    last_error = ""
    for x_0 in candidate_seeds:
        result = solve_least_squares_problem(
            residual_function=residual_computer.compute,
            x_0=x_0,
            args=(step_targets,),
            solver_config=solver_config,
            n_residuals=residual_computer.n_residuals,
            jacobian_function=residual_computer.compute_jacobian,
        )
        max_residual = float(np.max(np.abs(result.fun))) if len(result.fun) > 0 else 0.0
        if result.success and max_residual <= solver_config.residual_tolerance:
            working_state.update_from_array(result.x)
            derived_manager.update_in_place(working_state.positions)
            suspension.apply_ground_closure(working_state.positions)
            return working_state
        worst = describe_worst_residual(result.fun, constraints, step_targets)
        last_error = (
            f"max_residual={max_residual:.6g} (worst: {worst}), "
            f"message={result.message}"
        )

    raise RuntimeError(
        f"Static setup forward kinematic solve failed to converge: {last_error}."
    )


def _measure_corner_metrics(
    corner: CornerSuspension,
    state: SuspensionState,
    design_wc_z: float,
    *,
    side_prefix: Side | None = None,
) -> _CornerStaticMetrics:
    """Measure vehicle-relative camber, toe, and vertical wheel travel."""
    inboard, outboard = corner.wheel_axis_points()
    inboard_key: PointKey = (
        PointRef(side_prefix, inboard) if side_prefix is not None else inboard
    )
    outboard_key: PointKey = (
        PointRef(side_prefix, outboard) if side_prefix is not None else outboard
    )
    wc_key: PointKey = (
        PointRef(side_prefix, PointID.WHEEL_CENTER)
        if side_prefix is not None
        else PointID.WHEEL_CENTER
    )
    side_sign = corner.side.lateral_sign
    camber = kernels.camber_deg(state.positions, side_sign, inboard_key, outboard_key)
    toe = kernels.toe_deg(state.positions, side_sign, inboard_key, outboard_key)
    wheel_travel = float(state.positions[wc_key][Axis.Z]) - design_wc_z
    return _CornerStaticMetrics(
        camber_deg=float(camber),
        toe_deg=float(toe),
        wheel_travel_mm=wheel_travel,
    )


def _quantize_value(value: float, increment_mm: float, bounds: ShimBounds) -> float:
    """Round one shim thickness to the nearest discrete increment within bounds."""
    rounded = round(value / increment_mm) * increment_mm
    if rounded < bounds.min_thickness:
        candidate = math.ceil(bounds.min_thickness / increment_mm) * increment_mm
        rounded = (
            candidate if candidate <= bounds.max_thickness else bounds.min_thickness
        )
    elif rounded > bounds.max_thickness:
        candidate = math.floor(bounds.max_thickness / increment_mm) * increment_mm
        rounded = (
            candidate if candidate >= bounds.min_thickness else bounds.max_thickness
        )
    return 0.0 if rounded == 0.0 else float(rounded)


def _compute_sensitivity_matrix(
    x_star: np.ndarray,
    base_metrics: dict[str, float],
    variables: Sequence[_ActiveVariable],
    evaluate_metrics: Callable[[np.ndarray], dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Compute local d(metric) / d(shim_mm) sensitivities around ``x_star``."""
    metric_names = list(base_metrics.keys())
    matrix: dict[str, dict[str, float]] = {name: {} for name in metric_names}

    for index, variable in enumerate(variables):
        x_val = float(x_star[index])
        bounds = variable.bounds
        step = _SENSITIVITY_STEP_MM
        # Avoid landing inside the EPS_GEOMETRIC zero-delta deadband of camber shims.
        if variable.axis is _ShimAxis.CAMBER and (
            abs((x_val + step) - variable.design_thickness) < 2.0 * EPS_GEOMETRIC
            or abs((x_val - step) - variable.design_thickness) < 2.0 * EPS_GEOMETRIC
        ):
            step *= 1.5

        can_plus = (x_val + step) <= bounds.max_thickness
        can_minus = (x_val - step) >= bounds.min_thickness

        if can_plus and can_minus:
            x_plus = x_star.copy()
            x_plus[index] = x_val + step
            x_minus = x_star.copy()
            x_minus[index] = x_val - step
            m_plus = evaluate_metrics(x_plus)
            m_minus = evaluate_metrics(x_minus)
            for name in metric_names:
                matrix[name][variable.shim_key] = (m_plus[name] - m_minus[name]) / (
                    2.0 * step
                )
        elif can_plus:
            x_plus = x_star.copy()
            x_plus[index] = x_val + step
            m_plus = evaluate_metrics(x_plus)
            for name in metric_names:
                matrix[name][variable.shim_key] = (
                    m_plus[name] - base_metrics[name]
                ) / step
        elif can_minus:
            x_minus = x_star.copy()
            x_minus[index] = x_val - step
            m_minus = evaluate_metrics(x_minus)
            for name in metric_names:
                matrix[name][variable.shim_key] = (
                    base_metrics[name] - m_minus[name]
                ) / step
        else:
            span = bounds.max_thickness - bounds.min_thickness
            x_low = x_star.copy()
            x_low[index] = bounds.min_thickness
            x_high = x_star.copy()
            x_high[index] = bounds.max_thickness
            m_low = evaluate_metrics(x_low)
            m_high = evaluate_metrics(x_high)
            for name in metric_names:
                matrix[name][variable.shim_key] = (m_high[name] - m_low[name]) / span

    return matrix


def _outer_step_for_variable(
    x_val: float,
    variable: _ActiveVariable,
    base_step: float,
) -> float:
    """Choose a signed finite-difference step respecting bounds and deadbands."""
    bounds = variable.bounds
    span = bounds.max_thickness - bounds.min_thickness
    step = min(base_step, 0.5 * span) if math.isfinite(span) else base_step

    def avoids_deadband(candidate: float) -> bool:
        return (
            variable.axis is not _ShimAxis.CAMBER
            or abs(candidate - variable.design_thickness) >= 2.0 * EPS_GEOMETRIC
        )

    for sign in (1.0, -1.0):
        signed_step = sign * step
        candidate = x_val + signed_step
        if not (bounds.min_thickness <= candidate <= bounds.max_thickness):
            continue
        if avoids_deadband(candidate):
            return signed_step
        nudged = sign * min(
            1.5 * step, 0.5 * span if math.isfinite(span) else 1.5 * step
        )
        if bounds.min_thickness <= x_val + nudged <= bounds.max_thickness:
            return nudged
        return signed_step

    # Fallback when x_val sits strictly on one bound of a very narrow interval.
    if (bounds.max_thickness - x_val) >= (x_val - bounds.min_thickness):
        return bounds.max_thickness - x_val
    return bounds.min_thickness - x_val


def _run_outer_least_squares(
    variables: Sequence[_ActiveVariable],
    residual_fn: Callable[[np.ndarray], np.ndarray],
    max_nfev: int,
) -> tuple[np.ndarray, bool, int]:
    """Run SciPy LM (unbounded) or TRF (bounded) nonlinear least squares."""
    x_0 = np.array([var.initial_thickness for var in variables], dtype=np.float64)
    has_bounds = any(var.bounds.is_bounded for var in variables)
    cached_eval: list[tuple[np.ndarray, np.ndarray]] = []

    def cached_residual(x: np.ndarray) -> np.ndarray:
        res = residual_fn(x)
        cached_eval[:] = [(x.copy(), res.copy())]
        return res

    def jacobian_fn(x: np.ndarray) -> np.ndarray:
        if cached_eval and np.array_equal(x, cached_eval[0][0]):
            base_res = cached_eval[0][1]
        else:
            base_res = residual_fn(x)
        jac = np.empty((len(base_res), len(variables)), dtype=np.float64)
        for index, variable in enumerate(variables):
            step = _outer_step_for_variable(
                float(x[index]),
                variable,
                _OUTER_DIFF_STEP_MM,
            )
            x_perturbed = x.copy()
            x_perturbed[index] = float(x[index]) + step
            res_perturbed = residual_fn(x_perturbed)
            jac[:, index] = (res_perturbed - base_res) / step
        return jac

    if has_bounds:
        lb = np.array([var.bounds.min_thickness for var in variables], dtype=np.float64)
        ub = np.array([var.bounds.max_thickness for var in variables], dtype=np.float64)
        result = least_squares(
            cached_residual,
            x_0,
            method="trf",
            bounds=(lb, ub),
            jac=jacobian_fn,
            ftol=_OUTER_TOLERANCE,
            xtol=_OUTER_TOLERANCE,
            gtol=_OUTER_TOLERANCE,
            max_nfev=max_nfev,
        )
    else:
        result = least_squares(
            cached_residual,
            x_0,
            method="lm",
            jac=jacobian_fn,
            ftol=_OUTER_TOLERANCE,
            xtol=_OUTER_TOLERANCE,
            gtol=_OUTER_TOLERANCE,
            max_nfev=max_nfev,
        )

    x_star = result.x.copy()
    if has_bounds:
        snapped = x_star.copy()
        changed = False
        for index, var in enumerate(variables):
            if (
                math.isfinite(var.bounds.min_thickness)
                and abs(snapped[index] - var.bounds.min_thickness) <= 1e-9
            ):
                snapped[index] = var.bounds.min_thickness
                changed = True
            elif (
                math.isfinite(var.bounds.max_thickness)
                and abs(snapped[index] - var.bounds.max_thickness) <= 1e-9
            ):
                snapped[index] = var.bounds.max_thickness
                changed = True
        if changed:
            snapped_res = residual_fn(snapped)
            if float(np.linalg.norm(snapped_res)) <= (
                float(np.linalg.norm(result.fun)) + 1e-6
            ):
                x_star = snapped

    return x_star, bool(result.success), int(result.nfev)


def _corner_shim_thicknesses(
    corner_config: CornerConfig,
) -> tuple[float | None, float | None, float | None]:
    """Extract (camber, pushrod, toe) setup thicknesses from a CornerConfig."""
    return (
        corner_config.camber_shim.setup_thickness
        if corner_config.camber_shim is not None
        else None,
        corner_config.pushrod_shim.setup_thickness
        if corner_config.pushrod_shim is not None
        else None,
        corner_config.toe_shim.setup_thickness
        if corner_config.toe_shim is not None
        else None,
    )


def _corner_residuals(
    metrics: _CornerStaticMetrics,
    variables: Sequence[_ActiveVariable],
) -> dict[str, float]:
    """Build achieved-minus-target residuals for requested corner metrics."""
    return {
        variable.metric_name: (
            metrics.value_for(variable.metric_name) - variable.target_value
        )
        for variable in variables
    }


def solve_corner_shim_setup(
    suspension: CornerSuspension,
    target: CornerSetupTarget,
    config: InverseShimConfig = InverseShimConfig(),
) -> ShimSolution:
    """Solve coupled setup shim thicknesses for a single corner suspension.

    Finds the setup shim stack thicknesses (``camber_shim``, ``pushrod_shim``,
    and/or ``toe_shim``) that simultaneously achieve every metric requested in
    ``target`` at the static setup pose (installed damper length and steering
    rack held at their static reference values, matching ``initial_pose``).

    Args:
        suspension: Built corner suspension (never mutated).
        target: Desired static alignment and/or vertical wheel-travel targets.
        config: Solver tolerances, optional thickness bounds, and optional
            discrete shim increment.

    Returns:
        Solved continuous setup shims, achieved metrics, residuals, local
        sensitivity matrix ``d(metric) / d(shim_mm)``, static state, and
        optional quantized shim evaluation.

    Raises:
        TypeError: If ``suspension`` is not a ``CornerSuspension``.
        ValueError: If any requested target is unsupported by the corner's
            architecture, actuation, damper, or camber-shim face geometry.
        RuntimeError: If an inner forward kinematic solve fails to converge.
    """
    if isinstance(suspension, AxleSuspension):
        raise TypeError(
            "solve_corner_shim_setup expects a CornerSuspension; "
            "use solve_axle_shim_setup for an AxleSuspension."
        )
    if not isinstance(suspension, CornerSuspension):
        raise TypeError(
            "solve_corner_shim_setup expects a CornerSuspension; "
            f"got {type(suspension).__name__}."
        )

    variables = _validate_corner_target_and_build_vars(suspension, target, config)
    base_config = _extract_corner_config(suspension)
    design_wc_z = _design_wheel_center_z(suspension)
    scales = np.array(
        [var.tolerance / _DEFAULT_METRIC_SCALE for var in variables],
        dtype=np.float64,
    )
    warm_seed: list[SuspensionState | None] = [None]

    def evaluate(
        x: np.ndarray,
    ) -> tuple[CornerConfig, SuspensionState, _CornerStaticMetrics]:
        candidate_config = _build_corner_config_from_values(base_config, variables, x)
        try:
            candidate_susp = apply_corner_setup(suspension, candidate_config)
            state = _solve_static_setup_state(
                candidate_susp,
                seed_state=warm_seed[0],
            )
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(
                "Inverse shim solve failed during forward static evaluation at "
                f"thicknesses {[round(float(v), 6) for v in x]}: {error}"
            ) from error
        warm_seed[0] = state
        metrics = _measure_corner_metrics(candidate_susp, state, design_wc_z)
        return candidate_config, state, metrics

    def residuals_for_optimizer(x: np.ndarray) -> np.ndarray:
        _, _, metrics = evaluate(x)
        raw = np.array(
            [
                metrics.value_for(var.metric_name) - var.target_value
                for var in variables
            ],
            dtype=np.float64,
        )
        return raw / scales

    x_star, optimizer_ok, nfev = _run_outer_least_squares(
        variables,
        residuals_for_optimizer,
        config.max_nfev,
    )

    solved_config, solved_state, solved_metrics = evaluate(x_star)
    residuals = _corner_residuals(solved_metrics, variables)
    within_tolerance = all(
        abs(residuals[var.metric_name]) <= var.tolerance for var in variables
    )
    converged = bool(optimizer_ok and within_tolerance)
    max_residual = max(abs(value) for value in residuals.values())

    base_metric_map = {
        _METRIC_CAMBER: solved_metrics.camber_deg,
        _METRIC_TOE: solved_metrics.toe_deg,
        _METRIC_WHEEL_TRAVEL: solved_metrics.wheel_travel_mm,
    }

    def evaluate_metric_map(x: np.ndarray) -> dict[str, float]:
        _, _, metrics = evaluate(x)
        return {
            _METRIC_CAMBER: metrics.camber_deg,
            _METRIC_TOE: metrics.toe_deg,
            _METRIC_WHEEL_TRAVEL: metrics.wheel_travel_mm,
        }

    sensitivity_matrix = _compute_sensitivity_matrix(
        x_star,
        base_metric_map,
        variables,
        evaluate_metric_map,
    )

    quantized: QuantizedShimSolution | None = None
    if config.shim_increment_mm is not None:
        increment = config.shim_increment_mm
        x_quant = np.array(
            [
                _quantize_value(float(x_star[index]), increment, var.bounds)
                for index, var in enumerate(variables)
            ],
            dtype=np.float64,
        )
        q_config, q_state, q_metrics = evaluate(x_quant)
        q_camber, q_pushrod, q_toe = _corner_shim_thicknesses(q_config)
        quantized = QuantizedShimSolution(
            increment_mm=increment,
            corner_config=q_config,
            camber_shim_thickness_mm=q_camber,
            pushrod_shim_thickness_mm=q_pushrod,
            toe_shim_thickness_mm=q_toe,
            achieved_camber_deg=q_metrics.camber_deg,
            achieved_toe_deg=q_metrics.toe_deg,
            achieved_wheel_travel_mm=q_metrics.wheel_travel_mm,
            residuals=_corner_residuals(q_metrics, variables),
            state=q_state,
        )

    camber_mm, pushrod_mm, toe_mm = _corner_shim_thicknesses(solved_config)
    return ShimSolution(
        corner_config=solved_config,
        camber_shim_thickness_mm=camber_mm,
        pushrod_shim_thickness_mm=pushrod_mm,
        toe_shim_thickness_mm=toe_mm,
        achieved_camber_deg=solved_metrics.camber_deg,
        achieved_toe_deg=solved_metrics.toe_deg,
        achieved_wheel_travel_mm=solved_metrics.wheel_travel_mm,
        residuals=residuals,
        sensitivity_matrix=sensitivity_matrix,
        state=solved_state,
        converged=converged,
        nfev=nfev,
        max_residual=max_residual,
        quantized=quantized,
    )


def _build_corner_result(
    corner_config: CornerConfig,
    metrics: _CornerStaticMetrics,
    variables: Sequence[_ActiveVariable],
) -> CornerShimResult:
    """Pack one corner's solved config, thicknesses, metrics, and residuals."""
    camber_mm, pushrod_mm, toe_mm = _corner_shim_thicknesses(corner_config)
    return CornerShimResult(
        corner_config=corner_config,
        camber_shim_thickness_mm=camber_mm,
        pushrod_shim_thickness_mm=pushrod_mm,
        toe_shim_thickness_mm=toe_mm,
        achieved_camber_deg=metrics.camber_deg,
        achieved_toe_deg=metrics.toe_deg,
        achieved_wheel_travel_mm=metrics.wheel_travel_mm,
        residuals=_corner_residuals(metrics, variables),
    )


def _flatten_axle_metrics(
    metrics: dict[Side, _CornerStaticMetrics],
) -> dict[str, float]:
    """Flatten left and right corner metrics under side-prefixed keys."""
    flat: dict[str, float] = {}
    for side in (Side.LEFT, Side.RIGHT):
        prefix = side.name.lower()
        side_metrics = metrics[side]
        for metric_name in _ALL_METRICS:
            flat[f"{prefix}.{metric_name}"] = side_metrics.value_for(metric_name)
    return flat


def _quantize_vector(
    x_star: np.ndarray,
    variables: Sequence[_ActiveVariable],
    increment_mm: float,
) -> np.ndarray:
    """Round every active variable in ``x_star`` to the nearest increment."""
    return np.array(
        [
            _quantize_value(float(x_star[index]), increment_mm, var.bounds)
            for index, var in enumerate(variables)
        ],
        dtype=np.float64,
    )


def solve_axle_shim_setup(
    axle: AxleSuspension,
    left_target: CornerSetupTarget,
    right_target: CornerSetupTarget | None = None,
    config: InverseShimConfig = InverseShimConfig(),
) -> AxleShimSolution:
    """Solve coupled setup shim thicknesses across a full axle suspension.

    When ``right_target`` is omitted, ``left_target`` is applied symmetrically
    to both left and right corners. Both sides are solved simultaneously on the
    coupled axle model, respecting the shared rigid steering rack, anti-roll
    bar, heave link, and coupled axle ground closure.

    Args:
        axle: Built axle suspension (never mutated).
        left_target: Desired static setup targets for the left corner.
        right_target: Optional explicit targets for the right corner. Defaults
            to ``left_target``.
        config: Solver tolerances, optional thickness bounds, and optional
            discrete shim increment.

    Returns:
        Solved per-corner shim stacks, coupled axle static state, residuals,
        side-qualified sensitivity matrix, and optional quantized solution.

    Raises:
        TypeError: If ``axle`` is not an ``AxleSuspension``.
        ValueError: If any requested target is unsupported on either corner.
        RuntimeError: If an inner forward kinematic solve fails to converge.
    """
    if isinstance(axle, CornerSuspension):
        raise TypeError(
            "solve_axle_shim_setup expects an AxleSuspension; "
            "use solve_corner_shim_setup for a CornerSuspension."
        )
    if not isinstance(axle, AxleSuspension):
        raise TypeError(
            f"solve_axle_shim_setup expects an AxleSuspension; "
            f"got {type(axle).__name__}."
        )

    resolved_right_target = left_target if right_target is None else right_target
    left_corner = axle.corners[Side.LEFT]
    right_corner = axle.corners[Side.RIGHT]

    left_vars = _validate_corner_target_and_build_vars(
        left_corner,
        left_target,
        config,
        side=Side.LEFT,
    )
    right_vars = _validate_corner_target_and_build_vars(
        right_corner,
        resolved_right_target,
        config,
        side=Side.RIGHT,
    )
    all_vars = [*left_vars, *right_vars]
    n_left = len(left_vars)

    base_left_config = _extract_corner_config(left_corner)
    base_right_config = _extract_corner_config(right_corner)
    design_wc_z = {
        Side.LEFT: _design_wheel_center_z(left_corner),
        Side.RIGHT: _design_wheel_center_z(right_corner),
    }
    scales = np.array(
        [var.tolerance / _DEFAULT_METRIC_SCALE for var in all_vars],
        dtype=np.float64,
    )
    warm_seed: list[SuspensionState | None] = [None]

    def evaluate(
        x: np.ndarray,
    ) -> tuple[
        CornerConfig,
        CornerConfig,
        SuspensionState,
        dict[Side, _CornerStaticMetrics],
    ]:
        left_cfg = _build_corner_config_from_values(
            base_left_config,
            left_vars,
            x[:n_left],
        )
        right_cfg = _build_corner_config_from_values(
            base_right_config,
            right_vars,
            x[n_left:],
        )
        try:
            candidate_axle = apply_axle_setup(axle, left_cfg, right_cfg)
            state = _solve_static_setup_state(
                candidate_axle,
                seed_state=warm_seed[0],
            )
        except (RuntimeError, ValueError) as error:
            raise RuntimeError(
                "Inverse axle shim solve failed during forward static evaluation at "
                f"thicknesses {[round(float(v), 6) for v in x]}: {error}"
            ) from error
        warm_seed[0] = state
        metrics = {
            side: _measure_corner_metrics(
                candidate_axle.corners[side],
                state,
                design_wc_z[side],
                side_prefix=side,
            )
            for side in (Side.LEFT, Side.RIGHT)
        }
        return left_cfg, right_cfg, state, metrics

    def residuals_for_optimizer(x: np.ndarray) -> np.ndarray:
        _, _, _, metrics = evaluate(x)
        raw = np.array(
            [
                metrics[var.side].value_for(var.metric_name) - var.target_value
                for var in all_vars
                if var.side is not None
            ],
            dtype=np.float64,
        )
        return raw / scales

    x_star, optimizer_ok, nfev = _run_outer_least_squares(
        all_vars,
        residuals_for_optimizer,
        config.max_nfev,
    )

    left_cfg, right_cfg, solved_state, solved_metrics = evaluate(x_star)
    left_result = _build_corner_result(left_cfg, solved_metrics[Side.LEFT], left_vars)
    right_result = _build_corner_result(
        right_cfg,
        solved_metrics[Side.RIGHT],
        right_vars,
    )

    all_residuals = [
        (left_result.residuals[var.metric_name], var.tolerance) for var in left_vars
    ] + [(right_result.residuals[var.metric_name], var.tolerance) for var in right_vars]
    within_tolerance = all(abs(res) <= tol for res, tol in all_residuals)
    converged = bool(optimizer_ok and within_tolerance)
    max_residual = max(abs(res) for res, _ in all_residuals)

    sensitivity_matrix = _compute_sensitivity_matrix(
        x_star,
        _flatten_axle_metrics(solved_metrics),
        all_vars,
        lambda x: _flatten_axle_metrics(evaluate(x)[3]),
    )

    quantized: QuantizedAxleShimSolution | None = None
    if config.shim_increment_mm is not None:
        increment = config.shim_increment_mm
        x_quant = _quantize_vector(x_star, all_vars, increment)
        q_left_cfg, q_right_cfg, q_state, q_metrics = evaluate(x_quant)
        quantized = QuantizedAxleShimSolution(
            increment_mm=increment,
            left=_build_corner_result(q_left_cfg, q_metrics[Side.LEFT], left_vars),
            right=_build_corner_result(q_right_cfg, q_metrics[Side.RIGHT], right_vars),
            state=q_state,
        )

    return AxleShimSolution(
        left=left_result,
        right=right_result,
        sensitivity_matrix=sensitivity_matrix,
        state=solved_state,
        converged=converged,
        nfev=nfev,
        max_residual=max_residual,
        quantized=quantized,
    )
