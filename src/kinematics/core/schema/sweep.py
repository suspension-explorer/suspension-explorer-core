"""Validated, transport-independent sweep specifications."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, override

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_serializer,
    model_serializer,
    model_validator,
)

from kinematics.core.coordinates import (
    ActuatorCoordinate,
    ChassisAxisSystem,
    CoordinateAxis,
    CoordinateDirection,
    CoordinateTarget,
    CoordinateType,
    CoordinateVector,
    PointCoordinate,
    ScalarCoordinate,
    validate_sweep_controls,
)
from kinematics.core.enums import (
    ActuatorPositionCoordinateID,
    Axis,
    PointID,
    Scope,
    TargetValueMode,
)
from kinematics.core.holds import CoordinateHold
from kinematics.core.primitives.geometry import Direction3, extract_array
from kinematics.core.primitives.point_ref import Side
from kinematics.core.schema.decoding import (
    AxisValue,
    PointIDValue,
    SideValue,
    TargetValueModeValue,
)
from kinematics.core.targeting import (
    ACTUATOR_POSITION_TARGET_IDS,
    ELEMENT_LENGTH_TARGET_IDS,
    SweepConfig,
    SweepGrid,
    SweepGridAxis,
)

if TYPE_CHECKING:
    from kinematics.core.suspensions.base import Suspension

AXIS_VECTORS: dict[Axis, np.ndarray] = {
    Axis.X: ChassisAxisSystem.X.data,
    Axis.Y: ChassisAxisSystem.Y.data,
    Axis.Z: ChassisAxisSystem.Z.data,
}


def vector_to_axis(vector: np.ndarray) -> Axis | None:
    """Return the principal axis represented by a vector, if any."""
    vector_data = extract_array(vector)
    for axis, axis_vector in AXIS_VECTORS.items():
        if np.allclose(vector_data, axis_vector):
            return axis
    return None


class DirectionSpec(BaseModel):
    """Target direction specified by either an axis or a custom vector."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    axis: AxisValue | None = None
    vector: Sequence[float] | None = None

    @model_validator(mode="after")
    def check_exactly_one(self) -> DirectionSpec:
        if (self.axis is None) == (self.vector is None):
            raise ValueError("Specify exactly one of 'axis' or 'vector'")
        return self

    @field_serializer("axis")
    def serialize_axis(self, axis: Axis | None) -> str | None:
        """Write principal axes using their canonical lowercase names."""
        return axis.name.lower() if axis is not None else None

    def to_unit_vector(self) -> np.ndarray:
        """Convert this specification to a normalized three-dimensional vector."""
        if self.axis is not None:
            return AXIS_VECTORS[self.axis]
        vector = np.asarray(self.vector, dtype=np.float64)
        if vector.shape != (3,):
            raise ValueError(f"Vector must be 3D, got shape {vector.shape}")
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("Direction vector cannot be zero")
        return vector / norm


class SweepValueSpec(BaseModel):
    """Value/range fields shared by every scalar sweep target specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = None
    side: SideValue | None = None
    hold: bool = False
    mode: TargetValueModeValue = TargetValueMode.RELATIVE
    start: float | None = None
    stop: float | None = None
    values: Sequence[float] | None = None

    @model_validator(mode="after")
    def check_side(self) -> SweepValueSpec:
        if self.side == Side.CENTER:
            raise ValueError("Sweep target side must be 'left' or 'right'.")
        return self

    @model_validator(mode="after")
    def check_hold_values(self) -> SweepValueSpec:
        """A held coordinate has no authored value schedule."""
        if not self.hold:
            return self
        conflicting = self.model_fields_set.intersection(
            {"mode", "start", "stop", "values"}
        )
        if conflicting:
            rendered = ", ".join(sorted(conflicting))
            raise ValueError(
                f"Held coordinate '{self.coordinate_name}' cannot specify {rendered}."
            )
        return self

    @model_serializer(mode="wrap")
    def serialize_hold_without_schedule(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        """Keep explicit holds round-trip safe despite ordinary value defaults."""
        data = dict(handler(self))
        if self.hold:
            for field_name in ("mode", "start", "stop", "values"):
                data.pop(field_name, None)
        return data

    def expand_values(self, default_steps: int | None) -> list[float]:
        """Expand explicit values or a start-stop range exactly once."""
        if self.hold:
            raise ValueError(
                f"Held coordinate '{self.coordinate_name}' has no sweep values"
            )
        if self.values is not None:
            return [float(value) for value in self.values]
        target_name = self.name or self.coordinate_name
        if self.start is None or self.stop is None:
            raise ValueError(
                f"Target '{target_name}': must specify either 'values' or both "
                "'start' and 'stop'"
            )
        if default_steps is None:
            raise ValueError(
                f"Target '{target_name}': no 'steps' count available "
                "(specify at target or file level)"
            )
        return list(np.linspace(float(self.start), float(self.stop), default_steps))

    @property
    def coordinate_name(self) -> str:
        """Return the coordinate identifier used in validation errors."""
        return type(self).__name__


class TargetSpec(SweepValueSpec):
    """One point-coordinate target dimension in a suspension sweep."""

    type: Literal["point"]
    point: PointIDValue
    direction: DirectionSpec

    @property
    @override
    def coordinate_name(self) -> str:
        return self.point.name.lower()

    @model_validator(mode="after")
    def check_point(self) -> TargetSpec:
        if self.point is PointID.NOT_ASSIGNED:
            raise ValueError(
                "Point target ID 'not_assigned' is reserved and cannot be used"
            )
        return self

    @field_serializer("point")
    def serialize_point(self, point: PointIDValue) -> str:
        """Write point identifiers using their canonical wire names."""
        return point.name.lower()


class ElementLengthTargetSpec(SweepValueSpec):
    """One stable topology-owned element-length target dimension."""

    type: Literal["element_length"]
    element: str

    @property
    @override
    def coordinate_name(self) -> str:
        return self.element

    @model_validator(mode="after")
    def check_element(self) -> ElementLengthTargetSpec:
        if not self.element.strip():
            raise ValueError("Element target ID must not be empty")
        if self.element not in ELEMENT_LENGTH_TARGET_IDS:
            expected = ", ".join(ELEMENT_LENGTH_TARGET_IDS)
            raise ValueError(
                f"Unknown element-length target ID '{self.element}'. "
                f"Expected one of: {expected}."
            )
        return self


class ActuatorPositionTargetSpec(SweepValueSpec):
    """One topology-owned actuator position along an authored direction."""

    type: Literal["actuator_position"]
    actuator: str
    direction: DirectionSpec

    @property
    @override
    def coordinate_name(self) -> str:
        return self.actuator

    @model_validator(mode="after")
    def check_actuator(self) -> ActuatorPositionTargetSpec:
        if self.actuator not in ACTUATOR_POSITION_TARGET_IDS:
            expected = ", ".join(ACTUATOR_POSITION_TARGET_IDS)
            raise ValueError(
                f"Unknown actuator-position target ID '{self.actuator}'. "
                f"Expected one of: {expected}."
            )
        return self


SweepTargetSpec = Annotated[
    TargetSpec | ActuatorPositionTargetSpec | ElementLengthTargetSpec,
    Field(discriminator="type"),
]


class VirtualSteeringAnalysisSpec(BaseModel):
    """Analysis-only configuration for the virtual steering response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suspension_hold: str = "layout_default"

    @model_validator(mode="after")
    def check_suspension_hold(self) -> VirtualSteeringAnalysisSpec:
        if not self.suspension_hold.strip():
            raise ValueError("Suspension-hold ID must not be empty")
        return self


class SweepAnalysisSpec(BaseModel):
    """Optional calculations requested alongside the authored state sweep."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    virtual_steering: VirtualSteeringAnalysisSpec = Field(
        default_factory=VirtualSteeringAnalysisSpec
    )


_AXIS_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


class SweepAxisSpec(BaseModel):
    """One independent dimension of a Cartesian grid sweep."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    steps: int | None = Field(default=None, ge=1)
    targets: list[SweepTargetSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def check_name(self) -> SweepAxisSpec:
        if not _AXIS_NAME_PATTERN.match(self.name):
            raise ValueError(
                f"Sweep axis name '{self.name}' must be a non-empty lowercase "
                "snake_case identifier (matching ^[a-z][a-z0-9_]*$)."
            )
        return self

    @model_validator(mode="after")
    def check_no_holds(self) -> SweepAxisSpec:
        held = [target.coordinate_name for target in self.targets if target.hold]
        if held:
            names = ", ".join(held)
            raise ValueError(
                f"Sweep axis '{self.name}' cannot contain held targets ({names}); "
                "place held coordinates in top-level 'holds'."
            )
        return self

    def expand_target_values(self, default_steps: int | None) -> list[list[float]]:
        """Expand all targets on this axis and verify they share one length."""
        resolved_steps = self.steps if self.steps is not None else default_steps
        sequences = [target.expand_values(resolved_steps) for target in self.targets]
        lengths = {len(sequence) for sequence in sequences}
        if len(lengths) > 1:
            raise ValueError(
                f"Sweep axis '{self.name}': all targets must have the same length, "
                f"got: {sorted(lengths)}"
            )
        if not sequences or len(sequences[0]) < 1:
            raise ValueError(
                f"Sweep axis '{self.name}' must expand to at least one value."
            )
        return sequences


class SweepSpec(BaseModel):
    """Validated sweep file or API specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = 1
    steps: int | None = Field(default=None, ge=1)
    targets: list[SweepTargetSpec] = Field(default_factory=list)
    axes: list[SweepAxisSpec] = Field(default_factory=list)
    holds: list[SweepTargetSpec] = Field(default_factory=list)
    analysis: SweepAnalysisSpec = Field(default_factory=SweepAnalysisSpec)

    @model_validator(mode="after")
    def check_version(self) -> SweepSpec:
        if self.version != 1:
            raise ValueError(f"Unsupported sweep version: {self.version}")
        return self

    @model_validator(mode="after")
    def check_sweep_definition(self) -> SweepSpec:
        has_targets = "targets" in self.model_fields_set or bool(self.targets)
        has_axes = "axes" in self.model_fields_set or bool(self.axes)
        has_holds = "holds" in self.model_fields_set or bool(self.holds)

        if has_targets and has_axes:
            raise ValueError("Sweep cannot specify both 'targets' and 'axes'.")
        if has_targets and has_holds:
            raise ValueError(
                "Sweep cannot combine 'targets' with 'holds'; place held "
                "coordinates inside 'targets' with 'hold: true'."
            )

        if has_axes:
            if not self.axes:
                raise ValueError("Grid sweep 'axes' must contain at least one axis.")
            seen_names: set[str] = set()
            for axis in self.axes:
                if axis.name in seen_names:
                    raise ValueError(f"Duplicate sweep axis name '{axis.name}'.")
                seen_names.add(axis.name)
            non_held = [
                hold_spec.coordinate_name
                for hold_spec in self.holds
                if not hold_spec.hold
            ]
            if non_held:
                names = ", ".join(non_held)
                raise ValueError(
                    f"Every entry in 'holds' must set 'hold: true' (invalid: {names})."
                )
            return self

        if has_holds:
            raise ValueError(
                "Top-level 'holds' can only be used with grid sweep 'axes'."
            )
        if not self.targets:
            raise ValueError("Sweep must specify either 'targets' or 'axes'.")
        if not any(not target.hold for target in self.targets):
            raise ValueError("A sweep requires at least one non-held target.")
        return self

    @model_serializer(mode="wrap")
    def serialize_sweep_mode(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        """Omit unused 1D or grid fields so dumped specs round-trip cleanly."""
        data = dict(handler(self))
        if self.axes:
            data.pop("targets", None)
            if not self.holds:
                data.pop("holds", None)
        else:
            data.pop("axes", None)
            data.pop("holds", None)
        return data

    @property
    def is_grid(self) -> bool:
        """Whether this specification defines a Cartesian grid sweep."""
        return bool(self.axes)

    @property
    def n_steps(self) -> int:
        """Return the validated total number of sweep steps."""
        if self.axes:
            return math.prod(
                len(axis.expand_target_values(self.steps)[0]) for axis in self.axes
            )
        sequences = _expanded_swept_values(self)
        return len(sequences[0]) if sequences else 0


def _expanded_swept_values(spec: SweepSpec) -> list[list[float]]:
    """Expand swept targets once and validate their common length."""
    sequences = [
        target.expand_values(spec.steps) for target in spec.targets if not target.hold
    ]
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) > 1:
        raise ValueError(
            f"All targets must have the same length, got: {sorted(lengths)}"
        )
    return sequences


def _resolve_direction(direction_spec: DirectionSpec) -> CoordinateDirection:
    """Resolve a direction spec to an axis or normalized vector direction."""
    unit_vector = direction_spec.to_unit_vector()
    axis = vector_to_axis(unit_vector)
    if axis is not None:
        return CoordinateAxis(axis)
    return CoordinateVector(Direction3(unit_vector))


def _resolve_target_coordinate(
    target_spec: SweepTargetSpec,
    suspension: Suspension | None,
) -> ScalarCoordinate | None:
    """Resolve one target specification to its scalar coordinate.

    Returns ``None`` only when an unsteered suspension encounters an explicit
    rack hold, which is already satisfied by construction.
    """
    if isinstance(target_spec, ElementLengthTargetSpec):
        if suspension is None:
            raise ValueError(
                f"Element target '{target_spec.element}' requires a "
                "suspension context to resolve its endpoints."
            )
        return suspension.resolve_drive_coordinate(
            target_spec.element,
            target_spec.side,
            CoordinateType.ELEMENT_LENGTH,
        )

    direction = _resolve_direction(target_spec.direction)

    if isinstance(target_spec, ActuatorPositionTargetSpec):
        if suspension is None:
            raise ValueError(
                f"Actuator target '{target_spec.actuator}' requires a "
                "suspension context to resolve its physical coordinate."
            )
        # A held rack means fixed steering. An unsteered suspension has
        # no rack degree of freedom, so that condition is already met.
        if (
            target_spec.hold
            and target_spec.actuator == ActuatorPositionCoordinateID.RACK.value
            and target_spec.side is None
            and suspension.steering_actuator_coordinate() is None
        ):
            return None
        coordinate = suspension.resolve_drive_coordinate(
            target_spec.actuator,
            target_spec.side,
            CoordinateType.ACTUATOR_POSITION,
        )
        if not isinstance(coordinate, ActuatorCoordinate):
            raise TypeError("Resolved actuator coordinate has the wrong type")
        return coordinate.with_direction(direction)

    if suspension is not None:
        point_key = suspension.resolve_target_key(target_spec.point, target_spec.side)
    else:
        if target_spec.side is not None:
            raise ValueError(
                f"Sweep target for '{target_spec.point.name}' specifies a "
                "'side', which requires a suspension context to resolve."
            )
        point_key = target_spec.point

    return PointCoordinate(
        point=point_key,
        direction=direction,
        scope=(
            Scope.AXLE
            if suspension is not None
            and suspension.is_axle
            and target_spec.side is None
            else Scope.CORNER
        ),
    )


def _build_1d_sweep_targets(
    spec: SweepSpec,
    suspension: Suspension | None,
) -> tuple[list[list[CoordinateTarget]], list[ScalarCoordinate]]:
    """Expand a 1D paired sweep specification into target sequences and holds."""
    target_sequences = _expanded_swept_values(spec)
    if not target_sequences:
        raise ValueError("A sweep requires at least one non-held target.")

    dimensions: list[list[CoordinateTarget]] = []
    held_coordinates: list[ScalarCoordinate] = []
    swept_values = iter(target_sequences)
    for target_index, target_spec in enumerate(spec.targets):
        values = [] if target_spec.hold else next(swept_values)
        try:
            coordinate = _resolve_target_coordinate(target_spec, suspension)
        except ValueError as error:
            raise ValueError(f"Sweep target {target_index}: {error}") from error
        if coordinate is None:
            continue
        if target_spec.hold:
            held_coordinates.append(coordinate)
            continue
        dimensions.append(
            [coordinate.target(value, target_spec.mode) for value in values]
        )

    return dimensions, held_coordinates


def _build_grid_sweep_targets(
    spec: SweepSpec,
    suspension: Suspension | None,
) -> tuple[list[list[CoordinateTarget]], list[ScalarCoordinate], SweepGrid]:
    """Expand a multi-dimensional grid sweep in canonical row-major order."""
    expanded_axes = [axis.expand_target_values(spec.steps) for axis in spec.axes]
    shape = tuple(len(sequences[0]) for sequences in expanded_axes)

    dimensions: list[list[CoordinateTarget]] = []
    grid_axes: list[SweepGridAxis] = []
    for axis_index, (axis_spec, axis_sequences) in enumerate(
        zip(spec.axes, expanded_axes, strict=True)
    ):
        outer_repeat = math.prod(shape[:axis_index])
        inner_repeat = math.prod(shape[axis_index + 1 :])
        param_start = len(dimensions)
        for target_index, (target_spec, values) in enumerate(
            zip(axis_spec.targets, axis_sequences, strict=True)
        ):
            try:
                coordinate = _resolve_target_coordinate(target_spec, suspension)
            except ValueError as error:
                raise ValueError(
                    f"Sweep axis '{axis_spec.name}', target {target_index}: {error}"
                ) from error
            if coordinate is None:
                continue
            flat_targets = [
                coordinate.target(value, target_spec.mode)
                for _ in range(outer_repeat)
                for value in values
                for _ in range(inner_repeat)
            ]
            dimensions.append(flat_targets)
        grid_axes.append(
            SweepGridAxis(
                name=axis_spec.name,
                size=shape[axis_index],
                parameter_indices=tuple(range(param_start, len(dimensions))),
            )
        )

    held_coordinates: list[ScalarCoordinate] = []
    for hold_index, hold_spec in enumerate(spec.holds):
        try:
            coordinate = _resolve_target_coordinate(hold_spec, suspension)
        except ValueError as error:
            raise ValueError(f"Sweep hold {hold_index}: {error}") from error
        if coordinate is not None:
            held_coordinates.append(coordinate)

    return dimensions, held_coordinates, SweepGrid(axes=tuple(grid_axes))


def build_sweep_config(
    spec: SweepSpec,
    suspension: Suspension | None = None,
) -> SweepConfig:
    """Expand a validated sweep and resolve optional side-qualified targets."""
    grid: SweepGrid | None = None
    if spec.axes:
        dimensions, held_coordinates, grid = _build_grid_sweep_targets(spec, suspension)
    else:
        dimensions, held_coordinates = _build_1d_sweep_targets(spec, suspension)

    sweep_config = SweepConfig(
        dimensions,
        hold=CoordinateHold(tuple(held_coordinates)),
        suspension_hold_id=spec.analysis.virtual_steering.suspension_hold,
        grid=grid,
    )
    if suspension is not None:
        suspension.validate_sweep_targets(
            (target for dimension in dimensions for target in dimension),
            held_targets=sweep_config.hold.materialize(
                suspension.initial_state().positions
            ),
        )
        validate_sweep_controls(
            sweep_config,
            suspension.required_actuator_coordinates(),
        )
        # Selection is analysis-only: validate it after the state-driving
        # target basis is built, without adding a residual to the sweep solve.
        suspension.resolve_suspension_hold(sweep_config.suspension_hold_id)
    return sweep_config
