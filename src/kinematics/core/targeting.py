"""Sweep assembly and geometry-independent coordinate vocabulary."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, TypedDict

from kinematics.core.coordinates import CoordinateTarget, CoordinateType
from kinematics.core.enums import (
    ActuatorPositionCoordinateID,
    ElementLengthCoordinateID,
    PointID,
)
from kinematics.core.primitives.point_ref import Side

if TYPE_CHECKING:
    from kinematics.core.holds import CoordinateHold


def _empty_coordinate_hold() -> CoordinateHold:
    """Construct the default lazily to avoid a coordinate/hold import cycle."""
    from kinematics.core.holds import CoordinateHold

    return CoordinateHold()


@dataclass(frozen=True)
class SweepGridAxis:
    """Metadata describing one axis of a structured multi-dimensional sweep grid."""

    name: str
    size: int
    parameter_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Sweep grid axis name must not be empty.")
        if self.size < 1:
            raise ValueError(
                f"Sweep grid axis '{self.name}' size must be >= 1, got {self.size}."
            )
        if not self.parameter_indices:
            raise ValueError(
                f"Sweep grid axis '{self.name}' must reference at least one parameter."
            )
        if any(index < 0 for index in self.parameter_indices):
            raise ValueError(
                f"Sweep grid axis '{self.name}' parameter indices must be non-negative."
            )
        if len(set(self.parameter_indices)) != len(self.parameter_indices):
            raise ValueError(
                f"Sweep grid axis '{self.name}' contains duplicate parameter indices."
            )


@dataclass(frozen=True)
class SweepGrid:
    """Canonical row-major grid structure over a flattened sweep."""

    axes: tuple[SweepGridAxis, ...]

    def __post_init__(self) -> None:
        if not self.axes:
            raise ValueError("Sweep grid requires at least one axis.")
        seen_names: set[str] = set()
        seen_params: set[int] = set()
        for axis in self.axes:
            if axis.name in seen_names:
                raise ValueError(f"Duplicate sweep grid axis name '{axis.name}'.")
            seen_names.add(axis.name)
            overlap = seen_params.intersection(axis.parameter_indices)
            if overlap:
                raise ValueError(
                    f"Parameter index {sorted(overlap)[0]} belongs to multiple "
                    "sweep grid axes."
                )
            seen_params.update(axis.parameter_indices)

    @property
    def shape(self) -> tuple[int, ...]:
        """Axis sizes in canonical row-major order."""
        return tuple(axis.size for axis in self.axes)

    @property
    def axis_names(self) -> tuple[str, ...]:
        """Ordered axis names matching :attr:`shape`."""
        return tuple(axis.name for axis in self.axes)

    @property
    def n_steps(self) -> int:
        """Total number of cells in the Cartesian grid."""
        return math.prod(self.shape)

    def _strides(self) -> tuple[int, ...]:
        """Row-major flat-index strides per axis."""
        strides = [1] * len(self.shape)
        stride = 1
        for axis_index in range(len(self.shape) - 1, -1, -1):
            strides[axis_index] = stride
            stride *= self.shape[axis_index]
        return tuple(strides)

    def step_indices(self, step: int) -> tuple[int, ...]:
        """Convert a canonical row-major flat step index to per-axis indices."""
        if step < 0 or step >= self.n_steps:
            raise IndexError(
                f"Step index {step} is out of range for grid of size {self.n_steps}."
            )
        coords: list[int] = []
        remainder = step
        for stride in self._strides():
            coord, remainder = divmod(remainder, stride)
            coords.append(coord)
        return tuple(coords)

    def flat_index(self, indices: Sequence[int]) -> int:
        """Convert per-axis grid coordinates to a canonical row-major flat index."""
        if len(indices) != len(self.shape):
            raise ValueError(
                f"Expected {len(self.shape)} grid indices, got {len(indices)}."
            )
        index = 0
        for axis_index, (coord, size, stride) in enumerate(
            zip(indices, self.shape, self._strides(), strict=True)
        ):
            if coord < 0 or coord >= size:
                raise IndexError(
                    f"Grid index {coord} out of range for axis {axis_index} "
                    f"(size {size})."
                )
            index += coord * stride
        return index

    def axis_edges(self, axis_index: int) -> list[tuple[int, int]]:
        """Return adjacent flat step pairs ``(a, b)`` advancing by +1 on one axis."""
        if axis_index < 0 or axis_index >= len(self.shape):
            raise IndexError(
                f"Axis index {axis_index} out of range for {len(self.shape)}D grid."
            )
        axis_size = self.shape[axis_index]
        if axis_size < 2:
            return []
        stride = self._strides()[axis_index]
        edges: list[tuple[int, int]] = []
        for step in range(self.n_steps):
            if self.step_indices(step)[axis_index] + 1 < axis_size:
                edges.append((step, step + stride))
        return edges

    def solve_order_and_parents(
        self,
        root_indices: Sequence[int] | None = None,
    ) -> list[tuple[int, int | None]]:
        """Build a spanning-tree traversal order over the grid for warm-start solving.

        Starts at ``root_indices`` (defaulting to the origin ``(0, ..., 0)``) and
        expands outward along each axis via breadth-first search so every cell
        after the root is warm-started from an adjacent grid neighbor at
        Manhattan distance 1.
        """
        if root_indices is None:
            root_coords = (0,) * len(self.shape)
        else:
            root_coords = tuple(int(coord) for coord in root_indices)

        root_step = self.flat_index(root_coords)
        strides = self._strides()
        visited = [False] * self.n_steps
        visited[root_step] = True

        order: list[tuple[int, int | None]] = [(root_step, None)]
        queue: deque[tuple[int, tuple[int, ...]]] = deque([(root_step, root_coords)])

        while queue:
            parent_step, parent_coords = queue.popleft()
            for axis_index, size in enumerate(self.shape):
                coord = parent_coords[axis_index]
                stride = strides[axis_index]
                for delta in (1, -1):
                    next_coord = coord + delta
                    if 0 <= next_coord < size:
                        next_step = parent_step + delta * stride
                        if not visited[next_step]:
                            visited[next_step] = True
                            next_coords = (
                                *parent_coords[:axis_index],
                                next_coord,
                                *parent_coords[axis_index + 1 :],
                            )
                            order.append((next_step, parent_step))
                            queue.append((next_step, next_coords))

        return order


@dataclass
class SweepConfig:
    """Configuration for corresponding steps across scalar target dimensions."""

    target_sweeps: Sequence[Sequence[CoordinateTarget]]
    hold: CoordinateHold = field(default_factory=_empty_coordinate_hold)
    suspension_hold_id: str = "layout_default"
    grid: SweepGrid | None = None

    def __post_init__(self) -> None:
        if not self.suspension_hold_id.strip():
            raise ValueError("Suspension-hold ID must not be empty")
        if not self.target_sweeps:
            if self.grid is not None:
                raise ValueError(
                    "Sweep grid requires at least one swept target dimension."
                )
            return

        lengths = [len(sweep) for sweep in self.target_sweeps]
        if len(set(lengths)) > 1:
            raise ValueError(
                f"All sweep dimensions must have the same length. Got: {lengths}"
            )

        if self.grid is not None:
            if self.grid.n_steps != lengths[0]:
                raise ValueError(
                    f"Sweep grid expects {self.grid.n_steps} steps "
                    f"(shape {self.grid.shape}), but target sweeps have "
                    f"{lengths[0]} steps."
                )
            assigned_indices = {
                index for axis in self.grid.axes for index in axis.parameter_indices
            }
            expected_indices = set(range(len(self.target_sweeps)))
            if assigned_indices != expected_indices:
                raise ValueError(
                    "Sweep grid parameter indices must partition all target sweep "
                    f"dimensions (expected {sorted(expected_indices)}, "
                    f"got {sorted(assigned_indices)})."
                )

        for step_index in range(lengths[0]):
            coordinates = [
                *(dimension[step_index].coordinate for dimension in self.target_sweeps),
                *self.hold.coordinates,
            ]
            indices_by_identity: dict[tuple[object, ...], list[int]] = {}
            for target_index, coordinate in enumerate(coordinates):
                identity = coordinate.coordinate_identity
                indices_by_identity.setdefault(identity, []).append(target_index)
            duplicate = next(
                (
                    (identity, indices)
                    for identity, indices in indices_by_identity.items()
                    if len(indices) > 1
                ),
                None,
            )
            if duplicate is None:
                continue
            _identity, target_indices = duplicate
            description = coordinates[target_indices[0]].coordinate_description
            rendered_indices = ", ".join(str(index) for index in target_indices)
            raise ValueError(
                f"Sweep controls {rendered_indices} drive or hold the same "
                f"{description} at step {step_index}."
            )

    @property
    def n_steps(self) -> int:
        """Number of steps in the sweep."""
        if not self.target_sweeps:
            return 0
        return len(self.target_sweeps[0])


# These are syntactic wire vocabularies, not promises that a coordinate exists
# or can move in every suspension. Topology availability is a build-time rule.
POINT_TARGET_IDS: Final[tuple[str, ...]] = tuple(
    point.name.lower() for point in PointID if point is not PointID.NOT_ASSIGNED
)
ACTUATOR_POSITION_TARGET_IDS: Final[tuple[str, ...]] = tuple(
    coordinate.value for coordinate in ActuatorPositionCoordinateID
)
ELEMENT_LENGTH_TARGET_IDS: Final[tuple[str, ...]] = tuple(
    coordinate.value for coordinate in ElementLengthCoordinateID
)
SidePolicy = Literal["corner", "shared"]


def sweep_target_side_policy(
    coordinate_type: CoordinateType,
    coordinate_id: str,
) -> SidePolicy:
    """Return static side ownership for one globally recognized coordinate."""
    try:
        policy = {
            CoordinateType.POINT: lambda: PointID[
                coordinate_id.upper()
            ].sweep_side_policy,
            CoordinateType.ACTUATOR_POSITION: lambda: ActuatorPositionCoordinateID(
                coordinate_id
            ).side_policy,
            CoordinateType.ELEMENT_LENGTH: lambda: ElementLengthCoordinateID(
                coordinate_id
            ).side_policy,
        }[coordinate_type]()
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"Unknown {coordinate_type.value} coordinate ID '{coordinate_id}'."
        ) from error
    return policy.value


def resolve_published_target_side(
    description: str,
    candidate_sides: Sequence[Side | None],
    requested_side: Side | None,
) -> Side | None:
    """Resolve an explicit side against published coordinate ownership."""
    available_sides = tuple(dict.fromkeys(candidate_sides))
    if requested_side in available_sides:
        return requested_side

    if requested_side is None:
        names = " or ".join(
            side.name.lower() for side in available_sides if side is not None
        )
        raise ValueError(f"{description} requires side {names}.")

    if None in available_sides:
        raise ValueError(f"{description} is shared and does not accept a side.")

    names = ", ".join(side.name.lower() for side in available_sides if side is not None)
    raise ValueError(
        f"{description} is unavailable on side '{requested_side.name.lower()}'. "
        f"Available sides: {names}."
    )


class PointTargetVocabularyItem(TypedDict):
    """One JSON-native point-coordinate vocabulary entry."""

    type: Literal["point"]
    id: str
    label: str
    featured: bool
    side_policy: SidePolicy


class ActuatorPositionVocabularyItem(TypedDict):
    """One JSON-native actuator-position vocabulary entry."""

    type: Literal["actuator_position"]
    id: str
    label: str
    featured: bool
    side_policy: SidePolicy


class ElementLengthVocabularyItem(TypedDict):
    """One JSON-native element-length vocabulary entry."""

    type: Literal["element_length"]
    id: str
    label: str
    unit: str
    featured: bool
    side_policy: SidePolicy


class SweepTargetVocabulary(TypedDict):
    """Geometry-independent identifiers accepted by sweep documents."""

    positions: list[PointTargetVocabularyItem | ActuatorPositionVocabularyItem]
    element_lengths: list[ElementLengthVocabularyItem]


def _point_target_label(point_id: str) -> str:
    """Humanize one canonical point ID for geometry-independent editors."""
    label = point_id.replace("_", " ").title()
    return (
        label.replace("Arb", "ARB").replace("U Bar", "U-Bar").replace("T Bar", "T-Bar")
    )


def sweep_target_vocabulary() -> SweepTargetVocabulary:
    """Return the stable, JSON-native sweep target vocabulary."""
    featured_point_order = ("wheel_center",)
    featured_point_ids = frozenset(featured_point_order)
    ordered_point_ids = (
        *featured_point_order,
        *(
            point_id
            for point_id in POINT_TARGET_IDS
            if point_id not in featured_point_ids
        ),
    )
    positions: list[PointTargetVocabularyItem | ActuatorPositionVocabularyItem] = [
        ActuatorPositionVocabularyItem(
            type="actuator_position",
            id=ActuatorPositionCoordinateID.RACK.value,
            label="Rack",
            featured=True,
            side_policy=sweep_target_side_policy(
                CoordinateType.ACTUATOR_POSITION,
                ActuatorPositionCoordinateID.RACK.value,
            ),
        )
    ]
    positions.extend(
        PointTargetVocabularyItem(
            type="point",
            id=point_id,
            label=_point_target_label(point_id),
            featured=point_id in featured_point_ids,
            side_policy=sweep_target_side_policy(CoordinateType.POINT, point_id),
        )
        for point_id in ordered_point_ids
    )
    return {
        "positions": positions,
        "element_lengths": [
            {
                "type": "element_length",
                "id": coordinate.value,
                "label": coordinate.label,
                "unit": coordinate.unit,
                "featured": coordinate is ElementLengthCoordinateID.DAMPER,
                "side_policy": sweep_target_side_policy(
                    CoordinateType.ELEMENT_LENGTH,
                    coordinate.value,
                ),
            }
            for coordinate in ElementLengthCoordinateID
        ],
    }
