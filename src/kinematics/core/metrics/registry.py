"""Canonical metric identity, scope, and unit metadata."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, cast

from kinematics.core.enums import Scope
from kinematics.core.metrics.catalog import (
    geometric_instant_center_metric_keys,
    get_default_corner_derivative_metrics,
    get_default_corner_metrics,
    get_motion_instant_center_metrics,
    get_virtual_steering_metrics,
    physical_steering_metric_keys,
)
from kinematics.core.metrics.derivatives import DerivativeMetricDefinition
from kinematics.core.metrics.units import MetricUnit, MetricUnitQuotient

if TYPE_CHECKING:
    from kinematics.core.suspensions.axle import AxleSuspension
    from kinematics.core.suspensions.base import Suspension
    from kinematics.core.suspensions.corner.base import CornerSuspension

MetricUnits = MetricUnit | MetricUnitQuotient


class MetricKind(StrEnum):
    """Whether a metric is a state value or a declared derivative."""

    STATE = "state"
    DERIVATIVE = "derivative"


LOCATIONS: tuple[str, ...] = ("left", "right")


@dataclass(frozen=True)
class MetricSpec:
    """Metadata for one location-independent metric identity."""

    key: str
    label: str
    unit: MetricUnits
    kind: MetricKind
    scope: Scope
    component: str | None = None


def flat_key(key: str, location: str | None = None) -> str:
    """Render a location only at a flat export boundary."""
    return key if location is None else f"{key}_{location}"


def split_flat_key(key: str) -> tuple[str, str | None]:
    """Split a canonical flat key into its identity and location."""
    for location in LOCATIONS:
        suffix = f"_{location}"
        if key.endswith(suffix):
            return key[: -len(suffix)], location
    return key, None


_GEOMETRIC_ROLL_CENTER_KEYS = frozenset({"roll_center_y", "roll_center_z"})

_AXLE_BASE_SPECS = (
    MetricSpec("heave", "Heave", MetricUnit.MM, MetricKind.STATE, Scope.AXLE),
    MetricSpec("roll", "Roll", MetricUnit.DEG, MetricKind.STATE, Scope.AXLE),
    MetricSpec(
        "ride_height_change",
        "Ride Height Change",
        MetricUnit.MM,
        MetricKind.STATE,
        Scope.AXLE,
    ),
    MetricSpec("track", "Track", MetricUnit.MM, MetricKind.STATE, Scope.AXLE),
    MetricSpec(
        "track_change",
        "Track Change",
        MetricUnit.MM,
        MetricKind.STATE,
        Scope.AXLE,
    ),
    MetricSpec(
        "ackermann_percentage",
        "Ackermann",
        MetricUnit.PERCENT,
        MetricKind.STATE,
        Scope.AXLE,
    ),
    MetricSpec(
        "roll_center_y",
        "Roll Center Y, Geometric",
        MetricUnit.MM,
        MetricKind.STATE,
        Scope.AXLE,
    ),
    MetricSpec(
        "roll_center_z",
        "Roll Center Z, Geometric",
        MetricUnit.MM,
        MetricKind.STATE,
        Scope.AXLE,
    ),
    MetricSpec(
        "roll_center_y_motion",
        "Roll Center Y, Motion",
        MetricUnit.MM,
        MetricKind.STATE,
        Scope.AXLE,
    ),
    MetricSpec(
        "roll_center_z_motion",
        "Roll Center Z, Motion",
        MetricUnit.MM,
        MetricKind.STATE,
        Scope.AXLE,
    ),
    MetricSpec(
        "rack_displacement",
        "Rack Displacement",
        MetricUnit.MM,
        MetricKind.STATE,
        Scope.AXLE,
    ),
)


def derivative_spec(
    definition: DerivativeMetricDefinition,
    *,
    scope: Scope = Scope.CORNER,
) -> MetricSpec:
    """Derive metadata from a declarative derivative definition."""
    response = definition.response.label
    driver = definition.driver.label
    label = (
        f"{response} wrt. {driver}"
        if response is not None and driver is not None
        else definition.column_name
    )
    return MetricSpec(
        definition.column_name,
        label,
        definition.unit,
        MetricKind.DERIVATIVE,
        scope,
    )


def all_static_metric_specs() -> tuple[MetricSpec, ...]:
    """Return topology-independent corner and axle state metrics."""
    corner = tuple(
        MetricSpec(
            metric.column_name,
            metric.label,
            metric.unit,
            MetricKind.STATE,
            Scope.CORNER,
        )
        for metric in (
            *get_default_corner_metrics(),
            *get_motion_instant_center_metrics(),
        )
    )
    specs = corner + _AXLE_BASE_SPECS
    _validate_unique(specs)
    return specs


def specs_by_key(
    derivative_definitions: Sequence[DerivativeMetricDefinition] = (),
    topology_specs: Sequence[MetricSpec] = (),
) -> dict[str, MetricSpec]:
    """Return base, supplied topology, and derivative metadata by identity."""
    specs = (
        *all_static_metric_specs(),
        *topology_specs,
        *(derivative_spec(d) for d in derivative_definitions),
    )
    _validate_unique(specs)
    return {spec.key: spec for spec in specs}


def metric_specs_for_suspension(suspension: Suspension) -> dict[str, MetricSpec]:
    """Return all metadata that the selected topology can emit."""
    state_specs = list(all_static_metric_specs())
    if not _physical_steering_axis_available(suspension):
        omitted = physical_steering_metric_keys()
        state_specs = [spec for spec in state_specs if spec.key not in omitted]
    if not _geometric_instant_centers_available(suspension):
        omitted = geometric_instant_center_metric_keys() | _GEOMETRIC_ROLL_CENTER_KEYS
        state_specs = [spec for spec in state_specs if spec.key not in omitted]
    if suspension.steering_actuator_coordinate() is not None:
        state_specs.extend(
            MetricSpec(
                metric.column_name,
                metric.label,
                metric.unit,
                MetricKind.STATE,
                Scope.CORNER,
            )
            for metric in get_virtual_steering_metrics()
        )
    derivatives: list[tuple[DerivativeMetricDefinition, Scope]] = []
    if suspension.is_axle:
        axle = cast("AxleSuspension", suspension)
        for corner in axle.corners.values():
            state_specs.extend(corner.topology_metric_specs())
            derivatives.extend(
                (definition, Scope.CORNER)
                for definition in (
                    *get_default_corner_derivative_metrics(corner),
                    *corner.derivative_metric_definitions(),
                )
            )
        derivatives.extend(
            (definition, Scope.AXLE)
            for definition in axle.derivative_metric_definitions()
        )
        state_specs.extend(axle.topology_metric_specs())
    else:
        corner = cast("CornerSuspension", suspension)
        state_specs = [spec for spec in state_specs if spec.scope is Scope.CORNER]
        state_specs.extend(corner.topology_metric_specs())
        derivatives.extend(
            (definition, Scope.CORNER)
            for definition in (
                *get_default_corner_derivative_metrics(corner),
                *corner.derivative_metric_definitions(),
            )
        )

    result: dict[str, MetricSpec] = {}
    _merge_specs(result, state_specs)
    for definition, scope in derivatives:
        spec = derivative_spec(definition, scope=scope)
        _merge_specs(result, (spec,))
    return result


def _physical_steering_axis_available(suspension: Suspension) -> bool:
    """Return whether any corner declares a physical steering axis."""
    if suspension.is_axle:
        axle = cast("AxleSuspension", suspension)
        return any(
            corner.steering_axis_points() is not None
            for corner in axle.corners.values()
        )
    corner = cast("CornerSuspension", suspension)
    return corner.steering_axis_points() is not None


def _geometric_instant_centers_available(suspension: Suspension) -> bool:
    """Return whether the architecture defines geometric instant centers."""
    if suspension.is_axle:
        return cast("AxleSuspension", suspension).has_geometric_instant_centers
    return cast("CornerSuspension", suspension).HAS_GEOMETRIC_INSTANT_CENTERS


def _merge_specs(
    result: dict[str, MetricSpec],
    specs: Sequence[MetricSpec],
) -> None:
    """Merge identical declarations and reject conflicting metadata."""
    for spec in specs:
        existing = result.get(spec.key)
        if existing is not None and existing != spec:
            raise ValueError(f"Conflicting metric specification: {spec.key}")
        result[spec.key] = spec


def flat_specs_for_suspension(suspension: Suspension) -> dict[str, MetricSpec]:
    """Render topology metadata using the same keys as flat result exports."""
    specs = metric_specs_for_suspension(suspension)
    if not suspension.is_axle:
        return specs

    result: dict[str, MetricSpec] = {}
    for spec in specs.values():
        locations: tuple[str | None, ...] = (
            LOCATIONS if spec.scope is Scope.CORNER else (None,)
        )
        for location in locations:
            key = flat_key(spec.key, location)
            result[key] = replace(spec, key=key)
    return result


def _validate_unique(specs: Sequence[MetricSpec]) -> None:
    """Reject ambiguous metadata declarations."""
    seen: set[str] = set()
    for spec in specs:
        if spec.key in seen:
            raise ValueError(f"Duplicate metric specification: {spec.key}")
        seen.add(spec.key)
