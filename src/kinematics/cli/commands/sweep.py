"""
File-to-file sweep command service.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from kinematics.cli.io.loaders import load_geometry
from kinematics.cli.io.results_writer import (
    MetadataKey,
    SolutionFrame,
    create_writer_for_path,
)
from kinematics.cli.io.sweep_loader import load_sweep
from kinematics.core.coordinates import target_export_column_name
from kinematics.core.export import flatten_positions, grid_index_column_name
from kinematics.core.metrics.main import AxleMetricRows, MetricRow, flatten_metric_rows
from kinematics.core.metrics.registry import flat_specs_for_suspension
from kinematics.core.suspensions.base import Suspension
from kinematics.core.sweep import EvaluatedSweep, solve_evaluated_sweep
from kinematics.core.targeting import SweepGrid


@dataclass(frozen=True)
class SweepRun:
    """
    Solved objects retained for terminal reporting and optional rendering.
    """

    suspension: Suspension
    evaluated: EvaluatedSweep


def flatten_metrics_for_export(
    row: MetricRow | AxleMetricRows,
) -> dict[str, float | None]:
    """
    Flatten corner or axle metric rows at the file-output boundary.
    """
    if isinstance(row, AxleMetricRows):
        return flatten_metric_rows(row.axle, row.corners)
    return dict(row)


def run_sweep_files(
    geometry_path: Path,
    sweep_path: Path,
    output_path: Path,
) -> SweepRun:
    """
    Load, solve, analyze, and write one sweep without terminal behavior.
    """
    suspension = load_geometry(geometry_path)
    sweep_config = load_sweep(sweep_path, suspension)
    target_columns = [
        (
            target_export_column_name(dimension[0]),
            dimension[0],
        )
        for dimension in sweep_config.target_sweeps
        if dimension
    ]
    indices_by_column: dict[str, list[int]] = {}
    for target_index, (column, _target) in enumerate(target_columns):
        indices_by_column.setdefault(column, []).append(target_index)
    duplicate_column = next(
        (
            (column, indices)
            for column, indices in indices_by_column.items()
            if len(indices) > 1
        ),
        None,
    )
    if duplicate_column is not None:
        column, indices = duplicate_column
        rendered_indices = ", ".join(str(index) for index in indices)
        raise ValueError(
            f"Sweep targets {rendered_indices} produce duplicate export column "
            f"'{column}'. Choose distinct point/axis coordinates or directions."
        )

    evaluated = solve_evaluated_sweep(suspension, sweep_config)
    extra_metadata: dict[str, str] = {}
    if sweep_config.grid is not None:
        extra_metadata[MetadataKey.GRID_AXES.value] = json.dumps(
            list(sweep_config.grid.axis_names)
        )
        extra_metadata[MetadataKey.GRID_SHAPE.value] = json.dumps(
            list(sweep_config.grid.shape)
        )
    writer = create_writer_for_path(
        output_path,
        geometry_path=str(geometry_path),
        sweep_path=str(sweep_path),
        **extra_metadata,
    )
    output_points = suspension.output_points()
    metric_specs = flat_specs_for_suspension(suspension)
    target_coordinate_units = {
        column: target.coordinate.unit for column, target in target_columns
    }
    for step, state, solver_info, metric_row in zip(
        evaluated.steps,
        evaluated.states,
        evaluated.solver_stats,
        evaluated.metrics.rows,
        strict=True,
    ):
        writer.add_frame(
            step,
            SolutionFrame(
                positions=flatten_positions(state.positions, output_points),
                solver_info=solver_info,
                metrics=flatten_metrics_for_export(metric_row),
                metric_specs=metric_specs,
                target_coordinates={
                    column: target.coordinate.measure(state.positions)
                    for column, target in target_columns
                },
                target_coordinate_units=target_coordinate_units,
                grid_indices=_grid_index_columns(sweep_config.grid, step),
            ),
        )

    # Unsolved grid cells keep their row: requested targets, no results. A sweep
    # always has at least one solved step, which supplies the column names.
    solved_positions = flatten_positions(evaluated.states[0].positions, output_points)
    solved_metrics = flatten_metrics_for_export(evaluated.metrics.rows[0])
    for failure in evaluated.failures:
        writer.add_frame(
            failure.step,
            SolutionFrame(
                positions=dict.fromkeys(solved_positions),
                solver_info=failure.solver_info,
                metrics=dict.fromkeys(solved_metrics),
                metric_specs=metric_specs,
                target_coordinates={
                    column: target.value
                    for (column, _target), target in zip(
                        target_columns, failure.targets, strict=False
                    )
                },
                target_coordinate_units=target_coordinate_units,
                grid_indices=_grid_index_columns(sweep_config.grid, failure.step),
            ),
        )
    writer.write()

    return SweepRun(
        suspension=suspension,
        evaluated=evaluated,
    )


def _grid_index_columns(grid: SweepGrid | None, step: int) -> dict[str, int]:
    """Return the per-axis index columns of a grid cell, or none for a 1D sweep."""
    if grid is None:
        return {}
    return {
        grid_index_column_name(axis_name): axis_index
        for axis_name, axis_index in zip(
            grid.axis_names, grid.step_indices(step), strict=True
        )
    }
