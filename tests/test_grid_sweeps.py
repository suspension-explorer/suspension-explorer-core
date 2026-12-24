"""Tests for multi-dimensional Cartesian grid sweeps."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from kinematics.cli.commands.sweep import run_sweep_files
from kinematics.cli.io.loaders import load_geometry
from kinematics.cli.io.results_writer import METADATA_KEY, MetadataKey
from kinematics.core.analysis import analyze_sweep
from kinematics.core.diagnostics import DiagnosticCategory, diagnose_sweep
from kinematics.core.enums import PointID
from kinematics.core.input import build_sweep, parse_sweep_spec
from kinematics.core.points.derived.manager import DerivedPointsManager
from kinematics.core.primitives.constants import TEST_TOLERANCE
from kinematics.core.primitives.geometry import Point3
from kinematics.core.primitives.point_ref import PointRef, Side
from kinematics.core.solver import SolverInfo, SweepStepError, solve_grid_sweep
from kinematics.core.state import SuspensionState
from kinematics.core.steering_axis import SteeringResponseStatus
from kinematics.core.sweep import (
    evaluate_solved_sweep,
    solve_evaluated_sweep,
    solve_sweep,
)
from kinematics.core.targeting import SweepConfig, SweepGrid, SweepGridAxis

DATA_DIR = Path(__file__).parent / "data"


def _corner_bump_steer_grid_dict(
    *,
    bump_steps: int = 5,
    steer_steps: int = 5,
    bump_range: tuple[float, float] = (-25.0, 25.0),
    steer_range: tuple[float, float] = (-20.0, 20.0),
) -> dict[str, object]:
    return {
        "version": 1,
        "axes": [
            {
                "name": "bump",
                "steps": bump_steps,
                "targets": [
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "side": "left",
                        "direction": {"axis": "z"},
                        "mode": "relative",
                        "start": bump_range[0],
                        "stop": bump_range[1],
                    }
                ],
            },
            {
                "name": "steer",
                "steps": steer_steps,
                "targets": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "mode": "relative",
                        "start": steer_range[0],
                        "stop": steer_range[1],
                    }
                ],
            },
        ],
    }


def _axle_coupled_steer_grid_dict(
    *,
    axis_name: str,
    left_range: tuple[float, float],
    right_range: tuple[float, float],
    axis_steps: int = 5,
    steer_steps: int = 5,
    steer_range: tuple[float, float] = (-20.0, 20.0),
) -> dict[str, object]:
    return {
        "version": 1,
        "axes": [
            {
                "name": axis_name,
                "steps": axis_steps,
                "targets": [
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "side": "left",
                        "direction": {"axis": "z"},
                        "mode": "relative",
                        "start": left_range[0],
                        "stop": left_range[1],
                    },
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "side": "right",
                        "direction": {"axis": "z"},
                        "mode": "relative",
                        "start": right_range[0],
                        "stop": right_range[1],
                    },
                ],
            },
            {
                "name": "steer",
                "steps": steer_steps,
                "targets": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "mode": "relative",
                        "start": steer_range[0],
                        "stop": steer_range[1],
                    }
                ],
            },
        ],
    }


# ---------------------------------------------------------------------------
# SweepGrid unit tests
# ---------------------------------------------------------------------------


def test_sweep_grid_indexing_and_traversal_properties() -> None:
    grid = SweepGrid(
        axes=(
            SweepGridAxis(name="heave", size=3, parameter_indices=(0, 1)),
            SweepGridAxis(name="roll", size=2, parameter_indices=(2,)),
            SweepGridAxis(name="steer", size=4, parameter_indices=(3,)),
        )
    )

    assert grid.shape == (3, 2, 4)
    assert grid.axis_names == ("heave", "roll", "steer")
    assert grid.n_steps == 24

    for step in range(grid.n_steps):
        coords = grid.step_indices(step)
        assert grid.flat_index(coords) == step

    assert len(grid.axis_edges(0)) == 2 * 2 * 4
    assert len(grid.axis_edges(1)) == 3 * 1 * 4
    assert len(grid.axis_edges(2)) == 3 * 2 * 3

    for root in (None, (1, 1, 2)):
        order = grid.solve_order_and_parents(root)
        assert len(order) == grid.n_steps
        visited: set[int] = set()
        for position, (step, parent) in enumerate(order):
            if position == 0:
                assert parent is None
                expected_root = (0, 0, 0) if root is None else root
                assert grid.step_indices(step) == expected_root
            else:
                assert parent is not None
                assert parent in visited
                manhattan = sum(
                    abs(a - b)
                    for a, b in zip(
                        grid.step_indices(step),
                        grid.step_indices(parent),
                        strict=True,
                    )
                )
                assert manhattan == 1
            visited.add(step)
        assert visited == set(range(grid.n_steps))


# ---------------------------------------------------------------------------
# Schema parsing & validation
# ---------------------------------------------------------------------------


def test_grid_schema_round_trips_and_computes_n_steps() -> None:
    raw = _corner_bump_steer_grid_dict(bump_steps=3, steer_steps=4)
    spec = parse_sweep_spec(raw)

    assert spec.is_grid
    assert spec.n_steps == 12
    assert spec.targets == []
    assert [axis.name for axis in spec.axes] == ["bump", "steer"]

    dumped = spec.model_dump(mode="json")
    assert "targets" not in dumped
    assert "holds" not in dumped
    assert parse_sweep_spec(dumped) == spec


def test_grid_schema_supports_3d_cartesian_expansion_and_holds() -> None:
    axle = load_geometry(DATA_DIR / "axle_geometry.yaml")
    raw = {
        "version": 1,
        "steps": 2,
        "axes": [
            {
                "name": "left_bump",
                "targets": [
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "side": "left",
                        "direction": {"axis": "z"},
                        "values": [-10.0, 10.0],
                    }
                ],
            },
            {
                "name": "right_bump",
                "steps": 3,
                "targets": [
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "side": "right",
                        "direction": {"axis": "z"},
                        "start": -10.0,
                        "stop": 10.0,
                    }
                ],
            },
            {
                "name": "steer",
                "targets": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "start": -5.0,
                        "stop": 5.0,
                    }
                ],
            },
        ],
    }

    spec = parse_sweep_spec(raw)
    assert spec.n_steps == 12

    sweep = build_sweep(raw, axle)
    assert sweep.grid is not None
    assert sweep.grid.shape == (2, 3, 2)
    assert sweep.grid.axis_names == ("left_bump", "right_bump", "steer")
    assert sweep.n_steps == 12

    # Check canonical row-major order (axis 0 slowest, axis 2 fastest).
    expected_left = [-10.0] * 6 + [10.0] * 6
    expected_right = [-10.0, -10.0, 0.0, 0.0, 10.0, 10.0] * 2
    expected_steer = [-5.0, 5.0] * 6
    assert [t.value for t in sweep.target_sweeps[0]] == pytest.approx(expected_left)
    assert [t.value for t in sweep.target_sweeps[1]] == pytest.approx(expected_right)
    assert [t.value for t in sweep.target_sweeps[2]] == pytest.approx(expected_steer)


def test_grid_schema_supports_explicit_holds() -> None:
    axle = load_geometry(DATA_DIR / "axle_geometry.yaml")
    raw = {
        "version": 1,
        "axes": [
            {
                "name": "left_bump",
                "targets": [
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "side": "left",
                        "direction": {"axis": "z"},
                        "values": [-10.0, 0.0, 10.0],
                    }
                ],
            },
            {
                "name": "steer",
                "targets": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "values": [-5.0, 5.0],
                    }
                ],
            },
        ],
        "holds": [
            {
                "type": "point",
                "point": "wheel_center",
                "side": "right",
                "direction": {"axis": "z"},
                "hold": True,
            }
        ],
    }

    spec = parse_sweep_spec(raw)
    dumped = spec.model_dump(mode="json")
    assert "holds" in dumped
    assert parse_sweep_spec(dumped) == spec

    sweep = build_sweep(raw, axle)
    assert sweep.grid is not None
    assert sweep.grid.shape == (3, 2)
    assert len(sweep.hold.coordinates) == 1

    states, _stats = solve_sweep(axle, sweep)
    right_coord = sweep.hold.coordinates[0]
    ref_right_z = right_coord.measure(axle.initial_state().positions)
    assert [right_coord.measure(s.positions) for s in states] == pytest.approx(
        [ref_right_z] * 6, abs=1e-5
    )


def test_grid_schema_validation_rejects_invalid_definitions() -> None:
    corner = load_geometry(DATA_DIR / "geometry.yaml")

    # Mixing targets and axes.
    with pytest.raises(ValueError, match=r"cannot specify both 'targets' and 'axes'"):
        parse_sweep_spec(
            {
                "targets": [
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "direction": {"axis": "z"},
                        "values": [0.0],
                    }
                ],
                "axes": [
                    {
                        "name": "bump",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "direction": {"axis": "z"},
                                "values": [0.0],
                            }
                        ],
                    }
                ],
            }
        )

    # Mixing targets and holds.
    with pytest.raises(ValueError, match=r"cannot combine 'targets' with 'holds'"):
        parse_sweep_spec(
            {
                "targets": [
                    {
                        "type": "point",
                        "point": "wheel_center",
                        "direction": {"axis": "z"},
                        "values": [0.0],
                    }
                ],
                "holds": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "hold": True,
                    }
                ],
            }
        )

    # Duplicate axis names.
    with pytest.raises(ValueError, match=r"Duplicate sweep axis name 'bump'"):
        parse_sweep_spec(
            {
                "axes": [
                    {
                        "name": "bump",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "direction": {"axis": "z"},
                                "values": [0.0],
                            }
                        ],
                    },
                    {
                        "name": "bump",
                        "targets": [
                            {
                                "type": "actuator_position",
                                "actuator": "rack",
                                "direction": {"axis": "y"},
                                "values": [0.0],
                            }
                        ],
                    },
                ]
            }
        )

    # Invalid axis name (uppercase / hyphen).
    with pytest.raises(ValueError, match=r"lowercase snake_case"):
        parse_sweep_spec(
            {
                "axes": [
                    {
                        "name": "Bump-Axis",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "direction": {"axis": "z"},
                                "values": [0.0],
                            }
                        ],
                    }
                ]
            }
        )

    # Hold inside an axis.
    with pytest.raises(ValueError, match=r"cannot contain held targets"):
        parse_sweep_spec(
            {
                "axes": [
                    {
                        "name": "bump",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "direction": {"axis": "z"},
                                "hold": True,
                            }
                        ],
                    }
                ]
            }
        )

    # Non-held entry inside holds.
    with pytest.raises(
        ValueError, match=r"Every entry in 'holds' must set 'hold: true'"
    ):
        parse_sweep_spec(
            {
                "axes": [
                    {
                        "name": "bump",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "direction": {"axis": "z"},
                                "values": [0.0],
                            }
                        ],
                    }
                ],
                "holds": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "values": [0.0],
                    }
                ],
            }
        )

    # Duplicate scalar coordinate across axes.
    with pytest.raises(ValueError, match=r"drive or hold the same"):
        build_sweep(
            {
                "axes": [
                    {
                        "name": "bump_a",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "side": "left",
                                "direction": {"axis": "z"},
                                "values": [0.0, 5.0],
                            }
                        ],
                    },
                    {
                        "name": "bump_b",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "side": "left",
                                "direction": {"axis": "z"},
                                "values": [0.0, 5.0],
                            }
                        ],
                    },
                ],
                "holds": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "hold": True,
                    }
                ],
            },
            corner,
        )

    # Missing steering rack actuator on steered suspension.
    with pytest.raises(ValueError, match=r"steering rack"):
        build_sweep(
            {
                "axes": [
                    {
                        "name": "bump",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "side": "left",
                                "direction": {"axis": "z"},
                                "values": [-10.0, 10.0],
                            }
                        ],
                    }
                ]
            },
            corner,
        )

    # Empty / missing definitions.
    with pytest.raises(ValueError, match=r"either 'targets' or 'axes'"):
        parse_sweep_spec({})
    with pytest.raises(ValueError, match=r"either 'targets' or 'axes'"):
        parse_sweep_spec({"targets": []})
    with pytest.raises(ValueError, match=r"at least one axis"):
        parse_sweep_spec({"axes": []})
    with pytest.raises(ValueError, match=r"only be used with grid sweep 'axes'"):
        parse_sweep_spec(
            {
                "holds": [
                    {
                        "type": "actuator_position",
                        "actuator": "rack",
                        "direction": {"axis": "y"},
                        "hold": True,
                    }
                ]
            }
        )

    # Mismatched target lengths within one axis.
    with pytest.raises(ValueError, match=r"all targets must have the same length"):
        build_sweep(
            {
                "axes": [
                    {
                        "name": "roll",
                        "targets": [
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "side": "left",
                                "direction": {"axis": "z"},
                                "values": [-10.0, 10.0],
                            },
                            {
                                "type": "point",
                                "point": "wheel_center",
                                "side": "right",
                                "direction": {"axis": "z"},
                                "values": [-10.0, 0.0, 10.0],
                            },
                        ],
                    }
                ]
            },
            load_geometry(DATA_DIR / "axle_geometry.yaml"),
        )


def test_unsteered_axle_grid_ignores_explicit_rack_hold() -> None:
    axle = load_geometry(DATA_DIR / "trailing_arm_axle_geometry.yaml")
    sweep = build_sweep(
        {
            "axes": [
                {
                    "name": "left_bump",
                    "targets": [
                        {
                            "type": "point",
                            "point": "wheel_center",
                            "side": "left",
                            "direction": {"axis": "z"},
                            "values": [-5.0, 5.0],
                        }
                    ],
                },
                {
                    "name": "right_bump",
                    "targets": [
                        {
                            "type": "point",
                            "point": "wheel_center",
                            "side": "right",
                            "direction": {"axis": "z"},
                            "values": [-5.0, 5.0],
                        }
                    ],
                },
            ],
            "holds": [
                {
                    "type": "actuator_position",
                    "actuator": "rack",
                    "direction": {"axis": "y"},
                    "hold": True,
                }
            ],
        },
        axle,
    )

    assert sweep.grid is not None
    assert sweep.grid.shape == (2, 2)
    assert sweep.hold.coordinates == ()
    evaluated = solve_evaluated_sweep(axle, sweep)
    assert len(evaluated.states) == 4
    assert evaluated.diagnostics == []


# ---------------------------------------------------------------------------
# Corner 2D bump x steer sweep
# ---------------------------------------------------------------------------


def test_corner_2d_bump_steer_grid_sweep_solves_cleanly() -> None:
    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    bump_vals = np.linspace(-25.0, 25.0, 5)
    steer_vals = np.linspace(-20.0, 20.0, 5)
    sweep = build_sweep(
        _corner_bump_steer_grid_dict(
            bump_steps=5,
            steer_steps=5,
            bump_range=(-25.0, 25.0),
            steer_range=(-20.0, 20.0),
        ),
        suspension,
    )

    assert sweep.grid is not None
    assert sweep.grid.shape == (5, 5)
    assert sweep.n_steps == 25

    evaluated = solve_evaluated_sweep(suspension, sweep)
    assert len(evaluated.states) == 25
    assert evaluated.diagnostics == []
    assert evaluated.metrics.derivative_error is None
    assert evaluated.metrics.tangent_solve_infos is not None
    assert all(
        not info.rank_deficient for info in evaluated.metrics.tangent_solve_infos
    )

    initial_positions = suspension.initial_state().positions
    bump_coord = sweep.target_sweeps[0][0].coordinate
    steer_coord = sweep.target_sweeps[1][0].coordinate
    base_bump = bump_coord.measure(initial_positions)
    base_steer = steer_coord.measure(initial_positions)

    for step_index, (state, axes) in enumerate(
        zip(evaluated.states, evaluated.steering_response_axes, strict=True)
    ):
        bump_idx, steer_idx = sweep.grid.step_indices(step_index)
        assert bump_coord.measure(state.positions) == pytest.approx(
            base_bump + bump_vals[bump_idx], abs=1e-5
        )
        assert steer_coord.measure(state.positions) == pytest.approx(
            base_steer + steer_vals[steer_idx], abs=1e-5
        )
        assert len(axes) == 1
        assert axes[0].status is SteeringResponseStatus.VALID


# ---------------------------------------------------------------------------
# Axle 2D roll x steer & heave x steer sweeps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("axis_name", "left_range", "right_range"),
    [
        ("roll", (-20.0, 20.0), (20.0, -20.0)),
        ("heave", (-20.0, 20.0), (-20.0, 20.0)),
    ],
)
def test_axle_2d_coupled_steer_grid_sweep(
    axis_name: str,
    left_range: tuple[float, float],
    right_range: tuple[float, float],
) -> None:
    axle = load_geometry(DATA_DIR / "axle_geometry.yaml")
    sweep = build_sweep(
        _axle_coupled_steer_grid_dict(
            axis_name=axis_name,
            left_range=left_range,
            right_range=right_range,
            axis_steps=5,
            steer_steps=5,
            steer_range=(-20.0, 20.0),
        ),
        axle,
    )
    assert sweep.grid is not None
    assert sweep.grid.shape == (5, 5)
    assert sweep.grid.axes[0].parameter_indices == (0, 1)
    assert sweep.grid.axes[1].parameter_indices == (2,)

    evaluated = solve_evaluated_sweep(axle, sweep)
    assert len(evaluated.states) == 25
    assert evaluated.diagnostics == []

    # Verify all targets and coupled ground closure continuity.
    initial_positions = axle.initial_state().positions
    left_coord = sweep.target_sweeps[0][0].coordinate
    right_coord = sweep.target_sweeps[1][0].coordinate
    rack_coord = sweep.target_sweeps[2][0].coordinate
    base_left = left_coord.measure(initial_positions)
    base_right = right_coord.measure(initial_positions)
    base_rack = rack_coord.measure(initial_positions)

    left_vals = np.linspace(left_range[0], left_range[1], 5)
    right_vals = np.linspace(right_range[0], right_range[1], 5)
    steer_vals = np.linspace(-20.0, 20.0, 5)

    for step_index, state in enumerate(evaluated.states):
        row_idx, steer_idx = sweep.grid.step_indices(step_index)
        assert left_coord.measure(state.positions) == pytest.approx(
            base_left + left_vals[row_idx], abs=1e-5
        )
        assert right_coord.measure(state.positions) == pytest.approx(
            base_right + right_vals[row_idx], abs=1e-5
        )
        assert rack_coord.measure(state.positions) == pytest.approx(
            base_rack + steer_vals[steer_idx], abs=1e-5
        )

    # Raw states finalized via evaluate_solved_sweep must match solve_sweep closure.
    raw = solve_grid_sweep(
        initial_state=axle.initial_state(),
        constraints=axle.constraints(),
        sweep_config=sweep,
        derived_manager=DerivedPointsManager(axle.derived_spec()),
        finalize_step=lambda _step, _seed_step, _positions: None,
    )
    assert raw.failures == []
    re_evaluated = evaluate_solved_sweep(axle, sweep, raw.states, raw.solver_stats)
    contact_refs = (
        PointRef(Side.LEFT, PointID.WHEEL_CONTACT_CENTER),
        PointRef(Side.RIGHT, PointID.WHEEL_CONTACT_CENTER),
    )
    for direct_state, reeval_state in zip(
        evaluated.states, re_evaluated.states, strict=True
    ):
        for ref in contact_refs:
            np.testing.assert_allclose(
                reeval_state.get(ref).data,
                direct_state.get(ref).data,
                atol=TEST_TOLERANCE,
            )


# ---------------------------------------------------------------------------
# Neighbor-seeded warm-start & grid-aware continuity diagnostics
# ---------------------------------------------------------------------------


def test_neighbor_seeded_grid_solve_reduces_nfev_and_avoids_wrap_jump_warnings() -> (
    None
):
    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    grid_sweep = build_sweep(
        _corner_bump_steer_grid_dict(
            bump_steps=5,
            steer_steps=7,
            bump_range=(-35.0, 35.0),
            steer_range=(-35.0, 35.0),
        ),
        suspension,
    )
    assert grid_sweep.grid is not None
    flat_sweep = SweepConfig(
        target_sweeps=grid_sweep.target_sweeps,
        hold=grid_sweep.hold,
        suspension_hold_id=grid_sweep.suspension_hold_id,
        grid=None,
    )

    grid_states, grid_stats = solve_sweep(suspension, grid_sweep)
    flat_states, flat_stats = solve_sweep(suspension, flat_sweep)

    assert len(grid_states) == len(flat_states) == 35
    for grid_state, flat_state in zip(grid_states, flat_states, strict=True):
        for point in suspension.free_points():
            np.testing.assert_allclose(
                grid_state.positions[point].data,
                flat_state.positions[point].data,
                atol=1e-4,
            )

    grid_nfev = sum(info.nfev for info in grid_stats)
    flat_nfev = sum(info.nfev for info in flat_stats)
    assert grid_nfev < flat_nfev

    # Naive 1D continuity reports false-positive jump warnings at row wraps,
    # while grid-aware continuity has zero jump warnings.
    flat_diag = diagnose_sweep(suspension, grid_states, grid_stats, grid=None)
    grid_diag = diagnose_sweep(
        suspension, grid_states, grid_stats, grid=grid_sweep.grid
    )
    assert any(issue.category is DiagnosticCategory.JUMP for issue in flat_diag.issues)
    assert not any(
        issue.category is DiagnosticCategory.JUMP for issue in grid_diag.issues
    )


def test_grid_continuity_detects_synthetic_branch_snap() -> None:
    grid = SweepGrid(
        axes=(
            SweepGridAxis(name="bump", size=4, parameter_indices=(0,)),
            SweepGridAxis(name="steer", size=4, parameter_indices=(1,)),
        )
    )
    states: list[SuspensionState] = []
    for step in range(grid.n_steps):
        row, col = grid.step_indices(step)
        x = float(col)
        z = float(row) * 2.0
        if (row, col) == (2, 2):
            z += 50.0  # Synthetic branch snap inside the 2D surface.
        states.append(
            SuspensionState(
                positions={PointID.WHEEL_CENTER: Point3([x, 0.0, z])},
                free_points={PointID.WHEEL_CENTER},
            )
        )
    stats = [SolverInfo(True, 1, 0.0) for _ in states]
    fake_suspension = SimpleNamespace(
        free_points=lambda: (PointID.WHEEL_CENTER,),
        topology_diagnostics=lambda _states, _steps: [],
    )

    diagnostics = diagnose_sweep(fake_suspension, states, stats, grid=grid)  # ty: ignore[invalid-argument-type]
    jump_issues = [
        issue
        for issue in diagnostics.issues
        if issue.category is DiagnosticCategory.JUMP
    ]
    assert jump_issues
    flagged_steps = {issue.step for issue in jump_issues}
    assert grid.flat_index((2, 2)) in flagged_steps


# ---------------------------------------------------------------------------
# Infeasible cells
# ---------------------------------------------------------------------------

# The extreme bump and rack combinations of this grid lock the test corner out;
# each axis stays reachable on its own.
_PARTLY_INFEASIBLE_GRID = _corner_bump_steer_grid_dict(
    bump_steps=5,
    steer_steps=5,
    bump_range=(-180.0, 180.0),
    steer_range=(-120.0, 120.0),
)


def test_infeasible_cells_do_not_discard_the_solved_grid() -> None:
    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    sweep = build_sweep(_PARTLY_INFEASIBLE_GRID, suspension)
    assert sweep.grid is not None

    evaluated = solve_evaluated_sweep(suspension, sweep)

    failed_steps = [failure.step for failure in evaluated.failures]
    assert failed_steps
    assert sorted([*evaluated.steps, *failed_steps]) == list(range(25))
    assert sweep.grid.flat_index((2, 2)) in evaluated.steps
    for failure in evaluated.failures:
        assert not failure.solver_info.converged
        assert failure.solver_info.max_residual > 0.0

    # Solved cells still satisfy their own targets, not a neighbor's.
    initial_positions = suspension.initial_state().positions
    for step, state in zip(evaluated.steps, evaluated.states, strict=True):
        for dimension in sweep.target_sweeps:
            coordinate = dimension[step].coordinate
            assert coordinate.measure(state.positions) == pytest.approx(
                coordinate.measure(initial_positions) + dimension[step].value,
                abs=1e-3,
            )

    # Derivatives survive, and one diagnostic summarizes the missing cells.
    assert evaluated.metrics.derivative_error is None
    convergence_issues = [
        issue
        for issue in evaluated.diagnostics
        if issue.category is DiagnosticCategory.CONVERGENCE
    ]
    assert len(convergence_issues) == 1
    assert convergence_issues[0].step == failed_steps[0]
    assert f"{len(failed_steps)} of 25 grid cells" in convergence_issues[0].message

    # The strict entry point refuses to return a partial grid.
    with pytest.raises(SweepStepError, match=r"grid cells have no acceptable"):
        solve_sweep(suspension, sweep)


def test_infeasible_cells_match_cells_that_fail_from_the_design_state() -> None:
    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    sweep = build_sweep(_PARTLY_INFEASIBLE_GRID, suspension)
    evaluated = solve_evaluated_sweep(suspension, sweep)

    # Neighbor seeding must not reject a cell that solves from the design state.
    for failure in evaluated.failures:
        single_cell = SweepConfig(
            [[dimension[failure.step]] for dimension in sweep.target_sweeps]
        )
        with pytest.raises(SweepStepError):
            solve_sweep(suspension, single_cell)


def test_grid_without_any_feasible_cell_raises() -> None:
    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    sweep = build_sweep(
        _corner_bump_steer_grid_dict(
            bump_steps=2, steer_steps=2, bump_range=(900.0, 1000.0)
        ),
        suspension,
    )
    with pytest.raises(SweepStepError, match=r"No grid cell"):
        solve_evaluated_sweep(suspension, sweep)


def test_ground_closure_failure_rejects_only_its_own_cell() -> None:
    axle = load_geometry(DATA_DIR / "axle_geometry.yaml")
    sweep = build_sweep(
        _axle_coupled_steer_grid_dict(
            axis_name="roll",
            left_range=(-10.0, 10.0),
            right_range=(10.0, -10.0),
            axis_steps=3,
            steer_steps=3,
        ),
        axle,
    )

    def reject_first_cell(
        step: int, _seed_step: int | None, _positions: object
    ) -> None:
        if step == 0:
            raise ValueError("synthetic closure failure")

    solution = solve_grid_sweep(
        initial_state=axle.initial_state(),
        constraints=axle.constraints(),
        sweep_config=sweep,
        derived_manager=DerivedPointsManager(axle.derived_spec()),
        finalize_step=reject_first_cell,
    )
    assert solution.steps == list(range(1, 9))
    assert [failure.step for failure in solution.failures] == [0]
    assert "synthetic closure failure" in solution.failures[0].message


def test_analysis_and_exports_keep_infeasible_cells_as_empty_rows(
    tmp_path: Path,
) -> None:
    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    sweep = build_sweep(_PARTLY_INFEASIBLE_GRID, suspension)
    analysis = analyze_sweep(suspension, sweep)

    assert [frame.index for frame in analysis.frames] == list(range(25))
    failed_steps = {
        frame.index for frame in analysis.frames if not frame.solver.converged
    }
    assert failed_steps
    for frame in analysis.frames:
        assert bool(frame.positions) == (frame.index not in failed_steps)
        assert bool(frame.metrics) == (frame.index not in failed_steps)
        assert frame.grid_indices is not None

    # Requested values fill the gaps, so each axis stays regular.
    bump_values, steer_values = (
        np.reshape(parameter.values, (5, 5)) for parameter in analysis.sweep_parameters
    )
    np.testing.assert_allclose(bump_values - bump_values[:, :1], 0.0, atol=1e-3)
    np.testing.assert_allclose(steer_values - steer_values[:1, :], 0.0, atol=1e-3)

    sweep_path = tmp_path / "grid.yaml"
    sweep_path.write_text(yaml.safe_dump(_PARTLY_INFEASIBLE_GRID), encoding="utf-8")
    for name in ("grid.parquet", "grid.csv"):
        run_sweep_files(DATA_DIR / "geometry.yaml", sweep_path, tmp_path / name)
    table = pq.read_table(tmp_path / "grid.parquet")
    assert table.num_rows == 25
    rows = table.to_pylist()
    for row in rows:
        failed = row["step_index"] in failed_steps
        assert row["solver_converged"] is not failed
        assert (row["camber"] is None) == failed
        assert (row["wheel_center_z"] is None) == failed
        assert row["target_wheel_center_z"] is not None
    csv_lines = (tmp_path / "grid.csv").read_text(encoding="utf-8").splitlines()
    csv_rows = list(
        csv.DictReader(line for line in csv_lines if not line.startswith("#"))
    )
    assert len(csv_rows) == 25
    assert {
        int(row["step_index"]) for row in csv_rows if row["camber"] == ""
    } == failed_steps


# ---------------------------------------------------------------------------
# Structured analysis & CLI CSV/Parquet export
# ---------------------------------------------------------------------------


def test_analyze_sweep_exposes_grid_metadata_and_frame_indices() -> None:
    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    sweep = build_sweep(
        _corner_bump_steer_grid_dict(bump_steps=3, steer_steps=4),
        suspension,
    )
    assert sweep.grid is not None

    analysis = analyze_sweep(suspension, sweep)
    assert analysis.grid is not None
    assert analysis.grid.shape == (3, 4)
    assert [
        (axis.name, axis.size, axis.parameter_indices) for axis in analysis.grid.axes
    ] == [
        ("bump", 3, (0,)),
        ("steer", 4, (1,)),
    ]
    assert len(analysis.frames) == 12
    for frame in analysis.frames:
        assert frame.grid_indices == sweep.grid.step_indices(frame.index)

    # Confirm 1D analysis keeps grid metadata as None.
    flat_sweep = replace(sweep, grid=None)
    flat_analysis = analyze_sweep(suspension, flat_sweep)
    assert flat_analysis.grid is None
    assert all(frame.grid_indices is None for frame in flat_analysis.frames)


def test_cli_export_writes_grid_index_columns_and_metadata_to_csv_and_parquet(
    tmp_path: Path,
) -> None:
    geometry_path = DATA_DIR / "geometry.yaml"
    sweep_path = tmp_path / "grid_sweep.yaml"
    sweep_data = _corner_bump_steer_grid_dict(bump_steps=3, steer_steps=4)
    sweep_path.write_text(yaml.safe_dump(sweep_data), encoding="utf-8")

    csv_path = tmp_path / "grid_out.csv"
    parquet_path = tmp_path / "grid_out.parquet"

    run_sweep_files(geometry_path, sweep_path, csv_path)
    run_sweep_files(geometry_path, sweep_path, parquet_path)

    # Inspect CSV metadata comments and rows.
    csv_comments: dict[str, str] = {}
    csv_data_lines: list[str] = []
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            stripped = line[1:].strip()
            if ": " in stripped:
                key, value = stripped.split(": ", 1)
                csv_comments[key] = value
        else:
            csv_data_lines.append(line)

    assert json.loads(csv_comments[MetadataKey.GRID_AXES.value]) == ["bump", "steer"]
    assert json.loads(csv_comments[MetadataKey.GRID_SHAPE.value]) == [3, 4]

    reader = csv.DictReader(csv_data_lines)
    assert reader.fieldnames is not None
    assert reader.fieldnames[:3] == [
        "step_index",
        "grid_bump_index",
        "grid_steer_index",
    ]
    csv_rows = list(reader)
    assert len(csv_rows) == 12
    expected_pairs = [(r, c) for r in range(3) for c in range(4)]
    assert [
        (int(row["grid_bump_index"]), int(row["grid_steer_index"])) for row in csv_rows
    ] == expected_pairs

    # Inspect Parquet schema, types, metadata, and values.
    table = pq.read_table(parquet_path)
    assert table.column_names[:3] == [
        "step_index",
        "grid_bump_index",
        "grid_steer_index",
    ]
    assert table.schema.field("grid_bump_index").type == pa.int64()
    assert table.schema.field("grid_steer_index").type == pa.int64()

    parquet_meta = json.loads(table.schema.metadata[METADATA_KEY].decode("utf-8"))
    assert json.loads(parquet_meta[MetadataKey.GRID_AXES.value]) == ["bump", "steer"]
    assert json.loads(parquet_meta[MetadataKey.GRID_SHAPE.value]) == [3, 4]

    bump_col = table.column("grid_bump_index").to_pylist()
    steer_col = table.column("grid_steer_index").to_pylist()
    assert list(zip(bump_col, steer_col, strict=True)) == expected_pairs
    assert table.column_names == list(reader.fieldnames)
    for col_name in ("target_wheel_center_z", "target_rack", "wheel_center_z"):
        np.testing.assert_allclose(
            [float(row[col_name]) for row in csv_rows],
            table.column(col_name).to_pylist(),
            atol=TEST_TOLERANCE,
        )

    # Confirm 1D export remains free of grid columns and grid metadata.
    csv_1d = tmp_path / "flat_out.csv"
    parquet_1d = tmp_path / "flat_out.parquet"
    run_sweep_files(geometry_path, DATA_DIR / "sweep.yaml", csv_1d)
    run_sweep_files(geometry_path, DATA_DIR / "sweep.yaml", parquet_1d)

    flat_table = pq.read_table(parquet_1d)
    assert not any(name.startswith("grid_") for name in flat_table.column_names)
    flat_meta = json.loads(flat_table.schema.metadata[METADATA_KEY].decode("utf-8"))
    assert MetadataKey.GRID_AXES.value not in flat_meta
    assert MetadataKey.GRID_SHAPE.value not in flat_meta
