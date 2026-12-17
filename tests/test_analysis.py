"""Tests for the structured high-level analysis API."""

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import yaml

from kinematics.cli.io.loaders import load_geometry
from kinematics.cli.io.sweep_loader import load_sweep
from kinematics.core.analysis import (
    ReferenceCondition,
    _setup_reference,
    analyze_evaluated_sweep,
    analyze_solved_sweep,
    analyze_sweep,
    initial_pose,
    sweep_parameters,
)
from kinematics.core.coordinates import CoordinateAxis, PointCoordinate
from kinematics.core.enums import Axis, PointID, Scope, TargetValueMode
from kinematics.core.input import build_suspension
from kinematics.core.metrics.main import AxleMetricRows, flatten_metric_rows
from kinematics.core.sweep import (
    compute_sweep_metrics,
    solve_evaluated_sweep,
    solve_sweep,
)
from kinematics.core.targeting import SweepConfig

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def corner_analysis():
    suspension = load_geometry(DATA_DIR / "corner_strut_geometry.yaml")
    sweep = load_sweep(DATA_DIR / "sweep.yaml", suspension)
    return analyze_sweep(suspension, sweep)


@pytest.fixture(scope="module")
def axle_analysis():
    suspension = load_geometry(DATA_DIR / "axle_geometry_rocker.yaml")
    sweep = load_sweep(DATA_DIR / "axle_rocker_sweep.yaml", suspension)
    return analyze_sweep(suspension, sweep)


def test_corner_analysis_is_complete_and_structured(corner_analysis) -> None:
    assert corner_analysis.steps == len(corner_analysis.frames) > 0
    assert corner_analysis.locations == []
    assert corner_analysis.corner_metric_keys == []
    first = corner_analysis.frames[0]
    assert "wheel_center" in first.positions
    assert first.metrics
    assert first.corner_metrics == {}
    assert first.world_space is None
    assert first.solver.converged
    assert "setup" in corner_analysis.references
    assert list(corner_analysis.references["setup"].metrics) == (
        corner_analysis.metric_keys
    )


def test_axle_metrics_keep_corner_location_structural(axle_analysis) -> None:
    assert axle_analysis.locations == ["left", "right"]
    assert axle_analysis.corner_metric_keys
    frame = axle_analysis.frames[0]
    assert set(frame.corner_metrics) == {"left", "right"}
    assert all(frame.corner_metrics.values())
    assert frame.metrics
    assert frame.world_space is not None
    assert "ride_height_change" in frame.metrics
    assert not any(key.startswith("ground_") for key in frame.metrics)
    assert not any(key.endswith("_left") for key in frame.corner_metrics["left"])
    assert set(axle_analysis.references["setup"].corner_metrics) == {
        "left",
        "right",
    }
    expected_metadata = set(axle_analysis.corner_metric_keys) | set(
        axle_analysis.metric_keys
    )
    assert {display.key for display in axle_analysis.metric_display} == (
        expected_metadata
    )


def test_axle_metric_rows_flatten_only_at_export_boundary() -> None:
    suspension = load_geometry(DATA_DIR / "axle_geometry_rocker.yaml")
    sweep = load_sweep(DATA_DIR / "axle_rocker_sweep.yaml", suspension)
    states, _ = solve_sweep(suspension, sweep)
    row = compute_sweep_metrics(suspension, sweep, states).rows[0]
    assert isinstance(row, AxleMetricRows)
    flat = flatten_metric_rows(row.axle, row.corners)
    assert any(key.endswith("_left") for key in flat)
    assert any(key.endswith("_right") for key in flat)


def test_sweep_parameters_preserve_side_and_axis() -> None:
    suspension = load_geometry(DATA_DIR / "axle_geometry_rocker.yaml")
    sweep = load_sweep(DATA_DIR / "axle_rocker_sweep.yaml", suspension)
    parameters = {(p.point, p.axis, p.side) for p in sweep_parameters(sweep)}
    assert ("left_wheel_center", "z", "left") in parameters
    assert ("right_wheel_center", "z", "right") in parameters


def test_initial_pose_contains_display_geometry() -> None:
    suspension = load_geometry(DATA_DIR / "corner_strut_geometry.yaml")
    pose = initial_pose(suspension)
    assert "wheel_center" in pose.positions
    assert pose.wheel is not None
    assert pose.elements
    assert pose.wheel_references


def test_analyze_solved_sweep_rejects_mismatched_solver_stats() -> None:
    suspension = load_geometry(DATA_DIR / "corner_strut_geometry.yaml")
    sweep = load_sweep(DATA_DIR / "sweep.yaml", suspension)
    states, solver_stats = solve_sweep(suspension, sweep)

    with pytest.raises(ValueError, match="counts must match"):
        analyze_solved_sweep(suspension, sweep, states, solver_stats[:-1])


def test_evaluated_sweep_rejects_mismatched_metric_rows() -> None:
    suspension = load_geometry(DATA_DIR / "corner_strut_geometry.yaml")
    sweep = load_sweep(DATA_DIR / "sweep.yaml", suspension)
    evaluated = solve_evaluated_sweep(suspension, sweep)

    with pytest.raises(ValueError, match="metric counts must match"):
        replace(
            evaluated,
            metrics=replace(evaluated.metrics, rows=evaluated.metrics.rows[:-1]),
        )


def test_tangent_failure_is_visible_without_losing_metrics(monkeypatch) -> None:
    import kinematics.core.sweep as main

    def fail_tangents(*_args, **_kwargs):
        raise RuntimeError("synthetic tangent failure")

    monkeypatch.setattr(main, "compute_sweep_tangents", fail_tangents)
    suspension = load_geometry(DATA_DIR / "corner_strut_geometry.yaml")
    sweep = load_sweep(DATA_DIR / "sweep.yaml", suspension)
    analysis = analyze_sweep(suspension, sweep)
    assert all(frame.metrics for frame in analysis.frames)
    issues = [
        issue for issue in analysis.diagnostics if issue.category == "derivatives"
    ]
    assert len(issues) == 1
    assert issues[0].severity == "warning"
    assert "synthetic tangent failure" in issues[0].message


def test_diagnostic_failure_is_advisory(monkeypatch) -> None:
    import kinematics.core.sweep as sweep_module

    def fail_diagnostics(*_args, **_kwargs):
        raise RuntimeError("synthetic diagnostic failure")

    monkeypatch.setattr(sweep_module, "diagnose_sweep", fail_diagnostics)
    suspension = load_geometry(DATA_DIR / "corner_strut_geometry.yaml")
    sweep = load_sweep(DATA_DIR / "sweep.yaml", suspension)
    analysis = analyze_sweep(suspension, sweep)
    assert analysis.frames
    issues = [
        issue for issue in analysis.diagnostics if issue.category == "diagnostics"
    ]
    assert len(issues) == 1
    assert "synthetic diagnostic failure" in issues[0].message


def test_setup_reference_failure_is_visible(monkeypatch) -> None:
    import kinematics.core.analysis as analysis_module

    suspension = load_geometry(DATA_DIR / "corner_strut_geometry.yaml")
    sweep = load_sweep(DATA_DIR / "sweep.yaml", suspension)
    evaluated = solve_evaluated_sweep(suspension, sweep)

    def fail_reference(*_args, **_kwargs):
        raise RuntimeError("synthetic reference failure")

    monkeypatch.setattr(
        analysis_module,
        "solve_sweep",
        fail_reference,
    )
    analysis = analyze_evaluated_sweep(suspension, sweep, evaluated)

    assert "setup" not in analysis.references
    issues = [issue for issue in analysis.diagnostics if issue.category == "reference"]
    assert len(issues) == 1
    assert "synthetic reference failure" in issues[0].message


def _assert_reference_matches(
    actual: ReferenceCondition,
    expected: ReferenceCondition,
) -> None:
    assert actual.label == expected.label
    assert actual.positions.keys() == expected.positions.keys()
    for key, expected_pos in expected.positions.items():
        assert actual.positions[key] == pytest.approx(expected_pos, rel=0.0, abs=1e-8)
    assert list(actual.metrics) == list(expected.metrics)
    for key, expected_value in expected.metrics.items():
        if expected_value is None:
            assert actual.metrics[key] is None
        else:
            assert actual.metrics[key] == pytest.approx(
                expected_value,
                rel=1e-7,
                abs=1e-8,
            )
    assert actual.corner_metrics.keys() == expected.corner_metrics.keys()
    for side, expected_row in expected.corner_metrics.items():
        actual_row = actual.corner_metrics[side]
        assert list(actual_row) == list(expected_row)
        for key, expected_value in expected_row.items():
            if expected_value is None:
                assert actual_row[key] is None
            else:
                assert actual_row[key] == pytest.approx(
                    expected_value,
                    rel=1e-7,
                    abs=1e-8,
                )


def test_setup_reference_reuses_matching_sweep_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kinematics.core.analysis as analysis_module

    suspension = load_geometry(DATA_DIR / "axle_geometry_rocker.yaml")
    sweep = load_sweep(DATA_DIR / "axle_rocker_sweep.yaml", suspension)
    evaluated = solve_evaluated_sweep(suspension, sweep)
    expected_reference, expected_issue = _setup_reference(
        suspension,
        sweep,
        suspension.assembly(),
    )
    assert expected_reference is not None
    assert expected_issue is None

    def forbid_redundant_solve(*_args, **_kwargs):
        raise AssertionError("Expected matching sweep frame to be reused")

    monkeypatch.setattr(analysis_module, "solve_sweep", forbid_redundant_solve)
    monkeypatch.setattr(
        analysis_module,
        "compute_sweep_metrics",
        forbid_redundant_solve,
    )

    analysis = analyze_evaluated_sweep(suspension, sweep, evaluated)
    assert "setup" in analysis.references
    _assert_reference_matches(analysis.references["setup"], expected_reference)


def test_setup_reference_reuse_matches_separate_solve_with_length_shims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kinematics.core.analysis as analysis_module

    data = cast(
        "dict[str, object]",
        yaml.safe_load(
            (DATA_DIR / "corner_rocker_damper_geometry.yaml").read_text(
                encoding="utf-8"
            )
        ),
    )
    config = cast("dict[str, object]", data["config"])
    config["pushrod_shim"] = {"design_thickness": 0.0, "setup_thickness": 2.0}
    config["toe_shim"] = {"design_thickness": 1.0, "setup_thickness": 2.5}
    suspension = build_suspension(data)

    wheel_z = PointCoordinate(
        PointID.WHEEL_CENTER, CoordinateAxis(Axis.Z), Scope.CORNER
    )
    rack = suspension.steering_actuator_coordinate()
    assert rack is not None
    sweep = SweepConfig(
        [
            [
                wheel_z.target(offset, TargetValueMode.RELATIVE)
                for offset in (-10.0, 0.0, 10.0)
            ],
            [rack.target(0.0, TargetValueMode.RELATIVE) for _ in range(3)],
        ]
    )
    evaluated = solve_evaluated_sweep(suspension, sweep)
    expected_reference, expected_issue = _setup_reference(
        suspension,
        sweep,
        suspension.assembly(),
    )
    assert expected_reference is not None
    assert expected_issue is None

    def forbid_redundant_solve(*_args, **_kwargs):
        raise AssertionError("Expected matching shimmed sweep frame to be reused")

    monkeypatch.setattr(analysis_module, "solve_sweep", forbid_redundant_solve)
    analysis = analyze_evaluated_sweep(suspension, sweep, evaluated)

    assert "setup" in analysis.references
    _assert_reference_matches(analysis.references["setup"], expected_reference)


def test_setup_reference_reuse_handles_absolute_match_and_missing_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kinematics.core.analysis as analysis_module

    suspension = load_geometry(DATA_DIR / "geometry.yaml")
    initial_z = float(
        suspension.initial_state().positions[PointID.WHEEL_CENTER][Axis.Z]
    )
    wheel_z = PointCoordinate(
        PointID.WHEEL_CENTER, CoordinateAxis(Axis.Z), Scope.CORNER
    )
    rack = suspension.steering_actuator_coordinate()
    assert rack is not None
    initial_rack = float(rack.measure(suspension.initial_state().positions))

    absolute_with_zero = SweepConfig(
        [
            [
                wheel_z.target(initial_z - 10.0, TargetValueMode.ABSOLUTE),
                wheel_z.target(initial_z, TargetValueMode.ABSOLUTE),
                wheel_z.target(initial_z + 10.0, TargetValueMode.ABSOLUTE),
            ],
            [rack.target(initial_rack, TargetValueMode.ABSOLUTE) for _ in range(3)],
        ]
    )
    evaluated_abs = solve_evaluated_sweep(suspension, absolute_with_zero)
    expected_abs, _ = _setup_reference(
        suspension,
        absolute_with_zero,
        suspension.assembly(),
    )
    assert expected_abs is not None

    def forbid_solve(*_args, **_kwargs):
        raise AssertionError("Expected matching absolute frame to be reused")

    monkeypatch.setattr(analysis_module, "solve_sweep", forbid_solve)
    analysis_abs = analyze_evaluated_sweep(
        suspension,
        absolute_with_zero,
        evaluated_abs,
    )
    _assert_reference_matches(analysis_abs.references["setup"], expected_abs)

    # Without a zero frame in the sweep, _setup_reference must fall back to solve_sweep.
    monkeypatch.undo()
    without_zero = SweepConfig(
        [
            [
                wheel_z.target(-15.0, TargetValueMode.RELATIVE),
                wheel_z.target(-5.0, TargetValueMode.RELATIVE),
            ],
            [rack.target(0.0, TargetValueMode.RELATIVE) for _ in range(2)],
        ]
    )
    evaluated_no_zero = solve_evaluated_sweep(suspension, without_zero)
    solve_calls = 0
    original_solve = analysis_module.solve_sweep

    def counted_solve(*args, **kwargs):
        nonlocal solve_calls
        solve_calls += 1
        return original_solve(*args, **kwargs)

    monkeypatch.setattr(analysis_module, "solve_sweep", counted_solve)
    analysis_no_zero = analyze_evaluated_sweep(
        suspension,
        without_zero,
        evaluated_no_zero,
    )
    assert solve_calls == 1
    assert "setup" in analysis_no_zero.references
