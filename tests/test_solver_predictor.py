"""Integration tests for sweep solver predictor warm-starting."""

from pathlib import Path

import numpy as np
import pytest

import kinematics.core.solver as solver_module
from kinematics.cli.io.loaders import load_geometry
from kinematics.cli.io.sweep_loader import load_sweep
from kinematics.core.sweep import solve_sweep

DATA_DIR = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    ("geometry_file", "sweep_file"),
    [
        ("axle_geometry_rocker.yaml", "axle_rocker_sweep.yaml"),
        ("geometry.yaml", "sweep.yaml"),
        ("corner_rocker_damper_geometry.yaml", "corner_steer_bump_sweep.yaml"),
    ],
)
def test_predictor_warm_start_reduces_nfev_and_preserves_states(
    monkeypatch: pytest.MonkeyPatch,
    geometry_file: str,
    sweep_file: str,
) -> None:
    suspension = load_geometry(DATA_DIR / geometry_file)
    sweep_config = load_sweep(DATA_DIR / sweep_file, suspension)

    predicted_states, predicted_stats = solve_sweep(suspension, sweep_config)

    monkeypatch.setattr(
        solver_module,
        "_predict_initial_guess",
        lambda _computer, _x_prev2, x_prev1, *_rest: x_prev1,
    )
    baseline_states, baseline_stats = solve_sweep(suspension, sweep_config)

    assert sum(stat.nfev for stat in predicted_stats) <= sum(
        stat.nfev for stat in baseline_stats
    )
    assert len(predicted_states) == len(baseline_states)
    for predicted_state, baseline_state in zip(
        predicted_states,
        baseline_states,
        strict=True,
    ):
        for point_id in baseline_state.positions:
            np.testing.assert_allclose(
                predicted_state.positions[point_id].data,
                baseline_state.positions[point_id].data,
                rtol=0.0,
                atol=1e-9,
            )
