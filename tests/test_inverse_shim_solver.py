"""Tests for the inverse static setup-shim solver."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest
import yaml

from kinematics.core.analysis import initial_pose
from kinematics.core.enums import Axis, PointID
from kinematics.core.input import build_suspension
from kinematics.core.primitives.geometry import Direction3, Point3
from kinematics.core.primitives.point_ref import PointRef, Side
from kinematics.core.schema.config import (
    CamberShimConfig,
    CornerConfig,
    LengthShimConfig,
)
from kinematics.core.setup_solver import (
    AxleShimSolution,
    CornerSetupTarget,
    InverseShimConfig,
    ShimBounds,
    ShimSolution,
    apply_axle_setup,
    apply_corner_setup,
    solve_axle_shim_setup,
    solve_corner_shim_setup,
)
from kinematics.core.static_setup import solve_static_setup
from kinematics.core.suspensions.axle import AxleSuspension
from kinematics.core.suspensions.corner import (
    CornerSuspension,
    DoubleWishboneSuspension,
    MacPhersonSuspension,
    MultiLinkSuspension,
    TrailingArmSuspension,
)

DATA_DIR = Path(__file__).parent / "data"


def _load_yaml(filename: str) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        yaml.safe_load((DATA_DIR / filename).read_text(encoding="utf-8")),
    )


def _load_corner(filename: str) -> CornerSuspension:
    suspension = build_suspension(_load_yaml(filename))
    assert isinstance(suspension, CornerSuspension)
    return suspension


def _load_axle(filename: str) -> AxleSuspension:
    suspension = build_suspension(_load_yaml(filename))
    assert isinstance(suspension, AxleSuspension)
    return suspension


def _default_camber_shim(
    design_thickness: float = 30.0,
    setup_thickness: float = 30.0,
) -> CamberShimConfig:
    """Build a camber-shim face definition matching the double-wishbone UBJ."""
    return CamberShimConfig(
        shim_face_point_a=Point3([-25.0, 750.0, 510.0]),
        shim_face_point_b=Point3([-25.0, 750.0, 490.0]),
        shim_face_normal=Direction3([0.0, 1.0, 0.0]),
        design_thickness=design_thickness,
        setup_thickness=setup_thickness,
    )


def _forward_corner_metrics(
    design: CornerSuspension,
    corner_config: CornerConfig,
) -> tuple[float, float, float]:
    """Apply shims and measure static (camber_deg, toe_deg, wheel_travel_mm)."""
    shimmed = apply_corner_setup(design, corner_config)
    pose = initial_pose(shimmed)
    design_wc_z = float(design.initial_state().positions[PointID.WHEEL_CENTER][Axis.Z])
    wheel_travel_mm = pose.positions["wheel_center"][2] - design_wc_z

    # Reconstruct state from initial_pose via solve to compute exact catalog metrics.
    state = solve_static_setup(shimmed)
    metrics = shimmed.compute_state_metrics(state)
    camber = metrics["camber"]
    toe = metrics["toe_angle"]
    assert camber is not None and toe is not None
    return float(camber), float(toe), float(wheel_travel_mm)


def _forward_axle_metrics(
    design: AxleSuspension,
    left_config: CornerConfig,
    right_config: CornerConfig | None = None,
) -> dict[Side, tuple[float, float, float]]:
    """Apply axle shims and measure static (camber, toe, wheel_travel) per side."""
    shimmed = apply_axle_setup(design, left_config, right_config)
    state = solve_static_setup(shimmed)
    rows = shimmed.compute_state_metrics(state)
    result: dict[Side, tuple[float, float, float]] = {}
    for side in (Side.LEFT, Side.RIGHT):
        design_wc_z = float(
            design.corners[side].initial_state().positions[PointID.WHEEL_CENTER][Axis.Z]
        )
        current_wc_z = float(
            state.positions[PointRef(side, PointID.WHEEL_CENTER)][Axis.Z]
        )
        camber = rows.corners[side]["camber"]
        toe = rows.corners[side]["toe_angle"]
        assert camber is not None and toe is not None
        result[side] = (float(camber), float(toe), current_wc_z - design_wc_z)
    return result


def _make_multi_link_pushrod_corner() -> MultiLinkSuspension:
    """Build a multi-link corner with pushrod-rocker actuation and coilover."""
    data = _load_yaml("multi_link_geometry.yaml")
    data["actuation"] = {"type": "pushrod_rocker", "mount": "upright"}
    data["spring"] = {"type": "coilover"}
    hardpoints = cast("dict[str, object]", data["hardpoints"])
    hardpoints["pushrod_outboard"] = {"x": 0.0, "y": 760.0, "z": 240.0}
    hardpoints["pushrod_inboard"] = {"x": 0.0, "y": 400.0, "z": 480.0}
    hardpoints["rocker_axis_a"] = {"x": 100.0, "y": 400.0, "z": 430.0}
    hardpoints["rocker_axis_b"] = {"x": -100.0, "y": 400.0, "z": 430.0}
    hardpoints["strut_bottom"] = {"x": 0.0, "y": 360.0, "z": 450.0}
    hardpoints["strut_top"] = {"x": 0.0, "y": 200.0, "z": 480.0}
    suspension = build_suspension(data)
    assert isinstance(suspension, MultiLinkSuspension)
    return suspension


# ---------------------------------------------------------------------------
# Round-trip accuracy: single corners
# ---------------------------------------------------------------------------


def test_double_wishbone_direct_toe_only_round_trip() -> None:
    design = _load_corner("geometry.yaml")
    assert isinstance(design, DoubleWishboneSuspension)
    assert design.config is not None

    known_toe = 2.75
    known_config = CornerConfig(
        camber_shim=design.config.camber_shim,
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe),
    )
    _, target_toe, _ = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(design, CornerSetupTarget(toe_deg=target_toe))

    assert isinstance(sol, ShimSolution)
    assert sol.converged
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)
    assert sol.camber_shim_thickness_mm == pytest.approx(30.0, abs=1e-12)
    assert sol.pushrod_shim_thickness_mm is None
    assert sol.achieved_toe_deg == pytest.approx(target_toe, abs=1e-4)
    assert abs(sol.residuals["toe_deg"]) < 1e-4
    assert sol.max_residual < 1e-4
    # Input suspension must remain untouched.
    assert design.config.toe_shim is None


def test_double_wishbone_direct_camber_and_toe_coupled_round_trip() -> None:
    design = _load_corner("geometry.yaml")
    assert isinstance(design, DoubleWishboneSuspension)
    assert design.config is not None and design.config.camber_shim is not None

    known_camber = 34.5
    known_toe = -1.8
    known_config = CornerConfig(
        camber_shim=design.config.camber_shim.model_copy(
            update={"setup_thickness": known_camber}
        ),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe),
    )
    target_camber, target_toe, _ = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(camber_deg=target_camber, toe_deg=target_toe),
    )

    assert sol.converged
    assert sol.camber_shim_thickness_mm == pytest.approx(known_camber, abs=1e-4)
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)
    assert sol.achieved_camber_deg == pytest.approx(target_camber, abs=1e-4)
    assert sol.achieved_toe_deg == pytest.approx(target_toe, abs=1e-4)
    assert sol.max_residual < 1e-4


def test_double_wishbone_unsteered_toe_link_round_trip() -> None:
    data = _load_yaml("geometry.yaml")
    config = cast("dict[str, object]", data["config"])
    hardpoints = cast("dict[str, object]", data["hardpoints"])
    config["steering"] = {"type": "none"}
    hardpoints["toe_link_inboard"] = hardpoints.pop("trackrod_inboard")
    hardpoints["toe_link_outboard"] = hardpoints.pop("trackrod_outboard")
    design = build_suspension(data)
    assert isinstance(design, DoubleWishboneSuspension)
    assert design.config is not None

    known_toe = 1.65
    known_config = CornerConfig(
        camber_shim=design.config.camber_shim,
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe),
    )
    _, target_toe, _ = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(design, CornerSetupTarget(toe_deg=target_toe))

    assert sol.converged
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)


def test_double_wishbone_pushrod_coilover_pushrod_only_round_trip() -> None:
    design = _load_corner("corner_strut_rocker_geometry.yaml")
    assert isinstance(design, DoubleWishboneSuspension)

    known_pushrod = 4.25
    known_config = CornerConfig(
        pushrod_shim=LengthShimConfig(
            design_thickness=0.0,
            setup_thickness=known_pushrod,
        )
    )
    _, _, target_wt = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(design, CornerSetupTarget(wheel_travel_mm=target_wt))

    assert sol.converged
    assert sol.pushrod_shim_thickness_mm == pytest.approx(known_pushrod, abs=1e-4)
    assert sol.achieved_wheel_travel_mm == pytest.approx(target_wt, abs=1e-4)
    assert sol.max_residual < 1e-4


def test_double_wishbone_pushrod_coilover_toe_and_pushrod_round_trip() -> None:
    design = _load_corner("corner_strut_rocker_geometry.yaml")
    assert isinstance(design, DoubleWishboneSuspension)

    known_pushrod = 3.5
    known_toe = -2.2
    known_config = CornerConfig(
        pushrod_shim=LengthShimConfig(
            design_thickness=0.0,
            setup_thickness=known_pushrod,
        ),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe),
    )
    _, target_toe, target_wt = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(toe_deg=target_toe, wheel_travel_mm=target_wt),
    )

    assert sol.converged
    assert sol.pushrod_shim_thickness_mm == pytest.approx(known_pushrod, abs=1e-4)
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)
    assert sol.achieved_toe_deg == pytest.approx(target_toe, abs=1e-4)
    assert sol.achieved_wheel_travel_mm == pytest.approx(target_wt, abs=1e-4)


def test_double_wishbone_pushrod_coilover_full_3dof_round_trip() -> None:
    base = _load_corner("corner_strut_rocker_geometry.yaml")
    design = apply_corner_setup(
        base,
        CornerConfig(camber_shim=_default_camber_shim(30.0, 30.0)),
    )

    known_camber = 34.0
    known_pushrod = 2.8
    known_toe = 1.35
    known_config = CornerConfig(
        camber_shim=_default_camber_shim(30.0, known_camber),
        pushrod_shim=LengthShimConfig(
            design_thickness=0.0,
            setup_thickness=known_pushrod,
        ),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe),
    )
    target_camber, target_toe, target_wt = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(
            camber_deg=target_camber,
            toe_deg=target_toe,
            wheel_travel_mm=target_wt,
        ),
    )

    assert sol.converged
    assert sol.camber_shim_thickness_mm == pytest.approx(known_camber, abs=1e-4)
    assert sol.pushrod_shim_thickness_mm == pytest.approx(known_pushrod, abs=1e-4)
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)
    assert sol.achieved_camber_deg == pytest.approx(target_camber, abs=1e-4)
    assert sol.achieved_toe_deg == pytest.approx(target_toe, abs=1e-4)
    assert sol.achieved_wheel_travel_mm == pytest.approx(target_wt, abs=1e-4)

    # Applying sol.corner_config and evaluating initial_pose matches sol.state exactly.
    applied = apply_corner_setup(design, sol.corner_config)
    pose = initial_pose(applied)
    solved_wc = sol.state.get(PointID.WHEEL_CENTER)
    assert pose.positions["wheel_center"] == pytest.approx(
        (float(solved_wc[Axis.X]), float(solved_wc[Axis.Y]), float(solved_wc[Axis.Z])),
        abs=1e-5,
    )


def test_double_wishbone_pushrod_linear_damper_round_trip() -> None:
    design = _load_corner("corner_rocker_damper_geometry.yaml")
    known_pushrod = -2.4
    known_toe = 1.7
    known_config = CornerConfig(
        pushrod_shim=LengthShimConfig(
            design_thickness=0.0,
            setup_thickness=known_pushrod,
        ),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe),
    )
    _, target_toe, target_wt = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(toe_deg=target_toe, wheel_travel_mm=target_wt),
    )

    assert sol.converged
    assert sol.pushrod_shim_thickness_mm == pytest.approx(known_pushrod, abs=1e-4)
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)


def test_macpherson_toe_only_round_trip() -> None:
    design = _load_corner("macpherson_geometry.yaml")
    assert isinstance(design, MacPhersonSuspension)

    known_toe = -2.35
    known_config = CornerConfig(
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe)
    )
    _, target_toe, _ = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(design, CornerSetupTarget(toe_deg=target_toe))

    assert sol.converged
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)
    assert sol.achieved_toe_deg == pytest.approx(target_toe, abs=1e-4)


def test_multi_link_pushrod_and_toe_round_trip() -> None:
    design = _make_multi_link_pushrod_corner()

    known_pushrod = 3.1
    known_toe = -1.4
    known_config = CornerConfig(
        pushrod_shim=LengthShimConfig(
            design_thickness=0.0,
            setup_thickness=known_pushrod,
        ),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe),
    )
    _, target_toe, target_wt = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(toe_deg=target_toe, wheel_travel_mm=target_wt),
    )

    assert sol.converged
    assert sol.pushrod_shim_thickness_mm == pytest.approx(known_pushrod, abs=1e-4)
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)
    assert sol.achieved_toe_deg == pytest.approx(target_toe, abs=1e-4)
    assert sol.achieved_wheel_travel_mm == pytest.approx(target_wt, abs=1e-4)


def test_multi_link_direct_toe_only_round_trip() -> None:
    design = _load_corner("multi_link_geometry.yaml")
    assert isinstance(design, MultiLinkSuspension)

    known_toe = 1.9
    known_config = CornerConfig(
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=known_toe)
    )
    _, target_toe, _ = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(design, CornerSetupTarget(toe_deg=target_toe))

    assert sol.converged
    assert sol.toe_shim_thickness_mm == pytest.approx(known_toe, abs=1e-4)


def test_re_solving_from_already_shimmed_corner_preserves_design_reference() -> None:
    base = _load_corner("corner_strut_rocker_geometry.yaml")
    design = apply_corner_setup(
        base,
        CornerConfig(
            camber_shim=_default_camber_shim(30.0, 30.0),
            pushrod_shim=LengthShimConfig(design_thickness=2.0, setup_thickness=2.0),
            toe_shim=LengthShimConfig(design_thickness=1.0, setup_thickness=1.0),
        ),
    )
    # Start the solver from an already-perturbed setup.
    perturbed = apply_corner_setup(
        design,
        CornerConfig(
            camber_shim=_default_camber_shim(30.0, 33.0),
            pushrod_shim=LengthShimConfig(design_thickness=2.0, setup_thickness=4.0),
            toe_shim=LengthShimConfig(design_thickness=1.0, setup_thickness=2.5),
        ),
    )
    target_config = CornerConfig(
        camber_shim=_default_camber_shim(30.0, 35.0),
        pushrod_shim=LengthShimConfig(design_thickness=2.0, setup_thickness=5.5),
        toe_shim=LengthShimConfig(design_thickness=1.0, setup_thickness=0.25),
    )
    target_camber, target_toe, target_wt = _forward_corner_metrics(
        design, target_config
    )

    sol = solve_corner_shim_setup(
        perturbed,
        CornerSetupTarget(
            camber_deg=target_camber,
            toe_deg=target_toe,
            wheel_travel_mm=target_wt,
        ),
    )

    assert sol.converged
    assert sol.corner_config.pushrod_shim is not None
    assert sol.corner_config.pushrod_shim.design_thickness == pytest.approx(2.0)
    assert sol.corner_config.toe_shim is not None
    assert sol.corner_config.toe_shim.design_thickness == pytest.approx(1.0)
    assert sol.camber_shim_thickness_mm == pytest.approx(35.0, abs=1e-4)
    assert sol.pushrod_shim_thickness_mm == pytest.approx(5.5, abs=1e-4)
    assert sol.toe_shim_thickness_mm == pytest.approx(0.25, abs=1e-4)


# ---------------------------------------------------------------------------
# Coupled full-axle solves
# ---------------------------------------------------------------------------


def test_axle_symmetric_3dof_setup_round_trip() -> None:
    base = _load_axle("axle_geometry_rocker_damper.yaml")
    design = apply_axle_setup(
        base,
        CornerConfig(camber_shim=_default_camber_shim(30.0, 30.0)),
    )

    known_left = CornerConfig(
        camber_shim=_default_camber_shim(30.0, 33.5),
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=2.5),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=-1.2),
    )
    measured = _forward_axle_metrics(design, known_left)
    left_camber, left_toe, left_wt = measured[Side.LEFT]
    right_camber, right_toe, right_wt = measured[Side.RIGHT]
    assert left_camber == pytest.approx(right_camber, abs=1e-6)
    assert left_toe == pytest.approx(right_toe, abs=1e-6)
    assert left_wt == pytest.approx(right_wt, abs=1e-6)

    sol = solve_axle_shim_setup(
        design,
        CornerSetupTarget(
            camber_deg=left_camber,
            toe_deg=left_toe,
            wheel_travel_mm=left_wt,
        ),
    )

    assert isinstance(sol, AxleShimSolution)
    assert sol.converged
    assert sol.max_residual < 1e-4
    # Both sides must recover symmetric thickness stacks.
    assert sol.left.camber_shim_thickness_mm == pytest.approx(33.5, abs=1e-4)
    assert sol.right.camber_shim_thickness_mm == pytest.approx(33.5, abs=1e-4)
    assert sol.left.pushrod_shim_thickness_mm == pytest.approx(2.5, abs=1e-4)
    assert sol.right.pushrod_shim_thickness_mm == pytest.approx(2.5, abs=1e-4)
    assert sol.left.toe_shim_thickness_mm == pytest.approx(-1.2, abs=1e-4)
    assert sol.right.toe_shim_thickness_mm == pytest.approx(-1.2, abs=1e-4)

    # Forward evaluation of solved axle must match reported metrics and state.
    solved_axle = apply_axle_setup(
        design,
        sol.left.corner_config,
        sol.right.corner_config,
    )
    rows = solved_axle.compute_state_metrics(sol.state)
    assert rows.corners[Side.LEFT]["camber"] == pytest.approx(
        sol.left.achieved_camber_deg, abs=1e-6
    )
    assert rows.corners[Side.RIGHT]["toe_angle"] == pytest.approx(
        sol.right.achieved_toe_deg, abs=1e-6
    )


def test_axle_asymmetric_left_right_targets_round_trip() -> None:
    base = _load_axle("axle_geometry_rocker_damper.yaml")
    design = apply_axle_setup(
        base,
        CornerConfig(camber_shim=_default_camber_shim(30.0, 30.0)),
    )
    right_design_camber = design.corners[Side.RIGHT].config
    assert right_design_camber is not None
    assert right_design_camber.camber_shim is not None

    known_left = CornerConfig(
        camber_shim=_default_camber_shim(30.0, 34.0),
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=3.2),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=1.1),
    )
    known_right = CornerConfig(
        camber_shim=right_design_camber.camber_shim.model_copy(
            update={"setup_thickness": 28.5}
        ),
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=-1.8),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=-0.9),
    )
    measured = _forward_axle_metrics(design, known_left, known_right)
    l_camber, l_toe, l_wt = measured[Side.LEFT]
    r_camber, r_toe, r_wt = measured[Side.RIGHT]

    sol = solve_axle_shim_setup(
        design,
        left_target=CornerSetupTarget(
            camber_deg=l_camber,
            toe_deg=l_toe,
            wheel_travel_mm=l_wt,
        ),
        right_target=CornerSetupTarget(
            camber_deg=r_camber,
            toe_deg=r_toe,
            wheel_travel_mm=r_wt,
        ),
    )

    assert sol.converged
    assert sol.left.camber_shim_thickness_mm == pytest.approx(34.0, abs=1e-4)
    assert sol.left.pushrod_shim_thickness_mm == pytest.approx(3.2, abs=1e-4)
    assert sol.left.toe_shim_thickness_mm == pytest.approx(1.1, abs=1e-4)
    assert sol.right.camber_shim_thickness_mm == pytest.approx(28.5, abs=1e-4)
    assert sol.right.pushrod_shim_thickness_mm == pytest.approx(-1.8, abs=1e-4)
    assert sol.right.toe_shim_thickness_mm == pytest.approx(-0.9, abs=1e-4)

    # Verify shared rigid rack distance is preserved in the coupled axle state.
    design_state = design.initial_state()
    design_rack_len = float(
        (
            design_state.get(PointRef(Side.LEFT, PointID.TRACKROD_INBOARD))
            - design_state.get(PointRef(Side.RIGHT, PointID.TRACKROD_INBOARD))
        ).norm()
    )
    solved_rack_len = float(
        (
            sol.state.get(PointRef(Side.LEFT, PointID.TRACKROD_INBOARD))
            - sol.state.get(PointRef(Side.RIGHT, PointID.TRACKROD_INBOARD))
        ).norm()
    )
    assert solved_rack_len == pytest.approx(design_rack_len, abs=1e-5)


def test_macpherson_axle_asymmetric_toe_and_quantization() -> None:
    design = _load_axle("macpherson_axle_geometry.yaml")
    known_left = CornerConfig(
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=1.62)
    )
    known_right = CornerConfig(
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=-0.87)
    )
    measured = _forward_axle_metrics(design, known_left, known_right)

    sol = solve_axle_shim_setup(
        design,
        left_target=CornerSetupTarget(toe_deg=measured[Side.LEFT][1]),
        right_target=CornerSetupTarget(toe_deg=measured[Side.RIGHT][1]),
        config=InverseShimConfig(shim_increment_mm=0.5),
    )

    assert sol.converged
    assert sol.left.toe_shim_thickness_mm == pytest.approx(1.62, abs=1e-4)
    assert sol.right.toe_shim_thickness_mm == pytest.approx(-0.87, abs=1e-4)
    assert sol.quantized is not None
    assert sol.quantized.increment_mm == pytest.approx(0.5)
    assert sol.quantized.left.toe_shim_thickness_mm == pytest.approx(1.5, abs=1e-12)
    assert sol.quantized.right.toe_shim_thickness_mm == pytest.approx(-1.0, abs=1e-12)
    q_measured = _forward_axle_metrics(
        design,
        sol.quantized.left.corner_config,
        sol.quantized.right.corner_config,
    )
    assert sol.quantized.left.achieved_toe_deg == pytest.approx(
        q_measured[Side.LEFT][1], abs=1e-6
    )
    assert sol.quantized.right.achieved_toe_deg == pytest.approx(
        q_measured[Side.RIGHT][1], abs=1e-6
    )


# ---------------------------------------------------------------------------
# Sensitivity matrix verification against independent finite differences
# ---------------------------------------------------------------------------


def test_sensitivity_matrix_matches_finite_differences_3dof_corner() -> None:
    base = _load_corner("corner_strut_rocker_geometry.yaml")
    design = apply_corner_setup(
        base,
        CornerConfig(camber_shim=_default_camber_shim(30.0, 30.0)),
    )
    target_config = CornerConfig(
        camber_shim=_default_camber_shim(30.0, 33.0),
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=2.0),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=1.0),
    )
    target_camber, target_toe, target_wt = _forward_corner_metrics(
        design, target_config
    )

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(
            camber_deg=target_camber,
            toe_deg=target_toe,
            wheel_travel_mm=target_wt,
        ),
    )
    assert sol.converged

    h = 0.01  # Independent 10-micron central difference step.
    assert sol.camber_shim_thickness_mm is not None
    assert sol.pushrod_shim_thickness_mm is not None
    assert sol.toe_shim_thickness_mm is not None
    base_vals = {
        "camber_shim": sol.camber_shim_thickness_mm,
        "pushrod_shim": sol.pushrod_shim_thickness_mm,
        "toe_shim": sol.toe_shim_thickness_mm,
    }

    def eval_at(vals: dict[str, float]) -> dict[str, float]:
        cfg = CornerConfig(
            camber_shim=_default_camber_shim(30.0, vals["camber_shim"]),
            pushrod_shim=LengthShimConfig(
                design_thickness=0.0,
                setup_thickness=vals["pushrod_shim"],
            ),
            toe_shim=LengthShimConfig(
                design_thickness=0.0,
                setup_thickness=vals["toe_shim"],
            ),
        )
        camber, toe, wt = _forward_corner_metrics(design, cfg)
        return {"camber_deg": camber, "toe_deg": toe, "wheel_travel_mm": wt}

    for shim_key in ("camber_shim", "pushrod_shim", "toe_shim"):
        plus = {**base_vals, shim_key: base_vals[shim_key] + h}
        minus = {**base_vals, shim_key: base_vals[shim_key] - h}
        m_plus = eval_at(plus)
        m_minus = eval_at(minus)
        for metric_key in ("camber_deg", "toe_deg", "wheel_travel_mm"):
            fd = (m_plus[metric_key] - m_minus[metric_key]) / (2.0 * h)
            assert sol.sensitivity_matrix[metric_key][shim_key] == pytest.approx(
                fd, rel=1e-3, abs=1e-4
            )

    # Diagonal sensitivities must be clearly non-zero.
    assert abs(sol.sensitivity_matrix["camber_deg"]["camber_shim"]) > 0.05
    assert abs(sol.sensitivity_matrix["toe_deg"]["toe_shim"]) > 0.05
    assert abs(sol.sensitivity_matrix["wheel_travel_mm"]["pushrod_shim"]) > 0.2


# ---------------------------------------------------------------------------
# Discrete shim quantization & bounds handling
# ---------------------------------------------------------------------------


def test_discrete_shim_quantization_evaluates_rounded_stack() -> None:
    base = _load_corner("corner_strut_rocker_geometry.yaml")
    design = apply_corner_setup(
        base,
        CornerConfig(camber_shim=_default_camber_shim(30.0, 30.0)),
    )
    known_config = CornerConfig(
        camber_shim=_default_camber_shim(30.0, 33.32),
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=2.71),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=1.18),
    )
    target_camber, target_toe, target_wt = _forward_corner_metrics(design, known_config)

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(
            camber_deg=target_camber,
            toe_deg=target_toe,
            wheel_travel_mm=target_wt,
        ),
        config=InverseShimConfig(shim_increment_mm=0.5),
    )

    assert sol.converged
    assert sol.quantized is not None
    q = sol.quantized
    assert q.increment_mm == pytest.approx(0.5)
    assert q.camber_shim_thickness_mm == pytest.approx(33.5, abs=1e-12)
    assert q.pushrod_shim_thickness_mm == pytest.approx(2.5, abs=1e-12)
    assert q.toe_shim_thickness_mm == pytest.approx(1.0, abs=1e-12)

    q_camber, q_toe, q_wt = _forward_corner_metrics(design, q.corner_config)
    assert q.achieved_camber_deg == pytest.approx(q_camber, abs=1e-6)
    assert q.achieved_toe_deg == pytest.approx(q_toe, abs=1e-6)
    assert q.achieved_wheel_travel_mm == pytest.approx(q_wt, abs=1e-6)
    assert q.residuals["camber_deg"] == pytest.approx(
        q_camber - target_camber, abs=1e-6
    )
    assert q.residuals["toe_deg"] == pytest.approx(q_toe - target_toe, abs=1e-6)
    assert q.residuals["wheel_travel_mm"] == pytest.approx(q_wt - target_wt, abs=1e-6)


def test_bounds_satisfied_and_clamped_behavior() -> None:
    design = _load_corner("corner_strut_rocker_geometry.yaml")

    # 1. Reachable target inside [0.0, 5.0] converges cleanly.
    reachable_cfg = CornerConfig(
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=3.0)
    )
    _, _, wt_3mm = _forward_corner_metrics(design, reachable_cfg)
    sol_in = solve_corner_shim_setup(
        design,
        CornerSetupTarget(wheel_travel_mm=wt_3mm),
        config=InverseShimConfig(
            pushrod_bounds=ShimBounds(min_thickness=0.0, max_thickness=5.0)
        ),
    )
    assert sol_in.converged
    assert sol_in.pushrod_shim_thickness_mm == pytest.approx(3.0, abs=1e-4)

    # 2. Target requiring 8.0 mm hits upper bound 5.0 mm -> converged=False.
    unreachable_cfg = CornerConfig(
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=8.0)
    )
    _, _, wt_8mm = _forward_corner_metrics(design, unreachable_cfg)
    sol_upper = solve_corner_shim_setup(
        design,
        CornerSetupTarget(wheel_travel_mm=wt_8mm),
        config=InverseShimConfig(
            pushrod_bounds=ShimBounds(min_thickness=0.0, max_thickness=5.0),
            shim_increment_mm=0.5,
        ),
    )
    assert not sol_upper.converged
    assert sol_upper.pushrod_shim_thickness_mm == pytest.approx(5.0, abs=1e-6)
    _, _, wt_5mm = _forward_corner_metrics(
        design,
        CornerConfig(
            pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=5.0)
        ),
    )
    assert sol_upper.achieved_wheel_travel_mm == pytest.approx(wt_5mm, abs=1e-5)
    assert sol_upper.residuals["wheel_travel_mm"] == pytest.approx(
        wt_5mm - wt_8mm, abs=1e-5
    )
    assert sol_upper.quantized is not None
    assert sol_upper.quantized.pushrod_shim_thickness_mm == pytest.approx(5.0)

    # 3. Target requiring -3.0 mm hits lower bound 0.0 mm -> converged=False.
    negative_cfg = CornerConfig(
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=-3.0)
    )
    _, _, wt_neg = _forward_corner_metrics(design, negative_cfg)
    sol_lower = solve_corner_shim_setup(
        design,
        CornerSetupTarget(wheel_travel_mm=wt_neg),
        config=InverseShimConfig(
            pushrod_bounds=ShimBounds(min_thickness=0.0, max_thickness=5.0)
        ),
    )
    assert not sol_lower.converged
    assert sol_lower.pushrod_shim_thickness_mm == pytest.approx(0.0, abs=1e-6)
    assert sol_lower.achieved_wheel_travel_mm == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Validation & error handling
# ---------------------------------------------------------------------------


def test_target_and_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="At least one setup target"):
        CornerSetupTarget()
    with pytest.raises(ValueError, match="camber_deg must be finite"):
        CornerSetupTarget(camber_deg=float("nan"))
    with pytest.raises(ValueError, match="toe_deg must be finite"):
        CornerSetupTarget(toe_deg=float("inf"))
    with pytest.raises(ValueError, match="wheel_travel_mm must be finite"):
        CornerSetupTarget(wheel_travel_mm=float("-inf"))

    with pytest.raises(ValueError, match="must not be NaN"):
        ShimBounds(min_thickness=float("nan"), max_thickness=5.0)
    with pytest.raises(ValueError, match="strictly less than"):
        ShimBounds(min_thickness=5.0, max_thickness=5.0)
    with pytest.raises(ValueError, match="strictly less than"):
        ShimBounds(min_thickness=6.0, max_thickness=2.0)

    with pytest.raises(ValueError, match="metric_tolerance_deg"):
        InverseShimConfig(metric_tolerance_deg=0.0)
    with pytest.raises(ValueError, match="metric_tolerance_mm"):
        InverseShimConfig(metric_tolerance_mm=-1e-4)
    with pytest.raises(ValueError, match="max_nfev"):
        InverseShimConfig(max_nfev=0)
    with pytest.raises(ValueError, match="shim_increment_mm"):
        InverseShimConfig(shim_increment_mm=0.0)


def test_trailing_arm_rejects_toe_request() -> None:
    trailing_arm = _load_corner("trailing_arm_coilover_geometry.yaml")
    assert isinstance(trailing_arm, TrailingArmSuspension)

    with pytest.raises(ValueError, match="does not support toe shims"):
        solve_corner_shim_setup(trailing_arm, CornerSetupTarget(toe_deg=0.1))


def test_macpherson_rejects_camber_and_wheel_travel_requests() -> None:
    macpherson = _load_corner("macpherson_geometry.yaml")
    assert isinstance(macpherson, MacPhersonSuspension)

    with pytest.raises(ValueError, match="does not support outboard camber shims"):
        solve_corner_shim_setup(macpherson, CornerSetupTarget(camber_deg=-1.5))
    with pytest.raises(ValueError, match="does not support pushrod shims"):
        solve_corner_shim_setup(macpherson, CornerSetupTarget(wheel_travel_mm=5.0))


def test_direct_double_wishbone_rejects_pushrod_wheel_travel_request() -> None:
    direct = _load_corner("geometry.yaml")

    with pytest.raises(ValueError, match="requires pushrod-rocker actuation"):
        solve_corner_shim_setup(direct, CornerSetupTarget(wheel_travel_mm=5.0))


def test_bare_pushrod_without_damper_rejects_wheel_travel_request() -> None:
    bare_corner = _load_corner("corner_rocker_geometry.yaml")
    with pytest.raises(ValueError, match="installed linear damper or coilover"):
        solve_corner_shim_setup(bare_corner, CornerSetupTarget(wheel_travel_mm=5.0))

    bare_axle = _load_axle("axle_geometry_rocker.yaml")
    with pytest.raises(ValueError, match="installed linear damper or coilover"):
        solve_axle_shim_setup(bare_axle, CornerSetupTarget(wheel_travel_mm=5.0))


def test_missing_camber_shim_geometry_raises_actionable_error() -> None:
    corner = _load_corner("corner_strut_rocker_geometry.yaml")
    assert corner.config is not None
    assert corner.config.camber_shim is None

    with pytest.raises(ValueError, match="existing camber_shim configuration"):
        solve_corner_shim_setup(corner, CornerSetupTarget(camber_deg=-2.0))


def test_wrong_suspension_scope_raises_type_error() -> None:
    corner = _load_corner("geometry.yaml")
    axle = _load_axle("axle_geometry.yaml")

    with pytest.raises(TypeError, match="use solve_axle_shim_setup"):
        solve_corner_shim_setup(
            cast("CornerSuspension", axle),
            CornerSetupTarget(toe_deg=0.0),
        )
    with pytest.raises(TypeError, match="use solve_corner_shim_setup"):
        solve_axle_shim_setup(
            cast("AxleSuspension", corner),
            CornerSetupTarget(toe_deg=0.0),
        )


def test_axle_sensitivity_matrix_matches_finite_differences() -> None:
    design = _load_axle("axle_geometry_rocker_damper.yaml")
    known_left = CornerConfig(
        pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=2.0),
        toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=1.0),
    )
    measured = _forward_axle_metrics(design, known_left)
    target = CornerSetupTarget(
        toe_deg=measured[Side.LEFT][1],
        wheel_travel_mm=measured[Side.LEFT][2],
    )
    sol = solve_axle_shim_setup(design, target)
    assert sol.converged

    h = 0.01
    assert sol.left.pushrod_shim_thickness_mm is not None
    assert sol.left.toe_shim_thickness_mm is not None
    assert sol.right.pushrod_shim_thickness_mm is not None
    assert sol.right.toe_shim_thickness_mm is not None

    base_left_p = sol.left.pushrod_shim_thickness_mm
    base_left_t = sol.left.toe_shim_thickness_mm
    base_right_p = sol.right.pushrod_shim_thickness_mm
    base_right_t = sol.right.toe_shim_thickness_mm

    def eval_axle(lp: float, lt: float, rp: float, rt: float) -> dict[str, float]:
        l_cfg = CornerConfig(
            pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=lp),
            toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=lt),
        )
        r_cfg = CornerConfig(
            pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=rp),
            toe_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=rt),
        )
        m = _forward_axle_metrics(design, l_cfg, r_cfg)
        return {
            "left.camber_deg": m[Side.LEFT][0],
            "left.toe_deg": m[Side.LEFT][1],
            "left.wheel_travel_mm": m[Side.LEFT][2],
            "right.camber_deg": m[Side.RIGHT][0],
            "right.toe_deg": m[Side.RIGHT][1],
            "right.wheel_travel_mm": m[Side.RIGHT][2],
        }

    perturbations = {
        "left.pushrod_shim": (h, 0.0, 0.0, 0.0),
        "left.toe_shim": (0.0, h, 0.0, 0.0),
        "right.pushrod_shim": (0.0, 0.0, h, 0.0),
        "right.toe_shim": (0.0, 0.0, 0.0, h),
    }
    for shim_key, (dlp, dlt, drp, drt) in perturbations.items():
        m_plus = eval_axle(
            base_left_p + dlp,
            base_left_t + dlt,
            base_right_p + drp,
            base_right_t + drt,
        )
        m_minus = eval_axle(
            base_left_p - dlp,
            base_left_t - dlt,
            base_right_p - drp,
            base_right_t - drt,
        )
        for metric_key in m_plus:
            fd = (m_plus[metric_key] - m_minus[metric_key]) / (2.0 * h)
            assert sol.sensitivity_matrix[metric_key][shim_key] == pytest.approx(
                fd, rel=1e-3, abs=1e-4
            )


def test_max_nfev_exhaustion_reports_not_converged() -> None:
    design = _load_corner("corner_strut_rocker_geometry.yaml")
    _, _, wt_5mm = _forward_corner_metrics(
        design,
        CornerConfig(
            pushrod_shim=LengthShimConfig(design_thickness=0.0, setup_thickness=5.0)
        ),
    )

    sol = solve_corner_shim_setup(
        design,
        CornerSetupTarget(wheel_travel_mm=wt_5mm),
        config=InverseShimConfig(max_nfev=1),
    )

    assert not sol.converged
    assert sol.nfev >= 1
    assert sol.max_residual > 1e-4


def test_static_setup_seed_changes_only_the_first_guess() -> None:
    design = _load_corner("corner_strut_rocker_geometry.yaml")

    def shimmed(thickness: float) -> CornerSuspension:
        return apply_corner_setup(
            design,
            CornerConfig(
                pushrod_shim=LengthShimConfig(
                    design_thickness=0.0, setup_thickness=thickness
                )
            ),
        )

    seed = solve_static_setup(shimmed(3.0))
    unusable_seed = seed.copy()
    unusable_seed.update_from_array(np.full_like(seed.get_free_array(), 1e6))

    expected = solve_static_setup(shimmed(4.0))
    for candidate in (seed, unusable_seed):
        solved = solve_static_setup(shimmed(4.0), seed=candidate)
        np.testing.assert_allclose(
            solved.get_free_array(), expected.get_free_array(), atol=1e-5
        )
