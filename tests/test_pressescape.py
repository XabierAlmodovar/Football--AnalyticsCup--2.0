"""Unit, geometric-invariant, kloppy-portability, VIF, calibration, and anti-leakage tests for pressescape."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from src.data_loader import (
    CANONICAL_PITCH_LENGTH,
    CANONICAL_PITCH_WIDTH,
    consolidate_passing_and_physical,
    normalize_tracking_frame,
    scale_to_canonical_pitch,
)
from src.model import (
    CAT_COLS,
    NATIVE_SC_NUM,
    compute_calibration_slope,
    compute_ece,
    empirical_bayes_shrinkage,
)
from src.spatial_features import (
    FORBIDDEN_POST_EVENT_COLS,
    PRUNED_COLLINEAR_COLS,
    compute_defender_closing_kinematics,
    compute_local_voronoi_polygon,
    compute_max_free_exit_sector,
    compute_open_forward_lanes,
    extract_single_possession_features,
)


def test_package_import_or_skip() -> None:
    """Verify package imports cleanly via pytest.importorskip."""
    mod = pytest.importorskip("src")
    assert hasattr(mod, "compute_local_voronoi_polygon")
    assert hasattr(mod, "compute_defender_closing_kinematics")


def test_canonical_pitch_rescaling() -> None:
    """Stadium pitches (104m, 106m) rescale exactly to canonical 105x68m."""
    x104, y104 = scale_to_canonical_pitch(52.0, 34.0, 104.0, 68.0)
    assert math.isclose(x104, CANONICAL_PITCH_LENGTH / 2.0, rel_tol=1e-9)
    assert math.isclose(y104, CANONICAL_PITCH_WIDTH / 2.0, rel_tol=1e-9)

    x106, y106 = scale_to_canonical_pitch(-53.0, -34.0, 106.0, 68.0)
    assert math.isclose(x106, -CANONICAL_PITCH_LENGTH / 2.0, rel_tol=1e-9)
    assert math.isclose(y106, -CANONICAL_PITCH_WIDTH / 2.0, rel_tol=1e-9)


def test_attacking_direction_flip() -> None:
    """right_to_left frames reflect (-x, -y) while left_to_right remain unchanged."""
    players = {1: (8.0, -6.0, True)}
    ball = (8.5, -5.5)
    p_l, b_l = normalize_tracking_frame(players, ball, "left_to_right")
    assert p_l[1] == (8.0, -6.0, True) and b_l == (8.5, -5.5)

    p_r, b_r = normalize_tracking_frame(players, ball, "right_to_left")
    assert p_r[1] == (-8.0, 6.0, True) and b_r == (-8.5, 5.5)


def test_consolidate_aggregates_no_double_counting() -> None:
    """Multi-position Passing & Physical rows consolidate cleanly into 1 row per player_id."""
    pas = pd.DataFrame(
        [
            {"player_id": 7, "performance_included_count": 5, "minutes_tip": 30.0, "pass_pct_completed": 90.0, "pass_count_onetouch_attempted_p30tip": 10.0, "pass_count_quickpass_attempted_p30tip": 6.0, "pass_count_linebreak_completed_p30tip": 4.0, "pass_count_difficultpass_attempted_p30tip": 8.0},
            {"player_id": 7, "performance_included_count": 5, "minutes_tip": 30.0, "pass_pct_completed": 80.0, "pass_count_onetouch_attempted_p30tip": 6.0, "pass_count_quickpass_attempted_p30tip": 4.0, "pass_count_linebreak_completed_p30tip": 2.0, "pass_count_difficultpass_attempted_p30tip": 4.0},
        ]
    )
    phys = pd.DataFrame(
        [
            {"player_id": 7, "count_match": 10, "minutes_full_all": 90.0, "psv99": 30.0, "meddecel_count_full_tip": 20.0, "explacceltohsr_count_full_tip": 3.0},
            {"player_id": 7, "count_match": 10, "minutes_full_all": 90.0, "psv99": 28.0, "meddecel_count_full_tip": 10.0, "explacceltohsr_count_full_tip": 1.0},
        ]
    )
    out = consolidate_passing_and_physical(pas, phys)
    assert len(out) == 1
    assert out.loc[0, "pas_matches"] == 10
    assert math.isclose(out.loc[0, "pass_pct_macro"], 85.0, rel_tol=1e-6)
    assert math.isclose(out.loc[0, "psv99"], 29.0, rel_tol=1e-6)


def test_voronoi_polygon_local_radius_exact_area() -> None:
    """12-gon clipped to R=12m matches exact regular 12-gon area 3*R^2; 4 symmetric opponents yield exact 4x4=16 m^2."""
    carrier = np.array([0.0, 0.0])
    _, area_free = compute_local_voronoi_polygon(carrier, np.empty((0, 2)), radius=12.0, n_sides=12)
    # Exact area of regular 12-gon inscribed in circle of radius R is 3 * R^2 = 432.0 m^2
    assert math.isclose(area_free, 3.0 * 12.0 * 12.0, rel_tol=1e-6)

    box_defs = np.array([[4.0, 0.0], [-4.0, 0.0], [0.0, 4.0], [0.0, -4.0]])
    poly, area_sq = compute_local_voronoi_polygon(carrier, box_defs, radius=12.0, n_sides=12)
    assert len(poly) == 4
    assert math.isclose(area_sq, 16.0, abs_tol=1e-5)


def test_free_exit_sector_geometry() -> None:
    """Unobstructed center gives 360 deg; two opposite defenders at 3m yield exact 120 deg gap."""
    carrier = np.array([0.0, 0.0])
    deg_free, _, _ = compute_max_free_exit_sector(carrier, np.empty((0, 2)))
    assert math.isclose(deg_free, 360.0, abs_tol=1e-6)

    defs = np.array([[3.0, 0.0], [-3.0, 0.0]])
    deg_two, _, _ = compute_max_free_exit_sector(carrier, defs, radius=10.0, obstacle_radius=1.5)
    assert math.isclose(deg_two, 120.0, abs_tol=1e-4)


def test_open_forward_lanes_geometry() -> None:
    """Blocked lane is excluded while open forward teammate is counted."""
    carrier = np.array([0.0, 0.0])
    teammates = np.array([[10.0, 0.0], [10.0, 10.0], [-5.0, 0.0]])
    defs = np.array([[5.0, 0.2]])
    assert compute_open_forward_lanes(carrier, teammates, defs) == 1.0


def test_kloppy_pure_numpy_portability() -> None:
    """
    Verify all core 2D geometric kernels operate strictly on pure (N, 2) NumPy
    arrays (kloppy-style coordinate tensors) with ZERO SkillCorner metadata.
    """
    carrier_xy = np.array([5.0, -2.0], dtype=float)
    def_t0 = np.array([[8.0, -2.0], [5.0, 3.0], [20.0, 10.0]], dtype=float)  # dists: 3.0m, 5.0m, ~19.2m
    def_prev = np.array([[10.0, -2.0], [5.0, 4.5], [20.0, 10.0]], dtype=float)  # closing at 4.0 m/s and 3.0 m/s over dt=0.5s
    teammates_t0 = np.array([[16.0, -2.0], [15.0, 6.0]], dtype=float)  # 1st blocked by def_t0[0], 2nd open

    poly, v_area = compute_local_voronoi_polygon(carrier_xy, def_t0, radius=12.0, n_sides=12)
    gap_deg, gs, ge = compute_max_free_exit_sector(carrier_xy, def_t0, radius=10.0, obstacle_radius=1.5)
    kin = compute_defender_closing_kinematics(carrier_xy, def_t0, def_prev, dt=0.5)
    lanes = compute_open_forward_lanes(carrier_xy, teammates_t0, def_t0)

    assert len(poly) >= 3 and 0.0 < v_area < 3.0 * 144.0
    assert 0.0 < gap_deg < 360.0 and ge > gs
    assert math.isclose(kin["min_def_dist_t0"], 3.0, abs_tol=1e-6)
    assert math.isclose(kin["def2_dist_t0"], 5.0, abs_tol=1e-6)
    assert math.isclose(kin["closing_speed_1"], 4.0, abs_tol=1e-6)
    assert math.isclose(kin["closing_speed_2"], 3.0, abs_tol=1e-6)
    assert kin["n_def_within_5m"] == 2.0
    assert lanes == 1.0


def test_anti_leakage_future_frame_perturbation() -> None:
    """Mutating ALL future frames (t > 0s) MUST yield bit-for-bit identical t <= 0s features."""
    base_frames = {
        195: {"players": {1: (-1.0, 0.0, True), 2: (6.0, 0.0, True), 3: (12.0, 8.0, True), 4: (-4.0, 5.0, True)}, "ball": (-5.0, -2.0)},
        200: {"players": {1: (0.0, 0.0, True), 2: (3.0, 0.0, True), 3: (12.0, 8.0, True), 4: (-2.5, 4.0, True)}, "ball": (0.1, 0.0)},
        201: {"players": {1: (1.0, 0.0, True), 2: (2.0, 0.0, True)}, "ball": (2.0, 1.0)},
        210: {"players": {1: (10.0, 0.0, True), 2: (1.0, 0.0, True)}, "ball": (15.0, 5.0)},
    }
    perturbed = copy.deepcopy(base_frames)
    perturbed[201] = {"players": {1: (-45.0, 25.0, False), 2: (45.0, -25.0, False)}, "ball": (-40.0, 20.0)}
    perturbed[210] = {"players": {1: (48.0, -30.0, False), 2: (-48.0, 30.0, False)}, "ball": (48.0, -30.0)}
    pid_to_team = {1: 10, 3: 10, 2: 20, 4: 20}

    f_clean = extract_single_possession_features(base_frames, 200, "left_to_right", 1, 10, pid_to_team)
    f_pert = extract_single_possession_features(perturbed, 200, "left_to_right", 1, 10, pid_to_team)
    assert f_clean is not None and f_pert is not None
    assert f_clean == f_pert


def test_causality_vif_and_groupkfold_guards() -> None:
    """Retrospective ip_phase and collinear separation_start remain blocked; GroupKFold isolates matches."""
    assert "team_in_possession_phase_type" in FORBIDDEN_POST_EVENT_COLS
    assert "ip_phase" not in CAT_COLS
    assert "separation_start" in PRUNED_COLLINEAR_COLS
    assert "separation_start" not in NATIVE_SC_NUM
    assert "pass_outcome" in FORBIDDEN_POST_EVENT_COLS

    df = pd.DataFrame({"match_id": np.repeat(np.arange(10), 20), "y": np.tile([0, 1], 100)})
    gkf = GroupKFold(n_splits=10)
    for tr, va in gkf.split(df, df["y"], df["match_id"]):
        assert set(df.iloc[tr]["match_id"]).isdisjoint(set(df.iloc[va]["match_id"]))


def test_calibration_and_empirical_bayes_monotonicity() -> None:
    """Verify ECE/slope calibration helpers and unclipped Empirical-Bayes shrinkage monotonicity."""
    rng = np.random.default_rng(7)
    p = rng.uniform(0.1, 0.9, size=2000)
    y = rng.binomial(1, p)
    ece = compute_ece(y, p, n_bins=10)
    slope, intercept = compute_calibration_slope(y, p)
    assert ece < 0.03
    assert 0.85 < slope < 1.15 and abs(intercept) < 0.2

    rows = [{"player_id": 1, "y": 0.85, "p": 0.65} for _ in range(100)] + [
        {"player_id": 2, "y": 0.85, "p": 0.65} for _ in range(10)
    ]
    res = empirical_bayes_shrinkage(pd.DataFrame(rows), "player_id", "y", "p", min_prior_strength=25.0).set_index("player_id")
    assert res.loc[1, "eb_oe"] > res.loc[2, "eb_oe"] > 0.0
    assert res.loc[1, "eb_oe"] < res.loc[1, "raw_oe"]
