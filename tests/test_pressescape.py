"""Unit, geometric-invariant, degenerate-case, kloppy-adapter, calibration, and anti-leakage tests for pressescape."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from pressescape.data_loader import (
    CANONICAL_PITCH_LENGTH,
    CANONICAL_PITCH_WIDTH,
    consolidate_passing_and_physical,
    is_open_play_start_type,
    normalize_tracking_frame,
    scale_to_canonical_pitch,
)
from pressescape.kloppy_adapter import extract_frame_kinematics_from_kloppy
from pressescape.model import (
    CAT_COLS,
    NATIVE_SC_NUM,
    compute_calibration_slope,
    compute_ece,
    empirical_bayes_shrinkage,
)
from pressescape.spatial_features import (
    FORBIDDEN_POST_EVENT_COLS,
    PRUNED_COLLINEAR_COLS,
    _clip_polygon_halfplane,
    compute_defender_closing_kinematics,
    compute_honest_net_action_epv,
    compute_local_voronoi_polygon,
    compute_max_free_exit_sector,
    compute_open_forward_lanes,
    extract_single_possession_features,
)


def test_package_import_or_skip() -> None:
    """Verify installable pressescape package imports cleanly and exports all core APIs."""
    mod = pytest.importorskip("pressescape")
    assert hasattr(mod, "compute_local_voronoi_polygon")
    assert hasattr(mod, "compute_defender_closing_kinematics")
    assert hasattr(mod, "extract_frame_kinematics_from_kloppy")
    assert hasattr(mod, "plot_fig1_spatial_geometry")


def test_canonical_pitch_rescaling() -> None:
    """Stadium pitches (104m, 106m) rescale exactly to canonical 105x68m."""
    x104, y104 = scale_to_canonical_pitch(52.0, 34.0, 104.0, 68.0)
    assert math.isclose(x104, CANONICAL_PITCH_LENGTH / 2.0, rel_tol=1e-9)
    assert math.isclose(y104, CANONICAL_PITCH_WIDTH / 2.0, rel_tol=1e-9)

    x106, y106 = scale_to_canonical_pitch(-53.0, -34.0, 106.0, 68.0)
    assert math.isclose(x106, -CANONICAL_PITCH_LENGTH / 2.0, rel_tol=1e-9)
    assert math.isclose(y106, -CANONICAL_PITCH_WIDTH / 2.0, rel_tol=1e-9)


def test_open_play_start_type_filter() -> None:
    """Set-piece restarts are excluded while open-play receptions/recoveries are kept."""
    for sp in ("throw_in_reception", "throw_in_interception", "corner_reception", "free_kick_interception", "goal_kick_reception"):
        assert not is_open_play_start_type(sp)
    for op in ("pass_reception", "pass_interception", "recovery", "keep_possession"):
        assert is_open_play_start_type(op)
    assert not is_open_play_start_type(None)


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


def test_voronoi_polygon_exact_and_degenerate_cases() -> None:
    """Verify exact 12-gon area, <3/collinear opponents, coincident opponent, and safe clipping."""
    carrier = np.array([0.0, 0.0])
    _, area_free = compute_local_voronoi_polygon(carrier, np.empty((0, 2)), radius=12.0, n_sides=12)
    assert math.isclose(area_free, 3.0 * 12.0 * 12.0, rel_tol=1e-6)

    box_defs = np.array([[4.0, 0.0], [-4.0, 0.0], [0.0, 4.0], [0.0, -4.0]])
    poly, area_sq = compute_local_voronoi_polygon(carrier, box_defs, radius=12.0, n_sides=12)
    assert len(poly) == 4
    assert math.isclose(area_sq, 16.0, abs_tol=1e-5)

    # Degenerate <3 and collinear opponents must stay finite, convex, and CCW
    for opp in (
        np.array([[4.0, 0.0]]),
        np.array([[4.0, 0.0], [-4.0, 0.0]]),
        np.array([[2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]),
    ):
        p_deg, a_deg = compute_local_voronoi_polygon(carrier, opp)
        assert len(p_deg) >= 3 and 0.0 < a_deg < area_free
        signed = 0.5 * (np.dot(p_deg[:, 0], np.roll(p_deg[:, 1], -1)) - np.dot(p_deg[:, 1], np.roll(p_deg[:, 0], -1)))
        assert signed > 0.0

    # Coincident opponent (d -> 0) MUST yield 0.0 area (never full unobstructed circle)
    p_coinc, a_coinc = compute_local_voronoi_polygon(carrier, np.array([[0.0, 0.0]]))
    assert len(p_coinc) == 0 and a_coinc == 0.0
    p_near, a_near = compute_local_voronoi_polygon(carrier, np.array([[5e-4, 0.0]]))
    assert len(p_near) == 0 and a_near == 0.0

    # _clip_polygon_halfplane with negative near-zero denom (d1=1e-9, d2=1e-9+1e-12) must NEVER explode
    p_edge = np.array([[1e-9, 0.0], [1e-9 + 1e-12, 1.0], [0.0, 1.0]])
    clipped = _clip_polygon_halfplane(p_edge, 1.0, 0.0, 0.0)
    assert np.all(np.isfinite(clipped)) and np.max(np.abs(clipped)) <= 1.0 + 1e-6


def test_free_exit_sector_geometry_and_edge_cases() -> None:
    """Verify 360 deg open, 120 deg symmetric, +/-pi wraparound, and coincident defender d->0."""
    carrier = np.array([0.0, 0.0])
    deg_free, _, _ = compute_max_free_exit_sector(carrier, np.empty((0, 2)))
    assert math.isclose(deg_free, 360.0, abs_tol=1e-6)

    defs = np.array([[3.0, 0.0], [-3.0, 0.0]])
    deg_two, _, _ = compute_max_free_exit_sector(carrier, defs, radius=10.0, obstacle_radius=1.5)
    assert math.isclose(deg_two, 120.0, abs_tol=1e-4)

    # Wraparound crossing +/-pi (-180/+180 deg)
    wrap_defs = np.array([[-3.0, 0.1], [-3.0, -0.1]])
    deg_wrap, gs, ge = compute_max_free_exit_sector(carrier, wrap_defs, radius=10.0, obstacle_radius=1.5)
    assert 280.0 < deg_wrap < 310.0 and ge > gs

    # Coincident defender d -> 0 MUST return 0.0 deg
    deg_zero, _, _ = compute_max_free_exit_sector(carrier, np.array([[0.0, 0.0]]))
    assert deg_zero == 0.0


def test_relative_closing_kinematics_moving_carrier() -> None:
    """Relative closing rate accounts for carrier motion: identical parallel sprint => 0 m/s."""
    # Carrier sprints +3 m in 0.5 s (6 m/s) while defender also runs +3 m in 0.5 s => dist stays 4.0 m => 0 m/s
    kin_parallel = compute_defender_closing_kinematics(
        carrier_xy=np.array([3.0, 0.0]),
        def_xy_t0=np.array([[7.0, 0.0]]),
        def_xy_prev=np.array([[4.0, 0.0]]),
        dt=0.5,
        carrier_xy_prev=np.array([0.0, 0.0]),
    )
    assert math.isclose(kin_parallel["closing_speed_1"], 0.0, abs_tol=1e-6)

    # Carrier runs toward defender (+1 m) and defender runs toward carrier (-1.5 m) => dist 5.0 -> 2.5 => +5.0 m/s
    kin_converge = compute_defender_closing_kinematics(
        carrier_xy=np.array([1.0, 0.0]),
        def_xy_t0=np.array([[3.5, 0.0]]),
        def_xy_prev=np.array([[5.0, 0.0]]),
        dt=0.5,
        carrier_xy_prev=np.array([0.0, 0.0]),
    )
    assert math.isclose(kin_converge["closing_speed_1"], 5.0, abs_tol=1e-6)


def test_open_forward_lanes_geometry() -> None:
    """Blocked lane is excluded while open forward teammate is counted."""
    carrier = np.array([0.0, 0.0])
    teammates = np.array([[10.0, 0.0], [10.0, 10.0], [-5.0, 0.0]])
    defs = np.array([[5.0, 0.2]])
    assert compute_open_forward_lanes(carrier, teammates, defs) == 1.0


def test_honest_net_action_epv_penalizes_turnovers() -> None:
    """Non-pass turnovers (possession_loss) subtract lost possession value (-epv_for_end)."""
    epv_loss = compute_honest_net_action_epv(False, "possession_loss", 0.002, np.nan, 0.035)
    assert math.isclose(epv_loss, -0.033, abs_tol=1e-9)
    epv_clean = compute_honest_net_action_epv(True, "pass", 0.002, 0.006, 0.035)
    assert math.isclose(epv_clean, 0.008, abs_tol=1e-9)


def test_kloppy_adapter_with_mock_kloppy_frame() -> None:
    """Verify duck-typed kloppy Frame adapter across centered, unit (top/bottom y), R->L, players_data, and fallback dt."""
    @dataclass(frozen=True)
    class MockTeam:
        team_id: str

    @dataclass(frozen=True)
    class MockPlayer:
        player_id: str
        team: MockTeam

    @dataclass(frozen=True)
    class MockPoint:
        x: float
        y: float

    @dataclass(frozen=True)
    class MockPlayerState:
        coordinates: MockPoint

    @dataclass
    class MockKloppyFrame:
        players_coordinates: dict
        ball_coordinates: MockPoint

    @dataclass
    class MockKloppyDataFrame:
        players_data: dict
        ball_coordinates: MockPoint

    home, away = MockTeam("H"), MockTeam("A")
    p_car = MockPlayer("c1", home)
    p_tm = MockPlayer("t1", home)
    p_d1 = MockPlayer("d1", away)
    p_d2 = MockPlayer("d2", away)

    def to_unit(x: float, y: float, y_top_to_bottom: bool = True) -> MockPoint:
        ux = x / CANONICAL_PITCH_LENGTH + 0.5
        uy = (0.5 - y / CANONICAL_PITCH_WIDTH) if y_top_to_bottom else (y / CANONICAL_PITCH_WIDTH + 0.5)
        return MockPoint(ux, uy)

    f_prev = MockKloppyFrame(
        players_coordinates={
            p_car: MockPoint(4.0, -2.0),
            p_tm: MockPoint(15.0, 6.0),
            p_d1: MockPoint(10.0, -2.0),
            p_d2: MockPoint(5.0, 4.5),
        },
        ball_coordinates=MockPoint(-1.0, -2.0),
    )
    f_m3 = MockKloppyFrame(players_coordinates={}, ball_coordinates=MockPoint(1.0, -2.0))
    f_m1 = MockKloppyFrame(players_coordinates={}, ball_coordinates=MockPoint(3.4, -2.0))
    f_t0 = MockKloppyFrame(
        players_coordinates={
            p_car: MockPoint(5.0, -2.0),
            p_tm: MockPoint(15.0, 6.0),
            p_d1: MockPoint(8.0, -2.0),
            p_d2: MockPoint(5.0, 3.0),
        },
        ball_coordinates=MockPoint(5.0, -2.0),
    )

    feats_centered = extract_frame_kinematics_from_kloppy(
        frame=f_t0,
        carrier_id="c1",
        prev_frame=f_prev,
        dt=0.5,
        ball_m3_frame=f_m3,
        ball_m1_frame=f_m1,
        ball_dt=0.2,
        coordinate_system="centered",
        attacking_left_to_right=True,
    )
    assert math.isclose(feats_centered["min_def_dist_t0"], 3.0, abs_tol=1e-6)
    assert math.isclose(feats_centered["def2_dist_t0"], 5.0, abs_tol=1e-6)
    assert feats_centered["n_def_within_5m"] == 2.0
    # dist_prev = |10 - 4| = 6.0 m -> dist_t0 = |8 - 5| = 3.0 m over 0.5 s => +6.0 m/s relative closing
    assert math.isclose(feats_centered["closing_speed_1"], 6.0, abs_tol=1e-6)
    # Pre-impact ball speed over [-0.3, -0.1]: (3.4 - 1.0) / 0.2 = 12.0 m/s
    assert math.isclose(feats_centered["ball_arrival_speed"], 12.0, abs_tol=1e-6)
    assert feats_centered["open_fwd_lanes_t0"] == 1.0
    assert 0.0 < feats_centered["voronoi_escape_area"] < 3.0 * 144.0

    # Unit [0, 1] top-to-bottom L->R via players_coordinates must match centered identically
    fu_prev = MockKloppyFrame(
        players_coordinates={k: to_unit(v.x, v.y, True) for k, v in f_prev.players_coordinates.items()},
        ball_coordinates=to_unit(f_prev.ball_coordinates.x, f_prev.ball_coordinates.y, True),
    )
    fu_m3 = MockKloppyFrame(players_coordinates={}, ball_coordinates=to_unit(1.0, -2.0, True))
    fu_m1 = MockKloppyFrame(players_coordinates={}, ball_coordinates=to_unit(3.4, -2.0, True))
    fu_t0 = MockKloppyFrame(
        players_coordinates={k: to_unit(v.x, v.y, True) for k, v in f_t0.players_coordinates.items()},
        ball_coordinates=to_unit(5.0, -2.0, True),
    )
    feats_unit_ltr = extract_frame_kinematics_from_kloppy(
        frame=fu_t0,
        carrier_id="c1",
        prev_frame=fu_prev,
        dt=0.5,
        ball_m3_frame=fu_m3,
        ball_m1_frame=fu_m1,
        ball_dt=0.2,
        coordinate_system="unit",
        attacking_left_to_right=True,
        y_top_to_bottom=True,
    )
    for k, v in feats_centered.items():
        assert math.isclose(feats_unit_ltr[k], v, abs_tol=1e-9), f"Mismatch in unit L->R for {k}"

    # Unit [0, 1] R->L (rotated 180 deg) via players_data (with .coordinates) must match centered identically
    fd_prev = MockKloppyDataFrame(
        players_data={k: MockPlayerState(to_unit(-v.x, -v.y, True)) for k, v in f_prev.players_coordinates.items()},
        ball_coordinates=to_unit(1.0, 2.0, True),
    )
    fd_m3 = MockKloppyDataFrame(players_data={}, ball_coordinates=to_unit(-1.0, 2.0, True))
    fd_m1 = MockKloppyDataFrame(players_data={}, ball_coordinates=to_unit(-3.4, 2.0, True))
    fd_t0 = MockKloppyDataFrame(
        players_data={k: MockPlayerState(to_unit(-v.x, -v.y, True)) for k, v in f_t0.players_coordinates.items()},
        ball_coordinates=to_unit(-5.0, 2.0, True),
    )
    feats_unit_rl_data = extract_frame_kinematics_from_kloppy(
        frame=fd_t0,
        carrier_id="c1",
        prev_frame=fd_prev,
        dt=0.5,
        ball_m3_frame=fd_m3,
        ball_m1_frame=fd_m1,
        ball_dt=0.2,
        coordinate_system="unit",
        attacking_left_to_right=False,
        y_top_to_bottom=True,
    )
    for k, v in feats_centered.items():
        assert math.isclose(feats_unit_rl_data[k], v, abs_tol=1e-9), f"Mismatch in unit R->L players_data for {k}"

    # Fallback ball speed when ball_m3_frame is None uses exact dt - ball_m1_offset
    feats_fb = extract_frame_kinematics_from_kloppy(
        frame=f_t0,
        carrier_id="c1",
        prev_frame=f_prev,
        dt=0.5,
        ball_m3_frame=None,
        ball_m1_frame=f_m1,
        ball_m1_offset=0.1,
        coordinate_system="centered",
        attacking_left_to_right=True,
    )
    assert math.isclose(feats_fb["ball_arrival_speed"], (3.4 - (-1.0)) / 0.4, abs_tol=1e-9)


def test_anti_leakage_future_frame_and_impact_ball_perturbation() -> None:
    """Mutating future frames (t > 0s) AND ball position at t=0s leaves pre-impact ball speed identical."""
    base_frames = {
        195: {"players": {1: (-1.0, 0.0, True), 2: (6.0, 0.0, True), 3: (12.0, 8.0, True), 4: (-4.0, 5.0, True)}, "ball": (-5.0, 0.0)},
        197: {"players": {}, "ball": (-3.0, 0.0)},
        199: {"players": {}, "ball": (-1.0, 0.0)},
        200: {"players": {1: (0.0, 0.0, True), 2: (3.0, 0.0, True), 3: (12.0, 8.0, True), 4: (-2.5, 4.0, True)}, "ball": (0.1, 0.0)},
        201: {"players": {1: (1.0, 0.0, True), 2: (2.0, 0.0, True)}, "ball": (2.0, 1.0)},
        210: {"players": {1: (10.0, 0.0, True), 2: (1.0, 0.0, True)}, "ball": (15.0, 5.0)},
    }
    perturbed = copy.deepcopy(base_frames)
    perturbed[200]["ball"] = (40.0, -20.0)  # Mutate ball at impact t=0s -> pre-impact [-0.3,-0.1] must be immune!
    perturbed[201] = {"players": {1: (-45.0, 25.0, False), 2: (45.0, -25.0, False)}, "ball": (-40.0, 20.0)}
    perturbed[210] = {"players": {1: (48.0, -30.0, False), 2: (-48.0, 30.0, False)}, "ball": (48.0, -30.0)}
    pid_to_team = {1: 10, 3: 10, 2: 20, 4: 20}

    f_clean = extract_single_possession_features(base_frames, 200, "left_to_right", 1, 10, pid_to_team)
    f_pert = extract_single_possession_features(perturbed, 200, "left_to_right", 1, 10, pid_to_team)
    assert f_clean is not None and f_pert is not None
    assert math.isclose(f_clean["ball_arrival_speed"], 10.0, abs_tol=1e-6)
    assert f_clean == f_pert


def test_causality_vif_and_groupkfold_guards() -> None:
    """Retrospective ip_phase, duration-gated n_pass_opts*, and collinear separation_start remain blocked."""
    for leaky in (
        "team_in_possession_phase_type",
        "n_passing_options_at_start",
        "n_passing_options_ahead_at_start",
        "n_pass_opts_start",
        "n_pass_opts_ahead_start",
        "pass_outcome",
    ):
        assert leaky in FORBIDDEN_POST_EVENT_COLS
        assert leaky not in NATIVE_SC_NUM
        assert leaky not in CAT_COLS
    assert "separation_start" in PRUNED_COLLINEAR_COLS
    assert "separation_start" not in NATIVE_SC_NUM

    df = pd.DataFrame({"match_id": np.repeat(np.arange(10), 20), "y": np.tile([0, 1], 100)})
    gkf = GroupKFold(n_splits=10)
    for tr, va in gkf.split(df, df["y"], df["match_id"]):
        assert set(df.iloc[tr]["match_id"]).isdisjoint(set(df.iloc[va]["match_id"]))


def test_calibration_and_dersimonian_laird_eb_monotonicity() -> None:
    """Verify ECE/slope calibration helpers and true inverse-variance DL EB shrinkage."""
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
