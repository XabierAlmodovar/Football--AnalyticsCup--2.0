"""
Lightweight duck-typed kloppy Frame adapter for pressescape.

Accepts kloppy TrackingDataset Frame objects (or any duck-typed equivalent
exposing `players_coordinates` / `players_data` and `ball_coordinates`) without
requiring `kloppy` as a mandatory heavy dependency. Converts native coordinates
(either unit [0, 1] kloppy default or centered [-L/2, L/2] metric) to canonical
105 x 68 m left-to-right coordinates and invokes pressescape's pure NumPy kernels.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .data_loader import CANONICAL_PITCH_LENGTH, CANONICAL_PITCH_WIDTH
from .spatial_features import (
    VORONOI_NGON_SIDES,
    VORONOI_TACTICAL_RADIUS_M,
    compute_defender_closing_kinematics,
    compute_local_voronoi_polygon,
    compute_max_free_exit_sector,
    compute_open_forward_lanes,
)


def _extract_xy(coord: Any) -> tuple[float, float] | None:
    """Extract (x, y) floats from a kloppy Point/Point3D or (x, y) tuple."""
    if coord is None:
        return None
    if hasattr(coord, "x") and hasattr(coord, "y"):
        x, y = coord.x, coord.y
    elif isinstance(coord, (tuple, list, np.ndarray)) and len(coord) >= 2:
        x, y = coord[0], coord[1]
    else:
        return None
    if x is None or y is None:
        return None
    fx, fy = float(x), float(y)
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return None
    return fx, fy


def _to_canonical_ltr(
    xy: tuple[float, float] | None,
    pitch_length: float,
    pitch_width: float,
    coordinate_system: str,
    attacking_left_to_right: bool,
    y_top_to_bottom: bool = True,
) -> tuple[float, float] | None:
    """Convert unit [0, 1] or centered metric coordinates into canonical 105x68 m L->R."""
    if xy is None:
        return None
    x, y = xy
    if coordinate_system == "unit":
        # kloppy default unit coordinates: x in [0, 1] L->R, y in [0, 1] top-to-bottom (y=0 top, y=1 bottom)
        x_m = (x - 0.5) * CANONICAL_PITCH_LENGTH
        y_m = (0.5 - y) * CANONICAL_PITCH_WIDTH if y_top_to_bottom else (y - 0.5) * CANONICAL_PITCH_WIDTH
    elif coordinate_system == "centered":
        x_m = x * (CANONICAL_PITCH_LENGTH / float(pitch_length))
        y_m = y * (CANONICAL_PITCH_WIDTH / float(pitch_width))
    else:
        raise ValueError(f"Unsupported coordinate_system '{coordinate_system}'. Use 'centered' or 'unit'.")
    if not attacking_left_to_right:
        return -x_m, -y_m
    return x_m, y_m


def _player_id(player_obj: Any) -> Any:
    return getattr(player_obj, "player_id", player_obj)


def _player_team_id(player_obj: Any) -> Any:
    team = getattr(player_obj, "team", None)
    if team is None:
        return getattr(player_obj, "team_id", None)
    return getattr(team, "team_id", team)


def _iter_frame_players(frame: Any) -> dict[Any, tuple[Any, tuple[float, float]]]:
    """Return {player_id: (team_id, (x, y))} from a kloppy Frame or duck-typed object."""
    out: dict[Any, tuple[Any, tuple[float, float]]] = {}
    pcoords = getattr(frame, "players_coordinates", None)
    if pcoords is not None:
        for player_obj, coord in pcoords.items():
            xy = _extract_xy(coord)
            if xy is not None:
                out[_player_id(player_obj)] = (_player_team_id(player_obj), xy)
        return out
    pdata = getattr(frame, "players_data", None)
    if pdata is not None:
        for player_obj, p_state in pdata.items():
            coord = getattr(p_state, "coordinates", p_state)
            xy = _extract_xy(coord)
            if xy is not None:
                out[_player_id(player_obj)] = (_player_team_id(player_obj), xy)
    return out


def extract_frame_kinematics_from_kloppy(
    frame: Any,
    carrier_id: Any,
    prev_frame: Any | None = None,
    dt: float = 0.5,
    ball_m3_frame: Any | None = None,
    ball_m1_frame: Any | None = None,
    ball_dt: float = 0.2,
    ball_m1_offset: float = 0.1,
    pitch_length: float = CANONICAL_PITCH_LENGTH,
    pitch_width: float = CANONICAL_PITCH_WIDTH,
    coordinate_system: str = "centered",
    attacking_left_to_right: bool = True,
    y_top_to_bottom: bool = True,
    voronoi_radius: float = VORONOI_TACTICAL_RADIUS_M,
    voronoi_n_sides: int = VORONOI_NGON_SIDES,
    exit_radius: float = 10.0,
) -> dict[str, float]:
    """
    Extract pressescape's strictly ex-ante 2D escape kinematics directly from
    kloppy-style Frame objects with ZERO SkillCorner metadata dependencies.

    Parameters
    ----------
    frame : kloppy Frame (or duck-typed equivalent)
        Tracking frame at reception time t0.
    carrier_id : Any
        Identifier matching `player.player_id` for the ball carrier.
    prev_frame : kloppy Frame | None
        Tracking frame at t0 - dt (default dt = 0.5 s) for carrier & defender velocities.
    ball_m3_frame, ball_m1_frame : kloppy Frame | None
        Strictly pre-impact frames (default t0 - 0.3 s and t0 - 0.1 s, ball_dt = 0.2 s)
        for pre-impact incoming ball speed. Falls back to [prev_frame, ball_m1_frame]
        over exact elapsed time `dt - ball_m1_offset` if ball_m3_frame is absent.
    ball_m1_offset : float
        Time offset (seconds) of `ball_m1_frame` prior to `t0` (default 0.1 s), used
        to compute exact elapsed time `dt - ball_m1_offset` in the fallback window.
    coordinate_system : {'centered', 'unit'}
        'centered' for [-L/2, L/2] x [-W/2, W/2] meters, or 'unit' for kloppy [0, 1] coords.
    attacking_left_to_right : bool
        If False, coordinates are rotated 180 deg so attacking direction is +x.
    y_top_to_bottom : bool
        Only used when `coordinate_system='unit'`. When True (default, matching kloppy's
        `KloppyCoordinateSystem` where y=0 is the top touchline and y=1 is the bottom),
        maps `y_m = (0.5 - y) * 68.0` into SkillCorner canonical y (+34 top, -34 bottom).
        Set False for bottom-to-top unit feeds (`y_m = (y - 0.5) * 68.0`).
    """
    pl0_raw = _iter_frame_players(frame)
    if carrier_id not in pl0_raw:
        raise KeyError(f"Carrier '{carrier_id}' not present in tracking frame.")

    att_team_id, carrier_raw_xy = pl0_raw[carrier_id]
    carrier_xy_t = _to_canonical_ltr(
        carrier_raw_xy, pitch_length, pitch_width, coordinate_system, attacking_left_to_right, y_top_to_bottom
    )
    assert carrier_xy_t is not None
    carrier_xy = np.array(carrier_xy_t, dtype=float)

    pl_prev_raw = _iter_frame_players(prev_frame) if prev_frame is not None else {}
    if carrier_id in pl_prev_raw:
        c_prev_t = _to_canonical_ltr(
            pl_prev_raw[carrier_id][1],
            pitch_length,
            pitch_width,
            coordinate_system,
            attacking_left_to_right,
            y_top_to_bottom,
        )
        carrier_xy_prev = np.array(c_prev_t, dtype=float) if c_prev_t is not None else None
    else:
        carrier_xy_prev = None

    if carrier_xy_prev is not None:
        cvx = float(carrier_xy[0] - carrier_xy_prev[0]) / float(dt)
        cvy = float(carrier_xy[1] - carrier_xy_prev[1]) / float(dt)
        carrier_speed = math.hypot(cvx, cvy)
    else:
        cvx, carrier_speed = np.nan, np.nan

    # Strictly pre-impact ball arrival speed (never reads t0)
    b_m1 = (
        _to_canonical_ltr(
            _extract_xy(getattr(ball_m1_frame, "ball_coordinates", None)),
            pitch_length,
            pitch_width,
            coordinate_system,
            attacking_left_to_right,
            y_top_to_bottom,
        )
        if ball_m1_frame is not None
        else None
    )
    b_m3 = (
        _to_canonical_ltr(
            _extract_xy(getattr(ball_m3_frame, "ball_coordinates", None)),
            pitch_length,
            pitch_width,
            coordinate_system,
            attacking_left_to_right,
            y_top_to_bottom,
        )
        if ball_m3_frame is not None
        else None
    )
    b_prev = (
        _to_canonical_ltr(
            _extract_xy(getattr(prev_frame, "ball_coordinates", None)),
            pitch_length,
            pitch_width,
            coordinate_system,
            attacking_left_to_right,
            y_top_to_bottom,
        )
        if prev_frame is not None
        else None
    )
    fallback_dt = float(dt) - float(ball_m1_offset)
    if b_m1 is not None and b_m3 is not None:
        ball_arrival_speed = math.hypot(b_m1[0] - b_m3[0], b_m1[1] - b_m3[1]) / float(ball_dt)
    elif b_m1 is not None and b_prev is not None and fallback_dt > 1e-6:
        ball_arrival_speed = math.hypot(b_m1[0] - b_prev[0], b_m1[1] - b_prev[1]) / fallback_dt
    else:
        ball_arrival_speed = np.nan

    att_pts = []
    def_pts_t0 = []
    def_pts_prev = []
    for pid, (tid, raw_xy) in pl0_raw.items():
        if pid == carrier_id:
            continue
        xy_c = _to_canonical_ltr(
            raw_xy, pitch_length, pitch_width, coordinate_system, attacking_left_to_right, y_top_to_bottom
        )
        if xy_c is None:
            continue
        if tid == att_team_id:
            att_pts.append(xy_c)
        elif tid is not None:
            def_pts_t0.append(xy_c)
            if pid in pl_prev_raw:
                pxy = _to_canonical_ltr(
                    pl_prev_raw[pid][1],
                    pitch_length,
                    pitch_width,
                    coordinate_system,
                    attacking_left_to_right,
                    y_top_to_bottom,
                )
                def_pts_prev.append(pxy if pxy is not None else (np.nan, np.nan))
            else:
                def_pts_prev.append((np.nan, np.nan))

    att_arr = np.array(att_pts, dtype=float) if att_pts else np.empty((0, 2), dtype=float)
    def_t0_arr = np.array(def_pts_t0, dtype=float) if def_pts_t0 else np.empty((0, 2), dtype=float)
    def_prev_arr = np.array(def_pts_prev, dtype=float) if def_pts_prev else np.empty((0, 2), dtype=float)

    _, v_area = compute_local_voronoi_polygon(
        carrier_xy, def_t0_arr, radius=voronoi_radius, n_sides=voronoi_n_sides
    )
    free_deg, _, _ = compute_max_free_exit_sector(carrier_xy, def_t0_arr, radius=exit_radius, obstacle_radius=1.5)
    open_lanes = compute_open_forward_lanes(carrier_xy, att_arr, def_t0_arr)
    def_kin = compute_defender_closing_kinematics(
        carrier_xy, def_t0_arr, def_prev_arr, dt=dt, carrier_xy_prev=carrier_xy_prev
    )

    return {
        "x_start_std": float(carrier_xy[0]),
        "y_start_std": float(carrier_xy[1]),
        "y_abs_start_std": float(abs(carrier_xy[1])),
        "voronoi_escape_area": v_area,
        "max_free_exit_sector_deg": free_deg,
        **def_kin,
        "ball_arrival_speed": ball_arrival_speed,
        "carrier_speed_t0": carrier_speed,
        "carrier_vx_t0": cvx,
        "open_fwd_lanes_t0": open_lanes,
    }
