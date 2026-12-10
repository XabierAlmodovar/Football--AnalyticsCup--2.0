"""
Pure 2D kinematic press-resistance geometry: Sutherland-Hodgman opponent-only
Voronoi escape polygons clipped to canonical 105x68 m pitch bounds and a local
tactical control circle (12-gon, R = 12 m), unobstructed angular exit sectors,
exact relative defender closing kinematics, strictly pre-impact ball arrival
speed ([-0.3 s, -0.1 s]), and open forward passing lanes strictly ex-ante (t <= 0s).

All geometric primitives operate on pure NumPy (N, 2) coordinate arrays with
zero SkillCorner metadata dependencies, ensuring direct portability to kloppy.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import (
    CANONICAL_PITCH_LENGTH,
    CANONICAL_PITCH_WIDTH,
    consolidate_season_aggregates,
    is_open_play_start_type,
    load_dynamic_events,
    load_match_catalog,
    load_match_metadata,
    normalize_tracking_frame,
    stream_tracking_frames,
)

# Strictly forbidden post-event / retrospective / future-duration-gated columns.
# NOTE:
# - team_in_possession_phase_type (ip_phase) is assigned retrospectively over [phase_start, phase_end].
# - n_passing_options_at_start & n_passing_options_ahead_at_start are 100% NaN iff future
#   possession duration <= 0.5 s (deterministic future-duration missingness leak).
FORBIDDEN_POST_EVENT_COLS = frozenset(
    {
        "team_in_possession_phase_type",
        "team_out_of_possession_phase_type",
        "n_passing_options_at_start",
        "n_passing_options_ahead_at_start",
        "n_pass_opts_start",
        "n_pass_opts_ahead_start",
        "duration",
        "frame_end",
        "x_end",
        "y_end",
        "distance_covered",
        "speed_avg",
        "separation_end",
        "separation_gain",
        "end_type",
        "pass_outcome",
        "pass_ahead",
        "first_line_break",
        "second_last_line_break",
        "last_line_break",
        "lead_to_shot",
        "lead_to_goal",
        "possession_epv_for_end",
        "possession_epv_delta_for",
        "possession_epv_delta_against",
        "possession_epv_total",
        "pass_epv_total",
        "team_possession_loss_in_phase",
        "overall_pressure_end",
        "time_to_impact_end",
        "passing_option_ease_end",
    }
)
PRUNED_COLLINEAR_COLS = frozenset({"separation_start"})
VORONOI_TACTICAL_RADIUS_M = 12.0
VORONOI_NGON_SIDES = 12
GEOMETRIC_PRESSURE_DIST_M = 5.0


def _safe_bool(val: object) -> bool:
    """Safely convert scalar (Python bool, numpy.bool_, NaN, None) to bool."""
    if val is None:
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if pd.isna(val):
        return False
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes")
    return bool(val)


def _clip_polygon_halfplane(poly: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Clip 2D convex polygon to half-plane a*x + b*y <= c (numerically safe Sutherland-Hodgman)."""
    if len(poly) == 0:
        return poly
    out = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = a * float(p1[0]) + b * float(p1[1]) - c
        d2 = a * float(p2[0]) + b * float(p2[1]) - c
        in1 = d1 <= 1e-9
        in2 = d2 <= 1e-9
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            denom = d1 - d2
            if abs(denom) > 1e-12:
                t = max(0.0, min(1.0, d1 / denom))
                out.append(p1 + t * (p2 - p1))
            else:
                out.append(p1)
        elif not in1 and in2:
            denom = d1 - d2
            if abs(denom) > 1e-12:
                t = max(0.0, min(1.0, d1 / denom))
                out.append(p1 + t * (p2 - p1))
            else:
                out.append(p2)
            out.append(p2)
    return np.array(out, dtype=float) if out else np.empty((0, 2), dtype=float)


def compute_local_voronoi_polygon(
    carrier_xy: np.ndarray,
    opponent_xy: np.ndarray,
    radius: float = VORONOI_TACTICAL_RADIUS_M,
    n_sides: int = VORONOI_NGON_SIDES,
) -> tuple[np.ndarray, float]:
    """
    Compute the opponent-only Voronoi escape polygon around the ball carrier,
    clipped via Sutherland-Hodgman to BOTH:
      1) A local tactical control n-gon of radius R (default 12 m, 12-gon), preventing
         isolated carriers from accumulating unbounded backward cells, and
      2) Canonical 105 x 68 m pitch boundaries [-52.5, 52.5] x [-34.0, 34.0].

    Returns (empty, 0.0) if an opponent is coincident with the carrier (d <= 1e-3 m).
    Using opponents only ensures nearby teammates offering short passes do not
    artificially shrink the carrier's escape space.

    Returns (polygon_vertices [K, 2], area_m2).
    """
    cx, cy = float(carrier_xy[0]), float(carrier_xy[1])
    opp = np.asarray(opponent_xy, dtype=float)
    if opp.size > 0:
        opp = opp.reshape(-1, 2)
        diffs = opp - np.array([cx, cy], dtype=float)
        dists_sq = np.sum(diffs * diffs, axis=1)
        if np.any(dists_sq <= 1e-6):
            return np.empty((0, 2), dtype=float), 0.0
    else:
        opp = np.empty((0, 2), dtype=float)
        dists_sq = np.empty((0,), dtype=float)

    angles = np.linspace(0.0, 2.0 * math.pi, int(n_sides), endpoint=False)
    poly = np.column_stack([cx + float(radius) * np.cos(angles), cy + float(radius) * np.sin(angles)])

    # Clip to canonical 105 x 68 m pitch boundaries
    half_l = CANONICAL_PITCH_LENGTH / 2.0
    half_w = CANONICAL_PITCH_WIDTH / 2.0
    for a, b, c in ((1.0, 0.0, half_l), (-1.0, 0.0, half_l), (0.0, 1.0, half_w), (0.0, -1.0, half_w)):
        poly = _clip_polygon_halfplane(poly, a, b, c)
        if len(poly) < 3:
            return np.empty((0, 2), dtype=float), 0.0

    if len(opp) > 0:
        mask = dists_sq <= (2.0 * float(radius) + 2.0) ** 2
        near = opp[mask]
        order = np.argsort(dists_sq[mask])
        for pt in near[order]:
            a = float(pt[0] - cx)
            b = float(pt[1] - cy)
            c = 0.5 * (float(pt[0]) ** 2 - cx * cx + float(pt[1]) ** 2 - cy * cy)
            poly = _clip_polygon_halfplane(poly, a, b, c)
            if len(poly) < 3:
                return np.empty((0, 2), dtype=float), 0.0

    x = poly[:, 0]
    y = poly[:, 1]
    area = float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return poly, area


def compute_max_free_exit_sector(
    carrier_xy: np.ndarray,
    def_xy: np.ndarray,
    radius: float = 10.0,
    obstacle_radius: float = 1.5,
    boundary_margin: float = 4.0,
) -> tuple[float, float, float]:
    """
    Compute the largest contiguous unobstructed angular sector (0..360 deg) around
    the ball carrier, accounting for nearby defenders and pitch touchlines.

    Returns (0.0, 0.0, 0.0) if a defender is coincident with the carrier (d <= 1e-3 m).
    Returns (max_gap_deg, gap_start_rad, gap_end_rad).
    """
    blocked: list[tuple[float, float]] = []
    cx, cy = float(carrier_xy[0]), float(carrier_xy[1])

    for pt in def_xy:
        dx = float(pt[0] - cx)
        dy = float(pt[1] - cy)
        d = math.hypot(dx, dy)
        if d <= 1e-3:
            return 0.0, 0.0, 0.0
        if d <= radius:
            ang = math.atan2(dy, dx)
            half = math.asin(min(0.999, obstacle_radius / max(d, obstacle_radius)))
            blocked.append((ang - half, ang + half))

    if (CANONICAL_PITCH_WIDTH / 2.0) - cy < boundary_margin:
        half = math.acos(max(0.0, ((CANONICAL_PITCH_WIDTH / 2.0) - cy) / boundary_margin))
        blocked.append((math.pi / 2.0 - half, math.pi / 2.0 + half))
    if cy + (CANONICAL_PITCH_WIDTH / 2.0) < boundary_margin:
        half = math.acos(max(0.0, (cy + CANONICAL_PITCH_WIDTH / 2.0) / boundary_margin))
        blocked.append((-math.pi / 2.0 - half, -math.pi / 2.0 + half))
    if (CANONICAL_PITCH_LENGTH / 2.0) - cx < boundary_margin:
        half = math.acos(max(0.0, ((CANONICAL_PITCH_LENGTH / 2.0) - cx) / boundary_margin))
        blocked.append((-half, half))
    if cx + (CANONICAL_PITCH_LENGTH / 2.0) < boundary_margin:
        half = math.acos(max(0.0, (cx + CANONICAL_PITCH_LENGTH / 2.0) / boundary_margin))
        blocked.append((math.pi - half, math.pi + half))

    if not blocked:
        return 360.0, 0.0, 2.0 * math.pi

    two_pi = 2.0 * math.pi
    intervals = []
    for a, b in blocked:
        if b - a >= two_pi:
            return 0.0, 0.0, 0.0
        a_n = a % two_pi
        b_n = b % two_pi
        if a_n <= b_n:
            intervals.append((a_n, b_n))
        else:
            intervals.append((a_n, two_pi))
            intervals.append((0.0, b_n))

    intervals.sort()
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    best_gap = 0.0
    best_s, best_e = 0.0, 0.0
    for i in range(len(merged) - 1):
        g = merged[i + 1][0] - merged[i][1]
        if g > best_gap:
            best_gap = g
            best_s, best_e = merged[i][1], merged[i + 1][0]
    wrap_gap = (merged[0][0] + two_pi) - merged[-1][1]
    if wrap_gap > best_gap:
        best_gap = wrap_gap
        best_s, best_e = merged[-1][1], merged[0][0] + two_pi

    return float(math.degrees(best_gap)), float(best_s), float(best_e)


def compute_defender_closing_kinematics(
    carrier_xy: np.ndarray,
    def_xy_t0: np.ndarray,
    def_xy_prev: np.ndarray | None = None,
    dt: float = 0.5,
    carrier_xy_prev: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Pure NumPy kernel computing distances, local density (<=5 m, <=8 m), and
    exact relative radial closing velocities (m/s) of the 1st and 2nd nearest
    defenders over [t0 - dt, t0]:

      Primary (when carrier_xy_prev is finite):
          c = - (||p_def(t0) - p_car(t0)|| - ||p_def(t0 - dt) - p_car(t0 - dt)||) / dt
      Fallback (when carrier_xy_prev is None/non-finite):
          projection of (v_def - v_car) onto unit vector u_{def -> car}(t0) with v_car = 0.

    def_xy_prev must be row-aligned with def_xy_t0 (NaN rows permitted if missing).
    """
    if len(def_xy_t0) == 0:
        return {
            "min_def_dist_t0": np.nan,
            "def2_dist_t0": np.nan,
            "closing_speed_1": np.nan,
            "closing_speed_2": np.nan,
            "n_def_within_5m": 0.0,
            "n_def_within_8m": 0.0,
        }

    cx, cy = float(carrier_xy[0]), float(carrier_xy[1])
    dists = np.hypot(def_xy_t0[:, 0] - cx, def_xy_t0[:, 1] - cy)
    order = np.argsort(dists)

    has_car_prev = carrier_xy_prev is not None and bool(np.all(np.isfinite(carrier_xy_prev)))
    if has_car_prev:
        cx_p, cy_p = float(carrier_xy_prev[0]), float(carrier_xy_prev[1])
    else:
        cx_p, cy_p = np.nan, np.nan

    def _relative_closing(idx: int) -> float:
        if def_xy_prev is None or idx >= len(def_xy_prev):
            return np.nan
        prev = def_xy_prev[idx]
        if not np.all(np.isfinite(prev)):
            return np.nan
        dx0, dy0 = float(def_xy_t0[idx, 0]), float(def_xy_t0[idx, 1])
        d_now = float(dists[idx])
        if has_car_prev:
            d_prev = math.hypot(float(prev[0]) - cx_p, float(prev[1]) - cy_p)
            return float(-(d_now - d_prev) / float(dt))
        # Fallback: radial projection of defender velocity toward carrier at t0
        dvx = (dx0 - float(prev[0])) / float(dt)
        dvy = (dy0 - float(prev[1])) / float(dt)
        return float(((cx - dx0) * dvx + (cy - dy0) * dvy) / max(d_now, 0.2))

    i1 = int(order[0])
    d1 = float(dists[i1])
    c1 = _relative_closing(i1)

    if len(order) >= 2:
        i2 = int(order[1])
        d2 = float(dists[i2])
        c2 = _relative_closing(i2)
    else:
        d2, c2 = np.nan, np.nan

    return {
        "min_def_dist_t0": d1,
        "def2_dist_t0": d2,
        "closing_speed_1": c1,
        "closing_speed_2": c2,
        "n_def_within_5m": float(np.sum(dists <= 5.0 + 1e-9)),
        "n_def_within_8m": float(np.sum(dists <= 8.0 + 1e-9)),
    }


def compute_open_forward_lanes(
    carrier_xy: np.ndarray,
    teammates_xy: np.ndarray,
    def_xy: np.ndarray,
    lane_half_width: float = 1.6,
    max_pass_dist: float = 35.0,
) -> float:
    """Count teammates ahead of carrier at t0 with an unobstructed passing lane."""
    cx, cy = float(carrier_xy[0]), float(carrier_xy[1])
    open_count = 0
    for tpt in teammates_xy:
        tx, ty = float(tpt[0]), float(tpt[1])
        if tx <= cx + 1.5:
            continue
        seg = np.array([tx - cx, ty - cy], dtype=float)
        seg_len = float(np.hypot(seg[0], seg[1]))
        if seg_len < 2.0 or seg_len > max_pass_dist:
            continue
        blocked = False
        for dpt in def_xy:
            rel = dpt - carrier_xy
            proj = float(np.dot(rel, seg)) / (seg_len * seg_len)
            if 0.08 <= proj <= 0.95:
                perp = float(np.hypot(rel[0] - proj * seg[0], rel[1] - proj * seg[1]))
                if perp <= lane_half_width:
                    blocked = True
                    break
        if not blocked:
            open_count += 1
    return float(open_count)


def extract_single_possession_features(
    frames_data: dict[int, dict],
    frame_start: int,
    attacking_side: str,
    carrier_id: int,
    att_team_id: int,
    pid_to_team: dict[int, int],
) -> dict[str, float] | None:
    """
    Extract strictly ex-ante (t <= 0s) 2D escape kinematics from frames
    {frame_start - 5, frame_start - 3, frame_start - 1, frame_start} ONLY.
    Never reads any frame > frame_start. Ball arrival speed is measured strictly
    pre-impact over [-0.3 s, -0.1 s] (fallback [-0.5 s, -0.1 s]).
    """
    f0 = frames_data.get(frame_start)
    if f0 is None:
        return None
    pl0, _ = normalize_tracking_frame(f0["players"], f0["ball"], attacking_side)
    if carrier_id not in pl0:
        return None

    fm5 = frames_data.get(frame_start - 5)
    if fm5 is not None:
        pl_m5, b_m5 = normalize_tracking_frame(fm5["players"], fm5["ball"], attacking_side)
    else:
        pl_m5, b_m5 = {}, None

    fm3 = frames_data.get(frame_start - 3)
    _, b_m3 = normalize_tracking_frame(fm3["players"], fm3["ball"], attacking_side) if fm3 is not None else ({}, None)

    fm1 = frames_data.get(frame_start - 1)
    _, b_m1 = normalize_tracking_frame(fm1["players"], fm1["ball"], attacking_side) if fm1 is not None else ({}, None)

    cx0, cy0, c_det0 = pl0[carrier_id]
    carrier_xy = np.array([cx0, cy0], dtype=float)

    if carrier_id in pl_m5:
        carrier_xy_prev = np.array([pl_m5[carrier_id][0], pl_m5[carrier_id][1]], dtype=float)
        cvx = (cx0 - float(carrier_xy_prev[0])) / 0.5
        cvy = (cy0 - float(carrier_xy_prev[1])) / 0.5
        carrier_speed = math.hypot(cvx, cvy)
    else:
        carrier_xy_prev = None
        cvx, carrier_speed = np.nan, np.nan

    # Strictly pre-impact ball arrival speed: [-0.3 s, -0.1 s], fallback [-0.5 s, -0.1 s]
    if b_m1 is not None and b_m3 is not None:
        ball_arrival_speed = math.hypot(b_m1[0] - b_m3[0], b_m1[1] - b_m3[1]) / 0.2
    elif b_m1 is not None and b_m5 is not None:
        ball_arrival_speed = math.hypot(b_m1[0] - b_m5[0], b_m1[1] - b_m5[1]) / 0.4
    else:
        ball_arrival_speed = np.nan

    att_pts = []
    def_pts_t0 = []
    def_pts_m5 = []
    def_dets = []
    for pid, (x, y, det) in pl0.items():
        if pid == carrier_id:
            continue
        tid = pid_to_team.get(pid)
        if tid == att_team_id:
            att_pts.append((x, y))
        elif tid is not None:
            def_pts_t0.append((x, y))
            def_dets.append(det)
            if pid in pl_m5:
                def_pts_m5.append(pl_m5[pid][:2])
            else:
                def_pts_m5.append((np.nan, np.nan))

    att_arr = np.array(att_pts, dtype=float) if att_pts else np.empty((0, 2), dtype=float)
    def_t0_arr = np.array(def_pts_t0, dtype=float) if def_pts_t0 else np.empty((0, 2), dtype=float)
    def_m5_arr = np.array(def_pts_m5, dtype=float) if def_pts_m5 else np.empty((0, 2), dtype=float)

    _, v_area = compute_local_voronoi_polygon(
        carrier_xy, def_t0_arr, radius=VORONOI_TACTICAL_RADIUS_M, n_sides=VORONOI_NGON_SIDES
    )
    free_deg, _, _ = compute_max_free_exit_sector(carrier_xy, def_t0_arr, radius=10.0, obstacle_radius=1.5)
    open_lanes = compute_open_forward_lanes(carrier_xy, att_arr, def_t0_arr)
    def_kin = compute_defender_closing_kinematics(
        carrier_xy, def_t0_arr, def_m5_arr, dt=0.5, carrier_xy_prev=carrier_xy_prev
    )

    if len(def_t0_arr) > 0:
        nearest_idx = int(np.argmin(np.hypot(def_t0_arr[:, 0] - cx0, def_t0_arr[:, 1] - cy0)))
        d1_det = bool(def_dets[nearest_idx])
    else:
        d1_det = False

    min_tm_dist = float(np.min(np.hypot(att_arr[:, 0] - cx0, att_arr[:, 1] - cy0))) if len(att_arr) > 0 else np.nan

    return {
        "x_start_std": cx0,
        "y_start_std": cy0,
        "y_abs_start_std": abs(cy0),
        "carrier_detected": float(c_det0),
        "def1_detected": float(d1_det),
        "min_teammate_dist_t0": min_tm_dist,
        "voronoi_escape_area": v_area,
        "max_free_exit_sector_deg": free_deg,
        **def_kin,
        "ball_arrival_speed": ball_arrival_speed,
        "carrier_speed_t0": carrier_speed,
        "carrier_vx_t0": cvx,
        "open_fwd_lanes_t0": open_lanes,
    }


def compute_honest_net_action_epv(
    clean_ret: bool,
    end_type: str,
    epv_tot: float,
    pass_epv: float,
    epv_for_end: float,
) -> float:
    """
    Compute honest net action EPV that penalizes non-pass turnovers (possession_loss,
    failed clearance) by subtracting the lost possession value (-epv_for_end),
    preventing positive carry-EPV credit on dispossessions.
    """
    if pd.isna(epv_tot):
        return np.nan
    if clean_ret:
        p_val = 0.0 if pd.isna(pass_epv) else float(pass_epv)
        return float(epv_tot) + p_val
    if end_type == "pass" and pd.notna(pass_epv):
        return float(epv_tot) + float(pass_epv)
    if pd.notna(epv_for_end):
        return float(epv_tot) - float(epv_for_end)
    return np.nan


def extract_press_escape_features(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract strictly ex-ante (t <= 0s) 2D press-resistance features across all 20
    matches in STRICT OPEN PLAY (excluding throw_in_*, corner_*, free_kick_*, goal_kick_*):
      - df_pressured : SkillCorner pressured open-play possessions (medium / high / very_high)
      - collapse_df  : Full open-play 5-band pressure collapse summary
      - df_geom_press: 100% SkillCorner-independent geometric pressure cohort
                       (all open-play possessions with min_def_dist_t0 <= 5.0 m)
    """
    catalog = load_match_catalog(data_dir)
    macro_df = consolidate_season_aggregates(data_dir)

    pressured_records = []
    geom_records = []
    collapse_rows = []

    for m_cat in catalog:
        mid = int(m_cat["id"])
        mj = load_match_metadata(data_dir, mid)
        pitch_l = float(mj["pitch_length"])
        pitch_w = float(mj["pitch_width"])

        pid_to_team = {int(p["id"]): int(p["team_id"]) for p in mj["players"]}
        pid_to_pos = {
            int(p["id"]): str(p.get("player_role", {}).get("position_group", "Other"))
            for p in mj["players"]
        }
        team_short_map = {
            int(mj["home_team"]["id"]): str(mj["home_team"]["short_name"]),
            int(mj["away_team"]["id"]): str(mj["away_team"]["short_name"]),
        }
        home_id, away_id = int(mj["home_team"]["id"]), int(mj["away_team"]["id"])

        dyn = load_dynamic_events(data_dir, mid)
        pp = dyn[dyn["event_type"] == "player_possession"].copy()
        # Strict open-play filter: exclude set-piece restarts
        pp = pp[pp["start_type"].map(is_open_play_start_type)].copy()

        for _, r in pp[pp["overall_pressure_start"].notna()].iterrows():
            et = str(r["end_type"])
            po = str(r["pass_outcome"])
            clean_ret = (et in ("pass", "shot", "foul_suffered")) and (po != "unsuccessful")
            any_lb = (
                _safe_bool(r["first_line_break"])
                or _safe_bool(r["second_last_line_break"])
                or _safe_bool(r["last_line_break"])
            )
            collapse_rows.append(
                {
                    "overall_pressure_start": str(r["overall_pressure_start"]),
                    "clean_ret": int(clean_ret),
                    "any_lb": int(any_lb),
                    "pass_epv_total": float(r["pass_epv_total"]) if pd.notna(r["pass_epv_total"]) else np.nan,
                }
            )

        # Stream strictly ex-ante frames {t0-0.5s, t0-0.3s, t0-0.1s, t0} for ALL open-play possessions
        needed_frames: set[int] = set()
        for fs in pp["frame_start"].astype(int):
            needed_frames.add(fs)
            needed_frames.add(fs - 1)
            needed_frames.add(fs - 3)
            needed_frames.add(fs - 5)

        jsonl_path = data_dir / "data" / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl"
        frames_data = stream_tracking_frames(jsonl_path, needed_frames, pitch_l, pitch_w)

        for _, r in pp.iterrows():
            fr0 = int(r["frame_start"])
            carrier_id = int(r["player_id"])
            att_team = int(r["team_id"])
            def_team = away_id if att_team == home_id else home_id
            att_side = str(r["attacking_side"])
            press_band = str(r["overall_pressure_start"]) if pd.notna(r["overall_pressure_start"]) else "unknown"
            is_sc_pressured = press_band in ("medium_pressure", "high_pressure", "very_high_pressure")

            feats_2d = extract_single_possession_features(
                frames_data=frames_data,
                frame_start=fr0,
                attacking_side=att_side,
                carrier_id=carrier_id,
                att_team_id=att_team,
                pid_to_team=pid_to_team,
            )
            if feats_2d is None:
                continue

            is_geom_pressured = (
                pd.notna(feats_2d["min_def_dist_t0"])
                and float(feats_2d["min_def_dist_t0"]) <= GEOMETRIC_PRESSURE_DIST_M
            )
            if not is_sc_pressured and not is_geom_pressured:
                continue

            et = str(r["end_type"])
            po = str(r["pass_outcome"])
            clean_ret = (et in ("pass", "shot", "foul_suffered")) and (po != "unsuccessful")
            any_lb = (
                _safe_bool(r["first_line_break"])
                or _safe_bool(r["second_last_line_break"])
                or _safe_bool(r["last_line_break"])
            )
            epv_tot = float(r["possession_epv_total"]) if pd.notna(r["possession_epv_total"]) else np.nan
            pass_epv = float(r["pass_epv_total"]) if pd.notna(r["pass_epv_total"]) else np.nan
            epv_for_end = float(r["possession_epv_for_end"]) if pd.notna(r["possession_epv_for_end"]) else np.nan
            net_epv = compute_honest_net_action_epv(clean_ret, et, epv_tot, pass_epv, epv_for_end)

            val_pres_escape = bool(clean_ret and (pd.isna(net_epv) or net_epv >= -0.002))
            prog_escape = bool(
                clean_ret
                and (
                    (et == "shot")
                    or any_lb
                    or (et == "pass" and po == "successful" and _safe_bool(r["pass_ahead"]))
                    or (pd.notna(net_epv) and net_epv > 0.001)
                )
            )
            prev_phase = (
                str(r["current_team_in_possession_previous_phase_type"])
                if pd.notna(r["current_team_in_possession_previous_phase_type"])
                else "none"
            )

            rec = {
                "match_id": mid,
                "event_id": str(r["event_id"]),
                "frame_start": fr0,
                "period": int(r["period"]),
                "minute_start": int(r["minute_start"]),
                "second_start": int(r["second_start"]),
                "attacking_side": att_side,
                "player_id": carrier_id,
                "player_name": str(r["player_name"]),
                "player_position_group": pid_to_pos.get(carrier_id, "Other"),
                "team_id": att_team,
                "team_name": team_short_map.get(att_team, str(r["team_shortname"])),
                "opp_team_name": team_short_map.get(def_team, ""),
                # Strictly ex-ante context (retrospective ip_phase excluded)
                "prev_ip_phase": prev_phase,
                "start_type": str(r["start_type"]),
                "game_state": str(r["game_state"]),
                "overall_pressure_start": press_band,
                "inside_def_shape_start": float(_safe_bool(r["inside_defensive_shape_start"])),
                # Clean native SkillCorner ex-ante ratings
                # (separation_start PRUNED: VIF > 20; n_pass_opts* EXCLUDED: 100% NaN iff duration <= 0.5s)
                "overall_pressure_start_id": float(r["overall_pressure_start_id"])
                if pd.notna(r["overall_pressure_start_id"])
                else np.nan,
                "space_constraint_start_id": float(r["space_constraint_start_id"])
                if pd.notna(r["space_constraint_start_id"])
                else np.nan,
                "time_to_impact_start_id": float(r["time_to_impact_start_id"])
                if pd.notna(r["time_to_impact_start_id"])
                else np.nan,
                "passing_option_ease_start_id": float(r["passing_option_ease_start_id"])
                if pd.notna(r["passing_option_ease_start_id"])
                else np.nan,
                "reception_difficulty_start_id": float(r["reception_difficulty_start_id"])
                if pd.notna(r["reception_difficulty_start_id"])
                else np.nan,
                "epv_for_start": float(r["possession_epv_for_start"])
                if pd.notna(r["possession_epv_for_start"])
                else np.nan,
                # Strictly ex-ante 10 Hz 2D escape kinematics
                **feats_2d,
                # Causal targets (t > 0s)
                "is_clean_retention": int(clean_ret),
                "is_val_pres_escape": int(val_pres_escape),
                "is_prog_escape": int(prog_escape),
                "any_line_break": int(any_lb),
                "net_action_epv": net_epv,
                "end_type_real": et,
            }
            if is_sc_pressured:
                pressured_records.append(rec)
            if is_geom_pressured:
                geom_records.append(rec)

    df_pressured = pd.DataFrame(pressured_records).merge(macro_df, on="player_id", how="left")
    df_geom = pd.DataFrame(geom_records)
    collapse_df = pd.DataFrame(collapse_rows)
    return df_pressured, collapse_df, df_geom
