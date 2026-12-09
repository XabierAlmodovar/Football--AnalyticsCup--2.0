"""
Pure 2D kinematic press-resistance geometry: Sutherland-Hodgman clipped Voronoi
escape polygons, unobstructed angular exit sectors, radial defender closing
kinematics, ball arrival speed, and open forward passing lanes strictly t <= 0s.

All geometric primitives accept standard numpy arrays (105x68 m, attacking L->R),
making them directly portable to kloppy TrackingDataset.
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
    load_dynamic_events,
    load_match_catalog,
    load_match_metadata,
    normalize_tracking_frame,
    stream_tracking_frames,
)

# Forbidden post-event columns & collinear separation_start (VIF = 21.02 in Phase 1 audit)
FORBIDDEN_POST_EVENT_COLS = frozenset(
    {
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


def _clip_polygon_halfplane(poly: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Clip 2D convex polygon to half-plane a*x + b*y <= c (Sutherland-Hodgman)."""
    if len(poly) == 0:
        return poly
    out = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = a * p1[0] + b * p1[1] - c
        d2 = a * p2[0] + b * p2[1] - c
        in1 = d1 <= 1e-9
        in2 = d2 <= 1e-9
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            t = d1 / (d1 - d2 + 1e-12)
            out.append(p1 + t * (p2 - p1))
        elif not in1 and in2:
            t = d1 / (d1 - d2 + 1e-12)
            out.append(p1 + t * (p2 - p1))
            out.append(p2)
    return np.array(out, dtype=float) if out else np.empty((0, 2), dtype=float)


def compute_local_voronoi_polygon(
    carrier_xy: np.ndarray,
    other_xy: np.ndarray,
    max_radius: float = 15.0,
) -> tuple[np.ndarray, float]:
    """
    Compute the exact clipped Voronoi escape polygon around the ball carrier
    bounded by the canonical 105x68 m pitch and a local +/- max_radius box.

    Returns (polygon_vertices [K, 2], area_m2).
    """
    cx, cy = float(carrier_xy[0]), float(carrier_xy[1])
    xmin = max(-CANONICAL_PITCH_LENGTH / 2.0, cx - max_radius)
    xmax = min(CANONICAL_PITCH_LENGTH / 2.0, cx + max_radius)
    ymin = max(-CANONICAL_PITCH_WIDTH / 2.0, cy - max_radius)
    ymax = min(CANONICAL_PITCH_WIDTH / 2.0, cy + max_radius)
    if xmax <= xmin or ymax <= ymin:
        return np.empty((0, 2), dtype=float), 0.0

    poly = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=float)
    if len(other_xy) == 0:
        return poly, float((xmax - xmin) * (ymax - ymin))

    diffs = other_xy - carrier_xy
    dists_sq = np.sum(diffs * diffs, axis=1)
    mask = (dists_sq > 1e-6) & (dists_sq <= (2.0 * max_radius + 4.0) ** 2)
    near = other_xy[mask]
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

    Returns (max_gap_deg, gap_start_rad, gap_end_rad).
    """
    blocked: list[tuple[float, float]] = []
    cx, cy = float(carrier_xy[0]), float(carrier_xy[1])

    for pt in def_xy:
        dx = float(pt[0] - cx)
        dy = float(pt[1] - cy)
        d = math.hypot(dx, dy)
        if 1e-4 < d <= radius:
            ang = math.atan2(dy, dx)
            half = math.asin(min(0.999, obstacle_radius / max(d, obstacle_radius)))
            blocked.append((ang - half, ang + half))

    # Pitch boundary barriers when carrier is pinned within boundary_margin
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
    {frame_start - 5, frame_start} ONLY. Never reads any frame > frame_start.
    """
    f0 = frames_data.get(frame_start)
    if f0 is None:
        return None
    pl0, b0 = normalize_tracking_frame(f0["players"], f0["ball"], attacking_side)
    if carrier_id not in pl0:
        return None

    fm5 = frames_data.get(frame_start - 5)
    if fm5 is not None:
        pl_m5, b_m5 = normalize_tracking_frame(fm5["players"], fm5["ball"], attacking_side)
    else:
        pl_m5, b_m5 = {}, None

    cx0, cy0, c_det0 = pl0[carrier_id]
    carrier_xy = np.array([cx0, cy0], dtype=float)

    if carrier_id in pl_m5:
        cvx = (cx0 - pl_m5[carrier_id][0]) / 0.5
        cvy = (cy0 - pl_m5[carrier_id][1]) / 0.5
        carrier_speed = math.hypot(cvx, cvy)
    else:
        cvx, carrier_speed = np.nan, np.nan

    if b0 is not None and b_m5 is not None:
        ball_arrival_speed = math.hypot(b0[0] - b_m5[0], b0[1] - b_m5[1]) / 0.5
    else:
        ball_arrival_speed = np.nan

    all_other = []
    att_pts = []
    def_list = []
    for pid, (x, y, det) in pl0.items():
        if pid == carrier_id:
            continue
        all_other.append((x, y))
        tid = pid_to_team.get(pid)
        if tid == att_team_id:
            att_pts.append((x, y))
        elif tid is not None:
            def_list.append((pid, x, y, det))

    all_other_arr = np.array(all_other, dtype=float) if all_other else np.empty((0, 2))
    att_arr = np.array(att_pts, dtype=float) if att_pts else np.empty((0, 2))
    def_xy = np.array([(x, y) for _, x, y, _ in def_list], dtype=float) if def_list else np.empty((0, 2))

    _, v_area = compute_local_voronoi_polygon(carrier_xy, all_other_arr, max_radius=15.0)
    free_deg, _, _ = compute_max_free_exit_sector(carrier_xy, def_xy, radius=10.0, obstacle_radius=1.5)
    open_lanes = compute_open_forward_lanes(carrier_xy, att_arr, def_xy)

    if len(def_list) >= 1:
        ddists = [math.hypot(x - cx0, y - cy0) for _, x, y, _ in def_list]
        ord_d = np.argsort(ddists)
        n_def_5 = float(sum(d <= 5.0 for d in ddists))
        n_def_8 = float(sum(d <= 8.0 for d in ddists))
        d1_pid, d1x, d1y, d1_det = def_list[ord_d[0]]
        d1_dist = float(ddists[ord_d[0]])
        if d1_pid in pl_m5:
            dvx1 = (d1x - pl_m5[d1_pid][0]) / 0.5
            dvy1 = (d1y - pl_m5[d1_pid][1]) / 0.5
            closing_1 = float(((cx0 - d1x) * dvx1 + (cy0 - d1y) * dvy1) / max(d1_dist, 0.2))
        else:
            closing_1 = np.nan

        if len(def_list) >= 2:
            d2_pid, d2x, d2y, _ = def_list[ord_d[1]]
            d2_dist = float(ddists[ord_d[1]])
            if d2_pid in pl_m5:
                dvx2 = (d2x - pl_m5[d2_pid][0]) / 0.5
                dvy2 = (d2y - pl_m5[d2_pid][1]) / 0.5
                closing_2 = float(((cx0 - d2x) * dvx2 + (cy0 - d2y) * dvy2) / max(d2_dist, 0.2))
            else:
                closing_2 = np.nan
        else:
            d2_dist, closing_2 = np.nan, np.nan
    else:
        d1_dist, d2_dist, closing_1, closing_2 = np.nan, np.nan, np.nan, np.nan
        n_def_5, n_def_8, d1_det = 0.0, 0.0, False

    return {
        "x_start_std": cx0,
        "y_start_std": cy0,
        "y_abs_start_std": abs(cy0),
        "carrier_detected": float(c_det0),
        "def1_detected": float(d1_det),
        "voronoi_escape_area": v_area,
        "max_free_exit_sector_deg": free_deg,
        "min_def_dist_t0": d1_dist,
        "def2_dist_t0": d2_dist,
        "closing_speed_1": closing_1,
        "closing_speed_2": closing_2,
        "n_def_within_5m": n_def_5,
        "n_def_within_8m": n_def_8,
        "ball_arrival_speed": ball_arrival_speed,
        "carrier_speed_t0": carrier_speed,
        "carrier_vx_t0": cvx,
        "open_fwd_lanes_t0": open_lanes,
    }


def extract_press_escape_features(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract strictly ex-ante (t <= 0s) 2D press-resistance features for all
    pressured possessions (medium / high / very_high pressure) across all 20
    matches, plus the full-sample 5-band pressure collapse curve summary.
    """
    catalog = load_match_catalog(data_dir)
    macro_df = consolidate_season_aggregates(data_dir)

    records = []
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

        # Record all 5 pressure bands for empirical collapse curve
        for _, r in pp[pp["overall_pressure_start"].notna()].iterrows():
            et = str(r["end_type"])
            po = str(r["pass_outcome"])
            clean_ret = (et in ("pass", "shot", "foul_suffered")) and (po != "unsuccessful")
            any_lb = (r["first_line_break"] is True) or (r["second_last_line_break"] is True) or (r["last_line_break"] is True)
            collapse_rows.append(
                {
                    "overall_pressure_start": str(r["overall_pressure_start"]),
                    "clean_ret": int(clean_ret),
                    "any_lb": int(any_lb),
                    "pass_epv_total": float(r["pass_epv_total"]) if pd.notna(r["pass_epv_total"]) else np.nan,
                }
            )

        sub = pp[pp["overall_pressure_start"].isin(["medium_pressure", "high_pressure", "very_high_pressure"])].copy()
        needed_frames: set[int] = set()
        for fs in sub["frame_start"].astype(int):
            needed_frames.add(fs)
            needed_frames.add(fs - 5)

        jsonl_path = data_dir / "data" / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl"
        frames_data = stream_tracking_frames(jsonl_path, needed_frames, pitch_l, pitch_w)

        for _, r in sub.iterrows():
            fr0 = int(r["frame_start"])
            carrier_id = int(r["player_id"])
            att_team = int(r["team_id"])
            def_team = away_id if att_team == home_id else home_id
            att_side = str(r["attacking_side"])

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

            et = str(r["end_type"])
            po = str(r["pass_outcome"])
            clean_ret = (et in ("pass", "shot", "foul_suffered")) and (po != "unsuccessful")
            any_lb = (r["first_line_break"] is True) or (r["second_last_line_break"] is True) or (r["last_line_break"] is True)
            epv_tot = float(r["possession_epv_total"]) if pd.notna(r["possession_epv_total"]) else np.nan
            pass_epv = float(r["pass_epv_total"]) if pd.notna(r["pass_epv_total"]) else 0.0
            net_epv = (epv_tot + pass_epv) if pd.notna(epv_tot) else np.nan
            val_pres_escape = bool(clean_ret and (pd.isna(net_epv) or net_epv >= -0.002))
            prog_escape = bool(
                clean_ret
                and (
                    (et == "shot")
                    or any_lb
                    or (et == "pass" and po == "successful" and (r["pass_ahead"] is True))
                    or (pd.notna(net_epv) and net_epv > 0.001)
                )
            )

            records.append(
                {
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
                    "ip_phase": str(r["team_in_possession_phase_type"]),
                    "start_type": str(r["start_type"]),
                    "game_state": str(r["game_state"]),
                    "overall_pressure_start": str(r["overall_pressure_start"]),
                    # Ex-ante observable context
                    "inside_def_shape_start": float(r["inside_defensive_shape_start"] is True),
                    # Native SkillCorner ex-ante ratings (separation_start PRUNED due to VIF=21.02)
                    "overall_pressure_start_id": float(r["overall_pressure_start_id"]),
                    "space_constraint_start_id": float(r["space_constraint_start_id"]),
                    "time_to_impact_start_id": float(r["time_to_impact_start_id"]),
                    "passing_option_ease_start_id": float(r["passing_option_ease_start_id"]),
                    "reception_difficulty_start_id": float(r["reception_difficulty_start_id"])
                    if pd.notna(r["reception_difficulty_start_id"])
                    else np.nan,
                    "n_pass_opts_start": float(r["n_passing_options_at_start"])
                    if pd.notna(r["n_passing_options_at_start"])
                    else np.nan,
                    "n_pass_opts_ahead_start": float(r["n_passing_options_ahead_at_start"])
                    if pd.notna(r["n_passing_options_ahead_at_start"])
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
            )

    df = pd.DataFrame(records).merge(macro_df, on="player_id", how="left")
    collapse_df = pd.DataFrame(collapse_rows)
    return df, collapse_df
