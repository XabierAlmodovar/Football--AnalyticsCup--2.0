"""
Publication-grade 300 DPI visualizations (100% English, Okabe-Ito colorblind-safe
palette, mplsoccer SkillCorner 105x68 m pitch with tactical zoom) for pressescape.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

from .data_loader import (
    load_match_metadata,
    normalize_tracking_frame,
    stream_tracking_frames,
)
from .spatial_features import (
    VORONOI_NGON_SIDES,
    VORONOI_TACTICAL_RADIUS_M,
    compute_local_voronoi_polygon,
    compute_max_free_exit_sector,
)

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_AMBER = "#E69F00"
OI_SKY = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_DARK = "#1F2937"
OI_GRAY = "#6B7280"


def _select_contrast_receptions(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Select two visually clean, fully-detected OPEN-PLAY pass receptions
    (start_type == 'pass_reception') with unmistakable geometric, kinematic, and
    probabilistic contrast:
      - Panel A: High xRetain (>= 0.72), wide opponent Voronoi (>= 130 m^2),
                 wide free exit (>= 150 deg), moderate relative closing speed (<= 3.5 m/s),
                 clean line-breaking escape (+EPV).
      - Panel B: Low xRetain (<= 0.35), tight opponent Voronoi (<= 75 m^2),
                 tighter exit sector than Panel A, strictly HIGHER relative closing
                 speed than Panel A, close Closer 1 (<= 2.4 m), and real turnover (-EPV).
    """
    clean = df[
        (df["start_type"] == "pass_reception")
        & (df["carrier_detected"] == 1.0)
        & (df["def1_detected"] == 1.0)
        & (df["min_teammate_dist_t0"].fillna(0.0) >= 3.0)
        & (df["x_start_std"].between(-30.0, 26.0))
        & (df["y_start_std"].between(-20.0, 20.0))
        & (df["closing_speed_1"].notna())
        & (df["ball_arrival_speed"].notna())
    ].copy()

    # Panel A: High xRetain, wide Voronoi, wide exit sector, controlled relative closing, line-breaking escape
    hi_cand = clean[
        (clean["is_clean_retention"] == 1)
        & (clean["x_retain"] >= 0.72)
        & (clean["voronoi_escape_area"] >= 130.0)
        & (clean["max_free_exit_sector_deg"] >= 150.0)
        & (clean["closing_speed_1"].between(-1.0, 3.5))
        & (clean["min_def_dist_t0"] >= 2.8)
        & (clean["net_action_epv"] >= 0.002)
        & (clean["any_line_break"] == 1)
    ].sort_values(["x_retain", "voronoi_escape_area", "net_action_epv"], ascending=[False, False, False])
    if len(hi_cand) == 0:
        hi_cand = clean[
            (clean["is_clean_retention"] == 1)
            & (clean["x_retain"] >= 0.68)
            & (clean["voronoi_escape_area"] >= 120.0)
            & (clean["closing_speed_1"] <= 3.8)
            & (clean["net_action_epv"] > 0.001)
        ].sort_values(["x_retain", "voronoi_escape_area"], ascending=[False, False])
    play_high = hi_cand.iloc[0]

    # Panel B: Low xRetain, tight Voronoi, narrower exit, STRICTLY FASTER relative Closer 1, turnover (-EPV)
    min_close_b = max(3.5, float(play_high["closing_speed_1"]) + 1.0)
    lo_cand = clean[
        (clean["is_clean_retention"] == 0)
        & (clean["x_retain"] <= 0.35)
        & (clean["voronoi_escape_area"] <= 75.0)
        & (clean["max_free_exit_sector_deg"] < float(play_high["max_free_exit_sector_deg"]) - 30.0)
        & (clean["min_def_dist_t0"] <= 2.4)
        & (clean["closing_speed_1"] >= min_close_b)
        & (clean["net_action_epv"].fillna(0.0) < 0.0)
        & (clean["match_id"] != play_high["match_id"])
    ].sort_values(["x_retain", "voronoi_escape_area", "closing_speed_1"], ascending=[True, True, False])
    if len(lo_cand) == 0:
        lo_cand = clean[
            (clean["is_clean_retention"] == 0)
            & (clean["x_retain"] <= 0.40)
            & (clean["voronoi_escape_area"] <= 85.0)
            & (clean["closing_speed_1"] > float(play_high["closing_speed_1"]) + 0.5)
            & (clean["min_def_dist_t0"] <= 2.8)
            & (clean["net_action_epv"].fillna(0.0) < 0.0)
            & (clean["match_id"] != play_high["match_id"])
        ].sort_values(["x_retain", "voronoi_escape_area"], ascending=[True, True])
    play_low = lo_cand.iloc[0]
    return play_high, play_low


def _point_to_segment_dist(
    pt: tuple[float, float],
    seg_a: tuple[float, float],
    seg_b: tuple[float, float],
) -> float:
    """Euclidean distance from point `pt` to finite line segment `seg_a -> seg_b`."""
    px, py = pt
    ax, ay = seg_a
    bx, by = seg_b
    vx, vy = bx - ax, by - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len_sq))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _choose_clear_callout_pos(
    anchor: tuple[float, float],
    obstacles: list[tuple[float, float]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    prefer_upper: bool = True,
    box_half_w: float = 9.5,
    box_half_h: float = 2.6,
    leader_clearance_m: float = 2.2,
    player_obstacles: list[tuple[float, float]] | None = None,
) -> tuple[float, float]:
    """Select callout text center maximizing box clearance and penalizing leader-line crossings."""
    ax0, ay0 = anchor
    x_lo, x_hi = xlim[0] + box_half_w + 1.0, xlim[1] - box_half_w - 1.0
    y_lo, y_hi = ylim[0] + box_half_h + 1.2, ylim[1] - box_half_h - 2.6

    seg_check_pts = [
        pt
        for pt in (player_obstacles if player_obstacles is not None else obstacles)
        if math.hypot(pt[0] - ax0, pt[1] - ay0) > 0.35
    ]

    dy_signs = [1.0, -1.0] if prefer_upper else [-1.0, 1.0]
    best_pt = (float(np.clip(ax0, x_lo, x_hi)), float(np.clip(ay0 + 9.0 * dy_signs[0], y_lo, y_hi)))
    best_score = -1e9

    for dy_s in dy_signs:
        for dy_mag in (8.5, 11.5, 14.5):
            for dx in (-14.0, -9.0, -4.0, 0.0, 4.0, 9.0, 14.0):
                cx = ax0 + dx
                cy = ay0 + dy_s * dy_mag
                if not (x_lo <= cx <= x_hi and y_lo <= cy <= y_hi):
                    continue
                # Normalized rectangular clearance to all obstacle points (players + prior boxes)
                min_clear = 1e9
                for ox, oy in obstacles:
                    nx = max(0.0, abs(ox - cx) - box_half_w)
                    ny = max(0.0, abs(oy - cy) - box_half_h)
                    d_rect = math.hypot(nx, ny)
                    if d_rect < min_clear:
                        min_clear = d_rect
                # Penalize any candidate whose leader line (anchor -> callout) passes < 2.2 m from another player
                leader_penalty = 0.0
                for px, py in seg_check_pts:
                    d_seg = _point_to_segment_dist((px, py), (ax0, ay0), (cx, cy))
                    if d_seg < leader_clearance_m:
                        leader_penalty += 12.0 * (leader_clearance_m - d_seg)
                # Slight preference for preferred hemisphere and moderate leader length
                dist_anchor = math.hypot(cx - ax0, cy - ay0)
                hemi_bonus = 1.2 if (dy_s == dy_signs[0]) else 0.0
                score = min_clear + hemi_bonus - 0.06 * dist_anchor - leader_penalty
                if score > best_score:
                    best_score = score
                    best_pt = (cx, cy)
    return best_pt


def _plot_single_escape_panel(
    ax: plt.Axes,
    pitch: Pitch,
    play: pd.Series,
    data_dir: Path,
    panel_title: str,
    accent_color: str,
) -> dict:
    mid = int(play["match_id"])
    fr0 = int(play["frame_start"])
    att_side = str(play["attacking_side"])
    carrier_id = int(play["player_id"])
    att_team = int(play["team_id"])

    mj = load_match_metadata(data_dir, mid)
    pid_to_team = {int(p["id"]): int(p["team_id"]) for p in mj["players"]}
    pid_to_num = {int(p["id"]): str(p.get("number", "")) for p in mj["players"]}
    pid_to_name = {int(p["id"]): str(p.get("short_name", "")) for p in mj["players"]}

    needed = [fr0 - 5, fr0 - 3, fr0 - 1, fr0]
    jsonl_path = data_dir / "data" / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl"
    fdict = stream_tracking_frames(jsonl_path, needed, float(mj["pitch_length"]), float(mj["pitch_width"]))

    pl0, b0 = normalize_tracking_frame(fdict[fr0]["players"], fdict[fr0]["ball"], att_side)
    pl_m5, _ = normalize_tracking_frame(fdict[fr0 - 5]["players"], fdict[fr0 - 5]["ball"], att_side) if (fr0 - 5) in fdict else ({}, None)

    cx0, cy0, _ = pl0[carrier_id]
    carrier_xy = np.array([cx0, cy0], dtype=float)

    pitch.draw(ax=ax)

    # Tactical zoom (+/- 28 m x, +/- 21 m y around carrier), clipped cleanly to pitch bounds
    half_zx, half_zy = 28.0, 21.0
    zx_lo = max(-54.5, min(54.5 - 2 * half_zx, cx0 - half_zx))
    zx_hi = zx_lo + 2 * half_zx
    zy_lo = max(-36.0, min(36.0 - 2 * half_zy, cy0 - half_zy))
    zy_hi = zy_lo + 2 * half_zy
    ax.set_xlim(zx_lo, zx_hi)
    ax.set_ylim(zy_lo, zy_hi)
    ax.set_aspect("equal", adjustable="box")

    att_xy, def_xy = [], []
    for pid, (x, y, _) in pl0.items():
        tid = pid_to_team.get(pid)
        if tid == att_team:
            att_xy.append((pid, x, y))
        elif tid is not None:
            def_xy.append((pid, x, y))

    def_arr = np.array([(x, y) for _, x, y in def_xy], dtype=float) if def_xy else np.empty((0, 2))

    # Draw exact opponent-only 12-gon Voronoi escape polygon (R = 12 m)
    poly, poly_area = compute_local_voronoi_polygon(
        carrier_xy, def_arr, radius=VORONOI_TACTICAL_RADIUS_M, n_sides=VORONOI_NGON_SIDES
    )
    if len(poly) >= 3:
        ax.fill(poly[:, 0], poly[:, 1], color=accent_color, alpha=0.22, zorder=2)
        ax.plot(
            np.append(poly[:, 0], poly[0, 0]),
            np.append(poly[:, 1], poly[0, 1]),
            color=accent_color,
            lw=1.9,
            ls="-",
            alpha=0.92,
            zorder=3,
        )

    # Draw largest unobstructed free exit angular wedge (radius 7.5 m)
    gap_deg, gs, ge = compute_max_free_exit_sector(carrier_xy, def_arr, radius=10.0, obstacle_radius=1.5)
    if gap_deg > 10.0:
        wedge = mpatches.Wedge(
            (cx0, cy0),
            r=7.5,
            theta1=math.degrees(gs),
            theta2=math.degrees(ge),
            facecolor=OI_SKY,
            edgecolor=OI_BLUE,
            alpha=0.22,
            lw=1.1,
            ls="--",
            zorder=2,
        )
        ax.add_patch(wedge)

    # Strictly pre-impact incoming ball trajectory over [t0 - 0.5s, t0 - 0.1s]
    b_pts = []
    for tf in (fr0 - 5, fr0 - 3, fr0 - 1):
        if tf in fdict and fdict[tf]["ball"] is not None:
            _, bxy = normalize_tracking_frame(fdict[tf]["players"], fdict[tf]["ball"], att_side)
            if bxy is not None:
                b_pts.append(bxy)
    if len(b_pts) >= 2:
        ba = np.array(b_pts)
        ax.plot(ba[:, 0], ba[:, 1], color=OI_DARK, lw=2.0, ls=":", zorder=4)
        ax.annotate(
            "",
            xy=(ba[-1, 0], ba[-1, 1]),
            xytext=(ba[-2, 0], ba[-2, 1]),
            arrowprops=dict(arrowstyle="-|>", color=OI_DARK, lw=1.6, mutation_scale=11),
            zorder=4,
        )

    # Closest 2 defenders strictly sorted by distance to carrier at t0
    def_sorted = sorted(def_xy, key=lambda t: math.hypot(t[1] - cx0, t[2] - cy0))
    close_pids = [t[0] for t in def_sorted[:2]]
    for dpid, dx0, dy0 in def_sorted[:2]:
        if dpid in pl_m5:
            ox, oy, _ = pl_m5[dpid]
            if math.hypot(dx0 - ox, dy0 - oy) > 0.25:
                ax.annotate(
                    "",
                    xy=(dx0, dy0),
                    xytext=(ox, oy),
                    arrowprops=dict(arrowstyle="-|>", color=OI_VERMILION, lw=2.5, mutation_scale=13),
                    zorder=5,
                )

    # Plot attacking team (strictly clip to zoomed viewport so jersey numbers never float outside)
    for pid, x, y in att_xy:
        if not (zx_lo <= x <= zx_hi and zy_lo <= y <= zy_hi):
            continue
        is_c = pid == carrier_id
        fc = OI_AMBER if is_c else "#FFFFFF"
        ec = OI_DARK if is_c else OI_BLUE
        sz = 260 if is_c else 155
        ax.scatter(x, y, s=sz, facecolor=fc, edgecolor=ec, linewidth=2.2 if is_c else 1.5, zorder=6)
        ax.text(x, y, pid_to_num.get(pid, ""), ha="center", va="center", fontsize=7.5 if is_c else 7.0, fontweight="bold", color=OI_DARK, zorder=7, clip_on=True)

    # Plot defending team
    for pid, x, y in def_xy:
        if not (zx_lo <= x <= zx_hi and zy_lo <= y <= zy_hi):
            continue
        is_close = pid in close_pids
        fc = OI_VERMILION if is_close else OI_BLUE
        sz = 230 if is_close else 155
        ax.scatter(x, y, s=sz, facecolor=fc, edgecolor="#FFFFFF", linewidth=1.7, zorder=6)
        ax.text(x, y, pid_to_num.get(pid, ""), ha="center", va="center", fontsize=7.2 if is_close else 7.0, fontweight="bold", color="#FFFFFF", zorder=7, clip_on=True)

    # Plot ball marker without obscuring carrier jersey number
    if b0 is not None:
        bd = math.hypot(b0[0] - cx0, b0[1] - cy0)
        if bd < 1.3 and len(b_pts) >= 1:
            # Place small ball indicator on the incoming edge of the carrier circle
            ang_in = math.atan2(b_pts[-1][1] - cy0, b_pts[-1][0] - cx0)
            bx_draw, by_draw = cx0 + 1.35 * math.cos(ang_in), cy0 + 1.35 * math.sin(ang_in)
        else:
            bx_draw, by_draw = b0[0], b0[1]
        ax.scatter(bx_draw, by_draw, s=44, facecolor="#111111", edgecolor="#FFFFFF", linewidth=1.0, zorder=8)

    # Clear Attacking L -> R directional badge in top-right of zoomed viewport
    ax.annotate(
        "Attacking  L -> R",
        xy=(zx_hi - 2.2, zy_hi - 2.0),
        xytext=(zx_hi - 15.5, zy_hi - 2.0),
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=OI_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#9CA3AF", alpha=0.92),
        arrowprops=dict(arrowstyle="-|>", color=OI_DARK, lw=1.3, mutation_scale=10),
        zorder=9,
    )

    # Zero-overlap callouts for Carrier and verified exact Closer 1
    visible_players = [(x, y) for _, x, y in (att_xy + def_xy) if zx_lo <= x <= zx_hi and zy_lo <= y <= zy_hi]
    # Add attacking badge as obstacle
    obstacles = list(visible_players) + [(zx_hi - 9.0, zy_hi - 2.0)]

    ctx, cty = _choose_clear_callout_pos(
        (cx0, cy0),
        obstacles,
        (zx_lo, zx_hi),
        (zy_lo, zy_hi),
        prefer_upper=(cy0 < (zy_lo + zy_hi) / 2.0),
        box_half_w=8.5,
        box_half_h=2.4,
        player_obstacles=visible_players,
    )
    ax.annotate(
        f"Carrier: {play['player_name']}",
        xy=(cx0, cy0),
        xytext=(ctx, cty),
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color=OI_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBEB", ec=OI_AMBER, alpha=0.96, lw=1.1),
        arrowprops=dict(arrowstyle="-", color=OI_DARK, lw=1.0, shrinkB=6),
        zorder=9,
    )

    closer1_name = ""
    closer1_dist = float(play["min_def_dist_t0"])
    if def_sorted:
        d1_pid, d1x, d1y = def_sorted[0]
        closer1_name = pid_to_name.get(d1_pid, "Def")
        closer1_dist = math.hypot(d1x - cx0, d1y - cy0)
        obs2 = obstacles + [(ctx, cty), (ctx - 6.0, cty), (ctx + 6.0, cty)]
        dtx, dty = _choose_clear_callout_pos(
            (d1x, d1y),
            obs2,
            (zx_lo, zx_hi),
            (zy_lo, zy_hi),
            prefer_upper=(cty < cy0),
            box_half_w=12.0,
            box_half_h=2.5,
            player_obstacles=visible_players,
        )
        ax.annotate(
            f"Closer 1: {closer1_name} ({closer1_dist:.1f} m, {play['closing_speed_1']:+.1f} m/s rel.)",
            xy=(d1x, d1y),
            xytext=(dtx, dty),
            ha="center",
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color=OI_VERMILION,
            bbox=dict(boxstyle="round,pad=0.26", fc="#FFFFFF", ec=OI_VERMILION, alpha=0.96, lw=1.0),
            arrowprops=dict(arrowstyle="-", color=OI_VERMILION, lw=1.0, shrinkB=6),
            zorder=9,
        )

    outcome_txt = (
        "CLEAN ESCAPE + LINE BREAK"
        if (int(play["is_clean_retention"]) == 1 and int(play["any_line_break"]) == 1)
        else ("CLEAN ESCAPE" if int(play["is_clean_retention"]) == 1 else "TURNOVER UNDER SQUEEZE")
    )
    epv_txt = f"{play['net_action_epv']:+.4f}" if pd.notna(play["net_action_epv"]) else "n/a"
    subtitle = (
        f"{play['team_name']} vs {play['opp_team_name']}  |  P{int(play['period'])} {int(play['minute_start']):02d}:{int(play['second_start']):02d}  |  Open-Play Pass Reception ({play['overall_pressure_start'].replace('_', ' ').title()})\n"
        f"xRetain = {100*play['x_retain']:.1f}%  |  Outcome: {outcome_txt}  |  Honest Net EPV: {epv_txt}\n"
        f"Opp. Voronoi (R=12m): {poly_area:.1f} m^2  |  Free exit: {gap_deg:.0f} deg  |  Rel. closer 1: {play['closing_speed_1']:+.1f} m/s  |  Ball [-0.3,-0.1s]: {play['ball_arrival_speed']:.1f} m/s"
    )
    ax.set_title(f"{panel_title}\n{subtitle}", fontsize=8.4, fontweight="bold", color=OI_DARK, pad=10, loc="left")

    return {
        "match_id": mid,
        "start_type": str(play["start_type"]),
        "player_name": str(play["player_name"]),
        "team_name": str(play["team_name"]),
        "opp_team_name": str(play["opp_team_name"]),
        "period": int(play["period"]),
        "minute": int(play["minute_start"]),
        "second": int(play["second_start"]),
        "pressure_band": str(play["overall_pressure_start"]),
        "x_retain": float(play["x_retain"]),
        "voronoi_escape_area": float(poly_area),
        "max_free_exit_sector_deg": float(gap_deg),
        "closer1_name": closer1_name,
        "closer1_dist_m": float(closer1_dist),
        "closing_speed_1": float(play["closing_speed_1"]),
        "ball_arrival_speed": float(play["ball_arrival_speed"]),
        "net_action_epv": float(play["net_action_epv"]) if pd.notna(play["net_action_epv"]) else 0.0,
    }


def plot_fig1_spatial_geometry(df: pd.DataFrame, data_dir: Path, out_path: Path) -> dict:
    """Generate Fig 1: Zoomed tactical contrast of Open-Play High-xRetain Escape vs Low-xRetain Squeeze."""
    play_high, play_low = _select_contrast_receptions(df)

    pitch = Pitch(
        pitch_type="skillcorner",
        pitch_length=105,
        pitch_width=68,
        pitch_color="#F8FAF8",
        line_color="#9CA3AF",
        linewidth=1.2,
    )
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 7.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    meta_high = _plot_single_escape_panel(
        axes[0], pitch, play_high, data_dir, "A. High-xRetain Escape: Wide Voronoi & Controlled Closing", OI_GREEN
    )
    meta_low = _plot_single_escape_panel(
        axes[1], pitch, play_low, data_dir, "B. Low-xRetain Squeeze: Tight Voronoi & Rapid Relative Closer", OI_VERMILION
    )

    legend_handles = [
        mpatches.Patch(color=OI_GREEN, alpha=0.35, label="Opponent Voronoi cell (R=12 m, escape)"),
        mpatches.Patch(color=OI_VERMILION, alpha=0.35, label="Opponent Voronoi cell (R=12 m, turnover)"),
        mpatches.Patch(color=OI_SKY, alpha=0.35, label="Largest unobstructed exit sector (0-360 deg)"),
        plt.Line2D([0], [0], color=OI_DARK, lw=2.0, ls=":", marker="o", markerfacecolor="#111111", markersize=5, label="Pre-impact ball path [-0.5, -0.1 s]"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_AMBER, markeredgecolor=OI_DARK, markersize=8, label="Ball carrier at reception (t0)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_VERMILION, markeredgecolor="#FFF", markersize=8, label="Closest 2 defenders (0.5 s vector)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_BLUE, markeredgecolor="#FFF", markersize=8, label="Other defending players"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFF", markeredgecolor=OI_BLUE, markersize=8, label="Attacking teammates"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D1D5DB",
        fontsize=8.2,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.suptitle(
        "pressescape: Strictly Ex-Ante (t <= 0 s) Open-Play Voronoi Polygons & Relative Closing Kinematics (A-League 2024/25)",
        fontsize=12.1,
        fontweight="bold",
        color=OI_DARK,
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.095, 1.0, 0.91])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    return {"high_escape_play": meta_high, "low_squeeze_play": meta_low}


def plot_fig2_shap_and_scouting(
    shap_df: pd.DataFrame,
    scouting_df: pd.DataFrame,
    collapse_df: pd.DataFrame,
    metrics: dict,
    out_path: Path,
) -> list[dict]:
    """
    Generate Fig 2:
      - Panel A: All 12 2D kinematic drivers + pitch xy + grouped Event Context
                 (unified Base LightGBM OOF SHAP) + clean 5-tier Group-Platt ablation box.
      - Panel B: DerSimonian-Laird EB PROE vs Orthogonal Conditional Clean Net EPV
                 with bubble-size legend, labeled median line, and two tactical archetypes.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 7.2), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.18]})
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: Unified Out-of-Fold SHAP (all 12 2D features + xy + grouped Event Context) ----
    plot_sh = shap_df.iloc[::-1].copy()
    colors = []
    for d in plot_sh["direction"]:
        if d == "+":
            colors.append(OI_GREEN)
        elif d == "-":
            colors.append(OI_VERMILION)
        else:
            colors.append(OI_PURPLE)

    bars = ax1.barh(plot_sh["label"], plot_sh["mean_abs_shap"], color=colors, edgecolor="#FFFFFF", height=0.72, alpha=0.90)
    for bar, val, d, is2d in zip(bars, plot_sh["mean_abs_shap"], plot_sh["direction"], plot_sh["is_2d_kinematic"]):
        d_txt = f" ({d})" if d in ("+", "-") else ""
        tag = f" {val:.3f}{d_txt}" + (" [2D]" if is2d else "")
        ax1.text(
            val + 0.004,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=7.6,
            color=OI_DARK,
            fontweight="bold" if is2d else "normal",
        )

    ax1.set_xlim(0, plot_sh["mean_abs_shap"].max() * 1.56)
    ax1.set_xlabel("Mean |SHAP value| (Base LightGBM OOF log-odds, 20-fold GroupKFold)", fontsize=8.8, fontweight="bold", color=OI_DARK)
    ax1.set_title("A. Strict t<=0s 2D Kinematic Drivers & Grouped Context (Open Play)", fontsize=10.1, fontweight="bold", color=OI_DARK, loc="left", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=8.0)

    sh_leg = [
        mpatches.Patch(color=OI_GREEN, label="Higher value -> MORE retention (+)"),
        mpatches.Patch(color=OI_VERMILION, label="Higher value -> MORE turnovers (-)"),
        mpatches.Patch(color=OI_PURPLE, label="Grouped categorical context [Ctx]"),
    ]
    ax1.legend(handles=sh_leg, loc="lower right", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")

    ab_txt = (
        f"20-Fold LOMO-CV Open Play (N={metrics['n_pressured_possessions']:,}, Max VIF={metrics['max_vif_after_pruning']:.2f})\n"
        f"T0 Const         : AUC 0.500 | Brier {metrics['const_brier']:.4f}\n"
        f"T1 Pure xy (0%SC): AUC {metrics['tier1_xy_auc']:.3f} | Brier {metrics['tier1_xy_brier']:.4f}\n"
        f"T2 Pure 2D (0%SC): AUC {metrics['tier2_pure2d_auc']:.3f} | Brier {metrics['tier2_pure2d_brier']:.4f}\n"
        f"T2b Clean SC Only: AUC {metrics['tier2b_nat_lgb_auc']:.3f} | Brier {metrics['tier2b_nat_lgb_brier']:.4f}\n"
        f"T3 Hybrid (Platt): AUC {metrics['tier3_hyb_lgb_auc']:.3f} | Brier {metrics['tier3_hyb_lgb_brier']:.4f}\n"
        f"Group-Platt: ECE={metrics['tier3_hyb_lgb_ece']:.4f}, Slope={metrics['tier3_hyb_lgb_slope']:.2f}"
    )
    ax1.text(
        0.985,
        0.21,
        ab_txt,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        family="monospace",
        color=OI_DARK,
        bbox=dict(boxstyle="round,pad=0.34", fc="#F9FAFB", ec="#9CA3AF", alpha=0.95),
    )

    # ---- Panel B: DerSimonian-Laird EB PROE vs Orthogonal Conditional Clean Net EPV ----
    qual = scouting_df[scouting_df["n_actions"] >= 30].copy()
    qual["clean_epv_x1000"] = 1000.0 * qual["mean_clean_net_epv"].fillna(0.0)
    ot_vals = qual["onetouch_p30tip"].fillna(qual["onetouch_p30tip"].median())

    sc = ax2.scatter(
        qual["eb_oe_pp"],
        qual["clean_epv_x1000"],
        c=ot_vals,
        cmap="viridis",
        s=36 + 1.55 * qual["n_actions"],
        alpha=0.86,
        edgecolor=OI_DARK,
        linewidth=0.6,
        zorder=4,
    )
    ax2.axvline(0.0, color=OI_DARK, lw=1.1, ls="--", alpha=0.75, zorder=2)
    med_epv = float(qual["clean_epv_x1000"].median())
    ax2.axhline(med_epv, color=OI_GRAY, lw=1.1, ls=":", alpha=0.85, zorder=2)

    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, shrink=0.88)
    cbar.set_label("Season Macro One-Touch Passes / 30m TIP", fontsize=8.3, color=OI_DARK)
    cbar.ax.tick_params(labelsize=7.9)

    ax2.text(
        0.98,
        0.975,
        "PROGRESSIVE ESCAPERS\n(High PROE + High Clean EPV)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color=OI_GREEN,
        alpha=0.94,
    )
    ax2.text(
        0.98,
        0.025,
        "PRESS CONTROLLERS\n(High PROE, Safe Recycling)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=OI_BLUE,
        alpha=0.90,
    )
    ax2.text(
        0.02,
        0.025,
        "PRESS-VULNERABLE",
        transform=ax2.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        color=OI_VERMILION,
        alpha=0.88,
    )

    # Top 5 PROE + top positive-PROE progressive player (excluding extreme tiny-n outliers >99th pct if needed)
    elite_prog = qual[qual["eb_oe_pp"] > 1.0].nlargest(2, "clean_epv_x1000")
    to_label = pd.concat([qual.nlargest(5, "eb_oe_pp"), elite_prog]).drop_duplicates("player_id").head(6)
    to_label = to_label.sort_values("clean_epv_x1000", ascending=False)

    x_min, x_max = float(qual["eb_oe_pp"].min()), float(qual["eb_oe_pp"].max())
    y_min, y_max = float(qual["clean_epv_x1000"].min()), float(qual["clean_epv_x1000"].max())
    x_span = max(1.0, x_max - x_min)
    y_span = max(1.0, y_max - y_min)

    ax2.set_xlim(x_min - 0.14 * x_span, x_max + 0.60 * x_span)
    ax2.set_ylim(y_min - 0.18 * y_span, y_max + 0.22 * y_span)

    # Label the horizontal median line cleanly ABOVE the line in the open gap on the far-right margin
    ax2.text(
        x_max + 0.58 * x_span,
        med_epv + 0.012 * y_span,
        f"Median = {med_epv:+.1f}",
        ha="right",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=OI_GRAY,
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.88),
        zorder=5,
    )

    y_slots = np.linspace(y_max - 0.04 * y_span, y_min + 0.14 * y_span, len(to_label))
    # Keep callout boxes clearly separated from the horizontal Median = +6.8 dotted line
    median_guard = 0.072 * y_span
    for idx in range(len(y_slots)):
        if abs(y_slots[idx] - med_epv) < median_guard:
            y_slots[idx] = med_epv + (median_guard if y_slots[idx] >= med_epv else -median_guard)
    label_audit = []
    for (_, row), y_slot in zip(to_label.iterrows(), y_slots):
        x0 = float(row["eb_oe_pp"])
        y0 = float(row["clean_epv_x1000"])
        lbl = f"{row['player_name']} ({x0:+.1f} pp)"
        x_txt = x_max + 0.06 * x_span
        ax2.annotate(
            lbl,
            xy=(x0, y0),
            xytext=(x_txt, float(y_slot)),
            fontsize=7.7,
            fontweight="bold",
            color=OI_DARK,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#9CA3AF", alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color=OI_GRAY, lw=0.85, mutation_scale=8, shrinkA=0, shrinkB=4),
            zorder=7,
        )
        label_audit.append(
            {
                "player_name": str(row["player_name"]),
                "x_eb_oe_pp": round(x0, 3),
                "y_clean_epv_x1000": round(y0, 3),
                "n_actions": int(row["n_actions"]),
                "label": lbl,
            }
        )

    # Explicit bubble size legend (n = 30, 80, 140 actions)
    size_handles = [
        ax2.scatter([], [], s=36 + 1.55 * n_s, facecolor="#E5E7EB", edgecolor=OI_DARK, linewidth=0.7, label=f"n = {n_s}")
        for n_s in (30, 80, 140)
    ]
    ax2.legend(
        handles=size_handles,
        title="Bubble size (actions)",
        title_fontsize=7.2,
        fontsize=7.1,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.085),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D1D5DB",
        ncol=3,
        handletextpad=0.65,
        columnspacing=1.0,
        borderpad=0.45,
    )

    ax2.set_xlabel("DerSimonian-Laird EB PROE: Clean Retention Over Expected [pp] (n >= 30)", fontsize=8.8, fontweight="bold", color=OI_DARK)
    ax2.set_ylabel("Conditional Clean Net EPV [x 10^-3]  E[net EPV | clean retention]", fontsize=8.7, fontweight="bold", color=OI_DARK)
    ax2.set_title(
        f"B. Press-Resistance Scouting Quadrant (DL m0={metrics['eb_prior_m0']:.0f}) vs Clean Progressive EPV",
        fontsize=10.0,
        fontweight="bold",
        color=OI_DARK,
        loc="left",
        pad=10,
    )
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    c_lines = ["Open-Play Retention Collapse:"]
    short_names = {
        "no_pressure": "No Press",
        "low_pressure": "Low",
        "medium_pressure": "Medium",
        "high_pressure": "High",
        "very_high_pressure": "Very High",
    }
    for _, r in collapse_df.iterrows():
        nm = short_names.get(r["overall_pressure_start"], r["overall_pressure_start"])
        c_lines.append(f" {nm:9s}: {100*r['clean_ret_rate']:4.1f}% (LB {100*r['any_lb_rate']:4.1f}%)")
    ax2.text(
        0.02,
        0.975,
        "\n".join(c_lines),
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        family="monospace",
        color=OI_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F9FAFB", ec="#9CA3AF", alpha=0.95),
        zorder=7,
    )

    fig.suptitle(
        "Escaping the Squeeze: Strictly Ex-Ante Open-Play 2D Press Resistance & Scouting (A-League 2024/25)",
        fontsize=12.2,
        fontweight="bold",
        color=OI_DARK,
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return label_audit
