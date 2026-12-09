"""
Publication-grade 300 DPI visualizations (100% English, Okabe-Ito colorblind-safe
palette, mplsoccer SkillCorner 105x68 m pitch) for pressescape.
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
    Select two visually clean, fully-detected real pressured A-League receptions
    with unmistakable geometric and probabilistic contrast:
      - Panel A: High xRetain (>= 0.72), wide opponent-Voronoi cell (>= 130 m^2),
                 wide free exit sector (>= 150 deg), clean progressive escape (+EPV).
      - Panel B: Low xRetain (<= 0.35), tight opponent-Voronoi cell (<= 75 m^2) or
                 blocked exit, genuinely close & fast-closing Closer 1 (<= 2.4 m, >= 2.2 m/s),
                 and real turnover (-EPV).
    Enforces min_teammate_dist_t0 >= 3.0 m so no teammate visually overlaps the carrier.
    """
    clean = df[
        (df["carrier_detected"] == 1.0)
        & (df["def1_detected"] == 1.0)
        & (df["min_teammate_dist_t0"].fillna(0.0) >= 3.0)
        & (df["x_start_std"].between(-32.0, 26.0))
        & (df["y_start_std"].between(-22.0, 22.0))
        & (df["closing_speed_1"].notna())
        & (df["ball_arrival_speed"].notna())
    ].copy()

    # Panel A: High xRetain, wide Voronoi, wide exit sector, clean escape + progression (+EPV)
    hi_cand = clean[
        (clean["is_clean_retention"] == 1)
        & (clean["x_retain"] >= 0.72)
        & (clean["voronoi_escape_area"] >= 130.0)
        & (clean["max_free_exit_sector_deg"] >= 150.0)
        & (clean["net_action_epv"] >= 0.002)
        & (clean["any_line_break"] == 1)
    ].sort_values(["x_retain", "voronoi_escape_area", "net_action_epv"], ascending=[False, False, False])
    if len(hi_cand) == 0:
        hi_cand = clean[
            (clean["is_clean_retention"] == 1)
            & (clean["x_retain"] >= 0.70)
            & (clean["voronoi_escape_area"] >= 120.0)
            & (clean["net_action_epv"] > 0.001)
        ].sort_values(["x_retain", "voronoi_escape_area"], ascending=[False, False])
    play_high = hi_cand.iloc[0]

    # Panel B: Low xRetain, genuinely tight Voronoi & tight fast Closer 1, turnover (-EPV)
    lo_cand = clean[
        (clean["is_clean_retention"] == 0)
        & (clean["x_retain"] <= 0.35)
        & (clean["voronoi_escape_area"] <= 75.0)
        & (clean["min_def_dist_t0"] <= 2.4)
        & (clean["closing_speed_1"] >= 2.2)
        & (clean["net_action_epv"].fillna(0.0) <= 0.0)
        & (clean["match_id"] != play_high["match_id"])
    ].sort_values(["x_retain", "voronoi_escape_area", "closing_speed_1"], ascending=[True, True, False])
    if len(lo_cand) == 0:
        lo_cand = clean[
            (clean["is_clean_retention"] == 0)
            & (clean["x_retain"] <= 0.40)
            & (clean["min_def_dist_t0"] <= 2.8)
            & (clean["net_action_epv"].fillna(0.0) <= 0.0)
            & (clean["match_id"] != play_high["match_id"])
        ].sort_values(["x_retain", "voronoi_escape_area"], ascending=[True, True])
    play_low = lo_cand.iloc[0]
    return play_high, play_low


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
            lw=1.7,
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
            alpha=0.20,
            lw=1.0,
            ls="--",
            zorder=2,
        )
        ax.add_patch(wedge)

    # Incoming ball trajectory over [t0 - 0.5s, t0]
    b_pts = []
    for tf in needed:
        if tf in fdict and fdict[tf]["ball"] is not None:
            _, bxy = normalize_tracking_frame(fdict[tf]["players"], fdict[tf]["ball"], att_side)
            if bxy is not None:
                b_pts.append(bxy)
    if len(b_pts) >= 2:
        ba = np.array(b_pts)
        ax.plot(ba[:, 0], ba[:, 1], color=OI_DARK, lw=1.6, ls=":", zorder=4)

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
                    arrowprops=dict(arrowstyle="-|>", color=OI_VERMILION, lw=2.3, mutation_scale=12),
                    zorder=5,
                )

    # Plot attacking team
    for pid, x, y in att_xy:
        is_c = pid == carrier_id
        fc = OI_AMBER if is_c else "#FFFFFF"
        ec = OI_DARK if is_c else OI_BLUE
        sz = 205 if is_c else 115
        ax.scatter(x, y, s=sz, facecolor=fc, edgecolor=ec, linewidth=2.1 if is_c else 1.4, zorder=6)
        ax.text(x, y, pid_to_num.get(pid, ""), ha="center", va="center", fontsize=6.5, fontweight="bold", color=OI_DARK, zorder=7)

    # Plot defending team
    for pid, x, y in def_xy:
        is_close = pid in close_pids
        fc = OI_VERMILION if is_close else OI_BLUE
        sz = 180 if is_close else 115
        ax.scatter(x, y, s=sz, facecolor=fc, edgecolor="#FFFFFF", linewidth=1.6, zorder=6)
        ax.text(x, y, pid_to_num.get(pid, ""), ha="center", va="center", fontsize=6.5, fontweight="bold", color="#FFFFFF", zorder=7)

    if b0 is not None:
        ax.scatter(b0[0], b0[1], s=42, facecolor="#111111", edgecolor="#FFFFFF", linewidth=0.9, zorder=8)

    # Non-overlapping callouts for Carrier and verified exact Closer 1
    c_dy = 15.0 if cy0 < 12 else -15.0
    c_dx = -17.0 if cx0 > -10 else 14.0
    ctx = float(np.clip(cx0 + c_dx, -47.0, 44.0))
    cty = float(np.clip(cy0 + c_dy, -30.5, 30.5))
    ax.annotate(
        f"Carrier: {play['player_name']}",
        xy=(cx0, cy0),
        xytext=(ctx, cty),
        fontsize=8.0,
        fontweight="bold",
        color=OI_DARK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=OI_AMBER, alpha=0.95, lw=1.0),
        arrowprops=dict(arrowstyle="-", color=OI_DARK, lw=0.9),
        zorder=9,
    )

    closer1_name = ""
    closer1_dist = float(play["min_def_dist_t0"])
    if def_sorted:
        d1_pid, d1x, d1y = def_sorted[0]
        closer1_name = pid_to_name.get(d1_pid, "Def")
        closer1_dist = math.hypot(d1x - cx0, d1y - cy0)
        d_dy = -14.5 if c_dy > 0 else 14.5
        d_dx = 15.0 if d1x < 18 else -18.0
        dtx = float(np.clip(d1x + d_dx, -47.0, 44.0))
        dty = float(np.clip(d1y + d_dy, -30.5, 30.5))
        ax.annotate(
            f"Closer 1: {closer1_name} ({closer1_dist:.1f} m, {play['closing_speed_1']:.1f} m/s)",
            xy=(d1x, d1y),
            xytext=(dtx, dty),
            fontsize=7.6,
            fontweight="bold",
            color=OI_VERMILION,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=OI_VERMILION, alpha=0.94, lw=0.9),
            arrowprops=dict(arrowstyle="-", color=OI_VERMILION, lw=0.85),
            zorder=9,
        )

    outcome_txt = (
        "CLEAN ESCAPE + LINE BREAK"
        if (int(play["is_clean_retention"]) == 1 and int(play["any_line_break"]) == 1)
        else ("CLEAN ESCAPE" if int(play["is_clean_retention"]) == 1 else "TURNOVER UNDER SQUEEZE")
    )
    epv_txt = f"{play['net_action_epv']:+.4f}" if pd.notna(play["net_action_epv"]) else "n/a"
    subtitle = (
        f"{play['team_name']} vs {play['opp_team_name']}  |  P{int(play['period'])} {int(play['minute_start']):02d}:{int(play['second_start']):02d}  |  {play['overall_pressure_start'].replace('_', ' ').title()}\n"
        f"xRetain = {100*play['x_retain']:.1f}%  |  Outcome: {outcome_txt}  |  Net EPV: {epv_txt}\n"
        f"Opp. Voronoi (R=12m): {poly_area:.1f} m^2  |  Free exit: {gap_deg:.0f} deg  |  Closer 1: {closer1_dist:.1f} m  |  Ball in: {play['ball_arrival_speed']:.1f} m/s"
    )
    ax.set_title(f"{panel_title}\n{subtitle}", fontsize=8.7, fontweight="bold", color=OI_DARK, pad=10, loc="left")

    return {
        "match_id": mid,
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
    """Generate Fig 1: Side-by-side mplsoccer contrast of High-xRetain Escape vs Low-xRetain Squeeze."""
    play_high, play_low = _select_contrast_receptions(df)

    pitch = Pitch(
        pitch_type="skillcorner",
        pitch_length=105,
        pitch_width=68,
        pitch_color="#F8FAF8",
        line_color="#9CA3AF",
        linewidth=1.1,
    )
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 7.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    meta_high = _plot_single_escape_panel(
        axes[0], pitch, play_high, data_dir, "A. High-xRetain Escape: Wide Voronoi & Open Exit Sector", OI_GREEN
    )
    meta_low = _plot_single_escape_panel(
        axes[1], pitch, play_low, data_dir, "B. Low-xRetain Squeeze: Tight Voronoi & Rapid Closer 1", OI_VERMILION
    )

    legend_handles = [
        mpatches.Patch(color=OI_GREEN, alpha=0.35, label="Opponent Voronoi cell (R=12 m, escape)"),
        mpatches.Patch(color=OI_VERMILION, alpha=0.35, label="Opponent Voronoi cell (R=12 m, turnover)"),
        mpatches.Patch(color=OI_SKY, alpha=0.35, label="Largest unobstructed exit sector (0-360 deg)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_AMBER, markeredgecolor=OI_DARK, markersize=8, label="Ball carrier at reception (t0)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI_VERMILION, markeredgecolor="#FFF", markersize=8, label="Closest 2 defenders (0.5 s vector)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFF", markeredgecolor=OI_BLUE, markersize=8, label="Attacking teammates (L -> R)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D1D5DB",
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "pressescape: Strictly Ex-Ante (t <= 0 s) Opponent Voronoi Polygons & Closing Kinematics (A-League 2024/25)",
        fontsize=12.4,
        fontweight="bold",
        color=OI_DARK,
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.90])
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
    """Generate Fig 2: Panel A (Strict t<=0s 2D SHAP + Ablation) + Panel B (EB PROE vs Net Action EPV Quadrant)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.7), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.18]})
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: Out-of-Fold SHAP of Pure Open-Source 2D Kinematics (Tier 2, strict t<=0s) ----
    top_sh = shap_df.head(11).iloc[::-1]
    colors = [OI_GREEN if d == "+" else OI_VERMILION for d in top_sh["direction"]]
    bars = ax1.barh(top_sh["label"], top_sh["mean_abs_shap"], color=colors, edgecolor="#FFFFFF", height=0.72, alpha=0.90)
    for bar, val, d, is2d in zip(bars, top_sh["mean_abs_shap"], top_sh["direction"], top_sh["is_2d_kinematic"]):
        tag = f" {val:.3f} ({d})" + (" [2D]" if is2d else "")
        ax1.text(val + 0.005, bar.get_y() + bar.get_height() / 2.0, tag, va="center", ha="left", fontsize=8.0, color=OI_DARK, fontweight="bold" if is2d else "normal")

    ax1.set_xlim(0, top_sh["mean_abs_shap"].max() * 1.44)
    ax1.set_xlabel("Mean |SHAP value| (out-of-fold log-odds impact, 20-fold GroupKFold)", fontsize=9.0, fontweight="bold", color=OI_DARK)
    ax1.set_title("A. Strict t<=0s 2D Kinematic Drivers (kloppy-Portable Tier 2)", fontsize=10.3, fontweight="bold", color=OI_DARK, loc="left", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="y", labelsize=8.4)

    sh_leg = [
        mpatches.Patch(color=OI_GREEN, label="Higher value -> MORE clean retention (+)"),
        mpatches.Patch(color=OI_VERMILION, label="Higher value -> MORE turnovers (-)"),
    ]
    ax1.legend(handles=sh_leg, loc="lower right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")

    ab_txt = (
        f"20-Fold LOMO-CV (N={metrics['n_pressured_possessions']:,}, Max VIF={metrics['max_vif_after_pruning']:.2f})\n"
        f"Const Brier: {metrics['const_brier']:.4f}\n"
        f"Tier 1 (Context) : AUC {metrics['tier1_auc']:.3f} | Brier {metrics['tier1_brier']:.4f}\n"
        f"Tier 2 (2D Pure) : AUC {metrics['tier2_2d_auc']:.3f} | Brier {metrics['tier2_2d_brier']:.4f}\n"
        f"Tier 2b (Native) : AUC {metrics['tier2b_nat_lgb_auc']:.3f} | Brier {metrics['tier2b_nat_lgb_brier']:.4f}\n"
        f"Tier 3 (Hybrid*) : AUC {metrics['tier3_hyb_lgb_auc']:.3f} | Brier {metrics['tier3_hyb_lgb_brier']:.4f}\n"
        f"*Sigmoid cal: ECE={metrics['tier3_hyb_lgb_ece']:.4f}, Slope={metrics['tier3_hyb_lgb_slope']:.2f}"
    )
    ax1.text(
        0.98, 0.20, ab_txt, transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=7.3, family="monospace", color=OI_DARK,
        bbox=dict(boxstyle="round,pad=0.36", fc="#F9FAFB", ec="#9CA3AF", alpha=0.95),
    )

    # ---- Panel B: Empirical-Bayes PROE vs Net Action EPV Scouting Quadrant ----
    qual = scouting_df[scouting_df["n_actions"] >= 30].copy()
    qual["mean_net_epv_x1000"] = 1000.0 * qual["mean_net_epv"].fillna(0.0)
    ot_vals = qual["onetouch_p30tip"].fillna(qual["onetouch_p30tip"].median())

    sc = ax2.scatter(
        qual["eb_oe_pp"],
        qual["mean_net_epv_x1000"],
        c=ot_vals,
        cmap="viridis",
        s=42 + 1.7 * qual["n_actions"],
        alpha=0.86,
        edgecolor=OI_DARK,
        linewidth=0.6,
        zorder=4,
    )
    ax2.axvline(0.0, color=OI_DARK, lw=1.1, ls="--", alpha=0.75, zorder=2)
    med_epv = float(qual["mean_net_epv_x1000"].median())
    ax2.axhline(med_epv, color=OI_GRAY, lw=1.0, ls=":", alpha=0.75, zorder=2)

    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, shrink=0.88)
    cbar.set_label("Season Macro One-Touch Passes / 30m TIP", fontsize=8.4, color=OI_DARK)
    cbar.ax.tick_params(labelsize=8.0)

    ax2.text(0.98, 0.97, "ELITE PROGRESSIVE\nPRESS-RESISTANT", transform=ax2.transAxes, ha="right", va="top", fontsize=7.6, fontweight="bold", color=OI_GREEN, alpha=0.92)
    ax2.text(0.98, 0.03, "SAFE RECYCLERS\n(High PROE, Lower EPV)", transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=OI_BLUE, alpha=0.85)
    ax2.text(0.02, 0.03, "PRESS-VULNERABLE", transform=ax2.transAxes, ha="left", va="bottom", fontsize=7.5, fontweight="bold", color=OI_VERMILION, alpha=0.85)

    # Top 5 PROE + top progressive positive-PROE player, sorted cleanly vertically for zero overlap
    elite_prog = qual[qual["eb_oe_pp"] > 0.5].nlargest(2, "mean_net_epv_x1000")
    to_label = pd.concat([qual.nlargest(5, "eb_oe_pp"), elite_prog]).drop_duplicates("player_id").head(6)
    to_label = to_label.sort_values("mean_net_epv_x1000", ascending=False)

    x_min, x_max = float(qual["eb_oe_pp"].min()), float(qual["eb_oe_pp"].max())
    y_min, y_max = float(qual["mean_net_epv_x1000"].min()), float(qual["mean_net_epv_x1000"].max())
    x_span = max(1.0, x_max - x_min)
    y_span = max(1.0, y_max - y_min)

    # Place labels cleanly to the right of the data cloud with evenly spaced vertical slots
    y_slots = np.linspace(y_max - 0.14 * y_span, y_min + 0.24 * y_span, len(to_label))
    label_audit = []
    for (_, row), y_slot in zip(to_label.iterrows(), y_slots):
        x0 = float(row["eb_oe_pp"])
        y0 = float(row["mean_net_epv_x1000"])
        lbl = f"{row['player_name']} ({x0:+.1f} pp)"
        x_txt = x_max + 0.05 * x_span
        ax2.annotate(
            lbl,
            xy=(x0, y0),
            xytext=(x_txt, float(y_slot)),
            fontsize=7.8,
            fontweight="bold",
            color=OI_DARK,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#9CA3AF", alpha=0.94),
            arrowprops=dict(arrowstyle="-|>", color=OI_GRAY, lw=0.85, mutation_scale=8, shrinkA=0, shrinkB=4),
            zorder=7,
        )
        label_audit.append({"player_name": str(row["player_name"]), "x_eb_oe_pp": round(x0, 3), "y_net_epv_x1000": round(y0, 3), "label": lbl})

    ax2.set_xlabel("Empirical-Bayes PROE: Clean Retention Over Expected [pp] (n >= 30)", fontsize=9.0, fontweight="bold", color=OI_DARK)
    ax2.set_ylabel("Mean Net Action EPV Under Pressure [x 10^-3]", fontsize=9.0, fontweight="bold", color=OI_DARK)
    ax2.set_title(
        f"B. Press-Resistance Scouting Quadrant (unclipped m0={metrics['eb_prior_m0']:.0f}) vs Progressive Value",
        fontsize=10.1,
        fontweight="bold",
        color=OI_DARK,
        loc="left",
        pad=10,
    )
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlim(x_min - 0.10 * x_span, x_max + 0.56 * x_span)
    ax2.set_ylim(y_min - 0.14 * y_span, y_max + 0.14 * y_span)

    c_lines = ["A-League Retention Collapse:"]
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
        0.02, 0.97, "\n".join(c_lines), transform=ax2.transAxes, ha="left", va="top",
        fontsize=7.1, family="monospace", color=OI_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F9FAFB", ec="#9CA3AF", alpha=0.94),
        zorder=7,
    )

    fig.suptitle(
        "Escaping the Squeeze: Strict Ex-Ante 2D Kinematic Press Resistance & Scouting (A-League 2024/25)",
        fontsize=12.4,
        fontweight="bold",
        color=OI_DARK,
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return label_audit
