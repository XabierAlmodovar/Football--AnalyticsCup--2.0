"""
Master reproducible pipeline for pressescape (Proposal 3: Escaping the Squeeze).
Usage:
    pip install -e .
    python run_pipeline.py
    python run_pipeline.py --data-dir "../opendata" --output-dir "outputs"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pressescape.data_loader import resolve_data_dir
from pressescape.model import evaluate_press_escape_models
from pressescape.spatial_features import extract_press_escape_features
from pressescape.viz import plot_fig1_spatial_geometry, plot_fig2_shap_and_scouting


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pressescape end-to-end open-play kinematic press-resistance pipeline.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to SkillCorner opendata directory (default: ../opendata).")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for figures and metrics.")
    args = parser.parse_args()

    t_start = time.time()
    data_dir = resolve_data_dir(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Extracting strictly ex-ante (t <= 0s) open-play 2D kinematics from {data_dir} ...")
    t1 = time.time()
    df, collapse_df, df_geom = extract_press_escape_features(data_dir)
    print(
        f"      Extracted {len(df):,} open-play SC-pressured possessions & {len(df_geom):,} geometric-pressured "
        f"(<=5m) possessions across {df['match_id'].nunique()} matches in {time.time() - t1:.1f}s."
    )

    print("[2/3] Running VIF audit, 5-tier 20-fold LOMO-CV, inner-GroupKFold Platt, OOF SHAP, DL EB & 500-split stability ...")
    t2 = time.time()
    results = evaluate_press_escape_models(df, collapse_df, out_dir, df_geom=df_geom)
    m = results["metrics"]
    print(f"      Modeling complete in {time.time() - t2:.1f}s (Max VIF={m['max_vif_after_pruning']:.2f}, calibrator={m['selected_calibrator']}).")
    print(
        f"      T0 Const Brier={m['const_brier']:.5f} | T1(Pure xy) AUC={m['tier1_xy_auc']:.4f} | "
        f"T2(Pure 2D 0%SC) AUC={m['tier2_pure2d_auc']:.4f} Brier={m['tier2_pure2d_brier']:.5f} BSS={m['tier2_pure2d_bss']*100:.2f}%"
    )
    print(
        f"      T2b(Clean SC Native) AUC={m['tier2b_nat_lgb_auc']:.4f} Brier={m['tier2b_nat_lgb_brier']:.5f} | "
        f"T3(Hybrid Platt) AUC={m['tier3_hyb_lgb_auc']:.4f} Brier={m['tier3_hyb_lgb_brier']:.5f} "
        f"BSS={m['tier3_hyb_lgb_bss']*100:.2f}% ECE={m['tier3_hyb_lgb_ece']:.5f} Slope={m['tier3_hyb_lgb_slope']:.3f}"
    )
    gp = m.get("geometric_pressure_cohort", {})
    if gp:
        print(
            f"      Geometric-only (<=5m, N={gp['n_possessions']:,}): T1 xy AUC={gp['tier1_xy_auc']:.4f} -> "
            f"T2 Pure 2D AUC={gp['tier2_pure2d_auc']:.4f} (+{gp['auc_lift']:.4f}, Holm/Wilcoxon p={gp['wilcoxon_p_2sided']:.3e})"
        )
    print(
        f"      Voronoi SHAP: mean|SHAP|={m['voronoi_shap_mean_abs']:.4f} ({m['voronoi_shap_direction']}, "
        f"corr={m['voronoi_shap_corr']:+.3f}) | DL EB m0={m['eb_prior_m0']:.1f} (tau={m['eb_tau_skill_pp']:.2f} pp)"
    )

    print("[3/3] Generating 300 DPI mplsoccer figures ...")
    t3 = time.time()
    fig1_path = out_dir / "fig1_spatial_geometry_pitch.png"
    fig2_path = out_dir / "fig2_model_shap_and_scouting_matrix.png"
    plays_meta = plot_fig1_spatial_geometry(results["df"], data_dir, fig1_path)
    fig2_labels = plot_fig2_shap_and_scouting(results["shap"], results["scouting"], results["collapse"], m, fig2_path)
    (out_dir / "fig1_plays.json").write_text(json.dumps(plays_meta, indent=2), encoding="utf-8")
    (out_dir / "fig2_labels.json").write_text(json.dumps(fig2_labels, indent=2), encoding="utf-8")
    print(f"      Figures saved in {time.time() - t3:.1f}s.")

    for required in [fig1_path, fig2_path, out_dir / "press_escape_features.parquet", out_dir / "scouting_players.parquet", out_dir / "metrics.json"]:
        if not required.exists() or required.stat().st_size == 0:
            raise RuntimeError(f"Expected output missing or empty: {required}")

    print(f"Pipeline finished successfully in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
