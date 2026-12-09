# Escaping the Squeeze: 2D Kinematic Press Resistance and Progressive Value in Broadcast Football Tracking

**Authors:** Xabier Almodóvar and Unai Maguregui  
**Track:** SkillCorner × PySport Analytics Cup 2.0 — Football Track (`pressescape` Package)

---

## 1. Football Problem & Tactical Relevance

Building out under intense pressure defines modern football. Across the 2024/25 Australian A-League, clean retention collapses monotonically as initial pressure rises: from 92.6% (20.6% line breaks) under `no_pressure` to 74.9% under `medium_pressure`, 58.4% under `high_pressure`, and 48.4% (1.6% line breaks, `-0.0012` mean pass EPV) under `very_high_pressure`. Raw pass completion misleads scouts by mixing unpressured circulation with genuine press resistance.

Across 20 A-League matches, we measure how much of clean press escape is explained by pure 10 Hz reception kinematics strictly at or before ball arrival (`t <= 0 s`)—opponent-only Voronoi escape cells clipped to a 12 m local radius, unobstructed exit sectors, dual-defender closing velocities, incoming ball speed, and open forward lanes—and which players outperform calibrated expectation.

---

## 2. Data Hygiene, Strict Causality & Anti-Leakage Architecture

Our pipeline processes all 20 A-League 2024/25 tracking matches (10.0 Hz, 1,244,814 frames, 633,035 in-play frames) and consolidated season Passing and Physical aggregates from SkillCorner Open Data without redistributing raw files. Five hygiene fixes govern preprocessing: retaining match `1953632` despite its erroneous JSON `status = "not_started"`, removing ghost `player_id 973077`, rescaling pitches (`104`, `105`, `106 m`) to canonical `105 x 68 m`, normalizing attack left-to-right, and consolidating multi-position and transferred players into one minute-weighted row per player.

Across **8,475 pressured possessions** (`medium`, `high`, `very_high` pressure; 266 players, 103 with `n >= 30`, 4,086 under `high/very_high`), two audits hardened causality and geometry. First, we **excluded retrospective `team_in_possession_phase_type`** (whose `chaotic` label uses post-reception turnovers), keeping only strictly closed `prev_ip_phase`, `start_type`, and `game_state`. Second, pruning collinear `separation_start` (`VIF = 21.02`) in favor of continuous `min_def_dist_t0` leaves `Max VIF = 6.19` (all non-Voronoi features `<= 4.34`). Clipping Sutherland-Hodgman Voronoi cells against **opponents only** within pitch bounds and a 12-gon local circle (`R = 12 m`) prevents teammates from shrinking escape space and restores physically coherent positive SHAP attribution (`corr = +0.573`). A unit-tested perturbation check verifies that mutating future frames (`t > 0 s`) leaves all `t <= 0 s` features identical.

Because demanding immediate forward progression penalizes 26.0% of clean `build_up` retentions, our target is **clean retention (`is_clean_retention`, 66.1%)**, paired in scouting with realized **net action EPV**.

![Ex-ante 2D opponent Voronoi escape polygons and defender closing kinematics across two real A-League receptions](outputs/fig1_spatial_geometry_pitch.png)

Figure 1 contrasts two detected receptions on an `mplsoccer` pitch. Left (`Melbourne City vs CC Mariners`, P1 27:27): S. Souprayen receives a 4.4 m/s pass inside a 235.8 m² opponent Voronoi cell with a 306-degree exit sector as A. Kuol closes from 3.3 m (`xRetain = 89.1%`), executing a line-breaking escape (`+0.0086` net EPV). Right (`Auckland FC vs CC Mariners`, P2 46:37): N. Moreno receives an 11.7 m/s pass trapped in 60.2 m² with H. Eames closing from 1.8 m at 2.7 m/s (`xRetain = 27.2%`), losing possession (`-0.0020` net EPV).

---

## 3. Validation, Calibration, 2D Ablation & Empirical-Bayes Scouting

All preprocessors, Sigmoid (Platt) calibrators, models, and SHAP explainers are fit strictly inside **20-fold Leave-One-Match-Out `GroupKFold`** by `match_id`, with 1,000 match-clustered bootstrap replicates for 95% CIs and Holm-Bonferroni Wilcoxon tests.

Relative to the constant baseline (`Brier = 0.2241`, `Log-Loss = 0.6404`), our pure open-source **Tier 2** LightGBM model (strict `t <= 0 s` context plus 10 Hz 2D kinematics, zero proprietary pressure labels) lifts `Tier 1` context (`AUC = 0.599`, `Brier = 0.2163`) to **`ROC-AUC = 0.649`** (95% CI `[0.639, 0.659]`), **`Brier = 0.2094`** (`BSS = 6.6%`, `Holm p = 3.81e-6`). Combining 2D kinematics with VIF-pruned native ratings (**Tier 3 Hybrid**, in-fold Sigmoid calibration) achieves **`ROC-AUC = 0.721`** (`[0.708, 0.732]`), **`Brier = 0.1897`** (`BSS = 15.3%`, `Log-Loss = 0.5612`, `ECE = 0.0104`, slope `1.06`), significantly beating native ratings alone (`Tier 2b: AUC = 0.707`, `Brier = 0.1928`) on both LightGBM (`+0.0134` AUC, `Holm p = 5.86e-4`) and Logistic Regression (`0.674 -> 0.690`, `Holm p = 5.86e-4`).

![Out-of-fold strict ex-ante 2D SHAP drivers and Empirical-Bayes PROE vs net EPV scouting quadrant](outputs/fig2_model_shap_and_scouting_matrix.png)

Out-of-fold SHAP from `kloppy`-portable Tier 2 (Figure 2A) shows controlled reception speed (`0.160`, `-`), open forward lanes (`0.097`, `+`), softer ball arrival (`0.094`, `-`), nearest-defender distance (`0.084`, `+`), dual closing speeds (`-`), and opponent Voronoi area (`0.047`, `+`) govern escape. Unclipped Empirical-Bayes shrinkage (`m0 = 148`, skill SD `3.9 pp`) yields **Press Resistance Over Expected (`PROE`)** (Figure 2B), with significant split-half stability across alternating matches (`Spearman rho = 0.369`, `p = 0.045`, `n >= 20/half`, `K = 30`). Leaders (`n >= 30`): R. Teague (`+5.3 pp`, 18.5 one-touch/30m TIP), A. Burke-Gilroy (`+4.6 pp`, `+0.0089` EPV), K. Bos (`+4.6 pp`, `+0.0073`), L. Verstraete (`+3.7 pp`, 138 receptions), and B. Kraev (`+3.6 pp`, `+0.0084`).

---

## 4. Open-Source Architecture & Reproducibility

`pressescape` is an MIT-licensed package whose pure NumPy `(N, 2)` Voronoi, exit-sector, and closing-velocity kernels plug directly into `kloppy` and `mplsoccer`. Run `pip install -e .`, verify all 11 tests via `pytest -v`, and reproduce all outputs via `python run_pipeline.py --data-dir "../opendata"`.
