# Escaping the Squeeze: 2D Kinematic Press Resistance and Progressive Value in Broadcast Football Tracking

**Authors:** Xabier Almodóvar and Unai Maguregui  
**Track:** SkillCorner × PySport Analytics Cup 2.0 — Football Track (`pressescape` Package)

---

## 1. Football Problem & Tactical Relevance

Building out under intense pressure defines modern football. Across the 2024/25 Australian A-League, clean retention collapses monotonically as initial pressure escalates: from 92.6% retention (20.6% line breaks) under `no_pressure` down to 74.9% under `medium_pressure`, 58.4% under `high_pressure`, and just 48.4% retention (1.6% line breaks, `-0.0012` mean pass EPV) under `very_high_pressure`. Raw pass-completion rates mislead scouts by blending unpressured circulation with players who absorb rapid closing speed and still progress play.

Across 20 A-League matches, we ask how much of clean press escape is explained by pure 10 Hz two-dimensional reception kinematics strictly at or before ball arrival (`t <= 0 s`)—clipped Voronoi escape area, unobstructed angular exit sectors, dual-defender closing speeds, incoming ball velocity, and open forward lanes—and which players outperform geometric expectation.

---

## 2. Data Hygiene, VIF Pruning & Anti-Leakage Architecture

Our pipeline ingests all 20 A-League 2024/25 tracking matches (10.0 Hz, 1,244,814 frames, 633,035 in-play frames) and consolidated season Passing and Physical aggregates from SkillCorner Open Data without redistributing raw data. Five hygiene fixes govern preprocessing: retaining match `1953632` despite its erroneous JSON `status = "not_started"`, removing ghost `player_id 973077`, rescaling pitches (`104 m`, `105 m`, `106 m`) to canonical `105 x 68 m`, normalizing tracking to left-to-right attack, and consolidating multi-position and transferred players in season aggregates into one minute-weighted row per player.

Across all **8,475 pressured possessions** (`medium`, `high`, and `very_high` pressure; 266 players, 103 with at least 30 possessions, 4,086 under `high/very_high` pressure), a Variance Inflation Factor audit detected severe collinearity between native `separation_start` (`VIF = 21.02`) and our continuous 10 Hz `min_def_dist_t0` (`VIF = 19.06`). Pruning `separation_start` cuts maximum hybrid VIF to **`4.25`**. All post-event columns (`*_end`, `duration`, `pass_outcome`, `*_line_break`, `*_epv_delta_*`) are strictly excluded as predictors, and a unit-tested temporal perturbation check confirms that mutating future frames (`t > 0 s`) leaves all `t <= 0 s` features identical.

Because requiring immediate forward progression penalizes 26.0% of clean `build_up` retentions, our primary calibrated target is **clean retention under pressure (`is_clean_retention`, 66.1% base rate)**, paired in scouting with realized **net action EPV** to separate progressive press-resistant elites from safe recyclers.

![Ex-ante 2D Voronoi escape polygons and defender closing kinematics across two real high-pressure A-League receptions](outputs/fig1_spatial_geometry_pitch.png)

Figure 1 contrasts two fully detected `high_pressure` receptions on an `mplsoccer` pitch. On the left (`Brisbane FC vs Perth Glory`, P2 74:35), J. O'Shea receives an 8.7 m/s pass inside a 32.1 m² clipped Voronoi cell with a 101-degree free exit sector while N. Pennington closes at 3.7 m/s (`xRetain = 35.8%`), executing a clean line-breaking escape (`+0.0089` net EPV). On the right (`Western Sydney vs Wellington P FC`, P2 56:45), D. Scicluna faces a comparable 31.9 m² cell with K. Barbarouses closing at 5.5 m/s (`xRetain = 7.5%`), losing possession (`-0.0050` net EPV).

---

## 3. Validation, 2D Ablation & Empirical-Bayes Scouting

All preprocessors, models, and SHAP explainers are fit strictly inside **20-fold Leave-One-Match-Out `GroupKFold`** by `match_id`, paired with 1,000 match-clustered bootstrap replicates for 95% confidence intervals and Holm-Bonferroni corrected Wilcoxon tests.

Against the constant baseline (`Brier = 0.2241`, `Log-Loss = 0.6404`), our pure open-source **Tier 2** LightGBM model (pitch context plus 10 Hz 2D kinematics, zero proprietary SkillCorner pressure ratings) lifts performance from `Tier 1` context (`AUC = 0.712`, `Brier = 0.1886`) to **`ROC-AUC = 0.741`** (95% CI `[0.728, 0.754]`), **`Brier = 0.1831`** (`BSS = 18.3%`, `Log-Loss = 0.5494`, `Holm p = 4.01e-5`). Combining our 2D kinematics with VIF-pruned native SkillCorner ratings (**Tier 3 Hybrid**) reaches **`ROC-AUC = 0.782`** (95% CI `[0.771, 0.792]`), **`Brier = 0.1707`** (`BSS = 23.9%`, `Log-Loss = 0.5160`), significantly beating native SkillCorner ratings alone (`Tier 2b: AUC = 0.772`, `Brier = 0.1733`) on **both** LightGBM (`+0.0099` AUC, `Holm p = 5.86e-4`) and Logistic Regression (`AUC = 0.751 -> 0.764`, `Holm p = 7.16e-4`).

![Out-of-fold 2D kinematic SHAP drivers and Empirical-Bayes PROE vs net EPV scouting quadrant](outputs/fig2_model_shap_and_scouting_matrix.png)

Out-of-fold SHAP from our pure `kloppy`-portable Tier 2 model (Figure 2A) confirms that central positioning (`0.168`, `-`), controlled reception velocity (`0.166`, `-`), softer ball arrival speed (`0.129`, `-`), open forward lanes (`0.090`, `+`), nearest-defender distance (`0.071`, `+`), and unobstructed exit sector (`0.057`, `+`) govern clean escape. Empirical-Bayes shrinkage (`m0 = 150`) yields **Press Resistance Over Expected (`PROE`)** (Figure 2B): among players with `n >= 30`, A. Burke-Gilroy (`+5.0 pp`, `+0.0089` net EPV), K. Bos (`+3.9 pp`, `+0.0073`), and T. Payne (`+2.8 pp`, `+0.0073`) pair top retention with progressive value, while R. Teague (`+4.3 pp`, 18.5 one-touch passes/30m TIP) and L. Verstraete (`+2.8 pp`, 138 receptions) anchor secure circulation. Because 20 matches remain exploratory, multi-season replication is recommended.

---

## 4. Open-Source Architecture & Reproducibility

`pressescape` ships as an MIT-licensed Python package whose pure NumPy Sutherland-Hodgman Voronoi polygons, angular exit wedges, and closing-velocity kernels plug directly into `kloppy` `TrackingDataset` objects and `mplsoccer` pitches. Run `pip install -e .`, verify all 10 unit and anti-leakage tests via `pytest -v`, and reproduce every result via `python run_pipeline.py --data-dir "../opendata"`.
