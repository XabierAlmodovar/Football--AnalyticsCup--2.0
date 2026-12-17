# Escaping the Squeeze: 2D Kinematic Press Resistance in Open-Play Tracking

**Authors:** Xabier Almodovar and Unai Maguregui  
**Track:** SkillCorner × PySport Analytics Cup 2.0 (`pressescape` Package)

---

## 1. Football Problem & Open-Play Relevance

Escaping open-play pressure separates composed buildup teams from turnover-prone sides. Across 20 A-League 2024/25 matches (excluding set-piece restarts: throw-ins, corners, free kicks, goal kicks), clean retention collapses monotonically with initial pressure: **92.6%** (**21.2%** line breaks) under `no_pressure`, **87.2%** (`low`), **74.8%** (`medium`), **58.6%** (`high`), and **47.6%** (**1.8%** line breaks, `-0.0013` pass EPV) under `very_high_pressure`. Raw pass completion hides genuine press resistance by mixing unpressured circulation with tight escapes.

We built **`pressescape`**, an open-source Python package measuring how much open-play escape is governed by pure 10 Hz ex-ante kinematics (`t <= 0 s`) and which players beat calibrated expectation.

---

## 2. Hygiene, Double Causality Audit & Exact 2D Physics

Our pipeline processes all 20 matches (`1,244,814` total frames, `639,048` in-play frames) and consolidated season Passing/Physical aggregates without redistributing raw data. Preprocessing rescues match `1953632` (mislabeled `not_started`), removes `75` ghost `player_id 973077` rows, rescales stadiums (`104/105/106 m`) to `105 x 68 m`, normalizes attack left-to-right, and isolates **7,971 open-play pressured possessions** (`3,740` `high/very_high`, `266` players, `98` with `n >= 30`, `66.4%` clean retention).

Two audits hardened causality: excluding retrospective `team_in_possession_phase_type` and excluding `n_passing_options_at_start` / `n_passing_options_ahead_at_start`, which are `NaN` in 100% of possessions lasting `<= 0.5 s` (leaking future duration). Pruning collinear `separation_start` (`VIF = 24.29`) yields `Max VIF = 6.11` (all non-Voronoi features `<= 4.37`). Pure NumPy kernels compute opponent-only 12-gon Sutherland-Hodgman Voronoi cells (`R = 12 m`), unobstructed exit cones (`0–360°`), **relative closing rates** ($-\Delta d / \Delta t$), and strictly **pre-impact ball speed** (`[-0.3, -0.1 s]`). Because immediate progression penalizes **31.9%** of clean `build_up` retentions, our target is clean retention paired with orthogonal conditional clean EPV.

![Ex-ante open-play Voronoi escape polygons and relative closing kinematics](outputs/fig1_spatial_geometry_pitch.png)

Figure 1 contrasts two open-play pass receptions (`mplsoccer` zoom). Left (`Melbourne City vs CC Mariners`, P1 27:27): S. Souprayen receives a `4.0 m/s` pass inside `235.8 m²` (`306°` exit, A. Kuol closing at `+3.0 m/s` from `3.3 m`, `xRetain = 88.8%`) and breaks a line (`+0.0086` EPV). Right (`Macarthur FC vs Melbourne City`, P1 12:29): C. Ikonomidis faces an `11.4 m/s` pass trapped in `56.8 m²` (`133°` exit, S. Souprayen closing at `+3.7 m/s` from `2.7 m`, `xRetain = 30.5%`), turning it over (`-0.0196` honest EPV subtracting lost possession value).

---

## 3. Validation, Match-Grouped Calibration & 5-Tier Ablation

All preprocessors, single LightGBMs, and **match-grouped inner-`GroupKFold` Platt calibrators** (avoiding bagging confounds) fit inside **20-fold Leave-One-Match-Out `GroupKFold`**, evaluated via 1,000 match-clustered bootstraps and two-sided Holm-Bonferroni Wilcoxon tests.

Across 20-fold LOMO-CV (open play, `N = 7,971`), performance (`AUC` / `Brier` / `BSS` / `LogLoss` / `ECE`) improves monotonically:

- **Tier 0 (Constant Baseline):** `0.500` / `0.2233` / `0.0%` / `0.6387` / `0.0000`
- **Tier 1 (Pure `xy`, 0% SC):** `0.558` / `0.2210` / `1.0%` / `0.6336` / `0.0113`
- **Tier 2 (Pure 2D, 0% SC, `kloppy`):** `0.629` / `0.2120` / `5.0%` / `0.6141` / `0.0141`
- **Tier 2b (Clean Native SkillCorner):** `0.670` / `0.2052` / `8.1%` / `0.5977` / `0.0082`
- **Tier 3 (Hybrid, Group-Platt):** **`0.688`** / **`0.2007`** / **`10.1%`** / **`0.5871`** / **`0.0119`**

Pure 2D kinematics (**Tier 2**, 0% SkillCorner) lift `xy` by **`+0.071` AUC** (`CI [0.620, 0.637]`, `Holm p = 7.63e-6`). Under a **100% geometric pressure filter** (`min_def_dist_t0 <= 5.0 m`, `N = 7,356`, zero SkillCorner filtering), Tier 2 jumps `0.585 -> 0.664` AUC (`+0.078`, `BSS = 7.6%`, `ECE = 0.0051`, `p = 1.91e-6`). Adding 2D kinematics to clean SkillCorner ratings (**Tier 3**, slope `1.03`, `CI [0.677, 0.699]`) beats native ratings alone on LightGBM (`+0.018` AUC, `Holm p = 1.14e-5`) and Logistic Regression (`0.657 -> 0.679`, `Holm p = 1.05e-4`).

![Out-of-fold open-play 2D SHAP drivers and PROE vs clean progressive EPV quadrant](outputs/fig2_model_shap_and_scouting_matrix.png)

Base-model OOF SHAP (Figure 2A) highlights pitch `x` (`0.209`, `+`), center distance (`0.153`, `-`), forward velocity `vx` (`0.149`, `-`), grouped event context (`0.137`), pre-impact ball speed (`0.115`, `-`), forward lanes (`0.096`, `+`), carrier speed (`0.092`, `-`), nearest-defender distance (`0.083`, `+`), relative closing (`0.049`/`0.039`, `-`), Voronoi area (`0.036`, `+`, `corr = +0.559`), and exit cone (`0.024`, `+`).

---

## 4. Tactical Takeaway for Sporting Directors & Open-Source Package

Inverse-variance **DerSimonian-Laird** Empirical-Bayes shrinkage (`m0 = 142`, skill SD `4.0 pp`, `Spearman rho >= 0.997` across `m0 = 50..250`) separates two scouting archetypes (Figure 2B, `n >= 30`, orthogonal clean EPV median `+6.8 × 10⁻³`):
- **Press Controllers:** **R. Teague** (`+5.9 pp`, `18.5` 1-touch/30m, `+3.5` clean EPV) and **L. Verstraete** (`+3.9 pp`, `127` actions, `15.1` 1-touch/30m, `+2.7`).
- **Progressive Escapers:** **A. Burke-Gilroy** (`+5.3 pp`, `+10.3`), **K. Bos** (`+5.2 pp`, `+8.3`), and **B. Kraev** (`+3.6 pp`, `+11.7`).

*Caveat:* Across 500 random 10-vs-10 match splits (`n >= 20/half`, median `37`/half), median `PROE` `rho = 0.194` (`IQR [0.111, 0.276]`) matches expected split-half reliability (`ICC = 0.207`), confirming recruitment needs ~15–20 matches (`~140` actions); team coverage also varies (`Auckland FC = 7` vs `Newcastle = 1`).

MIT-licensed **`pressescape`** includes a duck-typed `kloppy` Frame adapter (`extract_frame_kinematics_from_kloppy`) and **14 `pytest` tests** verified in GitHub Actions CI (`.github/workflows/ci.yml`). Run `pip install -e ".[dev]"`, `pytest -v`, and `python run_pipeline.py --data-dir "../opendata"`. [LICENSE.md](LICENSE.md).
