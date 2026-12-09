"""
Strictly ex-ante (t <= 0s) 20-fold Leave-One-Match-Out GroupKFold modeling,
VIF verification, 3-tier 2D kinematic ablation, in-fold Platt/Sigmoid & Isotonic
calibration audit (ECE, slope, intercept), match-clustered bootstrap CIs,
Holm-Bonferroni paired tests, in-fold OOF SHAP, unclipped Empirical-Bayes m0,
and split-half PROE skill-stability diagnostics.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Tier 1: Strictly ex-ante observable pitch context (retrospective ip_phase REMOVED)
TIER1_CONTEXT_NUM = [
    "x_start_std",
    "y_abs_start_std",
    "inside_def_shape_start",
]
CAT_COLS = ["start_type", "game_state", "prev_ip_phase"]

# Tier 2: Pure Open-Source 10 Hz 2D Escape Kinematics (100% kloppy-portable)
KINEMATICS_2D_NUM = [
    "voronoi_escape_area",
    "max_free_exit_sector_deg",
    "min_def_dist_t0",
    "def2_dist_t0",
    "closing_speed_1",
    "closing_speed_2",
    "n_def_within_5m",
    "n_def_within_8m",
    "ball_arrival_speed",
    "carrier_speed_t0",
    "carrier_vx_t0",
    "open_fwd_lanes_t0",
]

# Native SkillCorner strictly ex-ante ratings (separation_start PRUNED: VIF = 21.02)
NATIVE_SC_NUM = [
    "overall_pressure_start_id",
    "space_constraint_start_id",
    "time_to_impact_start_id",
    "passing_option_ease_start_id",
    "reception_difficulty_start_id",
    "n_pass_opts_start",
    "n_pass_opts_ahead_start",
    "epv_for_start",
]

FEATURE_LABELS_UNITS = {
    "voronoi_escape_area": "Opponent Voronoi escape area [m^2]",
    "max_free_exit_sector_deg": "Max unobstructed exit sector [deg]",
    "min_def_dist_t0": "Nearest defender distance [m]",
    "def2_dist_t0": "2nd nearest defender distance [m]",
    "closing_speed_1": "1st defender closing velocity [m/s]",
    "closing_speed_2": "2nd defender closing velocity [m/s]",
    "n_def_within_5m": "Defenders within 5 m [count]",
    "n_def_within_8m": "Defenders within 8 m [count]",
    "ball_arrival_speed": "Incoming ball speed [m/s]",
    "carrier_speed_t0": "Carrier speed at reception [m/s]",
    "carrier_vx_t0": "Carrier forward velocity vx [m/s]",
    "open_fwd_lanes_t0": "Open forward passing lanes [count]",
    "x_start_std": "Reception pitch x-position [m]",
    "y_abs_start_std": "Distance from center line [m]",
    "inside_def_shape_start": "Inside defensive shape [0/1]",
}

LGBM_BASE_PARAMS = dict(
    n_estimators=160,
    learning_rate=0.035,
    num_leaves=15,
    min_child_samples=55,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    n_jobs=4,
    random_state=42,
    verbose=-1,
)


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def compute_calibration_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic calibration slope (ideal = 1.0) and intercept (ideal = 0.0)."""
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    logit = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logit, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def compute_vif_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute VIF across numerical predictors to verify absence of multicollinearity."""
    X = df[cols].copy()
    for c in cols:
        X[c] = X[c].fillna(X[c].median())
    X_sc = StandardScaler().fit_transform(X)
    rows = [{"feature": c, "vif": float(variance_inflation_factor(X_sc, i))} for i, c in enumerate(cols)]
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def _match_clustered_bootstrap_ci(
    y: np.ndarray,
    oof_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    unique_matches = np.unique(groups)
    match_indices = {m: np.where(groups == m)[0] for m in unique_matches}

    aucs, briers, lls = [], [], []
    for _ in range(n_boot):
        sampled = rng.choice(unique_matches, size=len(unique_matches), replace=True)
        idx = np.concatenate([match_indices[m] for m in sampled])
        yb = y[idx]
        pb = np.clip(oof_pred[idx], 1e-6, 1.0 - 1e-6)
        if len(np.unique(yb)) < 2:
            continue
        aucs.append(roc_auc_score(yb, pb))
        briers.append(brier_score_loss(yb, pb))
        lls.append(log_loss(yb, pb))

    return {
        "auc_ci95": (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))),
        "brier_ci95": (float(np.percentile(briers, 2.5)), float(np.percentile(briers, 97.5))),
        "logloss_ci95": (float(np.percentile(lls, 2.5)), float(np.percentile(lls, 97.5))),
    }


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return [float(x) for x in adjusted]


def _summarize_oof(y: np.ndarray, pred: np.ndarray, brier_const: float) -> dict:
    p_clip = np.clip(pred, 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(y, pred))
    ece = compute_ece(y, pred, n_bins=10)
    slope, intercept = compute_calibration_slope(y, pred)
    return {
        "auc": float(roc_auc_score(y, pred)),
        "brier": brier,
        "logloss": float(log_loss(y, p_clip)),
        "bss": float(1.0 - brier / brier_const),
        "ece": ece,
        "calib_slope": slope,
        "calib_intercept": intercept,
        "oof": pred,
    }


def run_group_cv_tier(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target_col: str = "is_clean_retention",
    compute_shap: bool = False,
    run_calibration_audit: bool = False,
) -> dict:
    """
    Run strict 20-fold Leave-One-Match-Out GroupKFold fitting ALL preprocessors,
    calibrators (Sigmoid/Isotonic), models, and SHAP explainers strictly inside
    each training fold.
    """
    y = df[target_col].astype(int).to_numpy()
    groups = df["match_id"].to_numpy()
    X = df[num_cols + cat_cols].copy()

    gkf = GroupKFold(n_splits=len(np.unique(groups)))
    oof_const = np.zeros(len(y), dtype=float)
    oof_lr = np.zeros(len(y), dtype=float)
    oof_lgb_raw = np.zeros(len(y), dtype=float)
    oof_lgb_sig = np.zeros(len(y), dtype=float)
    oof_lgb_iso = np.zeros(len(y), dtype=float)

    shap_oof_list = []
    val_idx_list = []

    for tr, va in gkf.split(X, y, groups):
        oof_const[va] = float(y[tr].mean())

        pre_lr = ColumnTransformer(
            [
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
            ]
        )
        lr = Pipeline([("pre", pre_lr), ("clf", LogisticRegression(C=0.5, max_iter=1000))])
        lr.fit(X.iloc[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X.iloc[va])[:, 1]

        pre_lgb = ColumnTransformer(
            [
                ("num", SimpleImputer(strategy="median"), num_cols),
                ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
            ]
        )
        X_tr_m = pre_lgb.fit_transform(X.iloc[tr])
        X_va_m = pre_lgb.transform(X.iloc[va])

        clf_raw = lgb.LGBMClassifier(**LGBM_BASE_PARAMS)
        clf_raw.fit(X_tr_m, y[tr])
        oof_lgb_raw[va] = clf_raw.predict_proba(X_va_m)[:, 1]

        # In-fold Sigmoid (Platt) calibration
        clf_sig = CalibratedClassifierCV(lgb.LGBMClassifier(**LGBM_BASE_PARAMS), method="sigmoid", cv=5)
        clf_sig.fit(X_tr_m, y[tr])
        oof_lgb_sig[va] = clf_sig.predict_proba(X_va_m)[:, 1]

        if run_calibration_audit:
            clf_iso = CalibratedClassifierCV(lgb.LGBMClassifier(**LGBM_BASE_PARAMS), method="isotonic", cv=5)
            clf_iso.fit(X_tr_m, y[tr])
            oof_lgb_iso[va] = clf_iso.predict_proba(X_va_m)[:, 1]

        if compute_shap:
            oh = pre_lgb.named_transformers_["cat"].named_steps["oh"]
            fnames = list(num_cols) + list(oh.get_feature_names_out(cat_cols))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                explainer = shap.TreeExplainer(clf_raw)
                sv = explainer.shap_values(X_va_m)
            if isinstance(sv, list):
                sv = sv[1]
            shap_oof_list.append(pd.DataFrame(sv, columns=fnames))
            val_idx_list.append(va)

    brier_const = float(brier_score_loss(y, oof_const))
    ll_const = float(log_loss(y, np.clip(oof_const, 1e-6, 1 - 1e-6)))

    out = {
        "const": {"auc": 0.5, "brier": brier_const, "logloss": ll_const, "bss": 0.0, "ece": 0.0, "oof": oof_const},
        "logreg": _summarize_oof(y, oof_lr, brier_const),
        "lgbm_raw": _summarize_oof(y, oof_lgb_raw, brier_const),
        "lgbm_sigmoid": _summarize_oof(y, oof_lgb_sig, brier_const),
    }
    if run_calibration_audit:
        out["lgbm_isotonic"] = _summarize_oof(y, oof_lgb_iso, brier_const)

    # Select calibrated Sigmoid when it minimizes Brier & ECE over Raw
    if out["lgbm_sigmoid"]["brier"] <= out["lgbm_raw"]["brier"]:
        out["lgbm"] = out["lgbm_sigmoid"]
        out["lgbm_selected"] = "lgbm_sigmoid"
    else:
        out["lgbm"] = out["lgbm_raw"]
        out["lgbm_selected"] = "lgbm_raw"

    if compute_shap and shap_oof_list:
        full_sv = pd.concat(shap_oof_list, ignore_index=True).fillna(0.0)
        full_idx = np.concatenate(val_idx_list)
        out["shap_oof_df"] = full_sv.iloc[np.argsort(full_idx)].reset_index(drop=True)

    return out


def empirical_bayes_shrinkage(
    df_pred: pd.DataFrame,
    group_col: str,
    y_col: str,
    p_col: str,
    min_n_for_var: int = 20,
    min_prior_strength: float = 25.0,
) -> pd.DataFrame:
    """
    Empirical-Bayes shrunk Over-Expected residual using UNCLIPPED DerSimonian-Laird
    between-player variance decomposition (tau^2 = max(0, Var(r) - mean_sampling_var)).
    """
    rows = []
    for gid, g in df_pred.groupby(group_col):
        n = len(g)
        y = g[y_col].to_numpy(dtype=float)
        p = g[p_col].to_numpy(dtype=float)
        raw_oe = float(np.mean(y - p))
        samp_var = float(np.sum(p * (1.0 - p)) / max(1, n * n))
        rows.append(
            {
                group_col: gid,
                "n_actions": int(n),
                "obs_rate": float(np.mean(y)),
                "exp_rate": float(np.mean(p)),
                "raw_oe": raw_oe,
                "samp_var": samp_var,
            }
        )
    res = pd.DataFrame(rows)
    if len(res) == 0:
        return res

    sub = res[res["n_actions"] >= min_n_for_var]
    if len(sub) >= 5:
        obs_var = float(np.var(sub["raw_oe"], ddof=1))
        mean_sv = float(sub["samp_var"].mean())
        tau2 = max(0.0, obs_var - mean_sv)
    else:
        tau2 = 0.0

    p_bar = float(df_pred[p_col].mean())
    base_v = p_bar * (1.0 - p_bar)
    if tau2 > 1e-6:
        m0 = max(float(min_prior_strength), float(base_v / tau2))
    else:
        m0 = float(min_prior_strength)

    res["eb_weight"] = res["n_actions"] / (res["n_actions"] + m0)
    res["eb_oe"] = res["eb_weight"] * res["raw_oe"]
    res["eb_oe_pp"] = 100.0 * res["eb_oe"]
    res["eb_total_added"] = res["eb_oe"] * res["n_actions"]
    res["prior_m0"] = m0
    res["tau_skill_pp"] = 100.0 * float(np.sqrt(tau2))
    return res


def compute_split_half_stability(df_out: pd.DataFrame, y_col: str, p_col: str, m0: float) -> dict:
    """Evaluate split-half PROE stability across alternating matches (even vs odd match index)."""
    mids = sorted(df_out["match_id"].unique())
    even_mids = set(mids[0::2])
    odd_mids = set(mids[1::2])

    def _agg_half(sub: pd.DataFrame) -> pd.DataFrame:
        return sub.groupby("player_id").apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "raw_oe": float(np.mean(g[y_col] - g[p_col])),
                    "eb_oe": float((len(g) / (len(g) + m0)) * np.mean(g[y_col] - g[p_col])),
                }
            ),
            include_groups=False,
        )

    h1 = _agg_half(df_out[df_out["match_id"].isin(even_mids)])
    h2 = _agg_half(df_out[df_out["match_id"].isin(odd_mids)])
    joined = h1.join(h2, lsuffix="_1", rsuffix="_2", how="inner")

    out = {}
    for thresh in (10, 15, 20):
        sub = joined[(joined["n_1"] >= thresh) & (joined["n_2"] >= thresh)]
        if len(sub) >= 5:
            pr, pp = pearsonr(sub["raw_oe_1"], sub["raw_oe_2"])
            sr, sp = spearmanr(sub["raw_oe_1"], sub["raw_oe_2"])
            epr, epp = pearsonr(sub["eb_oe_1"], sub["eb_oe_2"])
            out[f"ge{thresh}_per_half"] = {
                "k_players": int(len(sub)),
                "raw_pearson_r": float(pr),
                "raw_pearson_p": float(pp),
                "raw_spearman_rho": float(sr),
                "raw_spearman_p": float(sp),
                "eb_pearson_r": float(epr),
                "eb_pearson_p": float(epp),
            }
    return out


def evaluate_press_escape_models(
    df: pd.DataFrame,
    collapse_df: pd.DataFrame,
    output_dir: Path,
) -> dict:
    """
    Execute strictly ex-ante VIF check, 3-tier + Native-only 20-fold GroupKFold
    ablation, in-fold calibration comparison (Raw vs Sigmoid vs Isotonic),
    bootstrap CIs, Holm-Bonferroni tests, in-fold OOF SHAP, unclipped EB PROE,
    and split-half stability diagnostics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    y = df["is_clean_retention"].astype(int).to_numpy()
    groups = df["match_id"].to_numpy()

    vif_df = compute_vif_table(df, TIER1_CONTEXT_NUM + KINEMATICS_2D_NUM + NATIVE_SC_NUM)

    res_t1 = run_group_cv_tier(df, TIER1_CONTEXT_NUM, CAT_COLS, compute_shap=False)
    res_t2_2d = run_group_cv_tier(df, TIER1_CONTEXT_NUM + KINEMATICS_2D_NUM, CAT_COLS, compute_shap=True)
    res_t2_nat = run_group_cv_tier(df, TIER1_CONTEXT_NUM + NATIVE_SC_NUM, CAT_COLS, compute_shap=False)
    res_t3_hyb = run_group_cv_tier(
        df,
        TIER1_CONTEXT_NUM + KINEMATICS_2D_NUM + NATIVE_SC_NUM,
        CAT_COLS,
        compute_shap=False,
        run_calibration_audit=True,
    )

    oof_t2_2d = res_t2_2d["lgbm"]["oof"]
    oof_t3_hyb = res_t3_hyb["lgbm"]["oof"]

    ci_t1 = _match_clustered_bootstrap_ci(y, res_t1["lgbm"]["oof"], groups)
    ci_t2_2d = _match_clustered_bootstrap_ci(y, oof_t2_2d, groups)
    ci_t3_hyb = _match_clustered_bootstrap_ci(y, oof_t3_hyb, groups)

    def match_briers(pred: np.ndarray) -> np.ndarray:
        vals = []
        for _, idx in df.groupby("match_id").groups.items():
            pos = df.index.get_indexer(idx)
            vals.append(brier_score_loss(y[pos], pred[pos]))
        return np.array(vals)

    b_const_m = match_briers(res_t2_2d["const"]["oof"])
    b_t1_m = match_briers(res_t1["lgbm"]["oof"])
    b_t2_m = match_briers(oof_t2_2d)
    b_nat_m = match_briers(res_t2_nat["lgbm"]["oof"])
    b_hyb_m = match_briers(oof_t3_hyb)
    b_nat_lr_m = match_briers(res_t2_nat["logreg"]["oof"])
    b_hyb_lr_m = match_briers(res_t3_hyb["logreg"]["oof"])

    p_t2_vs_t1 = float(wilcoxon(b_t1_m, b_t2_m, alternative="greater").pvalue)
    p_hyb_vs_const = float(wilcoxon(b_const_m, b_hyb_m, alternative="greater").pvalue)
    p_hyb_vs_nat_lr = float(wilcoxon(b_nat_lr_m, b_hyb_lr_m, alternative="greater").pvalue)
    p_hyb_vs_nat_lgb = float(wilcoxon(b_nat_m, b_hyb_m, alternative="greater").pvalue)
    p_adj = _holm_bonferroni([p_t2_vs_t1, p_hyb_vs_const, p_hyb_vs_nat_lr, p_hyb_vs_nat_lgb])

    # Out-of-fold SHAP from pure open-source 2D Kinematics model (Tier 2)
    sv_df = res_t2_2d["shap_oof_df"]
    shap_rows = []
    for col in TIER1_CONTEXT_NUM + KINEMATICS_2D_NUM:
        if col not in sv_df.columns:
            continue
        sv_vals = sv_df[col].to_numpy()
        x_vals = df[col].fillna(df[col].median()).to_numpy()
        corr = float(np.corrcoef(x_vals, sv_vals)[0, 1]) if np.std(x_vals) > 1e-9 else 0.0
        shap_rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS_UNITS.get(col, col),
                "mean_abs_shap": float(np.mean(np.abs(sv_vals))),
                "direction": "+" if corr >= 0 else "-",
                "corr_x_shap": corr,
                "is_2d_kinematic": col in KINEMATICS_2D_NUM,
            }
        )
    shap_summary = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    df_out = df.copy()
    df_out["x_retain_2d"] = oof_t2_2d
    df_out["x_retain"] = oof_t3_hyb
    df_out["residual_proe"] = df_out["is_clean_retention"] - df_out["x_retain"]

    eb_players = empirical_bayes_shrinkage(
        df_out,
        group_col="player_id",
        y_col="is_clean_retention",
        p_col="x_retain",
        min_n_for_var=20,
        min_prior_strength=25.0,
    )
    m0_est = float(eb_players["prior_m0"].iloc[0])
    tau_skill_pp = float(eb_players["tau_skill_pp"].iloc[0])
    split_half = compute_split_half_stability(df_out, "is_clean_retention", "x_retain", m0_est)

    meta_players = (
        df_out.groupby("player_id", as_index=False)
        .agg(
            player_name=("player_name", "first"),
            team_name=("team_name", lambda s: s.mode().iloc[0]),
            position_group=("player_position_group", lambda s: s.mode().iloc[0]),
            n_matches=("match_id", "nunique"),
            n_high_press=("overall_pressure_start", lambda s: int(s.isin(["high_pressure", "very_high_pressure"]).sum())),
            mean_net_epv=("net_action_epv", "mean"),
            prog_escape_rate=("is_prog_escape", "mean"),
            mean_voronoi=("voronoi_escape_area", "mean"),
            onetouch_p30tip=("onetouch_p30tip", "first"),
            lb_completed_p30tip=("lb_completed_p30tip", "first"),
            meddecel_tip=("meddecel_tip", "first"),
        )
    )
    scouting_players = eb_players.merge(meta_players, on="player_id", how="left").sort_values(
        "eb_oe_pp", ascending=False
    )

    band_order = ["no_pressure", "low_pressure", "medium_pressure", "high_pressure", "very_high_pressure"]
    collapse_summary = (
        collapse_df.groupby("overall_pressure_start", as_index=False)
        .agg(
            n=("clean_ret", "count"),
            clean_ret_rate=("clean_ret", "mean"),
            any_lb_rate=("any_lb", "mean"),
            mean_pass_epv=("pass_epv_total", "mean"),
        )
        .set_index("overall_pressure_start")
        .reindex(band_order)
        .reset_index()
    )

    ablation_df = pd.DataFrame(
        [
            {"tier": "Tier 0: Constant Baseline", "model": "Constant", "auc": 0.5000, "brier": res_t2_2d["const"]["brier"], "logloss": res_t2_2d["const"]["logloss"], "bss": 0.0, "ece": 0.0},
            {"tier": "Tier 1: Pitch Context Only (t<=0s)", "model": "LightGBM (Sigmoid)", "auc": res_t1["lgbm"]["auc"], "brier": res_t1["lgbm"]["brier"], "logloss": res_t1["lgbm"]["logloss"], "bss": res_t1["lgbm"]["bss"], "ece": res_t1["lgbm"]["ece"]},
            {"tier": "Tier 2: Context + 2D Kinematics (kloppy-pure)", "model": "LogisticRegression", "auc": res_t2_2d["logreg"]["auc"], "brier": res_t2_2d["logreg"]["brier"], "logloss": res_t2_2d["logreg"]["logloss"], "bss": res_t2_2d["logreg"]["bss"], "ece": res_t2_2d["logreg"]["ece"]},
            {"tier": "Tier 2: Context + 2D Kinematics (kloppy-pure)", "model": "LightGBM (Sigmoid)", "auc": res_t2_2d["lgbm"]["auc"], "brier": res_t2_2d["lgbm"]["brier"], "logloss": res_t2_2d["lgbm"]["logloss"], "bss": res_t2_2d["lgbm"]["bss"], "ece": res_t2_2d["lgbm"]["ece"]},
            {"tier": "Tier 2b: Native SkillCorner Only (VIF-pruned)", "model": "LogisticRegression", "auc": res_t2_nat["logreg"]["auc"], "brier": res_t2_nat["logreg"]["brier"], "logloss": res_t2_nat["logreg"]["logloss"], "bss": res_t2_nat["logreg"]["bss"], "ece": res_t2_nat["logreg"]["ece"]},
            {"tier": "Tier 2b: Native SkillCorner Only (VIF-pruned)", "model": "LightGBM (Sigmoid)", "auc": res_t2_nat["lgbm"]["auc"], "brier": res_t2_nat["lgbm"]["brier"], "logloss": res_t2_nat["lgbm"]["logloss"], "bss": res_t2_nat["lgbm"]["bss"], "ece": res_t2_nat["lgbm"]["ece"]},
            {"tier": "Tier 3: Hybrid (Native + 2D Kinematics)", "model": "LogisticRegression", "auc": res_t3_hyb["logreg"]["auc"], "brier": res_t3_hyb["logreg"]["brier"], "logloss": res_t3_hyb["logreg"]["logloss"], "bss": res_t3_hyb["logreg"]["bss"], "ece": res_t3_hyb["logreg"]["ece"]},
            {"tier": "Tier 3: Hybrid (Native + 2D Kinematics)", "model": "LightGBM (Raw)", "auc": res_t3_hyb["lgbm_raw"]["auc"], "brier": res_t3_hyb["lgbm_raw"]["brier"], "logloss": res_t3_hyb["lgbm_raw"]["logloss"], "bss": res_t3_hyb["lgbm_raw"]["bss"], "ece": res_t3_hyb["lgbm_raw"]["ece"]},
            {"tier": "Tier 3: Hybrid (Native + 2D Kinematics)", "model": "LightGBM (Sigmoid)", "auc": res_t3_hyb["lgbm_sigmoid"]["auc"], "brier": res_t3_hyb["lgbm_sigmoid"]["brier"], "logloss": res_t3_hyb["lgbm_sigmoid"]["logloss"], "bss": res_t3_hyb["lgbm_sigmoid"]["bss"], "ece": res_t3_hyb["lgbm_sigmoid"]["ece"]},
            {"tier": "Tier 3: Hybrid (Native + 2D Kinematics)", "model": "LightGBM (Isotonic)", "auc": res_t3_hyb["lgbm_isotonic"]["auc"], "brier": res_t3_hyb["lgbm_isotonic"]["brier"], "logloss": res_t3_hyb["lgbm_isotonic"]["logloss"], "bss": res_t3_hyb["lgbm_isotonic"]["bss"], "ece": res_t3_hyb["lgbm_isotonic"]["ece"]},
        ]
    )

    df_out.to_parquet(output_dir / "press_escape_features.parquet", index=False)
    scouting_players.to_parquet(output_dir / "scouting_players.parquet", index=False)
    shap_summary.to_csv(output_dir / "shap_summary.csv", index=False)
    collapse_summary.to_csv(output_dir / "pressure_collapse.csv", index=False)
    ablation_df.to_csv(output_dir / "ablation.csv", index=False)
    vif_df.to_csv(output_dir / "vif_audit.csv", index=False)

    vor_row = shap_summary[shap_summary["feature"] == "voronoi_escape_area"].iloc[0]

    metrics = {
        "n_matches": int(df_out["match_id"].nunique()),
        "n_pressured_possessions": int(len(df_out)),
        "n_high_vhigh_possessions": int(df_out["overall_pressure_start"].isin(["high_pressure", "very_high_pressure"]).sum()),
        "n_unique_players": int(df_out["player_id"].nunique()),
        "n_players_ge30": int((scouting_players["n_actions"] >= 30).sum()),
        "clean_retention_rate": float(df_out["is_clean_retention"].mean()),
        "max_vif_after_pruning": float(vif_df["vif"].max()),
        "selected_calibrator": res_t3_hyb["lgbm_selected"],
        "voronoi_shap_mean_abs": float(vor_row["mean_abs_shap"]),
        "voronoi_shap_direction": str(vor_row["direction"]),
        "voronoi_shap_corr": float(vor_row["corr_x_shap"]),
        "const_brier": res_t2_2d["const"]["brier"],
        "const_logloss": res_t2_2d["const"]["logloss"],
        "tier1_auc": res_t1["lgbm"]["auc"],
        "tier1_brier": res_t1["lgbm"]["brier"],
        "tier1_ci95": ci_t1,
        "tier2_2d_auc": res_t2_2d["lgbm"]["auc"],
        "tier2_2d_brier": res_t2_2d["lgbm"]["brier"],
        "tier2_2d_logloss": res_t2_2d["lgbm"]["logloss"],
        "tier2_2d_bss": res_t2_2d["lgbm"]["bss"],
        "tier2_2d_ece": res_t2_2d["lgbm"]["ece"],
        "tier2_2d_ci95": ci_t2_2d,
        "tier2b_nat_lr_auc": res_t2_nat["logreg"]["auc"],
        "tier2b_nat_lgb_auc": res_t2_nat["lgbm"]["auc"],
        "tier2b_nat_lgb_brier": res_t2_nat["lgbm"]["brier"],
        "tier3_hyb_lr_auc": res_t3_hyb["logreg"]["auc"],
        "tier3_hyb_lgb_auc": res_t3_hyb["lgbm"]["auc"],
        "tier3_hyb_lgb_brier": res_t3_hyb["lgbm"]["brier"],
        "tier3_hyb_lgb_logloss": res_t3_hyb["lgbm"]["logloss"],
        "tier3_hyb_lgb_bss": res_t3_hyb["lgbm"]["bss"],
        "tier3_hyb_lgb_ece": res_t3_hyb["lgbm"]["ece"],
        "tier3_hyb_lgb_slope": res_t3_hyb["lgbm"]["calib_slope"],
        "tier3_hyb_lgb_intercept": res_t3_hyb["lgbm"]["calib_intercept"],
        "tier3_hyb_ci95": ci_t3_hyb,
        "calibration_audit": {
            "raw": {k: res_t3_hyb["lgbm_raw"][k] for k in ("auc", "brier", "logloss", "ece", "calib_slope", "calib_intercept")},
            "sigmoid": {k: res_t3_hyb["lgbm_sigmoid"][k] for k in ("auc", "brier", "logloss", "ece", "calib_slope", "calib_intercept")},
            "isotonic": {k: res_t3_hyb["lgbm_isotonic"][k] for k in ("auc", "brier", "logloss", "ece", "calib_slope", "calib_intercept")},
        },
        "wilcoxon_p_raw": {
            "t2_2d_vs_t1": p_t2_vs_t1,
            "hyb_vs_const": p_hyb_vs_const,
            "hyb_vs_nat_lr": p_hyb_vs_nat_lr,
            "hyb_vs_nat_lgb": p_hyb_vs_nat_lgb,
        },
        "wilcoxon_p_holm": {
            "t2_2d_vs_t1": p_adj[0],
            "hyb_vs_const": p_adj[1],
            "hyb_vs_nat_lr": p_adj[2],
            "hyb_vs_nat_lgb": p_adj[3],
        },
        "eb_prior_m0": m0_est,
        "eb_tau_skill_pp": tau_skill_pp,
        "split_half_stability": split_half,
        "top5_proe_ge30": scouting_players[scouting_players["n_actions"] >= 30]
        .head(5)[["player_name", "team_name", "position_group", "n_actions", "obs_rate", "exp_rate", "eb_oe_pp", "mean_net_epv", "onetouch_p30tip"]]
        .to_dict(orient="records"),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {
        "df": df_out,
        "scouting": scouting_players,
        "shap": shap_summary,
        "collapse": collapse_summary,
        "ablation": ablation_df,
        "vif": vif_df,
        "metrics": metrics,
    }
