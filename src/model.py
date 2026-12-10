"""
Strictly ex-ante (t <= 0s) open-play 20-fold Leave-One-Match-Out GroupKFold
modeling, VIF verification, clean 5-tier ablation (including 0% SkillCorner
kloppy-pure Tier 2 and geometric-pressure <=5m validation), single-model
inner-GroupKFold Platt/Sigmoid & Isotonic calibration audit, match-clustered
bootstrap CIs, Holm-Bonferroni tests, unified OOF SHAP, true inverse-variance
DerSimonian-Laird Empirical-Bayes PROE with m0 sensitivity, and 500-split
random split-half stability + expected split-half reliability (ICC) diagnostics.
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .spatial_features import FORBIDDEN_POST_EVENT_COLS, PRUNED_COLLINEAR_COLS

# Tier 1: Pure tracking pitch coordinates (0% SkillCorner)
TIER1_XY_NUM = [
    "x_start_std",
    "y_abs_start_std",
]

# SkillCorner open-play event context (retrospective ip_phase EXCLUDED)
CONTEXT_SC_NUM = [
    "inside_def_shape_start",
]
CAT_COLS = ["start_type", "game_state", "prev_ip_phase"]

# Tier 2: Pure Open-Source 10 Hz 2D Escape Kinematics (100% kloppy-portable, 0% SkillCorner)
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

# Clean Native SkillCorner strictly ex-ante ratings
# PRUNED/EXCLUDED:
# - separation_start (collinear, VIF > 20)
# - n_pass_opts_start & n_pass_opts_ahead_start (100% NaN iff future duration <= 0.5 s)
NATIVE_SC_NUM = [
    "overall_pressure_start_id",
    "space_constraint_start_id",
    "time_to_impact_start_id",
    "passing_option_ease_start_id",
    "reception_difficulty_start_id",
    "epv_for_start",
]

FEATURE_LABELS_UNITS = {
    "voronoi_escape_area": "Opponent Voronoi escape area [m^2]",
    "max_free_exit_sector_deg": "Max unobstructed exit sector [deg]",
    "min_def_dist_t0": "Nearest defender distance [m]",
    "def2_dist_t0": "2nd nearest defender distance [m]",
    "closing_speed_1": "1st defender relative closing [m/s]",
    "closing_speed_2": "2nd defender relative closing [m/s]",
    "n_def_within_5m": "Defenders within 5 m [count]",
    "n_def_within_8m": "Defenders within 8 m [count]",
    "ball_arrival_speed": "Pre-impact ball speed [-0.3,-0.1s] [m/s]",
    "carrier_speed_t0": "Carrier speed at reception [m/s]",
    "carrier_vx_t0": "Carrier forward velocity vx [m/s]",
    "open_fwd_lanes_t0": "Open forward passing lanes [count]",
    "x_start_std": "Reception pitch x-position [m]",
    "y_abs_start_std": "Distance from center line [m]",
    "event_context_grouped": "Event context (start/phase/shape) [Ctx]",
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


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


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
    logit = _prob_to_logit(p).reshape(-1, 1)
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


def _build_preprocessors(num_cols: list[str], cat_cols: list[str]) -> tuple[ColumnTransformer, ColumnTransformer]:
    lr_steps = [("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)]
    lgb_steps = [("num", SimpleImputer(strategy="median"), num_cols)]
    if cat_cols:
        lr_steps.append(
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
        )
        lgb_steps.append(
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                cat_cols,
            )
        )
    return ColumnTransformer(lr_steps), ColumnTransformer(lgb_steps)


def run_group_cv_tier(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target_col: str = "is_clean_retention",
    compute_shap: bool = False,
    run_calibration_audit: bool = False,
    inner_calib_splits: int = 5,
) -> dict:
    """
    Run strict Leave-One-Match-Out GroupKFold fitting ALL preprocessors,
    single-model LightGBM, strictly match-grouped inner-GroupKFold Platt/Sigmoid
    (and optional Isotonic) calibrators, and OOF SHAP explainers strictly inside
    each training fold (zero bagging confound, zero cross-match inner leakage).
    """
    all_cols = list(num_cols) + list(cat_cols)
    leaked = set(all_cols) & (FORBIDDEN_POST_EVENT_COLS | PRUNED_COLLINEAR_COLS)
    if leaked:
        raise ValueError(f"Forbidden or pruned columns detected in feature set: {sorted(leaked)}")

    y = df[target_col].astype(int).to_numpy()
    groups = df["match_id"].to_numpy()
    X = df[all_cols].copy()

    n_matches = len(np.unique(groups))
    gkf = GroupKFold(n_splits=n_matches)
    oof_const = np.zeros(len(y), dtype=float)
    oof_lr = np.zeros(len(y), dtype=float)
    oof_lgb_raw = np.zeros(len(y), dtype=float)
    oof_lgb_sig = np.zeros(len(y), dtype=float)
    oof_lgb_iso = np.zeros(len(y), dtype=float)

    shap_oof_list = []
    val_idx_list = []

    for tr, va in gkf.split(X, y, groups):
        oof_const[va] = float(y[tr].mean())

        pre_lr, pre_lgb = _build_preprocessors(num_cols, cat_cols)

        lr = Pipeline([("pre", pre_lr), ("clf", LogisticRegression(C=0.5, max_iter=1000))])
        lr.fit(X.iloc[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X.iloc[va])[:, 1]

        X_tr_m = pre_lgb.fit_transform(X.iloc[tr])
        X_va_m = pre_lgb.transform(X.iloc[va])

        # Single base LightGBM model trained on all 19 outer-train matches
        clf_raw = lgb.LGBMClassifier(**LGBM_BASE_PARAMS)
        clf_raw.fit(X_tr_m, y[tr])
        p_va_raw = clf_raw.predict_proba(X_va_m)[:, 1]
        oof_lgb_raw[va] = p_va_raw

        # Strictly match-grouped inner GroupKFold OOF logits -> genuine single-model Platt calibration
        tr_groups = groups[tr]
        n_inner = min(inner_calib_splits, len(np.unique(tr_groups)))
        igkf = GroupKFold(n_splits=n_inner)
        inner_oof_p = np.zeros(len(tr), dtype=float)
        for itr, iva in igkf.split(X_tr_m, y[tr], tr_groups):
            # Fit inner imputer/encoder inside inner split to avoid any subtle leakage
            _, pre_in = _build_preprocessors(num_cols, cat_cols)
            X_itr = pre_in.fit_transform(X.iloc[tr[itr]])
            X_iva = pre_in.transform(X.iloc[tr[iva]])
            clf_in = lgb.LGBMClassifier(**LGBM_BASE_PARAMS)
            clf_in.fit(X_itr, y[tr[itr]])
            inner_oof_p[iva] = clf_in.predict_proba(X_iva)[:, 1]

        platt = LogisticRegression(C=1e6, solver="lbfgs")
        platt.fit(_prob_to_logit(inner_oof_p).reshape(-1, 1), y[tr])
        oof_lgb_sig[va] = platt.predict_proba(_prob_to_logit(p_va_raw).reshape(-1, 1))[:, 1]

        if run_calibration_audit:
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(inner_oof_p, y[tr])
            oof_lgb_iso[va] = np.clip(iso.predict(p_va_raw), 1e-6, 1.0 - 1e-6)

        if compute_shap:
            fnames = list(num_cols)
            if cat_cols:
                oh = pre_lgb.named_transformers_["cat"].named_steps["oh"]
                fnames += list(oh.get_feature_names_out(cat_cols))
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
        "lgbm": _summarize_oof(y, oof_lgb_sig, brier_const),
        "lgbm_selected": "lgbm_group_platt",
    }
    if run_calibration_audit:
        out["lgbm_isotonic"] = _summarize_oof(y, oof_lgb_iso, brier_const)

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
    Empirical-Bayes shrunk Over-Expected residual using TRUE inverse-variance
    weighted DerSimonian-Laird between-player variance estimation:

        w_i = 1 / v_i,  r_bar = sum(w_i r_i) / sum(w_i)
        Q   = sum(w_i (r_i - r_bar)^2),  C = sum(w_i) - sum(w_i^2) / sum(w_i)
        tau^2_DL = max(0, (Q - (k - 1)) / C)
        m0 = p_bar * (1 - p_bar) / tau^2_DL
    """
    rows = []
    for gid, g in df_pred.groupby(group_col):
        n = len(g)
        y = g[y_col].to_numpy(dtype=float)
        p = g[p_col].to_numpy(dtype=float)
        raw_oe = float(np.mean(y - p))
        samp_var = float(max(1e-9, np.sum(p * (1.0 - p)) / max(1, n * n)))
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
        w = 1.0 / sub["samp_var"].to_numpy(dtype=float)
        r = sub["raw_oe"].to_numpy(dtype=float)
        r_bar_w = float(np.sum(w * r) / np.sum(w))
        q_stat = float(np.sum(w * (r - r_bar_w) ** 2))
        c_denom = float(np.sum(w) - np.sum(w * w) / np.sum(w))
        tau2 = max(0.0, (q_stat - (len(sub) - 1)) / max(c_denom, 1e-9))
    else:
        q_stat, tau2 = 0.0, 0.0

    p_bar = float(df_pred[p_col].mean())
    base_v = p_bar * (1.0 - p_bar)
    if tau2 > 1e-7:
        m0 = max(float(min_prior_strength), float(base_v / tau2))
    else:
        m0 = float(min_prior_strength)

    res["eb_weight"] = res["n_actions"] / (res["n_actions"] + m0)
    res["eb_oe"] = res["eb_weight"] * res["raw_oe"]
    res["eb_oe_pp"] = 100.0 * res["eb_oe"]
    res["eb_total_added"] = res["eb_oe"] * res["n_actions"]
    res["prior_m0"] = m0
    res["tau_skill_pp"] = 100.0 * float(np.sqrt(tau2))
    res["dl_q_stat"] = q_stat
    return res


def compute_m0_sensitivity(scouting_df: pd.DataFrame, m0_hat: float, min_n: int = 30) -> dict:
    """Evaluate PROE rank stability across m0 in {50, 100, m0_hat, 250} for qualified players."""
    q = scouting_df[scouting_df["n_actions"] >= min_n][["player_id", "player_name", "n_actions", "raw_oe"]].copy()
    grid = [50.0, 100.0, float(m0_hat), 250.0]
    ref_vals = (q["n_actions"] / (q["n_actions"] + float(m0_hat))) * q["raw_oe"]
    q["ref"] = ref_vals
    ref_top10 = set(q.nlargest(10, "ref")["player_name"])

    out = {}
    for mv in grid:
        key = f"m0_{mv:.1f}"
        vals = (q["n_actions"] / (q["n_actions"] + mv)) * q["raw_oe"]
        rho, _ = spearmanr(ref_vals, vals)
        q["cur"] = vals
        top10 = set(q.nlargest(10, "cur")["player_name"])
        top5_list = q.nlargest(5, "cur")["player_name"].tolist()
        out[key] = {
            "m0": round(mv, 2),
            "spearman_vs_hat": float(rho),
            "top10_overlap": int(len(ref_top10 & top10)),
            "top5": top5_list,
        }
    return out


def compute_split_half_stability(
    df_out: pd.DataFrame,
    y_col: str,
    p_col: str,
    m0: float,
    n_random_splits: int = 500,
    seed: int = 42,
) -> dict:
    """
    Evaluate PROE split-half stability across 500 random 10-vs-10 match splits
    (median + IQR for both raw_oe and EB PROE Spearman rho) plus theoretical
    expected split-half reliability (ICC = n / (n + m0)) at median half-sample volume.
    """
    mids = np.array(sorted(df_out["match_id"].unique()))
    n_half = len(mids) // 2

    # Pre-aggregate per (player_id, match_id) for fast vectorized 500-split resampling
    pm = (
        df_out.groupby(["player_id", "match_id"], as_index=False)
        .agg(n=(y_col, "size"), sum_res=(y_col, lambda s: float(np.sum(s - df_out.loc[s.index, p_col]))))
    )
    pids = pm["player_id"].unique()
    pid_idx = {pid: i for i, pid in enumerate(pids)}
    mid_idx = {mid: j for j, mid in enumerate(mids)}
    n_mat = np.zeros((len(pids), len(mids)), dtype=float)
    r_mat = np.zeros((len(pids), len(mids)), dtype=float)
    for row in pm.itertuples(index=False):
        i, j = pid_idx[row.player_id], mid_idx[row.match_id]
        n_mat[i, j] = row.n
        r_mat[i, j] = row.sum_res

    def _eval_mask(mask1: np.ndarray) -> dict:
        mask2 = ~mask1
        n1 = n_mat[:, mask1].sum(axis=1)
        n2 = n_mat[:, mask2].sum(axis=1)
        s1 = r_mat[:, mask1].sum(axis=1)
        s2 = r_mat[:, mask2].sum(axis=1)
        out_m = {}
        for th in (10, 15, 20):
            valid = (n1 >= th) & (n2 >= th)
            k = int(valid.sum())
            if k >= 5:
                raw1 = s1[valid] / n1[valid]
                raw2 = s2[valid] / n2[valid]
                eb1 = (n1[valid] / (n1[valid] + m0)) * raw1
                eb2 = (n2[valid] / (n2[valid] + m0)) * raw2
                rr, rp = spearmanr(raw1, raw2)
                er, ep = spearmanr(eb1, eb2)
                med_n = float(np.median(0.5 * (n1[valid] + n2[valid])))
                out_m[th] = (k, float(rr), float(rp), float(er), float(ep), med_n)
        return out_m

    rng = np.random.default_rng(seed)
    acc = {10: [], 15: [], 20: []}
    for _ in range(n_random_splits):
        perm = rng.permutation(len(mids))
        mask1 = np.zeros(len(mids), dtype=bool)
        mask1[perm[:n_half]] = True
        res_s = _eval_mask(mask1)
        for th in (10, 15, 20):
            if th in res_s:
                acc[th].append(res_s[th])

    random_summary = {}
    for th in (10, 15, 20):
        arr = np.array(acc[th], dtype=float)
        if len(arr) == 0:
            continue
        med_n = float(np.median(arr[:, 5]))
        expected_icc = med_n / (med_n + m0)
        random_summary[f"ge{th}_per_half"] = {
            "n_splits": int(len(arr)),
            "median_k_players": int(round(float(np.median(arr[:, 0])))),
            "median_n_per_half": round(med_n, 1),
            "expected_split_half_icc": float(expected_icc),
            "raw_spearman_median": float(np.median(arr[:, 1])),
            "raw_spearman_iqr": [float(np.percentile(arr[:, 1], 25)), float(np.percentile(arr[:, 1], 75))],
            "raw_pct_p_lt_05": float(np.mean(arr[:, 2] < 0.05)),
            "eb_spearman_median": float(np.median(arr[:, 3])),
            "eb_spearman_iqr": [float(np.percentile(arr[:, 3], 25)), float(np.percentile(arr[:, 3], 75))],
            "eb_pct_p_lt_05": float(np.mean(arr[:, 4] < 0.05)),
        }

    # Also log deterministic alternating even/odd split for reference
    alt_mask = np.arange(len(mids)) % 2 == 0
    alt_res = _eval_mask(alt_mask)
    alt_summary = {}
    for th, tup in alt_res.items():
        alt_summary[f"ge{th}_per_half"] = {
            "k_players": int(tup[0]),
            "raw_spearman_rho": tup[1],
            "raw_spearman_p": tup[2],
            "eb_spearman_rho": tup[3],
            "eb_spearman_p": tup[4],
        }

    return {"random_500_splits": random_summary, "alternating_split": alt_summary}


def evaluate_press_escape_models(
    df: pd.DataFrame,
    collapse_df: pd.DataFrame,
    output_dir: Path,
    df_geom: pd.DataFrame | None = None,
) -> dict:
    """
    Execute strictly ex-ante open-play VIF audit, clean 5-tier 20-fold GroupKFold
    ablation, independent geometric-pressure (<=5m) Tier 2 validation, single-model
    inner-GroupKFold Platt/Isotonic calibration audit, match-clustered bootstrap CIs,
    Holm-Bonferroni paired tests, unified OOF SHAP (all 12 2D + grouped context),
    true DerSimonian-Laird EB PROE, m0 sensitivity, and 500-split stability.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    y = df["is_clean_retention"].astype(int).to_numpy()
    groups = df["match_id"].to_numpy()

    vif_cols = TIER1_XY_NUM + CONTEXT_SC_NUM + KINEMATICS_2D_NUM + NATIVE_SC_NUM
    vif_df = compute_vif_table(df, vif_cols)

    # 5-Tier Clean Ablation:
    # Tier 1  : Pure pitch position xy (0% SkillCorner)
    # Tier 2  : Pure xy + 12 2D Kinematics (100% kloppy-portable, 0% SkillCorner)
    # Tier 2+ : Context + 12 2D Kinematics (unified OOF SHAP source)
    # Tier 2b : Clean Native SkillCorner Only (no separation_start, no n_pass_opts*, no ip_phase)
    # Tier 3  : Hybrid (Clean Native SkillCorner + 12 2D Kinematics)
    res_t1_xy = run_group_cv_tier(df, TIER1_XY_NUM, [], compute_shap=False)
    res_t2_pure = run_group_cv_tier(df, TIER1_XY_NUM + KINEMATICS_2D_NUM, [], compute_shap=False)
    res_t2_ctx = run_group_cv_tier(df, TIER1_XY_NUM + CONTEXT_SC_NUM + KINEMATICS_2D_NUM, CAT_COLS, compute_shap=True)
    res_t2b_nat = run_group_cv_tier(df, TIER1_XY_NUM + CONTEXT_SC_NUM + NATIVE_SC_NUM, CAT_COLS, compute_shap=False)
    res_t3_hyb = run_group_cv_tier(
        df,
        TIER1_XY_NUM + CONTEXT_SC_NUM + KINEMATICS_2D_NUM + NATIVE_SC_NUM,
        CAT_COLS,
        compute_shap=False,
        run_calibration_audit=True,
    )

    oof_t2_pure = res_t2_pure["lgbm"]["oof"]
    oof_t3_hyb = res_t3_hyb["lgbm"]["oof"]

    ci_t1_xy = _match_clustered_bootstrap_ci(y, res_t1_xy["lgbm"]["oof"], groups)
    ci_t2_pure = _match_clustered_bootstrap_ci(y, oof_t2_pure, groups)
    ci_t2b_nat = _match_clustered_bootstrap_ci(y, res_t2b_nat["lgbm"]["oof"], groups)
    ci_t3_hyb = _match_clustered_bootstrap_ci(y, oof_t3_hyb, groups)

    mids_sorted = sorted(df["match_id"].unique())

    def match_briers(pred: np.ndarray, y_arr: np.ndarray = y, grp_arr: np.ndarray = groups, mids: list = mids_sorted) -> np.ndarray:
        return np.array([brier_score_loss(y_arr[grp_arr == m], pred[grp_arr == m]) for m in mids])

    b_const_m = match_briers(res_t2_pure["const"]["oof"])
    b_t1_m = match_briers(res_t1_xy["lgbm"]["oof"])
    b_t2_m = match_briers(oof_t2_pure)
    b_nat_m = match_briers(res_t2b_nat["lgbm"]["oof"])
    b_hyb_m = match_briers(oof_t3_hyb)
    b_nat_lr_m = match_briers(res_t2b_nat["logreg"]["oof"])
    b_hyb_lr_m = match_briers(res_t3_hyb["logreg"]["oof"])

    # Two-sided paired Wilcoxon across 20 matches with Holm-Bonferroni correction
    p_t2_vs_t1 = float(wilcoxon(b_t1_m, b_t2_m, alternative="two-sided").pvalue)
    p_hyb_vs_const = float(wilcoxon(b_const_m, b_hyb_m, alternative="two-sided").pvalue)
    p_hyb_vs_nat_lr = float(wilcoxon(b_nat_lr_m, b_hyb_lr_m, alternative="two-sided").pvalue)
    p_hyb_vs_nat_lgb = float(wilcoxon(b_nat_m, b_hyb_m, alternative="two-sided").pvalue)
    p_adj = _holm_bonferroni([p_t2_vs_t1, p_hyb_vs_const, p_hyb_vs_nat_lr, p_hyb_vs_nat_lgb])

    # Independent 100% Geometric Pressure Cohort Check (min_def_dist_t0 <= 5.0 m, ZERO SkillCorner filter)
    geom_metrics = {}
    if df_geom is not None and len(df_geom) > 100:
        yg = df_geom["is_clean_retention"].astype(int).to_numpy()
        gg = df_geom["match_id"].to_numpy()
        g_mids = sorted(df_geom["match_id"].unique())
        res_g1 = run_group_cv_tier(df_geom, TIER1_XY_NUM, [], compute_shap=False)
        res_g2 = run_group_cv_tier(df_geom, TIER1_XY_NUM + KINEMATICS_2D_NUM, [], compute_shap=False)
        bg1 = match_briers(res_g1["lgbm"]["oof"], yg, gg, g_mids)
        bg2 = match_briers(res_g2["lgbm"]["oof"], yg, gg, g_mids)
        geom_metrics = {
            "n_possessions": int(len(df_geom)),
            "clean_retention_rate": float(yg.mean()),
            "const_brier": res_g2["const"]["brier"],
            "tier1_xy_auc": res_g1["lgbm"]["auc"],
            "tier1_xy_brier": res_g1["lgbm"]["brier"],
            "tier2_pure2d_auc": res_g2["lgbm"]["auc"],
            "tier2_pure2d_brier": res_g2["lgbm"]["brier"],
            "tier2_pure2d_bss": res_g2["lgbm"]["bss"],
            "tier2_pure2d_ece": res_g2["lgbm"]["ece"],
            "auc_lift": float(res_g2["lgbm"]["auc"] - res_g1["lgbm"]["auc"]),
            "wilcoxon_p_2sided": float(wilcoxon(bg1, bg2, alternative="two-sided").pvalue),
        }

    # Unified Out-of-Fold SHAP (base LightGBM on Context + 2D): all 12 2D + xy + grouped Event Context
    sv_df = res_t2_ctx["shap_oof_df"]
    shap_rows = []
    for col in TIER1_XY_NUM + KINEMATICS_2D_NUM:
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
                "is_grouped_context": False,
            }
        )
    # Summed event context SHAP (inside_def_shape_start + start_type + prev_ip_phase + game_state)
    ctx_cols = [c for c in sv_df.columns if c not in (TIER1_XY_NUM + KINEMATICS_2D_NUM)]
    if ctx_cols:
        ctx_sv = sv_df[ctx_cols].sum(axis=1).to_numpy()
        shap_rows.append(
            {
                "feature": "event_context_grouped",
                "label": FEATURE_LABELS_UNITS["event_context_grouped"],
                "mean_abs_shap": float(np.mean(np.abs(ctx_sv))),
                "direction": "ctx",
                "corr_x_shap": 0.0,
                "is_2d_kinematic": False,
                "is_grouped_context": True,
            }
        )
    shap_summary = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    df_out = df.copy()
    df_out["x_retain_2d"] = oof_t2_pure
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
    dl_q_stat = float(eb_players["dl_q_stat"].iloc[0])

    split_half = compute_split_half_stability(df_out, "is_clean_retention", "x_retain", m0_est, n_random_splits=500)

    # Orthogonal clean-retention conditional EPV + honest overall net EPV
    clean_epv_by_player = (
        df_out[df_out["is_clean_retention"] == 1]
        .groupby("player_id", as_index=False)
        .agg(mean_clean_net_epv=("net_action_epv", "mean"))
    )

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
        .merge(clean_epv_by_player, on="player_id", how="left")
    )
    scouting_players = eb_players.merge(meta_players, on="player_id", how="left").sort_values(
        "eb_oe_pp", ascending=False
    )
    m0_sens = compute_m0_sensitivity(scouting_players, m0_est, min_n=30)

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
            {"tier": "Tier 0: Constant Baseline", "model": "Constant", "auc": 0.5000, "brier": res_t2_pure["const"]["brier"], "logloss": res_t2_pure["const"]["logloss"], "bss": 0.0, "ece": 0.0},
            {"tier": "Tier 1: Pure Pitch Position xy (0% SC)", "model": "LightGBM (Group-Platt)", "auc": res_t1_xy["lgbm"]["auc"], "brier": res_t1_xy["lgbm"]["brier"], "logloss": res_t1_xy["lgbm"]["logloss"], "bss": res_t1_xy["lgbm"]["bss"], "ece": res_t1_xy["lgbm"]["ece"]},
            {"tier": "Tier 2: Pure 2D Kinematics (0% SC, kloppy)", "model": "LogisticRegression", "auc": res_t2_pure["logreg"]["auc"], "brier": res_t2_pure["logreg"]["brier"], "logloss": res_t2_pure["logreg"]["logloss"], "bss": res_t2_pure["logreg"]["bss"], "ece": res_t2_pure["logreg"]["ece"]},
            {"tier": "Tier 2: Pure 2D Kinematics (0% SC, kloppy)", "model": "LightGBM (Group-Platt)", "auc": res_t2_pure["lgbm"]["auc"], "brier": res_t2_pure["lgbm"]["brier"], "logloss": res_t2_pure["lgbm"]["logloss"], "bss": res_t2_pure["lgbm"]["bss"], "ece": res_t2_pure["lgbm"]["ece"]},
            {"tier": "Tier 2+: Event Context + 2D Kinematics", "model": "LightGBM (Group-Platt)", "auc": res_t2_ctx["lgbm"]["auc"], "brier": res_t2_ctx["lgbm"]["brier"], "logloss": res_t2_ctx["lgbm"]["logloss"], "bss": res_t2_ctx["lgbm"]["bss"], "ece": res_t2_ctx["lgbm"]["ece"]},
            {"tier": "Tier 2b: Clean Native SkillCorner Only", "model": "LogisticRegression", "auc": res_t2b_nat["logreg"]["auc"], "brier": res_t2b_nat["logreg"]["brier"], "logloss": res_t2b_nat["logreg"]["logloss"], "bss": res_t2b_nat["logreg"]["bss"], "ece": res_t2b_nat["logreg"]["ece"]},
            {"tier": "Tier 2b: Clean Native SkillCorner Only", "model": "LightGBM (Group-Platt)", "auc": res_t2b_nat["lgbm"]["auc"], "brier": res_t2b_nat["lgbm"]["brier"], "logloss": res_t2b_nat["lgbm"]["logloss"], "bss": res_t2b_nat["lgbm"]["bss"], "ece": res_t2b_nat["lgbm"]["ece"]},
            {"tier": "Tier 3: Hybrid (Clean Native + 2D Kin)", "model": "LogisticRegression", "auc": res_t3_hyb["logreg"]["auc"], "brier": res_t3_hyb["logreg"]["brier"], "logloss": res_t3_hyb["logreg"]["logloss"], "bss": res_t3_hyb["logreg"]["bss"], "ece": res_t3_hyb["logreg"]["ece"]},
            {"tier": "Tier 3: Hybrid (Clean Native + 2D Kin)", "model": "LightGBM (Raw)", "auc": res_t3_hyb["lgbm_raw"]["auc"], "brier": res_t3_hyb["lgbm_raw"]["brier"], "logloss": res_t3_hyb["lgbm_raw"]["logloss"], "bss": res_t3_hyb["lgbm_raw"]["bss"], "ece": res_t3_hyb["lgbm_raw"]["ece"]},
            {"tier": "Tier 3: Hybrid (Clean Native + 2D Kin)", "model": "LightGBM (Group-Platt)", "auc": res_t3_hyb["lgbm_sigmoid"]["auc"], "brier": res_t3_hyb["lgbm_sigmoid"]["brier"], "logloss": res_t3_hyb["lgbm_sigmoid"]["logloss"], "bss": res_t3_hyb["lgbm_sigmoid"]["bss"], "ece": res_t3_hyb["lgbm_sigmoid"]["ece"]},
            {"tier": "Tier 3: Hybrid (Clean Native + 2D Kin)", "model": "LightGBM (Group-Isotonic)", "auc": res_t3_hyb["lgbm_isotonic"]["auc"], "brier": res_t3_hyb["lgbm_isotonic"]["brier"], "logloss": res_t3_hyb["lgbm_isotonic"]["logloss"], "bss": res_t3_hyb["lgbm_isotonic"]["bss"], "ece": res_t3_hyb["lgbm_isotonic"]["ece"]},
        ]
    )

    df_out.to_parquet(output_dir / "press_escape_features.parquet", index=False)
    scouting_players.to_parquet(output_dir / "scouting_players.parquet", index=False)
    shap_summary.to_csv(output_dir / "shap_summary.csv", index=False)
    collapse_summary.to_csv(output_dir / "pressure_collapse.csv", index=False)
    ablation_df.to_csv(output_dir / "ablation.csv", index=False)
    vif_df.to_csv(output_dir / "vif_audit.csv", index=False)

    vor_row = shap_summary[shap_summary["feature"] == "voronoi_escape_area"].iloc[0]
    team_matches = {k: int(v) for k, v in df_out.groupby("team_name")["match_id"].nunique().sort_values(ascending=False).items()}

    metrics = {
        "n_matches": int(df_out["match_id"].nunique()),
        "n_pressured_possessions": int(len(df_out)),
        "n_high_vhigh_possessions": int(df_out["overall_pressure_start"].isin(["high_pressure", "very_high_pressure"]).sum()),
        "n_unique_players": int(df_out["player_id"].nunique()),
        "n_players_ge30": int((scouting_players["n_actions"] >= 30).sum()),
        "clean_retention_rate": float(df_out["is_clean_retention"].mean()),
        "team_match_counts": team_matches,
        "max_vif_after_pruning": float(vif_df["vif"].max()),
        "selected_calibrator": res_t3_hyb["lgbm_selected"],
        "voronoi_shap_mean_abs": float(vor_row["mean_abs_shap"]),
        "voronoi_shap_direction": str(vor_row["direction"]),
        "voronoi_shap_corr": float(vor_row["corr_x_shap"]),
        "const_brier": res_t2_pure["const"]["brier"],
        "const_logloss": res_t2_pure["const"]["logloss"],
        "tier1_xy_auc": res_t1_xy["lgbm"]["auc"],
        "tier1_xy_brier": res_t1_xy["lgbm"]["brier"],
        "tier1_xy_logloss": res_t1_xy["lgbm"]["logloss"],
        "tier1_xy_bss": res_t1_xy["lgbm"]["bss"],
        "tier1_xy_ece": res_t1_xy["lgbm"]["ece"],
        "tier1_xy_ci95": ci_t1_xy,
        "tier2_pure2d_auc": res_t2_pure["lgbm"]["auc"],
        "tier2_pure2d_brier": res_t2_pure["lgbm"]["brier"],
        "tier2_pure2d_logloss": res_t2_pure["lgbm"]["logloss"],
        "tier2_pure2d_bss": res_t2_pure["lgbm"]["bss"],
        "tier2_pure2d_ece": res_t2_pure["lgbm"]["ece"],
        "tier2_pure2d_slope": res_t2_pure["lgbm"]["calib_slope"],
        "tier2_pure2d_ci95": ci_t2_pure,
        "tier2_ctx2d_auc": res_t2_ctx["lgbm"]["auc"],
        "tier2_ctx2d_brier": res_t2_ctx["lgbm"]["brier"],
        "tier2b_nat_lr_auc": res_t2b_nat["logreg"]["auc"],
        "tier2b_nat_lgb_auc": res_t2b_nat["lgbm"]["auc"],
        "tier2b_nat_lgb_brier": res_t2b_nat["lgbm"]["brier"],
        "tier2b_nat_lgb_logloss": res_t2b_nat["lgbm"]["logloss"],
        "tier2b_nat_lgb_bss": res_t2b_nat["lgbm"]["bss"],
        "tier2b_nat_lgb_ece": res_t2b_nat["lgbm"]["ece"],
        "tier2b_nat_ci95": ci_t2b_nat,
        "tier3_hyb_lr_auc": res_t3_hyb["logreg"]["auc"],
        "tier3_hyb_lgb_auc": res_t3_hyb["lgbm"]["auc"],
        "tier3_hyb_lgb_brier": res_t3_hyb["lgbm"]["brier"],
        "tier3_hyb_lgb_logloss": res_t3_hyb["lgbm"]["logloss"],
        "tier3_hyb_lgb_bss": res_t3_hyb["lgbm"]["bss"],
        "tier3_hyb_lgb_ece": res_t3_hyb["lgbm"]["ece"],
        "tier3_hyb_lgb_slope": res_t3_hyb["lgbm"]["calib_slope"],
        "tier3_hyb_lgb_intercept": res_t3_hyb["lgbm"]["calib_intercept"],
        "tier3_hyb_ci95": ci_t3_hyb,
        "geometric_pressure_cohort": geom_metrics,
        "calibration_audit": {
            "raw": {k: res_t3_hyb["lgbm_raw"][k] for k in ("auc", "brier", "logloss", "ece", "calib_slope", "calib_intercept")},
            "group_platt": {k: res_t3_hyb["lgbm_sigmoid"][k] for k in ("auc", "brier", "logloss", "ece", "calib_slope", "calib_intercept")},
            "group_isotonic": {k: res_t3_hyb["lgbm_isotonic"][k] for k in ("auc", "brier", "logloss", "ece", "calib_slope", "calib_intercept")},
        },
        "wilcoxon_p_raw_2sided": {
            "t2_pure2d_vs_t1_xy": p_t2_vs_t1,
            "hyb_vs_const": p_hyb_vs_const,
            "hyb_vs_nat_lr": p_hyb_vs_nat_lr,
            "hyb_vs_nat_lgb": p_hyb_vs_nat_lgb,
        },
        "wilcoxon_p_holm_2sided": {
            "t2_pure2d_vs_t1_xy": p_adj[0],
            "hyb_vs_const": p_adj[1],
            "hyb_vs_nat_lr": p_adj[2],
            "hyb_vs_nat_lgb": p_adj[3],
        },
        "eb_estimator": "DerSimonian-Laird inverse-variance weighted",
        "eb_prior_m0": m0_est,
        "eb_tau_skill_pp": tau_skill_pp,
        "eb_dl_q_stat": dl_q_stat,
        "eb_m0_sensitivity": m0_sens,
        "split_half_stability": split_half,
        "top5_proe_ge30": scouting_players[scouting_players["n_actions"] >= 30]
        .head(5)[["player_name", "team_name", "position_group", "n_actions", "obs_rate", "exp_rate", "eb_oe_pp", "mean_clean_net_epv", "mean_net_epv", "onetouch_p30tip"]]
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
