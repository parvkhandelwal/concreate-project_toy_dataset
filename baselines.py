"""Chronological splits, comparable-tender rule and baselines.
Usage: python baselines.py   (expanding-window CV on the development period only; final test untouched)"""
import numpy as np, pandas as pd
import config as C
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.api as sm

QS = [0.1, 0.5, 0.9]
QN = ["q10", "q50", "q90"]
CAT = ["category", "district", "department"]
RATIO_NUM = ["log_est_value", "fin_year", "m_sin", "m_cos", "h_cd_ratio_median", "h_c_ratio_median"]
COUNT_NUM = RATIO_NUM + ["h_cd_bids_median", "h_c_bids_median"]

# ---------- data, scope, fallbacks ----------
def load(path=None):
    """Usable rows, chronological. Fallbacks: narrow to largest category if data is small; flag if bid counts missing."""
    df = pd.read_csv(path or C.FEATURES_CSV, parse_dates=["published_date", "award_date"])
    df = df[df["usable"] & df["published_date"].notna()].sort_values("published_date").reset_index(drop=True)
    df["m_sin"], df["m_cos"] = np.sin(2 * np.pi * df["month"] / 12), np.cos(2 * np.pi * df["month"] / 12)
    info = {"n_usable": len(df), "scope": "all categories"}
    if len(df) < C.MIN_RECORDS_BROAD:
        top = df["category"].value_counts().idxmax()
        df = df[df["category"] == top].reset_index(drop=True)
        info["scope"] = f"narrowed to category '{top}' (only {info['n_usable']} usable records < {C.MIN_RECORDS_BROAD})"
        if len(df) < C.MIN_RECORDS_SINGLE_CATEGORY:
            info["warning"] = f"only {len(df)} rows in the largest category: results will be unreliable"
    info["use_counts"] = bool(df["num_bids"].notna().mean() >= C.MIN_BIDCOUNT_COMPLETENESS)
    if not info["use_counts"]:
        info["competition"] = "num_bids missing/sparse: competition target SKIPPED; bid-range target only (documented)"
    info["n_rows"] = len(df)
    return df, info

# ---------- chronological splitting ----------
def gap_train(d, test_start):
    """Only tenders published >= GAP_DAYS before the test start AND already awarded by then."""
    return d[(d["published_date"] < test_start - pd.Timedelta(days=C.GAP_DAYS)) & (d["award_date"] < test_start)]

def split_final(df):
    """(dev, final_test): final test = most recent TEST_FRAC. Use final_test ONCE, after models are frozen."""
    cut = df["published_date"].iloc[int(len(df) * (1 - C.TEST_FRAC))]
    return df[df["published_date"] < cut].reset_index(drop=True), df[df["published_date"] >= cut].reset_index(drop=True)

def expanding_folds(dev):
    """Yield (fold, train, test) with an expanding training window and a gap before each test window."""
    qs = np.linspace(C.FIRST_TRAIN_FRAC, 1.0, C.N_FOLDS + 1)
    e = [dev["published_date"].quantile(q) for q in qs]; e[-1] += pd.Timedelta(days=1)
    for k in range(C.N_FOLDS):
        te = dev[(dev["published_date"] >= e[k]) & (dev["published_date"] < e[k + 1])]
        yield k + 1, gap_train(dev, e[k]), te

def final_train_test(df):
    dev, test = split_final(df)
    return gap_train(dev, test["published_date"].min()), test

# ---------- comparable tenders (fixed-order relaxation) ----------
LEVELS = [("category + district, value +-25%, last 12 months", True, .25, 365),
          ("category + district, value +-50%, last 12 months", True, .50, 365),
          ("category + district, value +-50%, last 24 months", True, .50, 730),
          ("category only, value +-50%, last 24 months", False, .50, 730),
          ("category only, any value, any time", False, None, None)]

def comparables(pool, category, district, est_value, pub_date, min_n=None):
    """Returns (comparable rows, level index, level description). Level > 0 means filters were relaxed.
    Pool rows must have been awarded before pub_date. 'Nearby district' is not modelled (no geography data)."""
    min_n = min_n or C.MIN_COMPARABLES
    pool = pool[(pool["category"] == category) & (pool["award_date"] < pub_date) & ~pool["flag_extreme_ratio"]]
    for lvl, (name, use_d, band, days) in enumerate(LEVELS):
        m = pd.Series(True, index=pool.index)
        if use_d: m &= pool["district"] == district
        if band: m &= pool["estimated_value"].between(est_value * (1 - band), est_value * (1 + band))
        if days: m &= pool["published_date"] >= pub_date - pd.Timedelta(days=days)
        if m.sum() >= min_n or lvl == len(LEVELS) - 1:
            return pool[m], lvl, name

# ---------- baselines ----------
def _gstats(train, key, col, fn):
    return {k: fn(g[col].dropna().values) for k, g in train.groupby(key) if g[col].notna().sum() >= C.MIN_GROUP}

def _design(num, drop):
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", drop=drop, sparse_output=False), CAT),
                              ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)])

def predict_all(train, test, use_counts=True):
    """Baseline predictions for `test`, fitted on `train` only."""
    P = pd.DataFrame(index=test.index)
    q = lambda v: np.quantile(v, QS)
    med = lambda v: float(np.median(v))
    # overall + category+district (falls back to category, then overall)
    r_all = q(train["bid_ratio"].dropna()); r_c = _gstats(train, "category", "bid_ratio", q)
    r_cd = _gstats(train, ["category", "district"], "bid_ratio", q)
    if use_counts:
        c_all = med(train["num_bids"].dropna()); c_c = _gstats(train, "category", "num_bids", med)
        c_cd = _gstats(train, ["category", "district"], "num_bids", med)
    rr = {k: np.zeros((len(test), 3)) for k in ["overall", "catdist", "comp"]}
    cc = {k: np.zeros(len(test)) for k in ["overall", "catdist", "comp"]}; lv = np.zeros(len(test), int)
    for i, (_, t) in enumerate(test.iterrows()):
        key = (t["category"], t["district"])
        rr["overall"][i] = r_all
        rr["catdist"][i] = r_cd.get(key, r_c.get(t["category"], r_all))
        sel, lv[i], _ = comparables(train, t["category"], t["district"], t["estimated_value"], t["published_date"])
        rr["comp"][i] = q(sel["bid_ratio"]) if len(sel) else r_all
        if use_counts:
            cc["overall"][i] = c_all
            cc["catdist"][i] = c_cd.get(key, c_c.get(t["category"], c_all))
            nb = sel["num_bids"].dropna(); cc["comp"][i] = med(nb) if len(nb) else c_all
    for k in rr:
        for j, n in enumerate(QN): P[f"ratio_{k}_{n}"] = rr[k][:, j]
        if use_counts: P[f"count_{k}"] = cc[k]
    P["comp_level"] = lv
    # ridge (point forecasts)
    tr = train[train["bid_ratio"].notna()]
    m = make_pipeline(_design(RATIO_NUM, None), Ridge(alpha=10.0)).fit(tr[CAT + RATIO_NUM], tr["bid_ratio"])
    P["ratio_ridge_q50"] = m.predict(test[CAT + RATIO_NUM])
    if use_counts:
        tc = train[train["num_bids"].notna()]
        m = make_pipeline(_design(COUNT_NUM, None), Ridge(alpha=10.0)).fit(tc[CAT + COUNT_NUM], tc["num_bids"])
        P["count_ridge"] = m.predict(test[CAT + COUNT_NUM])
    # linear quantile regression for the ratio range (sorted per row to avoid quantile crossing)
    d = _design(RATIO_NUM, "first").fit(tr[CAT + RATIO_NUM])
    X = sm.add_constant(d.transform(tr[CAT + RATIO_NUM]), has_constant="add")
    Xt = sm.add_constant(d.transform(test[CAT + RATIO_NUM]), has_constant="add")
    out = np.column_stack([sm.QuantReg(tr["bid_ratio"].values, X).fit(q=tau, max_iter=5000).predict(Xt) for tau in QS])
    out = np.sort(out, axis=1)
    for j, n in enumerate(QN): P[f"ratio_qreg_{n}"] = out[:, j]
    return P

# ---------- metrics ----------
mae = lambda y, p: float(np.mean(np.abs(y - p)))
rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
def pinball(y, p, tau): d = y - p; return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))

def summarise(test, P, use_counts, fold):
    rows_c, rows_r = [], []
    if use_counts:
        t = test[test["num_bids"].notna()]
        for c in [c for c in P if c.startswith("count_")]:
            rows_c.append({"fold": fold, "model": c[6:], "n": len(t), "MAE": mae(t["num_bids"], P.loc[t.index, c]),
                           "RMSE": rmse(t["num_bids"], P.loc[t.index, c])})
    t = test[test["bid_ratio"].notna()]; y = t["bid_ratio"]
    for k in sorted({c.split("_")[1] for c in P if c.startswith("ratio_")}):
        r = {"fold": fold, "model": k, "n": len(t), "MAE_median": mae(y, P.loc[t.index, f"ratio_{k}_q50"])}
        if f"ratio_{k}_q10" in P:
            lo, hi = P.loc[t.index, f"ratio_{k}_q10"], P.loc[t.index, f"ratio_{k}_q90"]
            r.update(coverage_80=float(((y >= lo) & (y <= hi)).mean()), mean_width=float((hi - lo).mean()),
                     pinball=np.mean([pinball(y, P.loc[t.index, f"ratio_{k}_{n}"], tau) for n, tau in zip(QN, QS)]))
        rows_r.append(r)
    return rows_c, rows_r

if __name__ == "__main__":
    df, info = load(); print(info)
    dev, _ = split_final(df)    # final test set is NOT touched here
    C_rows, R_rows = [], []
    for k, tr, te in expanding_folds(dev):
        print(f"fold {k}: train {len(tr)} ({tr.published_date.min().date()}..{tr.published_date.max().date()}), test {len(te)}")
        P = predict_all(tr, te, info["use_counts"])
        c, r = summarise(te, P, info["use_counts"], k); C_rows += c; R_rows += r
    C.RESULTS_DIR.mkdir(exist_ok=True)
    for name, rows, by in [("count", C_rows, ["MAE", "RMSE"]), ("ratio", R_rows, ["MAE_median", "coverage_80", "mean_width", "pinball"])]:
        if not rows: continue
        t = pd.DataFrame(rows); t.to_csv(C.RESULTS_DIR / f"baseline_cv_{name}_by_fold.csv", index=False)
        s = t.groupby("model")[[c for c in by if c in t]].mean().round(4); s.to_csv(C.RESULTS_DIR / f"baseline_cv_{name}.csv")
        print(f"\n{name} target (mean over folds):\n{s}")