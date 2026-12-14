"""Evaluation. `python evaluate.py` = expanding-window CV on the development period (final test untouched).
`python evaluate.py --final` = ONE-TIME final test run (refuses to repeat without --force)."""
import argparse, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
import config as C, baselines as B, models as M

MIN_SUBGROUP = 30
R = C.RESULTS_DIR

def add_classes(test, P, train, use_counts):
    """Low/medium/high from tertiles of TRAINING bid counts only. -1 = unknown actual."""
    if not use_counts: return P
    t1, t2 = train["num_bids"].dropna().quantile([1 / 3, 2 / 3])
    cls = lambda v: np.where(np.isnan(v), -1, np.where(v <= t1, 0, np.where(v <= t2, 1, 2)))
    P["cls_true"] = cls(test["num_bids"].values.astype(float))
    for c in [c for c in P if c.startswith("count_")]: P["cls_" + c[6:]] = cls(P[c].values)
    return P

def run_split(train, test, use_counts):
    Pm, art = M.fit_predict(train, test, use_counts)
    P = B.predict_all(train, test, use_counts).join(Pm)
    return add_classes(test, P, train, use_counts), art

def metrics(test, P, use_counts):
    rc, rr = B.summarise(test, P, use_counts, "all")
    cnt, rat = pd.DataFrame(rc), pd.DataFrame(rr)
    if use_counts and len(cnt):
        ok = (P["cls_true"] >= 0).values
        cnt["accuracy"] = [accuracy_score(P["cls_true"][ok], P["cls_" + m][ok]) for m in cnt["model"]]
        cnt["macro_F1"] = [f1_score(P["cls_true"][ok], P["cls_" + m][ok], average="macro") for m in cnt["model"]]
    return cnt.drop(columns="fold", errors="ignore"), rat.drop(columns="fold", errors="ignore")

def subgroups(test, P, ref, use_counts):
    D = test.join(P)
    edges = ref["estimated_value"].quantile([.25, .5, .75]).values
    D["value_band"] = pd.cut(D["estimated_value"], [-np.inf, *edges, np.inf], labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    rows, skipped = [], []
    for gt in ["category", "district", "value_band"]:
        for g, d in D.groupby(gt, observed=True):
            if len(d) < MIN_SUBGROUP: skipped.append(f"{gt}={g} (n={len(d)})"); continue
            y = d["bid_ratio"]; r = {"group_type": gt, "group": g, "n": len(d)}
            for m in ["lgbm", "catdist", "overall"]: r[f"ratio_MAE_{m}"] = B.mae(y, d[f"ratio_{m}_q50"])
            for m in ["lgbm", "lgbmcal"]:
                if f"ratio_{m}_q10" in d:
                    r[f"cov80_{m}"] = float(((y >= d[f"ratio_{m}_q10"]) & (y <= d[f"ratio_{m}_q90"])).mean())
                    r[f"width_{m}"] = float((d[f"ratio_{m}_q90"] - d[f"ratio_{m}_q10"]).mean())
            if use_counts:
                dc = d[d["num_bids"].notna()]
                for m in ["lgbm", "catdist", "overall"]: r[f"count_MAE_{m}"] = B.mae(dc["num_bids"], dc[f"count_{m}"]) if len(dc) else np.nan
            rows.append(r)
    return pd.DataFrame(rows), skipped

def worst(test, P, use_counts, tag):
    D = test.join(P); cols = ["tender_id", "category", "district", "department", "estimated_value", "published_date"]
    D["abs_err_ratio"] = (D["bid_ratio"] - D["ratio_lgbm_q50"]).abs()
    D.nlargest(25, "abs_err_ratio")[cols + ["bid_ratio", "ratio_lgbm_q50", "abs_err_ratio"]].to_csv(R / f"{tag}_worst_ratio.csv", index=False)
    top = D[D["abs_err_ratio"] >= D["abs_err_ratio"].quantile(0.9)]
    out = []
    for gt in ["category", "district"]:
        s = pd.DataFrame({"share_in_worst_10pct": top[gt].value_counts(normalize=True), "share_overall": D[gt].value_counts(normalize=True)}).fillna(0)
        s["over_representation"] = s["share_in_worst_10pct"] / s["share_overall"]; s.insert(0, "group_type", gt); out.append(s.reset_index(names="group"))
    pd.concat(out).sort_values("over_representation", ascending=False).to_csv(R / f"{tag}_worst_by_group.csv", index=False)
    if use_counts:
        D["abs_err_count"] = (D["num_bids"] - D["count_lgbm"]).abs()
        D.nlargest(25, "abs_err_count")[cols + ["num_bids", "count_lgbm", "abs_err_count"]].to_csv(R / f"{tag}_worst_count.csv", index=False)

def shap_report(art, tag):
    for name, key in [("q50", "ratio"), ("count", "count")]:
        if name not in art["models"] or art["models"][name] is None:
            continue
        m, X = art["models"][name], art["X"][key]
        pd.Series(m.feature_importances_, index=X.columns, name="gain_importance").sort_values(ascending=False).to_csv(R / f"{tag}_importance_{key}.csv")
        try:
            import shap
            Xs = X.sample(min(500, len(X)), random_state=C.SEED)
            sv = shap.TreeExplainer(m).shap_values(Xs)
            shap.summary_plot(sv, Xs, show=False); plt.title(f"SHAP summary: {key} model"); plt.tight_layout()
            plt.savefig(R / f"{tag}_shap_{key}.png", dpi=130); plt.close()
        except Exception as e:
            print(f"SHAP plot skipped for {key}: {e}")

def coverage_plot(rat, tag):
    t = rat.dropna(subset=["coverage_80"])
    plt.figure(figsize=(6, 3.5)); plt.bar(t["model"], t["coverage_80"]); plt.axhline(0.8, color="r", ls="--", label="nominal 80%")
    plt.ylabel("empirical coverage"); plt.title(f"Range coverage ({tag})"); plt.legend(); plt.tight_layout()
    plt.savefig(R / f"{tag}_coverage.png", dpi=130); plt.close()

def report(test, P, ref, art, info, tag, extra):
    use_counts = info["use_counts"]; R.mkdir(exist_ok=True)
    cnt, rat = metrics(test, P, use_counts)
    if len(cnt): cnt.round(4).to_csv(R / f"{tag}_count_metrics.csv", index=False); print("\nCOUNT\n", cnt.round(3).to_string(index=False))
    rat.round(4).to_csv(R / f"{tag}_ratio_metrics.csv", index=False); print("\nRATIO\n", rat.round(3).to_string(index=False))
    sub, skipped = subgroups(test, P, ref, use_counts); sub.round(4).to_csv(R / f"{tag}_subgroups.csv", index=False)
    worst(test, P, use_counts, tag); shap_report(art, tag); coverage_plot(rat, tag)
    (R / f"{tag}_run_info.json").write_text(json.dumps({**info, **extra, "subgroups_skipped_small_n": skipped,
                                                       "min_subgroup_n": MIN_SUBGROUP}, indent=2, default=str))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    df, info = B.load(); print(info); dev, _ = B.split_final(df); R.mkdir(exist_ok=True)
    if not a.final:
        Ps, tests, Qs = [], [], []
        for k, tr, te in B.expanding_folds(dev):
            P, art = run_split(tr, te, info["use_counts"]); P["fold"] = k
            Ps.append(P); tests.append(te); Qs.append(art["cal_Q"]); print(f"fold {k} done (train {len(tr)}, test {len(te)})")
        report(pd.concat(tests), pd.concat(Ps), dev, art, info, "cv", {"calibration_Q_per_fold": Qs, "lgbm_params": art["params"]})
    else:
        mark = R / ".final_done"
        if mark.exists() and not a.force: raise SystemExit("Final test already used. The test set may only be used once (--force to override).")
        train, test = B.final_train_test(df)
        P, art = run_split(train, test, info["use_counts"])
        report(test, P, train, art, info, "final", {"n_train": len(train), "n_test": len(test), "calibration_Q": art["cal_Q"], "lgbm_params": art["params"]})
        mark.write_text("final test evaluated")