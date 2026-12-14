"""Build feature table. History features for tender i use only tenders with award_date < published_date_i
(within HISTORY_WINDOW_DAYS), so the tender's own outcome is never used. Usage: python features.py"""
import numpy as np, pandas as pd
import config as C

def _hist(df, keys, prefix):
    """For each row, stats of already-awarded tenders in the same `keys` group (extreme-ratio rows excluded)."""
    out = pd.DataFrame(index=df.index, columns=[f"{prefix}_n", f"{prefix}_bids_median", f"{prefix}_ratio_median"], dtype=float)
    pool = df[df["usable"] & ~df["flag_extreme_ratio"] & df["award_date"].notna()]
    pool_g = {k: g.sort_values("award_date") for k, g in pool.groupby(keys)}
    win = pd.Timedelta(days=C.HISTORY_WINDOW_DAYS)
    for k, g in df.groupby(keys):
        p = pool_g.get(k)
        if p is None: out.loc[g.index, f"{prefix}_n"] = 0; continue
        ad = p["award_date"].values; bids = p["num_bids"].values; rat = p["bid_ratio"].values
        for i, pub in g["published_date"].items():
            if pd.isna(pub): out.at[i, f"{prefix}_n"] = 0; continue
            lo = np.searchsorted(ad, (pub - win).to_datetime64(), side="left")
            hi = np.searchsorted(ad, pub.to_datetime64(), side="left")   # strictly award_date < publish
            out.at[i, f"{prefix}_n"] = hi - lo
            if hi > lo:
                out.at[i, f"{prefix}_ratio_median"] = np.nanmedian(rat[lo:hi])
                if not np.isnan(bids[lo:hi]).all(): out.at[i, f"{prefix}_bids_median"] = np.nanmedian(bids[lo:hi])
    return out

def build(df):
    f = pd.DataFrame(index=df.index)
    f["tender_id"] = df["tender_id"]
    f["published_date"], f["award_date"] = df["published_date"], df["award_date"]
    for c in ["category", "district", "department"]: f[c] = df[c]
    f["estimated_value"] = df["estimated_value"]
    f["log_est_value"] = np.log(df["estimated_value"].where(df["estimated_value"] > 0))
    f["month"] = df["published_date"].dt.month
    f["fin_year"] = np.where(f["month"] >= 4, df["published_date"].dt.year, df["published_date"].dt.year - 1)
    f = f.join(_hist(df, ["category", "district"], "h_cd")).join(_hist(df, ["category"], "h_c"))
    f["num_bids"], f["bid_ratio"], f["usable"] = df["num_bids"], df["bid_ratio"], df["usable"]
    f["flag_extreme_ratio"] = df["flag_extreme_ratio"]
    return f

def leakage_check(df, n=200, seed=C.SEED):
    """Brute-force recompute h_cd_n for a sample and compare; also confirms strict award<publish rule."""
    f = build(df); rng = np.random.default_rng(seed)
    for i in rng.choice(df.index[df["published_date"].notna()], min(n, len(df)), replace=False):
        r = df.loc[i]; m = (df["usable"] & ~df["flag_extreme_ratio"] & (df["category"] == r["category"]) & (df["district"] == r["district"])
             & (df["award_date"] < r["published_date"]) & (df["award_date"] >= r["published_date"] - pd.Timedelta(days=C.HISTORY_WINDOW_DAYS)))
        assert m.sum() == f.at[i, "h_cd_n"], f"leakage/logic mismatch at {i}"
    print(f"leakage check passed on {min(n, len(df))} sampled tenders")

if __name__ == "__main__":
    df = pd.read_csv(C.CLEAN_CSV, parse_dates=["published_date", "award_date"])
    leakage_check(df)
    f = build(df); f.to_csv(C.FEATURES_CSV, index=False)
    print(f"saved {len(f)} rows, {f.shape[1]} cols -> {C.FEATURES_CSV}")