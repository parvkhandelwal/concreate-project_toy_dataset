"""Clean raw tenders. Usage: python clean.py [raw_csv]. Logs rows affected per rule."""
import re, sys
import numpy as np, pandas as pd
import config as C

UNIT_MULT = {"crore": 1e7, "lakh": 1e5}

def parse_amount(s):
    """-> rupees. 'Crore'/'Lakh' scaled; 'Rs.'/plain numbers assumed to already be rupees."""
    if pd.isna(s): return np.nan
    t = str(s).lower().replace(",", "")
    m = re.search(r"\d+(\.\d+)?", t)
    if not m: return np.nan
    v = float(m.group())
    if re.search(r"crore|\bcr\b", t): v *= UNIT_MULT["crore"]
    elif re.search(r"lakh|lac|\blk\b", t): v *= UNIT_MULT["lakh"]
    return v

def parse_dates(col):
    """ISO strings parsed year-first; everything else day-first (pandas' dayfirst corrupts ISO dates)."""
    iso = col.astype("string").str.fullmatch(r"\s*\d{4}-\d{1,2}-\d{1,2}.*").fillna(False).astype(bool)
    out = pd.Series(pd.NaT, index=col.index, dtype="datetime64[ns]")
    out[iso] = pd.to_datetime(col[iso], errors="coerce", format="mixed")
    out[~iso] = pd.to_datetime(col[~iso], dayfirst=True, errors="coerce", format="mixed")
    return out

def main(path):
    log = []
    def rec(rule, n, note=""): log.append({"rule": rule, "rows_affected": int(n), "note": note})
    df = pd.read_csv(path, dtype=str).replace(r"^\s*$", pd.NA, regex=True)
    rec("input_rows", len(df))

    # 1. dedupe: exact duplicates, then same tender_id (keep last)
    n0 = len(df); df = df.drop_duplicates(); rec("drop_exact_duplicates", n0 - len(df))
    n0 = len(df); df = df.dropna(subset=["tender_id"]); rec("drop_missing_tender_id", n0 - len(df))
    n0 = len(df); df = df.drop_duplicates("tender_id", keep="last"); rec("drop_duplicate_tender_id", n0 - len(df))

    # 2. text standardisation
    for c in ["category", "district", "department"]:
        df[c] = df[c].astype("string").str.replace(r"\s+", " ", regex=True).str.strip().str.title()
        rec(f"fill_missing_{c}_Unknown", df[c].isna().sum()); df[c] = df[c].fillna("Unknown")

    # 3. units -> rupees
    for c in ["estimated_value", "awarded_amount"]:
        raw = df[c]
        df[c] = raw.map(parse_amount)
        rec(f"convert_{c}_lakh_crore", raw.astype(str).str.contains(r"lakh|lac|crore", case=False, na=False).sum(),
            "plain/Rs. values assumed to be rupees")
        rec(f"{c}_unparseable", (raw.notna() & df[c].isna()).sum())

    # 4. dates
    for c in ["published_date", "award_date"]:
        raw = df[c]; df[c] = parse_dates(raw)
        rec(f"{c}_unparseable", (raw.notna() & df[c].isna()).sum())

    # 5. bid count
    if "num_bids" in df:
        df["num_bids"] = pd.to_numeric(df["num_bids"], errors="coerce")
        bad = df["num_bids"].notna() & (df["num_bids"] < 1); df.loc[bad, "num_bids"] = np.nan
        rec("num_bids_lt1_set_missing", bad.sum())
    else:
        df["num_bids"] = np.nan; rec("num_bids_column_absent", len(df))

    # 6. flags (rows kept)
    df["bid_ratio"] = df["awarded_amount"] / df["estimated_value"]
    df["flag_missing_or_zero_amount"] = ~(df["estimated_value"] > 0) | ~(df["awarded_amount"] > 0)
    df["flag_bad_dates"] = df[["published_date", "award_date"]].isna().any(axis=1) | (df["award_date"] < df["published_date"])
    df.loc[df["flag_missing_or_zero_amount"], "bid_ratio"] = np.nan
    df["flag_extreme_ratio"] = (df["bid_ratio"] < C.RATIO_LOW) | (df["bid_ratio"] > C.RATIO_HIGH)
    for f in ["flag_missing_or_zero_amount", "flag_bad_dates", "flag_extreme_ratio"]:
        rec(f, df[f].sum(), "flagged, not deleted")
    df["usable"] = ~(df["flag_missing_or_zero_amount"] | df["flag_bad_dates"])
    rec("usable_rows", df["usable"].sum()); rec("output_rows", len(df))

    C.DATA_DIR.mkdir(exist_ok=True)
    df.sort_values("published_date").to_csv(C.CLEAN_CSV, index=False)
    pd.DataFrame(log).to_csv(C.CLEAN_LOG_CSV, index=False)
    print(pd.DataFrame(log).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RAW_CSV)