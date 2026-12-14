"""Data audit: counts, date range, completeness, bid-count availability, unit/format variation.
Usage: python audit.py [path_to_raw_csv]"""
import json, re, sys
import pandas as pd
import config as C
from clean import parse_dates

def unit_of(s):
    s = str(s).lower()
    if re.search(r"crore|\bcr\b", s): return "crore"
    if re.search(r"lakh|lac|\blk\b", s): return "lakh"
    if re.search(r"rs\.?|₹|inr", s): return "rupee_prefixed"
    if re.fullmatch(r"[\d,\.\s]+", s.strip()): return "plain_number"
    return "other"

def date_format(s):
    s = str(s).strip()
    for name, pat in [("YYYY-MM-DD", r"\d{4}-\d{2}-\d{2}"), ("DD/MM/YYYY", r"\d{1,2}/\d{1,2}/\d{4}"),
                      ("DD-MM-YYYY", r"\d{1,2}-\d{1,2}-\d{4}"), ("DD Mon YYYY", r"\d{1,2} [A-Za-z]{3,9} \d{4}")]:
        if re.fullmatch(pat, s): return name
    return "other"

def main(path):
    df = pd.read_csv(path, dtype=str)
    n = len(df)
    df = df.replace(r"^\s*$", pd.NA, regex=True)
    rep = {"file": str(path), "n_records": n}
    id_col = "tender_id"
    rep["n_unique_ids"] = int(df[id_col].nunique()) if id_col in df else None
    rep["n_duplicate_rows"] = int(df.duplicated().sum())

    for c in ["published_date", "award_date"]:
        if c in df:
            d = parse_dates(df[c])
            rep[c] = {"min": str(d.min().date()) if d.notna().any() else None,
                      "max": str(d.max().date()) if d.notna().any() else None,
                      "unparseable": int(df[c].notna().sum() - d.notna().sum()),
                      "formats": df[c].dropna().map(date_format).value_counts().to_dict()}
            if c == "published_date":
                rep["records_per_year"] = d.dt.year.value_counts().sort_index().astype(int).to_dict()

    comp = pd.DataFrame({"present_in_file": [c in df for c in C.RAW_COLUMNS]}, index=C.RAW_COLUMNS)
    comp["non_missing"] = [int(df[c].notna().sum()) if c in df else 0 for c in C.RAW_COLUMNS]
    comp["completeness"] = (comp["non_missing"] / max(n, 1)).round(4)
    comp.index.name = "field"

    nb = pd.to_numeric(df["num_bids"], errors="coerce") if "num_bids" in df else pd.Series(dtype=float)
    nb_comp = float(nb.notna().mean()) if n and len(nb) else 0.0
    rep["num_bids"] = {"column_present": "num_bids" in df, "completeness": round(nb_comp, 4),
                       "usable_for_competition_target": nb_comp >= C.MIN_BIDCOUNT_COMPLETENESS,
                       "summary": nb.describe().round(2).to_dict() if nb.notna().any() else None}

    rep["unit_variation"] = {c: df[c].dropna().map(unit_of).value_counts().to_dict()
                             for c in ["estimated_value", "awarded_amount"] if c in df}
    if "category" in df: rep["records_per_category"] = df["category"].value_counts().head(20).to_dict()
    if "district" in df: rep["n_districts"] = int(df["district"].nunique())

    if n >= C.MIN_RECORDS_BROAD: scope = "broad infrastructure scope"
    elif n >= C.MIN_RECORDS_SINGLE_CATEGORY: scope = "narrow to one category (e.g. the largest)"
    else: scope = "too few records: collect more before modelling"
    comp_t = "num_bids target" if rep["num_bids"]["usable_for_competition_target"] else \
        "num_bids missing/sparse: use documented proxy or bid-range target only"
    rep["suggested_decision"] = {"scope": scope, "competition_target": comp_t,
                                 "note": "Suggestion from thresholds in config.py; record final decision manually."}

    C.DATA_DIR.mkdir(exist_ok=True)
    C.AUDIT_JSON.write_text(json.dumps(rep, indent=2, default=str))
    comp.to_csv(C.AUDIT_CSV)
    print(json.dumps(rep, indent=2, default=str)); print(comp)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.RAW_CSV)