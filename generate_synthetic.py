"""Generate synthetic raw tenders in the schema expected by the pipeline."""
import argparse

import numpy as np
import pandas as pd

import config as C


CATEGORIES = [
    "Road Works",
    "Building Works",
    "Water Supply",
    "Irrigation",
    "Electrical",
    "Bridge Works",
]
DISTRICTS = [
    "Bhopal",
    "Indore",
    "Jabalpur",
    "Gwalior",
    "Ujjain",
    "Sagar",
    "Rewa",
    "Satna",
    "Ratlam",
    "Dewas",
]
DEPARTMENTS = [
    "PWD",
    "PHE",
    "Water Resources",
    "Rural Development",
    "Urban Development",
    "Energy",
]


def money(value: float, rng: np.random.Generator) -> str:
    unit = rng.choice(["lakh", "crore", "rs", "plain"], p=[0.5, 0.2, 0.15, 0.15])
    if unit == "lakh":
        return f"{value / 1e5:.2f} Lakh"
    if unit == "crore":
        return f"{value / 1e7:.3f} Crore"
    if unit == "rs":
        return f"Rs. {value:,.0f}"
    return f"{value:.0f}"


def date_string(date: pd.Timestamp, rng: np.random.Generator) -> str:
    formats = ["%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d %b %Y"]
    return date.strftime(rng.choice(formats))


def main(n: int, seed: int, no_bids: bool, out: str) -> None:
    rng = np.random.default_rng(seed)
    category = rng.choice(CATEGORIES, n, p=[0.35, 0.20, 0.15, 0.10, 0.10, 0.10])
    district = rng.choice(DISTRICTS, n)
    department = rng.choice(DEPARTMENTS, n)
    estimate = np.exp(rng.normal(14.5, 1.1, n)).clip(2e5, 5e8)
    published = pd.Timestamp("2022-04-01") + pd.to_timedelta(
        rng.integers(0, 1500, n), unit="D"
    )

    category_effect = pd.Series(category).map(
        dict(zip(CATEGORIES, [1.4, 0.9, 0.8, 0.5, 0.7, 0.4]))
    ).to_numpy()
    district_effect = pd.Series(district).map(
        dict(zip(DISTRICTS, rng.uniform(-0.4, 0.4, len(DISTRICTS))))
    ).to_numpy()
    lam = np.exp(
        0.9 + 0.5 * category_effect + district_effect - 0.12 * (np.log(estimate) - 14.5)
    )
    bids = np.maximum(1, rng.poisson(lam))
    ratio = np.clip(0.97 - 0.018 * bids + rng.normal(0, 0.05, n), 0.4, 1.3)
    extreme = rng.random(n) < 0.01
    ratio[extreme] *= rng.choice([0.3, 2.5], size=extreme.sum())

    award = published + pd.to_timedelta(rng.integers(20, 120, n), unit="D")
    awarded = estimate * ratio
    data = pd.DataFrame(
        {
            "tender_id": [f"MP-{date.year}-{i:06d}" for i, date in enumerate(published)],
            "published_date": [date_string(date, rng) for date in published],
            "award_date": [date_string(date, rng) for date in award],
            "department": department,
            "category": category,
            "district": district,
            "estimated_value": [money(value, rng) for value in estimate],
            "awarded_amount": [money(value, rng) for value in awarded],
            "num_bids": bids,
        }
    )

    for column in ["district", "department", "num_bids"]:
        data.loc[rng.random(n) < 0.02, column] = np.nan
    data.loc[rng.random(n) < 0.01, "awarded_amount"] = "0"
    data = pd.concat(
        [data, data.sample(int(n * 0.01), random_state=seed)],
        ignore_index=True,
    )
    if no_bids:
        data = data.drop(columns="num_bids")

    C.DATA_DIR.mkdir(exist_ok=True)
    data.to_csv(out, index=False)
    print(f"wrote {len(data)} rows -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--no-bids", action="store_true")
    parser.add_argument("--out", default=str(C.RAW_CSV))
    args = parser.parse_args()
    main(args.n, args.seed, args.no_bids, args.out)
