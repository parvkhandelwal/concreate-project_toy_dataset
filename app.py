"""Minimal Streamlit demo for the synthetic tender pipeline."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import baselines as B
import config as C
import features as F
import models as M


@st.cache_data
def load_clean() -> pd.DataFrame:
    clean = pd.read_csv(C.CLEAN_CSV, parse_dates=["published_date", "award_date"])
    return clean


@st.cache_resource
def load_model(published: pd.Timestamp) -> dict:
    clean = load_clean()
    prior = clean[
        (clean["published_date"] < published)
        & (clean["award_date"] < published)
    ]
    feature_data = F.build(prior)
    train = feature_data[
        feature_data["usable"] & feature_data["published_date"].notna()
    ].copy()
    train["m_sin"] = np.sin(2 * np.pi * train["month"] / 12)
    train["m_cos"] = np.cos(2 * np.pi * train["month"] / 12)
    train = train.sort_values("published_date").reset_index(drop=True)
    train = B.gap_train(train, published)
    use_counts = bool(
        train["num_bids"].notna().mean() >= C.MIN_BIDCOUNT_COMPLETENESS
    )
    _, artifacts = M.fit_predict(train, train, use_counts)
    return artifacts


def user_features(
    clean: pd.DataFrame,
    category: str,
    district: str,
    department: str,
    estimate: float,
    published: pd.Timestamp,
) -> pd.DataFrame:
    row = pd.DataFrame(
        {
            "tender_id": ["USER-TENDER"],
            "published_date": [published],
            "award_date": [pd.NaT],
            "category": [category],
            "district": [district],
            "department": [department],
            "estimated_value": [estimate],
            "num_bids": [np.nan],
            "bid_ratio": [np.nan],
            "usable": [True],
            "flag_extreme_ratio": [False],
        }
    )
    prior = clean[
        (clean["published_date"] < published)
        & (clean["award_date"] < published)
    ]
    combined = pd.concat([prior, row], ignore_index=True)
    feature_data = F.build(combined)
    feature_data["m_sin"] = np.sin(2 * np.pi * feature_data["month"] / 12)
    feature_data["m_cos"] = np.cos(2 * np.pi * feature_data["month"] / 12)
    return feature_data.tail(1)


def predict(
    artifacts: dict, row: pd.DataFrame
) -> tuple[float | None, float, float, float]:
    ratio_preprocessor = artifacts["preprocessors"]["ratio"]
    ratio_matrix = M._matrix(
        ratio_preprocessor, row[M.CATEGORICAL + M.RATIO_NUMERIC]
    )
    lower = float(artifacts["models"]["q10"].predict(ratio_matrix)[0])
    middle = float(artifacts["models"]["q50"].predict(ratio_matrix)[0])
    upper = float(artifacts["models"]["q90"].predict(ratio_matrix)[0])
    calibration = artifacts["cal_Q"]
    lower -= calibration
    upper += calibration
    lower, middle, upper = np.sort([lower, middle, upper])
    count = None
    if artifacts["models"]["count"] is not None:
        count_preprocessor = artifacts["preprocessors"]["count"]
        count_matrix = M._matrix(
            count_preprocessor, row[M.CATEGORICAL + M.COUNT_NUMERIC]
        )
        count = float(artifacts["models"]["count"].predict(count_matrix)[0])
    return count, lower, middle, upper


def main() -> None:
    st.set_page_config(
        page_title="Tender Bid Intelligence",
        page_icon="📊",
        layout="wide",
    )
    clean = load_clean()

    st.title("Tender Bid Intelligence")
    st.caption(
        "Explore likely competition and awarded-bid ranges from historical tenders."
    )

    with st.sidebar:
        st.header("Tender details")
        category = st.selectbox("Category", sorted(clean["category"].unique()))
        district = st.selectbox("District", sorted(clean["district"].unique()))
        department = st.selectbox("Department", sorted(clean["department"].unique()))
        estimate = st.number_input(
            "Estimated value (₹)",
            min_value=1.0,
            value=5_000_000.0,
            step=100_000.0,
        )
        published = pd.Timestamp(
            st.date_input(
                "Tender date",
                value=pd.Timestamp("2026-01-01").date(),
            )
        )
        predict_clicked = st.button(
            "Predict tender outlook",
            type="primary",
            width="stretch",
        )

    with st.expander("What is bid ratio?", expanded=True):
        st.markdown(
            """
**Bid ratio = awarded amount ÷ estimated value.**

- `1.00` means the awarded amount equals the estimated value.
- `0.90` means the awarded amount is 90% of the estimate.
- `1.10` means the awarded amount is 110% of the estimate.

The forecast shows the lower, middle, and upper expected bid ratios from
historical tenders.
"""
        )

    if not predict_clicked:
        st.info("Set the tender details, then click **Predict tender outlook**.")
        return

    artifacts = load_model(published)
    row = user_features(
        clean, category, district, department, float(estimate), published
    )
    count, lower, middle, upper = predict(artifacts, row)

    st.subheader("Forecast")
    with st.container(border=True):
        columns = st.columns(4)
        columns[0].metric(
            "Expected bids",
            "Unavailable" if count is None else f"{count:.1f}",
        )
        columns[1].metric("Lower bid ratio", f"{lower:.2f}")
        columns[2].metric("Middle bid ratio", f"{middle:.2f}")
        columns[3].metric("Upper bid ratio", f"{upper:.2f}")

    comparable, level, label = B.comparables(
        clean, category, district, float(estimate), published
    )
    st.subheader("Comparable tenders")
    st.caption(f"Filter level {level}: {label}")
    table, chart = st.columns([3, 2], vertical_alignment="top")
    table.dataframe(
        comparable[
            [
                "tender_id",
                "published_date",
                "category",
                "district",
                "estimated_value",
                "num_bids",
                "bid_ratio",
            ]
        ],
        width="stretch",
        height=320,
    )
    if comparable.empty:
        st.warning("No prior awarded tenders are available.")
    else:
        figure, axis = plt.subplots(figsize=(5, 2.8), constrained_layout=True)
        axis.hist(comparable["bid_ratio"].dropna(), bins=min(10, len(comparable)))
        axis.set_xlabel("Awarded bid / estimate")
        axis.set_ylabel("Count")
        chart.pyplot(figure, width="content")


if __name__ == "__main__":
    main()
