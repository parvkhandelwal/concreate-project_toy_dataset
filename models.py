"""LightGBM models used by the evaluation and Streamlit app."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C


CATEGORICAL = ["category", "district", "department"]
RATIO_NUMERIC = [
    "log_est_value",
    "fin_year",
    "m_sin",
    "m_cos",
    "h_cd_ratio_median",
    "h_c_ratio_median",
]
COUNT_NUMERIC = RATIO_NUMERIC + ["h_cd_bids_median", "h_c_bids_median"]


def _preprocessor(numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                numeric,
            ),
        ]
    )


def _model(objective: str, alpha: float | None = None) -> LGBMRegressor:
    params = {
        "n_estimators": 180,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "reg_lambda": 1.0,
        "random_state": C.SEED,
        "n_jobs": 1,
        "verbosity": -1,
    }
    if objective == "quantile":
        params.update(objective="quantile", alpha=alpha)
    else:
        params["objective"] = "regression"
    return LGBMRegressor(**params)


def _matrix(preprocessor: ColumnTransformer, data: pd.DataFrame) -> pd.DataFrame:
    values = preprocessor.transform(data)
    names = preprocessor.get_feature_names_out()
    return pd.DataFrame(values, index=data.index, columns=names)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, use_counts: bool) -> tuple[pd.DataFrame, dict]:
    """Fit modest LightGBM models and return test predictions plus reusable artifacts."""
    ratio_train = train[train["bid_ratio"].notna()]
    ratio_preprocessor = _preprocessor(RATIO_NUMERIC).fit(
        ratio_train[CATEGORICAL + RATIO_NUMERIC]
    )
    x_train = _matrix(
        ratio_preprocessor, ratio_train[CATEGORICAL + RATIO_NUMERIC]
    )
    x_test = _matrix(ratio_preprocessor, test[CATEGORICAL + RATIO_NUMERIC])

    predictions = pd.DataFrame(index=test.index)
    ratio_models = {}
    for tau in [0.1, 0.5, 0.9]:
        model = _model("quantile", tau)
        model.fit(x_train, ratio_train["bid_ratio"])
        ratio_models[tau] = model
        predictions[f"ratio_lgbm_q{int(tau * 100):02d}"] = model.predict(x_test)

    train_q50 = ratio_models[0.5].predict(x_train)
    cal_q = float(np.quantile(np.abs(ratio_train["bid_ratio"] - train_q50), 0.80))
    predictions["ratio_lgbmcal_q10"] = predictions["ratio_lgbm_q10"] - cal_q
    predictions["ratio_lgbmcal_q50"] = predictions["ratio_lgbm_q50"]
    predictions["ratio_lgbmcal_q90"] = predictions["ratio_lgbm_q90"] + cal_q

    count_model = None
    if use_counts:
        count_train = train[train["num_bids"].notna()]
        count_preprocessor = _preprocessor(COUNT_NUMERIC).fit(
            count_train[CATEGORICAL + COUNT_NUMERIC]
        )
        count_x_train = _matrix(
            count_preprocessor, count_train[CATEGORICAL + COUNT_NUMERIC]
        )
        count_x_test = _matrix(
            count_preprocessor, test[CATEGORICAL + COUNT_NUMERIC]
        )
        count_model = _model("regression")
        count_model.fit(count_x_train, count_train["num_bids"])
        predictions["count_lgbm"] = count_model.predict(count_x_test)
    else:
        count_preprocessor = None

    artifacts = {
        "models": {
            "q10": ratio_models[0.1],
            "q50": ratio_models[0.5],
            "q90": ratio_models[0.9],
            "count": count_model,
        },
        "X": {"ratio": x_train, "count": count_x_train if use_counts else None},
        "preprocessors": {
            "ratio": ratio_preprocessor,
            "count": count_preprocessor,
        },
        "params": {
            "n_estimators": 180,
            "num_leaves": 15,
            "learning_rate": 0.05,
        },
        "cal_Q": cal_q,
    }
    return predictions, artifacts
