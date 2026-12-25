from __future__ import annotations

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.benchmark.features import ModeVarianceFilter

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    XGBRegressor = None
    HAS_XGBOOST = False


def build_models(random_state: int = 42, selected_models: list[str] | None = None) -> dict[str, Pipeline]:
    models = {
        "elasticnet": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("variance_filter", ModeVarianceFilter(threshold=0.97)),
                ("scaler", StandardScaler()),
                (
                    "model",
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
                        alphas=100,
                        cv=5,
                        max_iter=50000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "svr_rbf": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("variance_filter", ModeVarianceFilter(threshold=0.97)),
                ("scaler", StandardScaler()),
                ("model", SVR(kernel="rbf", C=10.0, epsilon=0.05)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("variance_filter", ModeVarianceFilter(threshold=0.97)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=400,
                        max_depth=None,
                        min_samples_leaf=1,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("variance_filter", ModeVarianceFilter(threshold=0.97)),
                ("model", GradientBoostingRegressor(random_state=random_state)),
            ]
        ),
    }
    if HAS_XGBOOST:
        models["xgboost"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("variance_filter", ModeVarianceFilter(threshold=0.97)),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=300,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        tree_method="hist",
                        n_jobs=4,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if selected_models is None:
        return models
    return {name: models[name] for name in selected_models if name in models}
