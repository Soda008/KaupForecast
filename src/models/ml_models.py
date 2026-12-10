"""
mlforecast: regression models (linear, trees, boosting, ...) trained on
engineered features (src/features.py). One global model is trained on all
series at once.

Horizon strategies:
  one step     cross_validation(h=1, step_size=1, refit=False)
  multi-step   predict(h=H): recursive, each prediction becomes a lag for the next step
  multi-output fit(max_horizon=H): H separate models, one per step ahead ("direct")

mlforecast has no model-based intervals: its intervals are conformal
(PredictionIntervals). This app computes conformal intervals the same way for
every library, see src/intervals.py.
"""

import pandas as pd
from mlforecast import MLForecast
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src import features
from src.models.common import backtest_plan, future_h, wide_to_long
from src.models.params import C, F, I, ModelInfo, resolve
from src.settings import RANDOM_SEED

SK = "https://scikit-learn.org/stable/modules/generated/sklearn.{}.html"
MLF = "https://nixtlaverse.nixtla.io/mlforecast/forecast.html"


def _depth(v):
    return None if v == 0 else v


def _lgbm(p):
    from lightgbm import LGBMRegressor
    depth = p.pop("max_depth") or -1
    return LGBMRegressor(**p, max_depth=depth, random_state=RANDOM_SEED, verbosity=-1)


def _xgb(p):
    from xgboost import XGBRegressor
    return XGBRegressor(**p, random_state=RANDOM_SEED, verbosity=0)


TREE = (I("n_estimators", 200, 10, 2000, "Number of trees."),
        I("max_depth", 0, 0, 100, "0 = unlimited."),
        I("min_samples_leaf", 1, 1, 100),
        C("max_features", "1.0", ["1.0", "sqrt", "log2"], "Share of features tried at each split."))


def _forest(cls):
    def build(p, ctx):
        mf = p["max_features"]
        return cls(n_estimators=p["n_estimators"], max_depth=_depth(p["max_depth"]),
                   min_samples_leaf=p["min_samples_leaf"],
                   max_features=float(mf) if mf == "1.0" else mf, random_state=RANDOM_SEED, n_jobs=-1)
    return build


CATALOG = {m.name: m for m in [
    ModelInfo("LinearRegression", "mlforecast", "Ordinary least squares on the features.",
              SK.format("linear_model.LinearRegression"), (),
              lambda p, ctx: LinearRegression()),
    ModelInfo("Ridge", "mlforecast", "Linear regression with an L2 penalty.",
              SK.format("linear_model.Ridge"), (F("alpha", 1.0, 0.0, 1e6, "Penalty strength."),),
              lambda p, ctx: Ridge(alpha=p["alpha"])),
    ModelInfo("Lasso", "mlforecast", "Linear regression with an L1 penalty (drops weak features).",
              SK.format("linear_model.Lasso"), (F("alpha", 0.1, 0.0, 1e6),),
              lambda p, ctx: Lasso(alpha=p["alpha"], max_iter=10000)),
    ModelInfo("ElasticNet", "mlforecast", "Mix of L1 and L2 penalties.",
              SK.format("linear_model.ElasticNet"),
              (F("alpha", 0.1, 0.0, 1e6), F("l1_ratio", 0.5, 0.0, 1.0, step=0.05)),
              lambda p, ctx: ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=10000)),
    ModelInfo("KNeighbors", "mlforecast", "Averages the k most similar past situations.",
              SK.format("neighbors.KNeighborsRegressor"),
              (I("n_neighbors", 5, 1, 200), C("weights", "distance", ["uniform", "distance"])),
              lambda p, ctx: KNeighborsRegressor(n_neighbors=p["n_neighbors"], weights=p["weights"])),
    ModelInfo("SVR", "mlforecast", "Support vector regression.", SK.format("svm.SVR"),
              (F("C", 1.0, 0.001, 1e6), F("epsilon", 0.1, 0.0, 1e6),
               C("kernel", "rbf", ["rbf", "linear", "poly", "sigmoid"])),
              lambda p, ctx: SVR(C=p["C"], epsilon=p["epsilon"], kernel=p["kernel"])),
    ModelInfo("DecisionTree", "mlforecast", "A single regression tree.",
              SK.format("tree.DecisionTreeRegressor"),
              (I("max_depth", 6, 0, 100, "0 = unlimited."), I("min_samples_leaf", 2, 1, 100)),
              lambda p, ctx: DecisionTreeRegressor(max_depth=_depth(p["max_depth"]),
                                                   min_samples_leaf=p["min_samples_leaf"],
                                                   random_state=RANDOM_SEED)),
    ModelInfo("RandomForest", "mlforecast", "Average of many decorrelated trees.",
              SK.format("ensemble.RandomForestRegressor"), TREE, _forest(RandomForestRegressor)),
    ModelInfo("ExtraTrees", "mlforecast", "Like random forest, with random split points.",
              SK.format("ensemble.ExtraTreesRegressor"), TREE, _forest(ExtraTreesRegressor)),
    ModelInfo("HistGradientBoosting", "mlforecast", "scikit-learn's fast gradient boosting.",
              SK.format("ensemble.HistGradientBoostingRegressor"),
              (I("max_iter", 200, 10, 5000), F("learning_rate", 0.05, 0.001, 1.0, step=0.01),
               I("max_leaf_nodes", 31, 2, 1000), I("max_depth", 0, 0, 100, "0 = unlimited."),
               I("min_samples_leaf", 5, 1, 200), F("l2_regularization", 0.0, 0.0, 100.0)),
              lambda p, ctx: HistGradientBoostingRegressor(**{**p, "max_depth": _depth(p["max_depth"])},
                                                           random_state=RANDOM_SEED)),
    ModelInfo("LightGBM", "mlforecast", "Microsoft's gradient boosting (leaf-wise trees).",
              "https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMRegressor.html",
              (I("n_estimators", 200, 10, 5000), F("learning_rate", 0.05, 0.001, 1.0, step=0.01),
               I("num_leaves", 31, 2, 1000), I("max_depth", 0, 0, 100, "0 = unlimited."),
               I("min_child_samples", 5, 1, 500), F("subsample", 1.0, 0.1, 1.0, step=0.05),
               I("subsample_freq", 0, 0, 10, "Bagging frequency (0 = off; needed for subsample < 1)."),
               F("colsample_bytree", 1.0, 0.1, 1.0, step=0.05), F("reg_lambda", 0.0, 0.0, 100.0)),
              lambda p, ctx: _lgbm(dict(p))),
    ModelInfo("XGBoost", "mlforecast", "Extreme gradient boosting (depth-wise trees).",
              "https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBRegressor",
              (I("n_estimators", 300, 10, 5000), F("learning_rate", 0.05, 0.001, 1.0, step=0.01),
               I("max_depth", 4, 1, 20), F("min_child_weight", 1.0, 0.0, 100.0),
               F("subsample", 1.0, 0.1, 1.0, step=0.05), F("colsample_bytree", 1.0, 0.1, 1.0, step=0.05),
               F("reg_lambda", 1.0, 0.0, 100.0)),
              lambda p, ctx: _xgb(dict(p))),
]}


def _engine(specs: list[dict], config: dict, ctx: dict) -> MLForecast:
    models = {}
    for spec in specs:
        info = CATALOG[spec["model"]]
        models[spec["alias"]] = info.builder(resolve(info, spec["params"]), ctx)
    return MLForecast(
        models=models,
        freq=ctx["freq"],
        lags=features.parse_lags(config["ml_lags"]),
        lag_transforms=features.lag_transforms(config),
        date_features=config["ml_date_features"] or None,
        target_transforms=features.target_transforms(config),
    )


def _data(df, ctx):
    return df[["unique_id", "ds", "y", *ctx["exog_cols"]]]


def backtest(df: pd.DataFrame, specs: list[dict], config: dict, mode: str, ctx: dict) -> pd.DataFrame:
    plan = backtest_plan(mode, config)
    wide = _engine(specs, config, ctx).cross_validation(
        df=_data(df, ctx), h=plan["h"], n_windows=plan["n_windows"], step_size=plan["step_size"],
        refit=plan["refit"], max_horizon=plan["h"] if mode == "multi_output" else None,
        static_features=[])
    return wide_to_long(wide, [s["alias"] for s in specs], ctx["levels"])


def forecast(df: pd.DataFrame, specs: list[dict], config: dict, mode: str, ctx: dict) -> pd.DataFrame:
    h = future_h(mode, config)
    engine = _engine(specs, config, ctx)
    engine.fit(_data(df, ctx), max_horizon=h if mode == "multi_output" else None, static_features=[])
    x_future = ctx["x_future"].groupby("unique_id").head(h) if ctx["exog_cols"] else None
    wide = engine.predict(h=h, X_df=x_future)
    return wide_to_long(wide, [s["alias"] for s in specs], ctx["levels"])
