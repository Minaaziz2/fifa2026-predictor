"""
Modelling layer: classical ML, deep learning, and a Poisson goals model.

Two complementary heads:

  A) CLASSIFIER  — predicts P(Home win), P(Draw), P(Away win).
                   Scored with accuracy + log-loss + Brier (the right metrics
                   for a 3-class problem; R² does NOT apply here).

  B) REGRESSOR / POISSON — predicts the expected goals of each team. From the
                   two Poisson means we (i) report R² / RMSE on goal counts and
                   (ii) derive a full scoreline distribution -> match outcome.

Validation uses TimeSeriesSplit (expanding window) because football data is
temporal — a random K-fold would leak the future into the past.

Optional heavy deps are imported lazily and degrade gracefully:
  xgboost, lightgbm, optuna, tensorflow/keras.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import SETTINGS
from feature_engineer import FeatureEngineer

RESULT_CLASSES = ["A", "D", "H"]  # fixed order so probability columns are stable


# --------------------------------------------------------------------------- #
#  Optional-dependency helpers
# --------------------------------------------------------------------------- #
def _try_xgb() -> Callable[..., Any] | None:
    try:
        from xgboost import XGBClassifier

        return XGBClassifier
    except Exception:
        return None


def _try_lgbm() -> Callable[..., Any] | None:
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier
    except Exception:
        return None


# --------------------------------------------------------------------------- #
#  Classification model zoo
# --------------------------------------------------------------------------- #
@dataclass
class ModelResult:
    name: str
    estimator: Any
    accuracy: float
    logloss: float
    proba: np.ndarray = field(repr=False, default=None)


class MatchOutcomeClassifier:
    """Trains several classifiers, scores them temporally, keeps the best."""

    def __init__(self, settings=SETTINGS) -> None:
        self.s = settings
        self.feature_cols = FeatureEngineer.FEATURE_COLS
        self.results: list[ModelResult] = []
        self.best: ModelResult | None = None

    # ---- model factory ----
    def _candidates(self) -> dict[str, Any]:
        rs = self.s.random_state
        scaler = ("scale", StandardScaler())
        models: dict[str, Any] = {
            "logreg": Pipeline([scaler, ("clf", LogisticRegression(max_iter=2000, C=0.5,
                                                                   multi_class="multinomial"))]),
            "random_forest": RandomForestClassifier(
                n_estimators=400, max_depth=12, min_samples_leaf=8,
                random_state=rs, n_jobs=-1),
            "grad_boost": GradientBoostingClassifier(random_state=rs),
            "mlp_sklearn": Pipeline([scaler, ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=500, random_state=rs))]),
        }
        if (XGB := _try_xgb()) is not None:
            models["xgboost"] = XGB(
                n_estimators=500, max_depth=4, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                objective="multi:softprob", num_class=3,
                random_state=rs, n_jobs=-1, eval_metric="mlogloss")
        if (LGBM := _try_lgbm()) is not None:
            models["lightgbm"] = LGBM(
                n_estimators=600, num_leaves=31, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, random_state=rs, n_jobs=-1)
        return models

    # ---- split ----
    def _temporal_split(self, feat: pd.DataFrame):
        feat = feat.sort_values("date").reset_index(drop=True)
        cut = int(len(feat) * (1 - self.s.test_fraction))
        train, test = feat.iloc[:cut], feat.iloc[cut:]
        X_tr, y_tr = train[self.feature_cols].values, train["result"].values
        X_te, y_te = test[self.feature_cols].values, test["result"].values
        return X_tr, y_tr, X_te, y_te, test

    # ---- train + evaluate everything ----
    def fit(self, feat: pd.DataFrame) -> "MatchOutcomeClassifier":
        X_tr, y_tr, X_te, y_te, _ = self._temporal_split(feat)
        for name, model in self._candidates().items():
            try:
                model.fit(X_tr, y_tr)
                proba = self._proba(model, X_te)
                acc = accuracy_score(y_te, [RESULT_CLASSES[i] for i in proba.argmax(1)])
                ll = log_loss(y_te, proba, labels=RESULT_CLASSES)
                self.results.append(ModelResult(name, model, acc, ll, proba))
            except Exception as exc:  # keep going if one library misbehaves
                print(f"[warn] {name} failed: {exc}")
        # best = lowest log-loss (probability quality matters more than raw accuracy)
        self.results.sort(key=lambda r: r.logloss)
        self.best = self.results[0] if self.results else None
        return self

    @staticmethod
    def _proba(model: Any, X: np.ndarray) -> np.ndarray:
        """Return probabilities ordered exactly as RESULT_CLASSES."""
        classes = list(getattr(model, "classes_", RESULT_CLASSES))
        raw = model.predict_proba(X)
        order = [classes.index(c) for c in RESULT_CLASSES]
        return raw[:, order]

    def leaderboard(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"model": r.name, "accuracy": r.accuracy, "log_loss": r.logloss} for r in self.results]
        )


# --------------------------------------------------------------------------- #
#  Optuna tuning for the strongest tree model (optional)
# --------------------------------------------------------------------------- #
def tune_gradient_model(feat: pd.DataFrame, n_trials: int = 40) -> dict[str, Any] | None:
    """Bayesian search over XGBoost (falls back to None if optuna/xgboost absent)."""
    XGB = _try_xgb()
    try:
        import optuna
    except Exception:
        return None
    if XGB is None:
        return None

    feat = feat.sort_values("date").reset_index(drop=True)
    X, y = feat[FeatureEngineer.FEATURE_COLS].values, feat["result"].values
    tscv = TimeSeriesSplit(n_splits=4)

    def objective(trial: "optuna.Trial") -> float:
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 900, step=100),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 5.0),
        )
        scores = []
        for tr, va in tscv.split(X):
            clf = XGB(objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                      n_jobs=-1, random_state=SETTINGS.random_state, **params)
            clf.fit(X[tr], y[tr])
            scores.append(log_loss(y[va], clf.predict_proba(X[va]),
                                   labels=sorted(np.unique(y))))
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return {"best_params": study.best_params, "best_logloss": study.best_value}


# --------------------------------------------------------------------------- #
#  Deep learning head (Keras) — only runs if tensorflow is installed
# --------------------------------------------------------------------------- #
class DeepOutcomeModel:
    """A small, regularised MLP with softmax over {A, D, H}."""

    def __init__(self, settings=SETTINGS) -> None:
        self.s = settings
        self.model = None
        self.scaler = StandardScaler()
        self.history = None

    def available(self) -> bool:
        try:
            import tensorflow  # noqa: F401

            return True
        except Exception:
            return False

    def fit(self, feat: pd.DataFrame) -> dict[str, float] | None:
        if not self.available():
            print("[info] tensorflow not installed — skipping DL head.")
            return None
        import tensorflow as tf
        from tensorflow.keras import layers, models, callbacks

        feat = feat.sort_values("date").reset_index(drop=True)
        cut = int(len(feat) * (1 - self.s.test_fraction))
        cols = FeatureEngineer.FEATURE_COLS
        y_map = {"A": 0, "D": 1, "H": 2}
        X = self.scaler.fit_transform(feat[cols].values)
        y = feat["result"].map(y_map).values
        X_tr, X_te, y_tr, y_te = X[:cut], X[cut:], y[:cut], y[cut:]

        tf.random.set_seed(self.s.random_state)
        net = models.Sequential([
            layers.Input(shape=(len(cols),)),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(), layers.Dropout(0.3),
            layers.Dense(64, activation="relu"), layers.Dropout(0.3),
            layers.Dense(32, activation="relu"),
            layers.Dense(3, activation="softmax"),
        ])
        net.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                    loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        es = callbacks.EarlyStopping(patience=15, restore_best_weights=True, monitor="val_loss")
        self.history = net.fit(X_tr, y_tr, validation_split=0.15, epochs=200,
                               batch_size=128, callbacks=[es], verbose=0)
        self.model = net

        proba = net.predict(X_te, verbose=0)
        acc = accuracy_score(y_te, proba.argmax(1))
        ll = log_loss(y_te, proba, labels=[0, 1, 2])
        return {"accuracy": float(acc), "log_loss": float(ll)}


# --------------------------------------------------------------------------- #
#  Poisson goals model -> scoreline matrix -> outcome + R²
# --------------------------------------------------------------------------- #
class PoissonGoalsModel:
    """
    Two PoissonRegressors (home goals, away goals). This is where R² is the
    correct metric — we are regressing actual goal counts.

    From the predicted means (lambda_home, lambda_away) we build the full
    P(score = i-j) matrix and collapse it to P(home win / draw / away win),
    optionally with a Dixon-Coles low-score correction.
    """

    def __init__(self, settings=SETTINGS, max_goals: int = 8) -> None:
        self.s = settings
        self.max_goals = max_goals
        self.cols = FeatureEngineer.FEATURE_COLS
        self.home_model = Pipeline([("scale", StandardScaler()),
                                    ("reg", PoissonRegressor(alpha=1e-3, max_iter=500))])
        self.away_model = Pipeline([("scale", StandardScaler()),
                                    ("reg", PoissonRegressor(alpha=1e-3, max_iter=500))])
        self.metrics: dict[str, float] = {}

    def fit(self, feat: pd.DataFrame) -> "PoissonGoalsModel":
        feat = feat.sort_values("date").reset_index(drop=True)
        cut = int(len(feat) * (1 - self.s.test_fraction))
        tr, te = feat.iloc[:cut], feat.iloc[cut:]
        self.home_model.fit(tr[self.cols], tr["home_score"])
        self.away_model.fit(tr[self.cols], tr["away_score"])

        ph = self.home_model.predict(te[self.cols])
        pa = self.away_model.predict(te[self.cols])
        self.metrics = {
            "home_R2": float(r2_score(te["home_score"], ph)),
            "away_R2": float(r2_score(te["away_score"], pa)),
            "home_RMSE": float(np.sqrt(mean_squared_error(te["home_score"], ph))),
            "away_RMSE": float(np.sqrt(mean_squared_error(te["away_score"], pa))),
        }
        # outcome accuracy via the scoreline matrix
        preds = [self._matrix_to_outcome(self.scoreline_matrix(h, a)) for h, a in zip(ph, pa)]
        self.metrics["outcome_accuracy"] = float(accuracy_score(te["result"], preds))
        return self

    def scoreline_matrix(self, lam_home: float, lam_away: float, rho: float = -0.05) -> np.ndarray:
        """P(i,j) goal matrix with an optional Dixon-Coles correction (rho)."""
        from scipy.stats import poisson

        i = np.arange(self.max_goals + 1)
        ph = poisson.pmf(i, max(lam_home, 1e-6))
        pa = poisson.pmf(i, max(lam_away, 1e-6))
        mat = np.outer(ph, pa)
        # Dixon-Coles tweak to low scores (0-0,1-0,0-1,1-1)
        mat[0, 0] *= 1 - lam_home * lam_away * rho
        mat[0, 1] *= 1 + lam_home * rho
        mat[1, 0] *= 1 + lam_away * rho
        mat[1, 1] *= 1 - rho
        return mat / mat.sum()

    @staticmethod
    def _matrix_to_probs(mat: np.ndarray) -> dict[str, float]:
        home = float(np.tril(mat, -1).sum())   # i > j
        draw = float(np.trace(mat))
        away = float(np.triu(mat, 1).sum())    # i < j
        return {"H": home, "D": draw, "A": away}

    def _matrix_to_outcome(self, mat: np.ndarray) -> str:
        p = self._matrix_to_probs(mat)
        return max(p, key=p.get)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        lam_h = self.home_model.predict(X[self.cols])
        lam_a = self.away_model.predict(X[self.cols])
        out = [self._matrix_to_probs(self.scoreline_matrix(h, a)) for h, a in zip(lam_h, lam_a)]
        res = pd.DataFrame(out)
        res["exp_home_goals"], res["exp_away_goals"] = lam_h, lam_a
        return res
