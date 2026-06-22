"""
Backtesting + self-improvement layer.

Two jobs:

1. SCORE THE MODEL ON ALREADY-PLAYED MATCHES
   - `holdout_report()` predicts the most recent ~20% of international matches
     (which the model never trained on) and compares prediction vs reality:
     a per-match table + accuracy / log-loss / Brier / confusion counts.
   - `world_cup_report(api_key)` does the same against the REAL FIFA-2026 games
     that have already been played (needs an API-Football key).

2. ENHANCE THE MODEL USING THOSE RESULTS
   - `enhance()` learns the best blend weight between the classifier and the
     Poisson model. The weight is tuned on the EARLIER half of the played
     matches and verified on the LATER half (so we don't grade our own homework),
     then written back onto the predictor and saved. Future predictions use it.

Nothing here re-trains the heavy models — it reuses the already-fitted ones, so
it is fast and safe to run any time new results come in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

from config import SETTINGS
from data_collector import APIFootballClient, ResultsDataSource
from feature_engineer import FeatureEngineer

CLASSES = ["A", "D", "H"]          # fixed column order for probabilities
_ONEHOT = {"A": [1, 0, 0], "D": [0, 1, 0], "H": [0, 0, 1]}


def _brier(actual: list[str], proba: np.ndarray) -> float:
    """Multiclass Brier score (lower = better)."""
    y = np.array([_ONEHOT[a] for a in actual], dtype=float)
    return float(np.mean(np.sum((proba - y) ** 2, axis=1)))


class Backtester:
    def __init__(self, predictor, settings=SETTINGS) -> None:
        self.wc = predictor
        self.s = settings
        self.holdout_table: pd.DataFrame | None = None
        self.holdout_metrics: dict[str, float] = {}
        self.weight_curve: pd.DataFrame | None = None
        self.enhancement: dict[str, float] = {}
        self._cache: pd.DataFrame | None = None

    # ---- rebuild the leakage-free hold-out (model never saw these) -------- #
    def _holdout(self) -> pd.DataFrame:
        if self._cache is not None:                     # rebuilt once per session
            return self._cache
        matches = ResultsDataSource().load()
        feat = FeatureEngineer().transform(matches).sort_values("date").reset_index(drop=True)
        cut = int(len(feat) * (1 - self.s.test_fraction))
        self._cache = feat.iloc[cut:].reset_index(drop=True)
        return self._cache

    def _component_probas(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Classifier and Poisson probabilities, both as columns [A, D, H]."""
        cols = FeatureEngineer.FEATURE_COLS
        clf_p = self.wc.clf._proba(self.wc.clf.best.estimator, frame[cols].values)
        pois = self.wc.poisson.predict_proba(frame)[["A", "D", "H"]].values
        return clf_p, pois

    @staticmethod
    def _blend(clf_p: np.ndarray, pois_p: np.ndarray, w: float) -> np.ndarray:
        p = w * clf_p + (1 - w) * pois_p
        return p / p.sum(axis=1, keepdims=True)

    # ---- 1a. score on recent played internationals ----------------------- #
    def holdout_report(self, weight: float | None = None) -> pd.DataFrame:
        test = self._holdout()
        clf_p, pois_p = self._component_probas(test)
        w = self.wc.ensemble_weight if weight is None else weight
        ens = self._blend(clf_p, pois_p, w)

        actual = test["result"].tolist()
        pred = [CLASSES[i] for i in ens.argmax(1)]
        self.holdout_metrics = {
            "n_matches": len(test),
            "accuracy": round(accuracy_score(actual, pred), 4),
            "log_loss": round(log_loss(actual, ens, labels=CLASSES), 4),
            "brier": round(_brier(actual, ens), 4),
            "weight": round(w, 3),
        }
        self.holdout_table = pd.DataFrame({
            "date": test["date"].dt.date,
            "home": test["home_team"], "away": test["away_team"],
            "p_home": ens[:, 2].round(3), "p_draw": ens[:, 1].round(3), "p_away": ens[:, 0].round(3),
            "predicted": pred, "actual": actual,
            "correct": [p == a for p, a in zip(pred, actual)],
        })
        return self.holdout_table

    def confusion(self, weight: float | None = None) -> pd.DataFrame:
        if self.holdout_table is None:
            self.holdout_report(weight)
        cm = confusion_matrix(self.holdout_table["actual"], self.holdout_table["predicted"], labels=CLASSES)
        return pd.DataFrame(cm, index=[f"actual_{c}" for c in CLASSES],
                            columns=[f"pred_{c}" for c in CLASSES])

    # ---- 2. learn a better ensemble weight from played matches ----------- #
    def enhance(self, save_path: str | None = None) -> dict[str, float]:
        test = self._holdout()
        mid = len(test) // 2
        val, hold = test.iloc[:mid], test.iloc[mid:]          # tune on val, verify on hold

        cv_clf, cv_pois = self._component_probas(val)
        ho_clf, ho_pois = self._component_probas(hold)
        y_val, y_hold = val["result"].tolist(), hold["result"].tolist()

        grid = np.round(np.linspace(0.0, 1.0, 21), 2)
        curve = [(w, log_loss(y_val, self._blend(cv_clf, cv_pois, w), labels=CLASSES)) for w in grid]
        self.weight_curve = pd.DataFrame(curve, columns=["weight", "val_log_loss"])
        best_w = float(self.weight_curve.sort_values("val_log_loss").iloc[0]["weight"])

        def _ll(probs, y):
            return float(log_loss(y, probs, labels=CLASSES))

        old = _ll(self._blend(ho_clf, ho_pois, 0.5), y_hold)        # current default
        new = _ll(self._blend(ho_clf, ho_pois, best_w), y_hold)     # learned weight
        self.enhancement = {
            "old_weight": 0.5, "new_weight": best_w,
            "verify_logloss_old": round(old, 4), "verify_logloss_new": round(new, 4),
            "improvement_%": round((old - new) / old * 100, 2),
        }
        # only adopt the new weight if it actually helps on the verify half
        if new <= old:
            self.wc.ensemble_weight = best_w
            if save_path:
                self.wc.save(save_path)
                self.enhancement["saved_to"] = save_path
        else:
            self.enhancement["note"] = "kept 0.5 — learned weight did not beat the default"
        return self.enhancement

    # ---- 1b. score against the REAL played FIFA-2026 matches ------------- #
    def world_cup_report(self, api_key: str | None = None) -> pd.DataFrame:
        client = APIFootballClient(api_key)
        if not client.available:
            raise RuntimeError("Set API_FOOTBALL_KEY to compare against played WC-2026 games.")
        fx = client.world_cup_fixtures()
        played = fx[fx["status"].isin(["FT", "AET", "PEN"])].dropna(subset=["home_score", "away_score"])
        rows = []
        for r in played.itertuples(index=False):
            try:
                pr = self.wc.predict_match(r.home_team, r.away_team, neutral=True)
            except ValueError:
                continue
            actual = "H" if r.home_score > r.away_score else ("A" if r.home_score < r.away_score else "D")
            pred = "H" if pr["pick"] == pr["home"] else ("A" if pr["pick"] == pr["away"] else "D")
            rows.append({
                "date": pd.to_datetime(r.date).date(),
                "home": r.home_team, "away": r.away_team,
                "score": f"{int(r.home_score)}-{int(r.away_score)}",
                "predicted": pr["pick"], "actual": actual, "correct": pred == actual,
            })
        table = pd.DataFrame(rows)
        if not table.empty:
            print(f"WC-2026 played: {table['correct'].sum()}/{len(table)} correct "
                  f"({table['correct'].mean()*100:.1f}%)")
        else:
            print("No finished WC-2026 matches with known teams yet.")
        return table
