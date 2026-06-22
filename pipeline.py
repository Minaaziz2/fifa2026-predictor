"""
Orchestrator: ties data -> features -> models -> evaluation -> prediction
into one reproducible run.

    from pipeline import WorldCupPredictor
    wc = WorldCupPredictor().run()              # train + evaluate + charts
    wc.predict_match("Brazil", "Argentina")     # single tie
    wc.predict_world_cup()                       # all live WC-2026 fixtures (needs API key)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import SETTINGS
from data_collector import APIFootballClient, ResultsDataSource
from evaluate import Visualizer
from feature_engineer import FeatureEngineer
from models import (
    RESULT_CLASSES,
    DeepOutcomeModel,
    MatchOutcomeClassifier,
    PoissonGoalsModel,
    tune_gradient_model,
)


@dataclass
class WorldCupPredictor:
    settings: Any = SETTINGS
    fe: FeatureEngineer = field(default_factory=FeatureEngineer)
    clf: MatchOutcomeClassifier = field(default_factory=MatchOutcomeClassifier)
    poisson: PoissonGoalsModel = field(default_factory=PoissonGoalsModel)
    viz: Visualizer = field(default_factory=Visualizer)

    # blend between classifier and Poisson outcome distributions (0.5 = equal).
    # learned from already-played matches by the Backtester (see backtest.py).
    ensemble_weight: float = 0.5

    _feat: pd.DataFrame | None = field(default=None, repr=False)
    summary: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    def run(self, do_tuning: bool = False, do_deep: bool = True) -> "WorldCupPredictor":
        print("1/5  Downloading historical results ...")
        matches = ResultsDataSource().load()
        print(f"     {len(matches):,} matches loaded.")

        print("2/5  Engineering leakage-free features (Elo, form, H2H) ...")
        self._feat = self.fe.transform(matches)
        print(f"     {len(self._feat):,} modelling rows, {len(self.fe.FEATURE_COLS)} features.")

        print("3/5  Training & comparing classifiers ...")
        self.clf.fit(self._feat)
        board = self.clf.leaderboard()
        print(board.to_string(index=False))

        print("4/5  Training Poisson goals model (R² head) ...")
        self.poisson.fit(self._feat)
        print(f"     {self.poisson.metrics}")

        deep_metrics = None
        if do_deep:
            print("     Training deep-learning head ...")
            deep_metrics = DeepOutcomeModel().fit(self._feat)
            if deep_metrics:
                print(f"     DL: {deep_metrics}")

        tuning = None
        if do_tuning:
            print("     Optuna tuning XGBoost ...")
            tuning = tune_gradient_model(self._feat)
            print(f"     {tuning}")

        print("5/5  Rendering charts ...")
        self._render_charts(board)

        self.summary = {
            "n_matches": int(len(matches)),
            "n_rows": int(len(self._feat)),
            "best_model": self.clf.best.name if self.clf.best else None,
            "best_accuracy": round(self.clf.best.accuracy, 4) if self.clf.best else None,
            "best_logloss": round(self.clf.best.logloss, 4) if self.clf.best else None,
            "poisson": {k: round(v, 4) for k, v in self.poisson.metrics.items()},
            "deep_learning": deep_metrics,
            "tuning": tuning,
            "leaderboard": board.round(4).to_dict("records"),
        }
        (self.settings.out_dir / "summary.json").write_text(json.dumps(self.summary, indent=2))
        print(f"\nBest model: {self.summary['best_model']}  "
              f"acc={self.summary['best_accuracy']}  logloss={self.summary['best_logloss']}")
        return self

    # ------------------------------------------------------------------ #
    def _render_charts(self, board: pd.DataFrame) -> None:
        feat = self._feat.sort_values("date").reset_index(drop=True)
        cut = int(len(feat) * (1 - self.settings.test_fraction))
        test = feat.iloc[cut:]
        X_te = test[self.fe.FEATURE_COLS].values
        y_te = test["result"].values

        self.viz.leaderboard(board)
        self.viz.correlation(feat)
        self.viz.elo_top20(self.fe.current_elo_table())
        if self.clf.best is not None:
            self.viz.confusion(y_te, self.clf.best.proba)
            self.viz.calibration(y_te, self.clf.best.proba)
            self.viz.feature_importance(self.clf.best.estimator, X_te, y_te)

    # ------------------------------------------------------------------ #
    def _features_for_tie(self, home: str, away: str, neutral: bool = True,
                          importance: float = 1.0) -> pd.DataFrame:
        """Build a one-row feature vector from current Elo/form state."""
        elo_h, elo_a = self.fe.elo.get(home), self.fe.elo.get(away)
        win_p = self.fe.elo.expected(home, away, neutral)
        today = pd.Timestamp.today()
        fh = self.fe.form.snapshot(home, today)
        fa = self.fe.form.snapshot(away, today)
        h2h = self.fe.h2h.snapshot(home, away)
        row = {
            "elo_home": elo_h, "elo_away": elo_a, "elo_diff": elo_h - elo_a,
            "elo_winprob_home": win_p,
            "form_gf_home": fh["form_gf"], "form_ga_home": fh["form_ga"],
            "form_points_home": fh["form_points"], "form_winrate_home": fh["form_winrate"],
            "form_gf_away": fa["form_gf"], "form_ga_away": fa["form_ga"],
            "form_points_away": fa["form_points"], "form_winrate_away": fa["form_winrate"],
            "rest_diff": 0.0, "matches_home": fh["matches_played"], "matches_away": fa["matches_played"],
            "h2h_home_winrate": h2h["h2h_home_winrate"], "h2h_matches": h2h["h2h_matches"],
            "neutral": float(neutral), "importance": importance,
        }
        return pd.DataFrame([row])[self.fe.FEATURE_COLS]

    # ---- team-name handling ------------------------------------------ #
    def known_teams(self) -> list[str]:
        """Every team the model has an Elo/form history for."""
        return sorted(self.fe.elo._ratings.keys())

    def resolve_team(self, name: str) -> str:
        """Map a user's typed name to a known team (case-insensitive + fuzzy)."""
        teams = self.known_teams()
        lookup = {t.lower(): t for t in teams}
        key = name.strip().lower()
        if key in lookup:
            return lookup[key]
        close = get_close_matches(key, lookup.keys(), n=1, cutoff=0.6)
        if close:
            return lookup[close[0]]
        raise ValueError(
            f"Unknown team '{name}'. Closest matches: "
            f"{', '.join(get_close_matches(name, teams, n=5, cutoff=0.3)) or 'none'}"
        )

    def predict_match(self, home: str, away: str, neutral: bool = True) -> dict[str, Any]:
        """Ensemble the best classifier with the Poisson model for one tie."""
        home, away = self.resolve_team(home), self.resolve_team(away)
        X = self._features_for_tie(home, away, neutral)
        clf_p = self.clf._proba(self.clf.best.estimator, X.values)[0]
        clf_probs = dict(zip(RESULT_CLASSES, clf_p))
        pois = self.poisson.predict_proba(X).iloc[0].to_dict()
        # weighted ensemble (weight learned from played matches; 0.5 = equal)
        w = self.ensemble_weight
        ens = {k: w * clf_probs[k] + (1 - w) * pois[k] for k in RESULT_CLASSES}
        return {
            "home": home, "away": away, "neutral": neutral,
            "p_home_win": round(ens["H"], 3),
            "p_draw": round(ens["D"], 3),
            "p_away_win": round(ens["A"], 3),
            "expected_score": f"{pois['exp_home_goals']:.2f} - {pois['exp_away_goals']:.2f}",
            "pick": {"H": home, "D": "Draw", "A": away}[max(ens, key=ens.get)],
        }

    def predict_world_cup(self) -> pd.DataFrame:
        """Predict every scheduled WC-2026 fixture (requires API_FOOTBALL_KEY)."""
        client = APIFootballClient()
        if not client.available:
            raise RuntimeError("Set API_FOOTBALL_KEY to pull live WC-2026 fixtures.")
        fixtures = client.world_cup_fixtures()
        preds = [self.predict_match(r.home_team, r.away_team, neutral=True)
                 for r in fixtures.itertuples(index=False)
                 if r.home_team and r.away_team]
        return pd.DataFrame(preds)

    # ---- persistence: train once, predict forever -------------------- #
    def save(self, path: str | Path | None = None) -> Path:
        """Persist the fitted state needed for prediction (no retraining later)."""
        path = Path(path or self.settings.out_dir / "model.joblib")
        joblib.dump(
            {"fe": self.fe, "clf": self.clf, "poisson": self.poisson,
             "summary": self.summary, "ensemble_weight": self.ensemble_weight},
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path | None = None) -> "WorldCupPredictor":
        """Rebuild a ready-to-predict instance from a saved model file."""
        path = Path(path or SETTINGS.out_dir / "model.joblib")
        if not path.exists():
            raise FileNotFoundError(f"No saved model at {path}. Run training first (python main.py).")
        blob = joblib.load(path)
        obj = cls(fe=blob["fe"], clf=blob["clf"], poisson=blob["poisson"])
        obj.summary = blob.get("summary", {})
        obj.ensemble_weight = blob.get("ensemble_weight", 0.5)
        return obj
