"""
Feature engineering.

The single most important rule for a sports model: NO LEAKAGE.
Every feature for match t is computed using ONLY information available before
kick-off of match t. We walk the fixtures in chronological order and snapshot
each team's state (Elo, rolling form) *before* applying the match outcome.

Feature groups produced
------------------------
- Strength      : pre-match Elo of each side + Elo difference (the heavy lifter)
- Form          : rolling goals for/against, points, win-rate over last N games
- Attack/Defense: rolling goal means (proxy for xG when xG isn't available)
- Context       : neutral venue, rest days, tournament importance weight
- History       : head-to-head win rate between the two teams

Targets
-------
- Classification: `result` in {H, D, A}  -> metrics: accuracy, log-loss, Brier
- Regression    : `home_score`, `away_score`, and `goal_diff` -> metric: R², RMSE
                  (R² only makes sense for the goal-count regression, not the
                   3-way classification — see README "Metrics" note.)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import SETTINGS

# Rough importance multipliers (FIFA-style): scales the Elo K-factor and is also
# exposed as a feature so the model can weight competitive vs friendly form.
TOURNAMENT_WEIGHT = {
    "FIFA World Cup": 1.00,
    "FIFA World Cup qualification": 0.85,
    "UEFA Euro": 0.85,
    "UEFA Euro qualification": 0.70,
    "Copa América": 0.85,
    "African Cup of Nations": 0.80,
    "AFC Asian Cup": 0.80,
    "UEFA Nations League": 0.70,
    "Confederations Cup": 0.75,
    "Friendly": 0.40,
}
DEFAULT_WEIGHT = 0.60


@dataclass
class EloRatingSystem:
    """
    Classic Elo adapted for national teams (the World Football Elo recipe).

        E_home = 1 / (1 + 10 ** (-(R_home + HFA - R_away) / 400))
        R'     = R + K * G * (S - E)

    where S in {1, 0.5, 0} is the actual result, G is a goal-difference
    multiplier, K is scaled by tournament importance, and HFA is the home-field
    advantage (0 at neutral venues, e.g. World Cup group games).
    """

    k_base: float = SETTINGS.elo_k
    home_adv: float = SETTINGS.elo_home_adv
    start: float = SETTINGS.elo_start

    def __post_init__(self) -> None:
        # plain dict (not defaultdict) so the fitted state pickles cleanly
        self._ratings: dict[str, float] = {}

    def get(self, team: str) -> float:
        return self._ratings.get(team, self.start)

    @staticmethod
    def _goal_multiplier(goal_diff: int) -> float:
        gd = abs(goal_diff)
        if gd <= 1:
            return 1.0
        if gd == 2:
            return 1.5
        return (11 + gd) / 8.0  # 3 -> 1.75, 4 -> 1.875, ...

    def expected(self, home: str, away: str, neutral: bool) -> float:
        hfa = 0.0 if neutral else self.home_adv
        return 1.0 / (1.0 + 10 ** (-(self.get(home) + hfa - self.get(away)) / 400.0))

    def update(self, home: str, away: str, hs: int, as_: int, neutral: bool, weight: float) -> None:
        exp_home = self.expected(home, away, neutral)
        s_home = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        k = self.k_base * max(weight, 0.3)
        g = self._goal_multiplier(hs - as_)
        delta = k * g * (s_home - exp_home)
        self._ratings[home] = self.get(home) + delta
        self._ratings[away] = self.get(away) - delta


class RollingForm:
    """Maintains per-team rolling windows of recent matches (no leakage)."""

    def __init__(self, window: int = SETTINGS.form_window) -> None:
        self.window = window
        # plain dicts so the fitted state pickles cleanly
        self._gf: dict[str, deque] = {}
        self._ga: dict[str, deque] = {}
        self._pts: dict[str, deque] = {}
        self._last_date: dict[str, pd.Timestamp] = {}

    def _dq(self, store: dict, team: str) -> deque:
        if team not in store:
            store[team] = deque(maxlen=self.window)
        return store[team]

    def snapshot(self, team: str, match_date: pd.Timestamp) -> dict[str, float]:
        gf = self._gf.get(team, ())
        ga = self._ga.get(team, ())
        pts = self._pts.get(team, ())
        n = len(gf)
        rest = (match_date - self._last_date[team]).days if team in self._last_date else 365
        return {
            "form_gf": float(np.mean(gf)) if n else 1.0,
            "form_ga": float(np.mean(ga)) if n else 1.0,
            "form_points": float(np.mean(pts)) if n else 1.0,
            "form_winrate": float(np.mean([p == 3 for p in pts])) if n else 0.33,
            "matches_played": float(n),
            "rest_days": float(min(rest, 365)),
        }

    def update(self, team: str, gf: int, ga: int, match_date: pd.Timestamp) -> None:
        self._dq(self._gf, team).append(gf)
        self._dq(self._ga, team).append(ga)
        self._dq(self._pts, team).append(3 if gf > ga else (1 if gf == ga else 0))
        self._last_date[team] = match_date


class HeadToHead:
    """Symmetric head-to-head record between every pair of teams."""

    def __init__(self) -> None:
        # [first_team_wins, draws, second_team_wins]; plain dict for pickling
        self._record: dict[tuple[str, str], list[int]] = {}

    @staticmethod
    def _key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    def _rec(self, key: tuple[str, str]) -> list[int]:
        if key not in self._record:
            self._record[key] = [0, 0, 0]
        return self._record[key]

    def snapshot(self, home: str, away: str) -> dict[str, float]:
        w, d, l = self._record.get(self._key(home, away), (0, 0, 0))
        total = w + d + l
        if total == 0:
            return {"h2h_home_winrate": 0.33, "h2h_matches": 0.0}
        # Orient wins toward the alphabetical-first team, then flip if needed.
        first = min(home, away)
        home_wins = w if home == first else l
        return {"h2h_home_winrate": home_wins / total, "h2h_matches": float(total)}

    def update(self, home: str, away: str, result: str) -> None:
        key = self._key(home, away)
        rec = self._rec(key)
        first = min(home, away)
        if result == "D":
            rec[1] += 1
        elif (result == "H" and home == first) or (result == "A" and away == first):
            rec[0] += 1
        else:
            rec[2] += 1


class FeatureEngineer:
    """Turns the raw match table into a leakage-free, model-ready feature frame."""

    FEATURE_COLS = [
        "elo_home", "elo_away", "elo_diff", "elo_winprob_home",
        "form_gf_home", "form_ga_home", "form_points_home", "form_winrate_home",
        "form_gf_away", "form_ga_away", "form_points_away", "form_winrate_away",
        "rest_diff", "matches_home", "matches_away",
        "h2h_home_winrate", "h2h_matches",
        "neutral", "importance",
    ]

    def __init__(self) -> None:
        self.elo = EloRatingSystem()
        self.form = RollingForm()
        self.h2h = HeadToHead()

    def transform(self, matches: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for m in matches.itertuples(index=False):
            home, away = m.home_team, m.away_team
            neutral = bool(m.neutral)
            weight = TOURNAMENT_WEIGHT.get(m.tournament, DEFAULT_WEIGHT)

            elo_h, elo_a = self.elo.get(home), self.elo.get(away)
            win_p = self.elo.expected(home, away, neutral)
            fh = self.form.snapshot(home, m.date)
            fa = self.form.snapshot(away, m.date)
            h2h = self.h2h.snapshot(home, away)

            rows.append(
                {
                    "date": m.date,
                    "home_team": home,
                    "away_team": away,
                    "elo_home": elo_h,
                    "elo_away": elo_a,
                    "elo_diff": elo_h - elo_a,
                    "elo_winprob_home": win_p,
                    "form_gf_home": fh["form_gf"], "form_ga_home": fh["form_ga"],
                    "form_points_home": fh["form_points"], "form_winrate_home": fh["form_winrate"],
                    "form_gf_away": fa["form_gf"], "form_ga_away": fa["form_ga"],
                    "form_points_away": fa["form_points"], "form_winrate_away": fa["form_winrate"],
                    "rest_diff": fh["rest_days"] - fa["rest_days"],
                    "matches_home": fh["matches_played"], "matches_away": fa["matches_played"],
                    "h2h_home_winrate": h2h["h2h_home_winrate"], "h2h_matches": h2h["h2h_matches"],
                    "neutral": float(neutral), "importance": weight,
                    # targets
                    "home_score": int(m.home_score), "away_score": int(m.away_score),
                    "goal_diff": int(m.home_score) - int(m.away_score), "result": m.result,
                }
            )

            # --- AFTER snapshotting, update state with the actual outcome -----
            self.elo.update(home, away, int(m.home_score), int(m.away_score), neutral, weight)
            self.form.update(home, int(m.home_score), int(m.away_score), m.date)
            self.form.update(away, int(m.away_score), int(m.home_score), m.date)
            self.h2h.update(home, away, m.result)

        feat = pd.DataFrame(rows)
        # Warm-up filter: drop rows where both teams have almost no history.
        feat = feat[(feat.matches_home >= 3) & (feat.matches_away >= 3)].reset_index(drop=True)
        return feat

    def current_elo_table(self) -> pd.DataFrame:
        return (
            pd.Series(dict(self.elo._ratings), name="elo")
            .sort_values(ascending=False)
            .rename_axis("team")
            .reset_index()
        )
