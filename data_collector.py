"""
Data collection layer.

Sources (all chosen so you never extract data by hand):

1. martj42 / international_results  (PRIMARY, CC0, no key, DIRECT download)
   https://github.com/martj42/international_results
   ~49k men's full internationals, 1872->today. results.csv + shootouts.csv.

2. API-Football v3  (fixtures, predictions, odds, injuries; free tier 100 req/day)
   https://v3.football.api-sports.io  | docs: https://api-sports.io/documentation/football/v3
   World Cup 2026 lives at league=1, season=2026.

3. football-data.org v4  (alternative free results feed)
   https://www.football-data.org/documentation/api

4. soccerdata  (optional scraper wrapper for Club Elo / FBref xG, etc.)
   https://soccerdata.readthedocs.io  | pip install soccerdata

Design: one thin client per source, each returning a tidy pandas DataFrame.
"""
from __future__ import annotations

import io
import time
from typing import Any

import pandas as pd
import requests

from config import SETTINGS


class ResultsDataSource:
    """Historical international results — the model's training backbone."""

    def __init__(self, results_url: str | None = None, shootouts_url: str | None = None) -> None:
        self.results_url = results_url or SETTINGS.results_csv_url
        self.shootouts_url = shootouts_url or SETTINGS.shootouts_csv_url

    def load(self) -> pd.DataFrame:
        """Return a clean, date-sorted match table."""
        df = pd.read_csv(self.results_url, parse_dates=["date"])
        df = df.dropna(subset=["home_score", "away_score"]).copy()
        df["home_score"] = df["home_score"].astype(int)
        df["away_score"] = df["away_score"].astype(int)
        df["neutral"] = df["neutral"].astype(bool)
        # Result label from the home perspective: H / D / A
        df["result"] = "D"
        df.loc[df.home_score > df.away_score, "result"] = "H"
        df.loc[df.home_score < df.away_score, "result"] = "A"
        df = df.sort_values("date").reset_index(drop=True)
        df = df[df["date"] >= pd.Timestamp(SETTINGS.min_match_date)].reset_index(drop=True)
        return df


class APIFootballClient:
    """
    Minimal API-Football v3 wrapper. Key is read from the environment only.

    Auth header is `x-apisports-key` when calling api-sports.io directly.
    """

    def __init__(self, api_key: str | None = None, base: str | None = None) -> None:
        self.api_key = api_key or SETTINGS.api_football_key
        self.base = base or SETTINGS.api_football_base

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError("API_FOOTBALL_KEY is not set in the environment.")
        resp = requests.get(
            f"{self.base}/{endpoint}",
            headers={"x-apisports-key": self.api_key},
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    def world_cup_fixtures(self) -> pd.DataFrame:
        """All 104 WC-2026 fixtures (filled in as the tournament progresses)."""
        payload = self._get("fixtures", {"league": SETTINGS.wc_league_id, "season": SETTINGS.wc_season})
        rows = []
        for item in payload.get("response", []):
            fx, teams, goals = item["fixture"], item["teams"], item["goals"]
            rows.append(
                {
                    "fixture_id": fx["id"],
                    "date": pd.to_datetime(fx["date"]),
                    "round": item["league"]["round"],
                    "venue_neutral": True,  # WC group games are at neutral venues
                    "home_team": teams["home"]["name"],
                    "away_team": teams["away"]["name"],
                    "home_score": goals["home"],
                    "away_score": goals["away"],
                    "status": fx["status"]["short"],
                }
            )
        return pd.DataFrame(rows)

    def model_predictions(self, fixture_id: int) -> dict[str, Any]:
        """API-Football's own bookmaker-style prediction for a fixture (useful as a feature/benchmark)."""
        return self._get("predictions", {"fixture": fixture_id})

    def odds(self, fixture_id: int) -> dict[str, Any]:
        return self._get("odds", {"fixture": fixture_id})

    def injuries(self) -> pd.DataFrame:
        payload = self._get("injuries", {"league": SETTINGS.wc_league_id, "season": SETTINGS.wc_season})
        return pd.json_normalize(payload.get("response", []))


class ClubEloSource:
    """
    Optional Elo feed via the `soccerdata` package (Club Elo). National-team Elo
    is computed internally from results (see feature_engineer.EloRatingSystem),
    so this is only a convenience hook for club-level extensions.
    """

    def team_elo(self, team: str) -> pd.DataFrame | None:
        try:
            import soccerdata as sd
        except ImportError:
            return None
        try:
            return sd.ClubElo().read_team_history(team)
        except Exception:
            return None


def load_training_frame() -> pd.DataFrame:
    """Convenience: one call to get the cleaned historical match table."""
    return ResultsDataSource().load()


if __name__ == "__main__":
    frame = load_training_frame()
    print(f"Loaded {len(frame):,} matches  ({frame.date.min().date()} -> {frame.date.max().date()})")
    print(frame.tail(3).to_string())
