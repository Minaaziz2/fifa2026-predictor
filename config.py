"""
Central configuration. ALL secrets are read from environment variables only.
Never hard-code an API key here.

Set them in your shell before running, e.g.:

    export API_FOOTBALL_KEY="xxxxxxxxxxxxxxxxxxxx"      # https://dashboard.api-football.com
    export FOOTBALL_DATA_KEY="xxxxxxxxxxxxxxxxxxxx"     # https://www.football-data.org
    # (Optional) Kaggle, only if you pull data via the Kaggle API:
    export KAGGLE_USERNAME="..."
    export KAGGLE_KEY="..."

Or drop them in a local .env file and `pip install python-dotenv` (auto-loaded below).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Optional .env support — silently ignored if python-dotenv is not installed.
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Settings:
    # ---- Secrets (env only) -------------------------------------------------
    api_football_key: str | None = field(default_factory=lambda: os.getenv("API_FOOTBALL_KEY"))
    football_data_key: str | None = field(default_factory=lambda: os.getenv("FOOTBALL_DATA_KEY"))

    # ---- Endpoints ----------------------------------------------------------
    api_football_base: str = "https://v3.football.api-sports.io"
    football_data_base: str = "https://api.football-data.org/v4"

    # Direct, key-free, CC0 historical results (England-Scotland 1872 -> today).
    results_csv_url: str = (
        "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
    )
    shootouts_csv_url: str = (
        "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"
    )

    # ---- World Cup 2026 identifiers in API-Football -------------------------
    wc_league_id: int = 1          # FIFA World Cup
    wc_season: int = 2026

    # ---- Modelling knobs ----------------------------------------------------
    elo_k: float = 40.0            # K-factor base (scaled by match importance)
    elo_home_adv: float = 65.0     # Elo points added to the home side (0 at neutral venues)
    elo_start: float = 1500.0
    form_window: int = 10          # rolling-form look-back in matches
    min_match_date: str = "2002-01-01"   # ignore very old eras for modelling
    random_state: int = 42
    test_fraction: float = 0.2     # most-recent share held out (temporal split)

    # ---- Paths --------------------------------------------------------------
    out_dir: Path = field(default_factory=lambda: Path("/content/drive/MyDrive/FIFA2026/artifacts"))

    def __post_init__(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)


SETTINGS = Settings()
