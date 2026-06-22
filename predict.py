"""
Interactive predictor — enter two teams, get the result.

    python predict.py                      # interactive loop (type two teams)
    python predict.py Brazil Argentina     # one-off prediction
    python predict.py "Saudi Arabia" Japan --home   # treat team1 as host (not neutral)

It loads the model saved by `python main.py`. If none exists yet, it trains one
first (downloads data + fits models), saves it, then drops into the prompt — so
every run after the first is instant.
"""
from __future__ import annotations

import argparse
import sys

from config import SETTINGS
from pipeline import WorldCupPredictor


def _load_or_train() -> WorldCupPredictor:
    model_path = SETTINGS.out_dir / "model.joblib"
    if model_path.exists():
        print(f"Loading saved model from {model_path} ...")
        return WorldCupPredictor.load(model_path)
    print("No saved model found — training one now (first run only) ...")
    wc = WorldCupPredictor().run(do_deep=False)   # skip DL for a fast first build
    wc.save(model_path)
    return wc


def _show(wc: WorldCupPredictor, home: str, away: str, neutral: bool) -> None:
    try:
        r = wc.predict_match(home, away, neutral=neutral)
    except ValueError as exc:
        print(f"  ⚠ {exc}")
        return
    venue = "neutral venue" if neutral else f"{r['home']} at home"
    print(f"\n  {r['home']}  vs  {r['away']}   ({venue})")
    print(f"    {r['home']} win : {r['p_home_win'] * 100:5.1f}%")
    print(f"    Draw       : {r['p_draw'] * 100:5.1f}%")
    print(f"    {r['away']} win : {r['p_away_win'] * 100:5.1f}%")
    print(f"    Expected score : {r['expected_score']}")
    print(f"    ➜ Prediction   : {r['pick']}\n")


def _interactive(wc: WorldCupPredictor) -> None:
    print("\nType two teams (or 'list' to see names, 'quit' to exit).")
    print("Add ' @home' after the second team to make team 1 the host.\n")
    while True:
        try:
            team1 = input("Team 1 > ").strip()
            if team1.lower() in {"quit", "exit", "q"}:
                break
            if team1.lower() == "list":
                teams = wc.known_teams()
                print(f"  {len(teams)} teams. Sample: {', '.join(teams[:40])} ...\n")
                continue
            team2 = input("Team 2 > ").strip()
            neutral = True
            if team2.lower().endswith("@home"):
                neutral = False
                team2 = team2[:-5].strip()
            if not team1 or not team2:
                continue
            _show(wc, team1, team2, neutral)
        except (KeyboardInterrupt, EOFError):
            break
    print("Bye!")


def main() -> None:
    p = argparse.ArgumentParser(description="Predict a single match result")
    p.add_argument("teams", nargs="*", help="optional: TEAM1 TEAM2 for a one-off prediction")
    p.add_argument("--home", action="store_true", help="treat team1 as host (not a neutral venue)")
    args = p.parse_args()

    wc = _load_or_train()

    if len(args.teams) >= 2:
        _show(wc, args.teams[0], args.teams[1], neutral=not args.home)
        sys.exit(0)
    _interactive(wc)


if __name__ == "__main__":
    main()
