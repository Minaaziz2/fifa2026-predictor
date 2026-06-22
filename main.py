"""
Entry point.

    python main.py                       # full train + evaluate + charts
    python main.py --tune --no-deep      # add Optuna tuning, skip the DL head
    python main.py --match Brazil France # one-off prediction after training
    python main.py --worldcup            # predict all live WC-2026 fixtures (needs API key)

API keys are read from environment variables only (see config.py / README).
"""
from __future__ import annotations

import argparse

from pipeline import WorldCupPredictor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FIFA World Cup 2026 match predictor")
    p.add_argument("--tune", action="store_true", help="run Optuna hyper-parameter search")
    p.add_argument("--no-deep", action="store_true", help="skip the TensorFlow DL head")
    p.add_argument("--match", nargs=2, metavar=("HOME", "AWAY"), help="predict a single tie")
    p.add_argument("--worldcup", action="store_true", help="predict all live WC-2026 fixtures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    wc = WorldCupPredictor().run(do_tuning=args.tune, do_deep=not args.no_deep)
    saved = wc.save()
    print(f"\nModel saved to {saved} — run `python predict.py` to enter teams interactively.")

    if args.match:
        home, away = args.match
        print("\nPrediction:")
        print(wc.predict_match(home, away, neutral=True))

    if args.worldcup:
        print("\nWorld Cup 2026 fixture predictions:")
        print(wc.predict_world_cup().to_string(index=False))


if __name__ == "__main__":
    main()
