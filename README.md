# FIFA World Cup 2026 — Match Result Predictor

A clean, object-oriented Python pipeline that predicts international football
match outcomes (and scorelines) using classical ML, deep learning, and a
Poisson goals model — with automatic data collection, leakage-free feature
engineering, temporal validation, hyper-parameter tuning, and analysis charts.

```
config.py           env-var API keys + all tunable settings
data_collector.py   data sources (martj42 CSV, API-Football, football-data, soccerdata)
feature_engineer.py Elo system, rolling form, head-to-head, leakage-free matrix
models.py           ML zoo + Keras DL head + Poisson/Dixon-Coles + Optuna tuning
evaluate.py         metrics + 6 matplotlib charts
pipeline.py         orchestrator (train -> evaluate -> predict)
main.py             CLI entry point
```

## Quick start

```bash
pip install -r requirements.txt

# secrets are read from the environment ONLY (never hard-coded)
export API_FOOTBALL_KEY="your_key"     # https://dashboard.api-football.com  (free 100 req/day)
export FOOTBALL_DATA_KEY="your_key"    # https://www.football-data.org       (optional)

python main.py                         # train, evaluate, write charts to artifacts/
python main.py --tune --match Brazil Argentina
python main.py --worldcup              # predict all live WC-2026 fixtures (needs API key)
```

The historical training data (martj42) needs **no key** and downloads directly,
so `python main.py` works out of the box. API keys are only needed to pull the
**live WC-2026 fixture list, odds, and injuries**.

---

## 1. What variables drive accuracy (and R²)?

Ranked roughly by predictive power for international football:

| Group | Features | Why it matters |
|---|---|---|
| **Strength** | Pre-match **Elo** of each team, Elo difference, Elo win-probability | Elo difference alone explains the majority of outcome variance — it is the single strongest signal. |
| **Form** | Rolling goals for/against, points, win-rate over last *N* matches | Captures momentum and current squad quality beyond the slow-moving Elo. |
| **Attack/Defense** | Rolling goal means (proxy for **xG/npxG** when available from FBref) | Separates "lucky" results from underlying performance. |
| **Context** | Neutral venue, **rest days**, travel, tournament **importance weight** | WC group games are neutral; rest/altitude/travel shift goal expectation. |
| **History** | **Head-to-head** win-rate & sample size | Some matchups are persistently lop-sided beyond ratings. |
| **Market (optional)** | Bookmaker **odds** / API-Football predictions | Odds embed information no public feature has; strong as a feature *and* a benchmark. |
| **Squad (optional)** | Transfermarkt market value, key-player **injuries/availability** | Missing a star striker measurably lowers goal expectation. |

**Important metric note** — your two goals need different metrics:

- **Match result is a 3-class classification** (Home / Draw / Away). The right
  metrics are **accuracy, log-loss, and Brier score**. *R² does not apply to
  classification.*
- **R² is only meaningful for the goals-regression head** (predicting how many
  goals each side scores). That is exactly what `PoissonGoalsModel` reports
  (`home_R2`, `away_R2`, RMSE), and it converts the two Poisson means into a
  full scoreline distribution → outcome probabilities.

Realistic ceilings (football has high irreducible randomness, especially draws):
~**52–56% outcome accuracy** and **log-loss ≈ 0.97–1.00**; goal-count **R²** is
typically **0.15–0.30** (low by nature — single-match goals are very noisy).
Anyone promising 90%+ is overfitting or leaking.

## 2. Data sources (direct connect / scraping — no manual extraction)

| Source | Access | Key? | Link |
|---|---|---|---|
| **martj42 / international_results** (PRIMARY, CC0, ~49k matches 1872→today) | Direct CSV download | No | https://github.com/martj42/international_results |
| Same dataset on Kaggle | Kaggle API | Kaggle token | https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017 |
| **API-Football v3** (WC-2026 fixtures `league=1&season=2026`, predictions, odds, injuries) | REST | Yes (free 100/day) | https://api-sports.io/documentation/football/v3 · https://www.api-football.com/news/post/fifa-world-cup-2026-guide-to-using-data-with-api-sports |
| **football-data.org v4** (alt results/competitions feed) | REST | Yes (free) | https://www.football-data.org/documentation/api |
| **soccerdata** (scraper wrapper: Club Elo, FBref **xG**, Understat, Sofascore) | Python lib | No | https://soccerdata.readthedocs.io · https://github.com/probberechts/soccerdata |
| **World Football Elo** (national-team Elo) | Scrape / CSV | No | https://www.eloratings.net |

This project computes national-team **Elo internally** from the martj42 results
(fully reproducible, no extra calls), and uses API-Football only for the live
2026 fixture list and optional market features.

## 3. The math

**Elo** (World Football Elo recipe):

```
E_home = 1 / (1 + 10^(-(R_home + HFA − R_away)/400))      # expected score
R'     = R + K · G · (S − E)                               # update
```
`S ∈ {1, 0.5, 0}` (actual result), `G` = goal-difference multiplier
(blowouts move ratings more), `K` scaled by tournament importance, `HFA` = home
advantage (0 at neutral WC venues).

**Classification** — multinomial logistic / gradient-boosted trees / MLP output
`softmax` over {A, D, H}; trained by minimising **cross-entropy (log-loss)**:
`L = −Σ y·log(p̂)`.

**Poisson goals** — model each side's goals as
`Goals ~ Poisson(λ)`, `log λ = β·x` (a `PoissonRegressor`). The joint scoreline
matrix `P(i,j)=Pois(i;λ_home)·Pois(j;λ_away)` is corrected for the known
low-score dependence with the **Dixon-Coles** τ adjustment (ρ on 0-0/1-0/0-1/1-1),
then collapsed to P(home win)=Σ_{i>j}, P(draw)=Σ_{i=j}, P(away)=Σ_{i<j}.

## 4. Algorithm structure

```
download results ─▶ FeatureEngineer (chronological walk, snapshot-then-update)
                      │  Elo · rolling form · rest · H2H · importance
                      ▼
        ┌─────────────┴──────────────┐
        ▼                            ▼
  MatchOutcomeClassifier       PoissonGoalsModel
  (LogReg, RF, GBM, XGB,       (2× PoissonRegressor → Dixon-Coles
   LightGBM, sklearn-MLP)        scoreline matrix → outcome + R²)
        │   + DeepOutcomeModel (Keras MLP)
        ▼
  TimeSeriesSplit CV  ·  Optuna tuning (XGBoost)
        ▼
  pick best by log-loss  ─▶  ensemble(classifier, Poisson)  ─▶  predictions + charts
```

**No-leakage guarantee:** features for match *t* are snapshotted *before* the
result of *t* is applied, and validation is a **temporal hold-out / expanding
`TimeSeriesSplit`** — never a random K-fold.

## 5. Tuning checklist (already wired in)

- Temporal CV (`TimeSeriesSplit`) instead of random folds.
- Model selection by **log-loss**, not accuracy (probability quality).
- `class_weight`/regularisation, early stopping (DL), L2 (`reg_lambda`).
- **Optuna** Bayesian search over XGBoost (`--tune`).
- Probability **calibration** curve to check over/under-confidence.
- Ensemble of the classifier and the Poisson outcome distribution.

## 6. Outputs (`artifacts/`)

`summary.json` + `model_leaderboard.png`, `confusion_matrix.png`,
`feature_importance.png`, `calibration.png`, `elo_top20.png`,
`correlation_heatmap.png`.

---
*Optional libraries (xgboost, lightgbm, optuna, tensorflow, soccerdata) degrade
gracefully — the pipeline runs with just the core stack and simply skips any
component whose library is absent.*
