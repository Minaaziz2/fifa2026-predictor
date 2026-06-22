"""
Evaluation + visual analysis. All figures are written to artifacts/.

Charts produced
---------------
1. model_leaderboard.png   — accuracy & log-loss per model
2. confusion_matrix.png    — best classifier on the temporal hold-out
3. feature_importance.png  — permutation / tree importance of the best model
4. calibration.png         — reliability curve for P(Home win)
5. elo_top20.png           — current Elo ranking of the top 20 nations
6. correlation_heatmap.png — feature correlation structure
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from config import SETTINGS
from feature_engineer import FeatureEngineer
from models import RESULT_CLASSES, MatchOutcomeClassifier


class Visualizer:
    def __init__(self, out_dir: Path = SETTINGS.out_dir) -> None:
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})

    # 1 -------------------------------------------------------------------
    def leaderboard(self, board: pd.DataFrame) -> Path:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        board = board.sort_values("accuracy")
        ax[0].barh(board.model, board.accuracy, color="#2a9d8f")
        ax[0].set_title("Accuracy (higher better)"); ax[0].set_xlim(0, 0.75)
        board2 = board.sort_values("log_loss", ascending=False)
        ax[1].barh(board2.model, board2.log_loss, color="#e76f51")
        ax[1].set_title("Log-loss (lower better)")
        fig.suptitle("Model leaderboard — temporal hold-out", fontweight="bold")
        return self._save(fig, "model_leaderboard.png")

    # 2 -------------------------------------------------------------------
    def confusion(self, y_true: np.ndarray, proba: np.ndarray) -> Path:
        from sklearn.metrics import confusion_matrix

        y_pred = [RESULT_CLASSES[i] for i in proba.argmax(1)]
        cm = confusion_matrix(y_true, y_pred, labels=RESULT_CLASSES)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3), RESULT_CLASSES); ax.set_yticks(range(3), RESULT_CLASSES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        fig.colorbar(im); ax.set_title("Confusion matrix — best model")
        return self._save(fig, "confusion_matrix.png")

    # 3 -------------------------------------------------------------------
    def feature_importance(self, model, X_test: np.ndarray, y_test: np.ndarray) -> Path:
        from sklearn.inspection import permutation_importance

        cols = FeatureEngineer.FEATURE_COLS
        try:
            imp = permutation_importance(model, X_test, y_test, n_repeats=8,
                                         random_state=SETTINGS.random_state, n_jobs=-1)
            vals = imp.importances_mean
        except Exception:
            vals = getattr(model, "feature_importances_", np.zeros(len(cols)))
        order = np.argsort(vals)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(np.array(cols)[order], vals[order], color="#264653")
        ax.set_title("Feature importance (permutation)")
        return self._save(fig, "feature_importance.png")

    # 4 -------------------------------------------------------------------
    def calibration(self, y_true: np.ndarray, proba: np.ndarray) -> Path:
        from sklearn.calibration import calibration_curve

        home_idx = RESULT_CLASSES.index("H")
        y_home = (np.array(y_true) == "H").astype(int)
        frac, mean = calibration_curve(y_home, proba[:, home_idx], n_bins=10, strategy="quantile")
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.plot([0, 1], [0, 1], "k--", label="perfect")
        ax.plot(mean, frac, "o-", color="#e9c46a", label="model")
        ax.set_xlabel("Predicted P(Home win)"); ax.set_ylabel("Observed frequency")
        ax.set_title("Calibration — Home win"); ax.legend()
        return self._save(fig, "calibration.png")

    # 5 -------------------------------------------------------------------
    def elo_top20(self, elo_table: pd.DataFrame) -> Path:
        top = elo_table.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top.team, top.elo, color="#457b9d")
        ax.set_title("Current Elo — top 20 nations"); ax.set_xlim(1500, top.elo.max() + 40)
        return self._save(fig, "elo_top20.png")

    # 6 -------------------------------------------------------------------
    def correlation(self, feat: pd.DataFrame) -> Path:
        cols = FeatureEngineer.FEATURE_COLS
        corr = feat[cols].corr()
        fig, ax = plt.subplots(figsize=(10, 9))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
        ax.set_yticks(range(len(cols)), cols, fontsize=7)
        fig.colorbar(im); ax.set_title("Feature correlation")
        return self._save(fig, "correlation_heatmap.png")

    def _save(self, fig, name: str) -> Path:
        path = self.out / name
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path
