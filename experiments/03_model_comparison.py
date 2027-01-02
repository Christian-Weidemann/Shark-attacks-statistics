"""Experiment 3. Does shrinkage help, is ridge the right penalty, and is a linear model enough?

Nested cross-validation: 10 outer folds give the reported error, 5 inner folds pick the penalty.
Attacks in the same country and month always share a fold, so victims of one incident are never
split. Otherwise a flexible model could recognise them.
"""

import _setup  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from src.analysis_data import load_analysis_data
from src.design import SharkDesign
from src.inference import run_parallel, wilson_interval
from src.logistic import deviance, effective_df, fit_ridge, linear_predictor
from src.models import LAMBDAS, PenalisedLogistic, make_folds
from src.plotting import BLUE, GREY, ORANGE, PURPLE, TEAL, WIDTH, save, save_table

SEED, OUTER = 42, 10
L1_GRID = np.logspace(2.5, 0, 14)


class Boosting:
    """Gradient-boosted trees, with the size chosen by the same inner folds."""

    def __init__(self, design):
        self.design = design

    def fit(self, X, y, ids=None):
        fold, best = make_folds(y, 5, 0, ids), (np.inf, None)
        for leaves in (4, 8, 16):
            loss = np.zeros(400)                      # one number per tree count, from a single fit
            for k in range(5):
                d, gb = self._one(X[fold != k], y[fold != k], leaves, 400)
                Z = d.transform(X[fold == k])
                loss += [deviance(y[fold == k], e.ravel()) for e in gb.staged_decision_function(Z)]
            best = min(best, (loss.min(), (leaves, int(loss.argmin()) + 1)))
        d, gb = self._one(X, y, *best[1])
        self.logit = lambda new: gb.decision_function(d.transform(new))
        return self

    def _one(self, X, y, leaves, iters):
        d = SharkDesign(**self.design).fit(X)
        gb = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=leaves, max_iter=iters,
                                            min_samples_leaf=20, early_stopping=False, random_state=0)
        return d, gb.fit(d.transform(X), y)


class Constant:
    def fit(self, X, y, ids=None):
        self.eta = logit(y.mean())
        return self

    def logit(self, X):
        return np.full(len(X), self.eta)


MODELS = {
    "No predictors": Constant,
    "Year only": lambda: PenalisedLogistic(SharkDesign(only_year=True, reference=True), lam=0),
    "Main: no penalty": lambda: PenalisedLogistic(SharkDesign(reference=True), lam=0),
    "Main: ridge": lambda: PenalisedLogistic(SharkDesign()),
    "Main: elastic net": lambda: PenalisedLogistic(SharkDesign(), alpha=0.5, lambdas=L1_GRID),
    "Main: lasso": lambda: PenalisedLogistic(SharkDesign(), alpha=1.0, lambdas=L1_GRID),
    "Main: ridge + interactions": lambda: PenalisedLogistic(SharkDesign(interactions=True), lambdas=np.logspace(2.5, 0, 8)),
    "Main: boosted trees": lambda: Boosting({}),
    "Full: no penalty": lambda: PenalisedLogistic(SharkDesign(shark=True, reference=True), lam=0),
    "Full: ridge": lambda: PenalisedLogistic(SharkDesign(shark=True)),
    "Full: elastic net": lambda: PenalisedLogistic(SharkDesign(shark=True), alpha=0.5, lambdas=L1_GRID),
    "Full: lasso": lambda: PenalisedLogistic(SharkDesign(shark=True), alpha=1.0, lambdas=L1_GRID),
    "Full: boosted trees": lambda: Boosting({"shark": True}),
}


def outer_fold(df, y, fold, k, name):
    train = fold != k
    return name, k, MODELS[name]().fit(df[train].reset_index(drop=True), y[train], ids=df["event_group"].to_numpy()[train]).logit(df[~train])


def main():
    df = load_analysis_data()
    y = df["y"].to_numpy(float)
    fold = make_folds(y, OUTER, SEED, df["event_group"].to_numpy())
    eta = {name: np.empty(len(y)) for name in MODELS}
    # the slow models first, so that the workers finish together
    names = sorted(MODELS, key=lambda n: not n.endswith(("trees", "lasso", "net", "interactions")))
    for name, k, out in run_parallel(outer_fold, [(df, y, fold, k, n) for n in names for k in range(OUTER)]):
        eta[name][fold == k] = out

    # ---------- Table: out-of-fold error, and paired difference to ridge in the same folds ----------
    per_fold = pd.DataFrame({n: [deviance(y[fold == k], e[fold == k]) / (fold == k).sum() for k in range(OUTER)]
                             for n, e in eta.items()})
    rows = []
    for n, e in eta.items():
        p = 1 / (1 + np.exp(-e))
        diff = per_fold[n] - per_fold[n.split(":")[0] + ": ridge" if ":" in n else "Main: ridge"]
        rows.append({"model": n, "deviance_per_attack": deviance(y, e) / len(y), "auc": roc_auc_score(y, e) if n != "No predictors" else 0.5,
                     "brier": np.mean((p - y) ** 2), "minus_ridge": diff.mean(),
                     "minus_ridge_se": diff.std(ddof=1) / np.sqrt(OUTER)})
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    save_table(table, "03_model_comparison")

    year_only = table.set_index("model").loc["Year only", "deviance_per_attack"]
    for version, height, title in [("", 3.8, "The type of penalty hardly matters; interactions and shark data do"),
                                   ("_main", 2.5, "The type of penalty hardly matters; interactions do")]:
        fig, ax = plt.subplots(figsize=(WIDTH, height))
        shown = table[table["model"].str.startswith("Main" if version else ("Main", "Full"))].iloc[::-1].reset_index(drop=True)
        for i, r in shown.iterrows():
            main_model = r["model"].startswith("Main")
            ax.errorbar(r["deviance_per_attack"], i, xerr=per_fold[r["model"]].std(ddof=1) / np.sqrt(OUTER),
                        fmt="o" if main_model else "s", color=BLUE if main_model else TEAL, ms=5, lw=1.1)
        ax.set_yticks(range(len(shown)), [m.removeprefix("Main: ").capitalize() for m in shown["model"]] if version else shown["model"])
        ax.grid(axis="x")
        ax.margins(y=0.08)
        ax.set(xlabel=f"Out-of-fold deviance per attack ± 1 SE over folds (lower = better)\n"
                      f"For scale: no predictors {table.loc[0, 'deviance_per_attack']:.3f}, year only {year_only:.3f}")
        ax.set_title(title)
        save(fig, "03_model_comparison" + version)

    # ---------- Ridge penalty: CV curve, AIC and coefficient path ----------
    chosen, curves = {}, {}
    for shark, title in [(False, "Main model"), (True, "Full model (with shark variables)")]:
        m = PenalisedLogistic(SharkDesign(shark=shark), folds=10, seed=SEED).fit(df, y, ids=df["event_group"].to_numpy())
        Z, beta, aic, path, dfs = m.design_.transform(df), None, [], [], []
        pf = m.penalty_factor(m.design_.columns_)
        for lam in LAMBDAS:
            beta, _ = fit_ridge(Z, y, lam, penalty_factor=pf, start=beta)
            dfs.append(effective_df(Z, beta, lam, pf))
            aic.append((deviance(y, linear_predictor(Z, beta)) + 2 * dfs[-1]) / len(y))
            path.append(beta[1:][pf > 0])
        mean, err = m.cv_curve_.mean(0), m.cv_curve_.std(0, ddof=1) / np.sqrt(10)
        chosen[title] = (m.lam_, LAMBDAS[int(np.argmin(aic))], np.interp(-np.log(m.lam_), -np.log(LAMBDAS), dfs), len(pf))
        curves[title] = (mean, err, aic, path)
    for version in ("", "_main"):
        if version:                                   # one model: error and coefficients side by side
            fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9))
            axes = axes.reshape(2, 1)
            axes[0, 0].set_xlabel("Ridge penalty λ (stronger to the right)")
        else:
            fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.8), sharex=True)
        for col, title in enumerate(["Main model"] if version else curves):
            (mean, err, aic, path), lam = curves[title], chosen[title][0]
            ax = axes[0, col]
            ax.fill_between(LAMBDAS, mean - err, mean + err, color=BLUE, alpha=0.15, lw=0)
            ax.plot(LAMBDAS, mean, color=BLUE, label="10-fold CV (± 1 SE)")
            ax.plot(LAMBDAS, aic, color=ORANGE, ls="--", label="AIC with effective df")
            ax.set_title("Prediction error" if version else title)
            axes[1, col].plot(LAMBDAS, path, color=GREY, lw=0.7, alpha=0.7)
            axes[1, col].set_xlabel("Ridge penalty λ (stronger to the right)")
            for a in axes[:, col]:
                a.axvline(lam, color=PURPLE, lw=1.2, ls=":", label="Chosen by CV" if a is ax else None)
                a.set_xscale("log")
                a.grid(axis="y")
        if version:
            axes[1, 0].set_title("Coefficients shrink towards 0")
        axes[0, 0].set_ylabel("Deviance per attack")
        axes[1, 0].set_ylabel("Coefficient (log-odds)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
        save(fig, "03_ridge_penalty" + version)
    pen = pd.DataFrame([(k, *v) for k, v in chosen.items()], columns=["model", "lambda_cv", "lambda_aic", "effective_df_at_cv", "columns"])
    print(pen.round(3).to_string(index=False))
    save_table(pen, "03_chosen_penalty")

    # ---------- Discrimination and calibration of ridge, out of fold ----------
    for version in ("", "_main"):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
        for n, c, ls in [("Main: ridge", BLUE, "-"), ("Full: ridge", TEAL, "--"), ("Year only", GREY, ":")]:
            if version and n == "Full: ridge":
                continue
            fpr, tpr, _ = roc_curve(y, eta[n])
            axes[0].plot(fpr, tpr, color=c, ls=ls, label=f"{n.replace(':', '')} (AUC {roc_auc_score(y, eta[n]):.2f})")
        axes[0].plot([0, 1], [0, 1], color="#c9c9c9", lw=0.8)
        axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Ranking of attacks by risk")
        axes[0].legend(loc="lower right")
        axes[1].plot([0, 100], [0, 100], color="#c9c9c9", lw=0.8)
        for n, c, mk in [("Main: ridge", BLUE, "o"), ("Full: ridge", TEAL, "s")][:1 if version else 2]:
            p = 1 / (1 + np.exp(-eta[n]))
            bins = np.searchsorted(np.quantile(p, np.linspace(0, 1, 11)[1:-1]), p, side="right")
            g = pd.DataFrame({"p": p, "y": y}).groupby(bins).agg(p=("p", "mean"), k=("y", "sum"), n=("y", "size"))
            lo, hi = wilson_interval(g["k"], g["n"])
            r = g["k"] / g["n"]
            axes[1].errorbar(100 * g["p"], 100 * r, yerr=100 * np.array([r - lo, hi - r]), fmt=mk, ms=4, lw=1, color=c, label=n.replace(":", ""))
        axes[1].set(xlabel="Predicted risk (%), tenths of the data", ylabel="Observed fatal (%), 95% interval",
                    title="Predicted risks are roughly right", xlim=(-2, 85), ylim=(-2, 85))
        axes[1].legend(loc="upper left")
        save(fig, "03_roc_calibration" + version)

    # ---------- Secondary: turning risks into yes/no labels ----------
    rows = []
    for n in ["Main: ridge", "Full: ridge"]:
        p = 1 / (1 + np.exp(-eta[n]))
        labels = {"cut-off 0.5": np.full(len(y), 0.5), "F1 cut-off from the other folds": np.empty(len(y))}
        for k in range(OUTER):
            prec, rec, thr = precision_recall_curve(y[fold != k], p[fold != k])
            f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
            labels["F1 cut-off from the other folds"][fold == k] = thr[np.argmax(f1[:-1])]
        for rule, cut in labels.items():
            hit = p >= cut
            tp = (hit & (y == 1)).sum()
            rows.append({"model": n, "rule": rule, "mean_cutoff": cut.mean(), "accuracy": np.mean(hit == y),
                         "precision": tp / hit.sum(), "recall": tp / y.sum(), "f1": 2 * tp / (hit.sum() + y.sum())})
    cuts = pd.DataFrame(rows)
    print(cuts.round(3).to_string(index=False))
    save_table(cuts, "03_classification_cutoffs")


if __name__ == "__main__":
    main()
