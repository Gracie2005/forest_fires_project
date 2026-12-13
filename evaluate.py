"Model evaluation and diagnostic helpers."
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedKFold, RepeatedStratifiedKFold, cross_validate, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan

SEED = 42


def cv_scores(formula, data):
    "Mean R2 and RMSE over 10 repeats of 5-fold cross-validation."
    r2, rmse = [], []
    for tr, te in RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(data):
        model = smf.ols(formula, data=data.iloc[tr]).fit()
        y, pred = data.iloc[te].log_area, model.predict(data.iloc[te])
        r2.append(r2_score(y, pred))
        rmse.append(mean_squared_error(y, pred) ** 0.5)
    return np.mean(r2), np.mean(rmse)


def residual_diagnostics(model):
    "Residual plots plus normality and constant-variance tests."
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].scatter(model.fittedvalues, model.resid, s=12)
    ax[0].axhline(0, color="red")
    ax[0].set(title="Residuals vs fitted", xlabel="fitted", ylabel="residual")
    sm.qqplot(model.resid, line="45", fit=True, ax=ax[1])
    ax[1].set_title("Q-Q plot")
    sns.histplot(model.resid, kde=True, ax=ax[2]).set_title("Residual distribution")
    plt.tight_layout()
    plt.show()
    print("Shapiro-Wilk p (normality):", f"{stats.shapiro(model.resid).pvalue:.2g}")
    print("Breusch-Pagan p (constant variance):",
          round(het_breuschpagan(model.resid, model.model.exog)[1], 3))


def evaluate_classifier(df, features, threshold_ha):
    "Logistic regression for area > threshold_ha, compared with a majority-class guess."
    y = (df.area > threshold_ha).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(df[features], y, test_size=0.2, random_state=SEED, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000)).fit(Xtr, ytr)
    cv = cross_validate(model, df[features], y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED), scoring=["accuracy", "f1", "roc_auc"])
    rows = []
    for name, est in [("Always majority", DummyClassifier().fit(Xtr, ytr)), ("Logistic", model)]:
        pred, prob = est.predict(Xte), est.predict_proba(Xte)[:, 1]
        rows.append([name, accuracy_score(yte, pred), precision_score(yte, pred, zero_division=0), recall_score(yte, pred), f1_score(yte, pred), roc_auc_score(yte, prob)])
    table = pd.DataFrame(rows, columns=["model", "accuracy", "precision", "recall", "F1", "ROC AUC"])
    print(f"\nTarget area > {threshold_ha} ha | positive share {y.mean():.2f}")
    print(table.set_index("model").round(3))
    print("10x5-fold CV:", {k: round(float(cv["test_" + k].mean()), 3) for k in ["accuracy", "f1", "roc_auc"]})
    return model, Xte, yte
