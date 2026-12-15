import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

SEED = 23
os.makedirs("results", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# --------------------------
# Исходная таблица
# --------------------------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test_features.csv")
features = test.columns.drop(["patient_id", "prediction", "Статус_глюкозы", "Доклинический_риск"], errors="ignore")
assert not set(features) & {"prediction", "Статус_глюкозы", "Доклинический_риск"}
x, y = train[features], train.prediction

# --------------------------
# Модель и оценка на проверочной выборке
# --------------------------
learning, checking = train_test_split(train, test_size=0.25, stratify=y, random_state=SEED)
expected = checking["prediction"]
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced", random_state=SEED
    ),
)
model.fit(learning[features], learning["prediction"])
pred = model.predict(checking[features])
scores = model.predict_proba(checking[features])[:, 1]
labels = [0, 1]
table = classification_report(expected, pred, labels=labels, output_dict=True, zero_division=0)
pd.DataFrame(table).T.to_csv("results/class_metrics.csv")
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(expected, pred, labels=labels, ax=ax, colorbar=False)
fig.tight_layout()
fig.savefig("results/confusion.png", dpi=135)
plt.close(fig)
matrix = confusion_matrix(expected, pred, labels=labels)
metrics = {"accuracy": accuracy_score(expected, pred), "macro_f1": f1_score(expected, pred, average="macro"),
        "confusion_matrix": matrix.tolist()}
tn, fp, fn, tp = matrix.ravel()
metrics.update(recall=recall_score(expected, pred), specificity=tn/(tn+fp),
               precision=precision_score(expected, pred), f1=f1_score(expected, pred),
               roc_auc=roc_auc_score(expected, scores), class_counts=y.value_counts().to_dict())
fig, ax = plt.subplots()
RocCurveDisplay.from_predictions(expected, scores, ax=ax)
fig.tight_layout()
fig.savefig("results/roc.png", dpi=135)
plt.close(fig)
importance = permutation_importance(model, checking[features], expected, scoring="roc_auc",
                                    n_repeats=10, random_state=SEED)
pd.Series(importance.importances_mean, index=features).sort_values(ascending=False).to_csv(
    "results/permutation_importance.csv")

# --------------------------
# Графики по исходным данным
# --------------------------
x.isna().sum().rename("missing").to_csv("results/missing.csv")
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(x.corr(), vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(features)), features, rotation=90)
ax.set_yticks(range(len(features)), features)
fig.colorbar(im)
fig.tight_layout()
fig.savefig("results/correlation.png", dpi=135)
plt.close(fig)
glucose = "Глюкоза_натощак_ммоль_л"
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, column in zip(axes, [glucose, "Возраст", "САД_мм_рт_ст"]):
    for label in [0, 1]:
        ax.hist(x.loc[y == label, column], bins=18, density=True, alpha=.5, label=str(label))
    ax.set_title(column)
    ax.legend()
fig.tight_layout()
fig.savefig("results/distributions.png", dpi=135)
plt.close(fig)

# --------------------------
# Прогноз после обучения на всей таблице
# --------------------------
full_model = clone(model).fit(x, y)
submission = pd.DataFrame({"patient_id": test.patient_id,
                           "prediction": full_model.predict(test[features])})

submission.to_csv("outputs/task1_predictions.csv", index=False)

# --------------------------
# Оценка по соседям для пограничной глюкозы
# --------------------------
transform = full_model[:-1]
mask = test[glucose].between(5.4, 6.5)
neighbors = NearestNeighbors(n_neighbors=15).fit(transform.transform(x))
distances, indices = neighbors.kneighbors(transform.transform(test.loc[mask, features]))
weights = 1 / np.maximum(distances, 1e-8)**2
exact = distances == 0
weights[exact.any(axis=1)] = exact[exact.any(axis=1)]
risk = (weights * y.to_numpy()[indices]).sum(axis=1) / weights.sum(axis=1)
fuzzy = pd.DataFrame({"patient_id": test.loc[mask, "patient_id"], "membership_0": 1-risk,
                      "membership_1": risk, "risk_score": risk,
                      "uncertain": np.abs(risk-.5) <= .15})
fuzzy.to_csv("results/fuzzy_risk.csv", index=False)
fig, ax = plt.subplots()
ax.hist(risk, bins=np.linspace(0, 1, 16))
ax.axvspan(.35, .65, alpha=.2, color="orange")
ax.set(xlabel="Fuzzy risk score", ylabel="Patients")
fig.tight_layout()
fig.savefig("results/fuzzy_risk.png", dpi=135)
plt.close(fig)
metrics.update(fuzzy_n=len(fuzzy), uncertain_n=int(fuzzy.uncertain.sum()))

summary = json.dumps(metrics, indent=2)
with open("results/metrics.json", "w", encoding="utf-8") as file:
    file.write(summary)
print(summary)

