import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split

SEED = 23
os.makedirs("results", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

torch.manual_seed(SEED)
torch.set_num_threads(4)

# --------------------------
# Чтение данных и подготовка выборок
# --------------------------
train = np.load("data/train.npz")
test = np.load("data/test_features.npz")
raw, raw_test, y = (train['images'], test['images'], train['prediction'].ravel())
x, test_x = [v.transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1 for v in (raw, raw_test)]
ids, classes = test["image_id"], 9
train_rows, rest = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
val_rows, test_rows = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=SEED)
labels = list(range(classes))

# --------------------------
# Слои сети и настройки обучения
# --------------------------
model = nn.Sequential(
    nn.Conv2d(3, 32, 5, padding=2),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.AdaptiveAvgPool2d((4, 4)),
    nn.Flatten(),
    nn.Dropout(0.2),
    nn.Linear(64 * 16, classes),
)
counts = np.bincount(y[train_rows], minlength=classes)
weights = torch.tensor(np.sqrt(counts.max() / counts), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
tx, ty = (torch.from_numpy(x), torch.tensor(y, dtype=torch.long))
loader = DataLoader(TensorDataset(tx[train_rows], ty[train_rows]), batch_size=96, shuffle=True)

# --------------------------
# Обучение и выбор лучшей эпохи
# --------------------------
history = []
best_f1 = -1
evaluation = [
    (tx[train_rows].split(192), ty[train_rows]),
    (tx[val_rows].split(192), ty[val_rows]),
]
for epoch in range(1, 26):
    model.train()
    for batch, target in loader:
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model(batch), target).backward()
        optimizer.step()
    model.eval()
    split_scores = []
    with torch.inference_mode():
        for batches, true_labels in evaluation:
            logits = torch.cat([model(batch) for batch in batches])
            loss = loss_fn(logits, true_labels).item()
            score = f1_score(true_labels.numpy(), logits.argmax(1).numpy(), average="macro")
            split_scores.append((loss, score))
    (train_loss, train_f1), (val_loss, val_f1) = split_scores
    history.append((epoch, train_loss, val_loss, train_f1, val_f1))
    if val_f1 > best_f1:
        best_f1, best_epoch, best_state = (val_f1, epoch, deepcopy(model.state_dict()))
    if epoch - best_epoch >= 6:
        break

# --------------------------
# Оценка лучшей модели и графики
# --------------------------
model.load_state_dict(best_state)
history = pd.DataFrame(history, columns=['epoch', 'train_loss', 'val_loss', 'train_f1', 'val_f1'])
history.to_csv("results/history.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for ax, metric in zip(axes, ['loss', 'f1']):
    for split in ['train', 'val']:
        ax.plot(history.epoch, history[f'{split}_{metric}'], label=split)
    ax.set(xlabel='Epoch', ylabel=metric)
    ax.legend()
fig.tight_layout()
fig.savefig("results/learning_curves.png", dpi=135)
plt.close(fig)
model.eval()
with torch.inference_mode():
    pred = torch.cat([model(batch) for batch in tx[test_rows].split(192)]).argmax(1).numpy()
    test_pred = torch.cat([
        model(batch) for batch in torch.from_numpy(test_x).split(192)
    ]).argmax(1).numpy()

fig, axes = plt.subplots(1, classes, figsize=(2 * classes, 2.5), squeeze=False)
for label, ax in enumerate(axes[0]):
    sample = raw[train_rows[y[train_rows] == label][0]]
    ax.imshow(sample)
    ax.axis('off')
    ax.set_title(str(label))
fig.tight_layout()
fig.savefig("results/examples.png", dpi=135)
plt.close(fig)

expected = y[test_rows]
table = classification_report(expected, pred, labels=labels, output_dict=True, zero_division=0)
pd.DataFrame(table).T.to_csv("results/class_metrics.csv")
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(expected, pred, labels=labels, ax=ax, colorbar=False)
fig.tight_layout()
fig.savefig("results/confusion.png", dpi=135)
plt.close(fig)
metrics = {"accuracy": accuracy_score(expected, pred), "macro_f1": f1_score(expected, pred, average="macro"),
        "confusion_matrix": confusion_matrix(expected, pred, labels=labels).tolist()}
if np.any(pred != y[test_rows]):
    wrong = np.flatnonzero(pred != y[test_rows])[:8]
    fig, axes = plt.subplots(1, len(wrong), figsize=(1.8 * len(wrong), 2.3), squeeze=False)
    for ax, j in zip(axes[0], wrong):
        ax.imshow(raw[test_rows[j]])
        ax.set_title(f'{y[test_rows[j]]} → {pred[j]}')
        ax.axis('off')
    fig.tight_layout()
    fig.savefig("results/errors.png", dpi=135)
    plt.close(fig)

# --------------------------
# Прогноз для файла без меток
# --------------------------
submission = pd.DataFrame({"image_id": ids, "prediction": test_pred})
metrics.update(best_epoch=best_epoch, validation_macro_f1=best_f1, split_sizes=[len(train_rows), len(val_rows), len(test_rows)], train_class_counts=counts.tolist())

submission.to_csv("outputs/task3_1_predictions.csv", index=False)
summary = json.dumps(metrics, indent=2)
with open("results/metrics.json", "w", encoding="utf-8") as file:
    file.write(summary)
print(summary)

