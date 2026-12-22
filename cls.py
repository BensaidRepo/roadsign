"""EF2 + chapitres 2 et 3 : CNN maison (from scratch) vs ResNet-18 pre-entraine.

Usage : python cls.py   (~20 min sur Colab T4)
Ecrit : weights/cls_<run>.pt, results/cls_<run>_val.json,
        results/cls_<run>_history.csv, results/cls_<run>_confusion.png
Validation uniquement (selection du modele sur val) : le test n'est jamais touche.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader, TensorDataset

from config import (BATCH, EPOCHS, GTSRB, IMG_SIZE, RESULTS, RUNS, SEED,
                    SPLITS, WEIGHTS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SmallCNN(nn.Module):
    """CNN maison : 4 blocs Conv+BN+ReLU+MaxPool, GAP, FC 43."""
    def __init__(self, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 43))

    def forward(self, x):
        return self.classifier(self.features(x))


def pretrained_model():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    m.fc = nn.Linear(m.fc.in_features, 43)
    return m


def load_gtsrb(csv):
    df = pd.read_csv(csv)
    X = torch.zeros(len(df), 3, IMG_SIZE, IMG_SIZE)
    y = torch.tensor(df["ClassId"].to_numpy(), dtype=torch.long)
    for i, rel in enumerate(df["Path"]):
        img = Image.open(GTSRB / rel).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        X[i] = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (X - mean) / std, y


def loader(X, y, bs, shuffle):
    return DataLoader(TensorDataset(X, y), batch_size=bs, shuffle=shuffle, num_workers=2)


def train_and_eval(name, kind, opt_name, lr, dropout, wd, Xtr, ytr, Xva, yva):
    torch.manual_seed(SEED)
    model = (SmallCNN(dropout) if kind == "scratch" else pretrained_model()).to(DEVICE)
    if opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    tr_loader = loader(Xtr, ytr, BATCH, True)
    va_loader = loader(Xva, yva, 256, False)

    rows, best_acc, best_state = [], 0.0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
            n += len(xb)
        tr_loss = tot / n

        model.eval()
        vtot, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                vtot += lossf(out, yb).item() * len(xb)
                correct += (out.argmax(1) == yb).sum().item()
        va_loss, va_acc = vtot / len(yva), correct / len(yva)
        rows.append([epoch, round(tr_loss, 4), round(va_loss, 4), round(va_acc, 4)])
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"[{name}] epoch {epoch:02d}/{EPOCHS} train_loss={tr_loss:.4f} "
              f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

    # sauvegardes
    pd.DataFrame(rows, columns=["epoch", "train_loss", "val_loss", "val_acc"]).to_csv(
        RESULTS / f"cls_{name}_history.csv", index=False)
    torch.save(best_state, WEIGHTS / f"cls_{name}.pt")

    # metriques finales sur la validation avec les meilleurs poids
    model.load_state_dict(best_state)
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in va_loader:
            y_pred += model(xb.to(DEVICE)).argmax(1).cpu().tolist()
            y_true += yb.tolist()
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(43)), zero_division=0)
    out = {
        "run": name,
        "modele": kind,
        "optimiseur": opt_name,
        "lr": lr,
        "dropout": dropout,
        "weight_decay": wd,
        "best_val_acc": round(float(best_acc), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {str(c): {"precision": round(float(p[c]), 3),
                               "recall": round(float(r[c]), 3),
                               "f1": round(float(f[c]), 3)} for c in range(43)},
    }
    (RESULTS / f"cls_{name}_val.json").write_text(json.dumps(out, indent=2))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(43)))
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(cm)
    ax.set_xlabel("prediction")
    ax.set_ylabel("vraie classe")
    ax.set_title(name)
    fig.savefig(RESULTS / f"cls_{name}_confusion.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    torch.manual_seed(SEED)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    x = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
    print("sortie SmallCNN :", tuple(SmallCNN()(x).shape),
          "| params :", sum(p.numel() for p in SmallCNN().parameters()))

    Xtr, ytr = load_gtsrb(SPLITS / "gtsrb_train.csv")
    Xva, yva = load_gtsrb(SPLITS / "gtsrb_val.csv")
    print("donnees :", tuple(Xtr.shape), tuple(Xva.shape), "| device :", DEVICE)

    for name, kind, opt_name, lr, dropout, wd in RUNS:
        out = train_and_eval(name, kind, opt_name, lr, dropout, wd, Xtr, ytr, Xva, yva)
        print(f"== {name} : accuracy={out['accuracy']} f1_macro={out['f1_macro']}")