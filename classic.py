"""Chapitre 1 : baseline classique HOG + SVM lineaire (sans deep learning).

Usage : python classic.py  ->  results/classic_val.json
"""
import json

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.svm import LinearSVC

from config import GTSRB, IMG_SIZE, RESULTS, SPLITS

RESULTS.mkdir(parents=True, exist_ok=True)


def features(csv):
    df = pd.read_csv(csv)
    feats = []
    for rel in df["Path"]:
        img = Image.open(GTSRB / rel).convert("L").resize((IMG_SIZE, IMG_SIZE))
        feats.append(hog(np.asarray(img), orientations=9,
                         pixels_per_cell=(8, 8), cells_per_block=(2, 2)))
    return np.stack(feats).astype(np.float32), df["ClassId"].to_numpy()


if __name__ == "__main__":
    Xtr, ytr = features(SPLITS / "gtsrb_train.csv")
    Xva, yva = features(SPLITS / "gtsrb_val.csv")
    print("features :", Xtr.shape, Xva.shape)

    clf = LinearSVC(max_iter=2000)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xva)

    rep = classification_report(yva, pred, output_dict=True, zero_division=0)
    out = {
        "modele": "HOG (9 orientations, 8x8, 2x2) + LinearSVC",
        "accuracy": round(float(accuracy_score(yva, pred)), 4),
        "f1_macro": round(float(f1_score(yva, pred, average="macro")), 4),
        "f1_par_classe": {str(c): round(rep[str(c)]["f1-score"], 3) for c in range(43)},
    }
    (RESULTS / "classic_val.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "f1_par_classe"}, indent=2))
    print("ecrit :", RESULTS / "classic_val.json")