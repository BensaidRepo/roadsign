"""Evaluation finale sur le TEST (une seule fois) + mesures ENF + JSON par image (EF4).

Usage : python final.py
Ecrit : results/test_final.json, results/test_confusion_cnn.png, results/json/<image>.json
"""
import json
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from cls import SmallCNN
from config import (CLASS_NAMES, CONF_THR, DET_IMG, GTSRB, IMG_SIZE, NMS_IOU,
                    RESULTS, SEED, SPLITS, SPEED_LIMITS, SUPER_NAMES, WEIGHTS)
from det import IMG_DIR, apply_post, load_frcnn, predict_frcnn, predict_yolo
from metrics import compute_map, iou, precision_recall

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_test_cls():
    df = pd.read_csv(SPLITS / "gtsrb_test.csv")
    X = torch.zeros(len(df), 3, IMG_SIZE, IMG_SIZE)
    lum = np.zeros(len(df))
    for i, rel in enumerate(df["Path"]):
        a = np.array(Image.open(GTSRB / rel).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        lum[i] = a.mean()
        X[i] = torch.from_numpy(a).permute(2, 0, 1).float() / 255.0
    y = torch.tensor(df["ClassId"].to_numpy(), dtype=torch.long)
    return (X - MEAN) / STD, y, df, lum


def eval_cls(cnn, X, y):
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            preds += cnn(X[i:i + 256].to(DEVICE)).argmax(1).cpu().tolist()
    t = y.tolist()
    p, r, f, _ = precision_recall_fscore_support(t, preds, labels=list(range(43)), zero_division=0)
    res = {"accuracy": round(float(accuracy_score(t, preds)), 4),
           "f1_macro": round(float(f1_score(t, preds, average="macro")), 4),
           "per_class": {str(c): {"precision": round(float(p[c]), 3),
                                  "recall": round(float(r[c]), 3),
                                  "f1": round(float(f[c]), 3)} for c in range(43)}}
    return res, np.array(preds)


def test_targets(images):
    df = pd.read_csv(SPLITS / "gtsdb_test.csv")
    out = []
    for img in images:
        g = df[df["image"] == img]
        out.append({"boxes": torch.tensor(g[["x1", "y1", "x2", "y2"]].to_numpy(),
                                          dtype=torch.float32).reshape(-1, 4),
                    "labels": torch.tensor(g["super"].to_numpy(), dtype=torch.int64)})
    return out


def gt_rows(preds, targets, lum):
    rows = []
    for i, (p, t) in enumerate(zip(preds, targets)):
        pb, pl = p["boxes"].numpy(), p["labels"].numpy()
        tb, tl = t["boxes"].numpy(), t["labels"].numpy()
        for j in range(len(tb)):
            hit = False
            if len(pb):
                cand = pl == tl[j]
                if cand.any() and iou(tb[j], pb[cand]).max() >= 0.5:
                    hit = True
            rows.append({"taille": max(float(tb[j, 2] - tb[j, 0]), float(tb[j, 3] - tb[j, 1])),
                         "luminance": float(lum[i]), "detecte": hit})
    return pd.DataFrame(rows)


def rr(sub):
    return {"n": int(len(sub)),
            "recall": round(float(sub["detecte"].mean()), 3) if len(sub) else None}


if __name__ == "__main__":
    torch.manual_seed(SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "json").mkdir(exist_ok=True)

    # ---------- 1) Classification : GTSRB test (12630 images) ----------
    cnn = SmallCNN(0.0)
    cnn.load_state_dict(torch.load(WEIGHTS / "cls_scratch_adam.pt", map_location="cpu"))
    cnn = cnn.to(DEVICE).eval()
    X, y, df_cls, lum_cls = load_test_cls()
    cls_res, pred = eval_cls(cnn, X, y)

    acc = (pred == y.numpy())
    m_small = ((df_cls["Width"] < 50) | (df_cls["Height"] < 50)).to_numpy()
    m_dark = lum_cls < 90

    def acc_sub(mask):
        return {"n": int(mask.sum()),
                "accuracy": round(float(acc[mask].mean()), 4) if mask.sum() else None}

    cls_rob = {"petite vignette (min W,H < 50 px)": acc_sub(m_small),
               "vignette >= 50 px": acc_sub(~m_small),
               "image sombre (luminance < 90)": acc_sub(m_dark),
               "image claire (luminance >= 90)": acc_sub(~m_dark)}

    cm = confusion_matrix(y.tolist(), pred.tolist(), labels=list(range(43)))
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(cm)
    ax.set_xlabel("prediction")
    ax.set_ylabel("vraie classe")
    ax.set_title("CNN - test")
    fig.savefig(RESULTS / "test_confusion_cnn.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    # ---------- 2) Detection : GTSDB test (300 images) ----------
    test_imgs = (SPLITS / "gtsdb_test_images.txt").read_text().split()
    targets = test_targets(test_imgs)
    lum_det = np.array([cv2.imread(str(IMG_DIR / im), cv2.IMREAD_GRAYSCALE).mean() for im in test_imgs])
    det_res, preds_op = {}, {}
    for name in ("yolo", "frcnn"):
        raw = predict_yolo(test_imgs) if name == "yolo" else predict_frcnn(test_imgs)
        preds = apply_post(raw, CONF_THR, NMS_IOU)
        preds_op[name] = preds
        mp = compute_map(preds, targets)
        pr, rc = precision_recall(preds, targets)
        det_res[name] = {"mAP50": round(mp["mAP50"], 3), "mAP50_95": round(mp["mAP50_95"], 3),
                         "precision": round(pr, 3), "recall": round(rc, 3),
                         "mAP50_par_classe": {SUPER_NAMES.get(int(k), str(k)): round(float(v), 3)
                                              for k, v in mp["per_class"].items() if v >= 0}}

    g = gt_rows(preds_op["yolo"], targets, lum_det)
    det_rob = {"petits (< 40 px)": rr(g[g.taille < 40]),
               "moyens (40-80 px)": rr(g[(g.taille >= 40) & (g.taille <= 80)]),
               "grands (> 80 px)": rr(g[g.taille > 80]),
               "images sombres (luminance < 90)": rr(g[g.luminance < 90]),
               "images claires": rr(g[g.luminance >= 90])}

    # ---------- 3) ENF2 vitesse + ENF3 taille (batch 1, warm-up 20) ----------
    with torch.no_grad():
        for i in range(20):
            cnn(X[i:i + 1].to(DEVICE))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(200):
            cnn(X[i:i + 1].to(DEVICE))
        torch.cuda.synchronize()
        ms_cnn = (time.perf_counter() - t0) / 200 * 1000

    from ultralytics import YOLO
    ymodel = YOLO(str(WEIGHTS / "yolo.pt"))
    imgs = [cv2.imread(str(IMG_DIR / im)) for im in test_imgs[:100]]
    for im in imgs[:20]:
        ymodel.predict(im, conf=CONF_THR, iou=1.0, imgsz=DET_IMG, verbose=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for im in imgs:
        ymodel.predict(im, conf=CONF_THR, iou=1.0, imgsz=DET_IMG, verbose=False)
    torch.cuda.synchronize()
    ms_yolo = (time.perf_counter() - t0) / len(imgs) * 1000

    fr = load_frcnn(WEIGHTS / "frcnn.pt").eval()
    rimgs = [torch.from_numpy(np.array(Image.open(IMG_DIR / im).convert("RGB").resize((DET_IMG, DET_IMG))))
             .permute(2, 0, 1).float() / 255.0 for im in test_imgs[:50]]
    with torch.no_grad():
        for x in rimgs[:10]:
            fr([x.to(DEVICE)])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for x in rimgs:
            fr([x.to(DEVICE)])
        torch.cuda.synchronize()
        ms_fr = (time.perf_counter() - t0) / len(rimgs) * 1000

    enf2 = {"cnn_ms": round(ms_cnn, 2), "yolo_ms": round(ms_yolo, 2), "frcnn_ms": round(ms_fr, 2)}
    enf3 = {
        "cnn_scratch_adam": {"params": int(sum(p.numel() for p in cnn.parameters())),
                             "poids_mo": round(os.path.getsize(WEIGHTS / "cls_scratch_adam.pt") / 1e6, 2)},
        "yolov8n": {"params": int(sum(p.numel() for p in ymodel.model.parameters())),
                    "poids_mo": round(os.path.getsize(WEIGHTS / "yolo.pt") / 1e6, 2)},
        "frcnn_resnet50_fpn_v2": {"params": int(sum(p.numel() for p in fr.parameters())),
                                  "poids_mo": round(os.path.getsize(WEIGHTS / "frcnn.pt") / 1e6, 2)},
    }

    # ---------- 4) EF4 : JSON par image (YOLO + CNN en cascade) ----------
    for k, im_name in enumerate(test_imgs):
        im = cv2.imread(str(IMG_DIR / im_name))
        p = preds_op["yolo"][k]
        boxes, scores, labels = p["boxes"].numpy(), p["scores"].numpy(), p["labels"].numpy()
        dets, crops = [], []
        for b in boxes:
            x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
            x2, y2 = min(im.shape[1], int(b[2])), min(im.shape[0], int(b[3]))
            x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
            crop = Image.fromarray(cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)).resize((IMG_SIZE, IMG_SIZE))
            crops.append(torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255.0)
        if crops:
            xx = (torch.stack(crops) - MEAN) / STD
            with torch.no_grad():
                probs = torch.softmax(cnn(xx.to(DEVICE)), dim=1).cpu()
            for i, (b, s, l) in enumerate(zip(boxes, scores, labels)):
                c = int(probs[i].argmax())
                dets.append({"bbox_xyxy": [round(float(v), 1) for v in b],
                             "superclass": SUPER_NAMES[int(l)],
                             "class_id": c, "class_name": CLASS_NAMES[c],
                             "score": round(float(s), 3),
                             "classifier_proba": round(float(probs[i].max()), 3)})
        lim = None
        for d in dets:
            if d["class_id"] in SPEED_LIMITS and (lim is None or d["score"] > lim[1]):
                lim = (SPEED_LIMITS[d["class_id"]], d["score"])
        (RESULTS / "json" / (im_name.replace(".ppm", ".json"))).write_text(json.dumps({
            "image": im_name, "detections": dets,
            "business": {"n_signs": len(dets), "limit_speed_kmh": lim[0] if lim else None},
            "meta": {"detecteur": "yolov8n", "classifieur": "SmallCNN scratch_adam",
                     "conf_thr": CONF_THR, "nms_iou": NMS_IOU}}, indent=2))

    # ---------- 5) sauvegarde ----------
    out = {"classification": cls_res, "classification_robustesse": cls_rob,
           "detection": det_res, "detection_robustesse_yolo": det_rob,
           "ENF2_ms_par_image": enf2,
           "ENF2_fps": {k: round(1000 / v, 1) for k, v in enf2.items()},
           "ENF3": enf3,
           "conditions_mesure": {"gpu": torch.cuda.get_device_name(0), "batch": 1,
                                 "warmup": 20,
                                 "images_mesurees": {"cnn": 200, "yolo": 100, "frcnn": 50}}}
    (RESULTS / "test_final.json").write_text(json.dumps(out, indent=2))
    print("\n=== TEST classification :", cls_res["accuracy"], cls_res["f1_macro"])
    print("=== TEST yolo :", json.dumps(det_res["yolo"]))
    print("=== TEST frcnn :", json.dumps(det_res["frcnn"]))
    print("=== ENF2 ms/image :", enf2)
    print("=== robustesse cls :", json.dumps(cls_rob))
    print("=== robustesse det (yolo) :", json.dumps(det_rob))
    print("ecrit :", RESULTS / "test_final.json")