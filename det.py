"""EF3 : detection - YOLOv8n (1 etage) vs Faster R-CNN (2 etages), meme protocole.

Usage : python det.py yolo   |   python det.py frcnn   |   python det.py val
Ecrit : weights/yolo.pt, weights/frcnn.pt, results/det_<nom>_val.json,
        results/det_<nom>_val_sweep.csv  (balayage seuils sur la validation)
Le test n'est jamais touche ici.
"""
import json
import shutil
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import (CONF_THR, DET_IMG, FRCNN_BATCH, FRCNN_EPOCHS, FRCNN_LR,
                    GTSDB, NMS_IOU, RESULTS, SEED, SPLITS, SUPER_NAMES, WEIGHTS,
                    YOLO_BATCH, YOLO_EPOCHS)
from metrics import compute_map, nms, precision_recall

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_DIR = next(GTSDB.rglob("00000.ppm")).parent
W0, H0 = 1360, 800


# ---------------- YOLO (1 etage) ----------------
def train_yolo():
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    model.train(data=str(SPLITS / "yolo.yaml"), epochs=YOLO_EPOCHS, imgsz=DET_IMG,
                batch=YOLO_BATCH, seed=SEED, workers=2, cache=True, project=str(WEIGHTS),
                name="yolo_run", exist_ok=True, plots=False, verbose=False)
    shutil.copy(WEIGHTS / "yolo_run" / "weights" / "best.pt", WEIGHTS / "yolo.pt")
    print("YOLO ->", WEIGHTS / "yolo.pt")


def predict_yolo(images):
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS / "yolo.pt"))
    raw = []
    for img in images:
        im = cv2.imread(str(IMG_DIR / img))          # BGR, 1360x800
        r = model.predict(im, conf=0.05, iou=1.0, imgsz=DET_IMG, verbose=False)[0]
        raw.append({"boxes": r.boxes.xyxy.cpu(), "scores": r.boxes.conf.cpu(),
                    "labels": r.boxes.cls.cpu().long() + 1})   # classes 0,1,2 -> 1,2,3
    return raw


# ---------------- Faster R-CNN (2 etages) ----------------
def load_frcnn(weights_path=None):
    from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                               fasterrcnn_resnet50_fpn_v2)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    w = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if weights_path is None else None
    model = fasterrcnn_resnet50_fpn_v2(weights=w)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, 4)   # 0 fond + 3 classes
    model.transform.min_size = (DET_IMG,)
    model.transform.max_size = DET_IMG
    model.roi_heads.score_thresh = 0.0     # sorties brutes : le filtrage est fait par nous
    model.roi_heads.nms_thresh = 1.0
    if weights_path is not None:
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model.to(DEVICE)


class GTSDB(Dataset):
    def __init__(self, images_txt, csv):
        self.images = (SPLITS / images_txt).read_text().split()
        df = pd.read_csv(SPLITS / csv)
        self.boxes = {img: g for img, g in df.groupby("image")}

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        name = self.images[i]
        im = Image.open(IMG_DIR / name).convert("RGB").resize((DET_IMG, DET_IMG))
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
        g = self.boxes.get(name)
        if g is None or len(g) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(g[["x1", "y1", "x2", "y2"]].to_numpy(), dtype=torch.float32)
            boxes[:, [0, 2]] *= DET_IMG / W0
            boxes[:, [1, 3]] *= DET_IMG / H0
            labels = torch.tensor(g["super"].to_numpy(), dtype=torch.int64)
        return x, {"boxes": boxes, "labels": labels}


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def train_frcnn():
    torch.manual_seed(SEED)
    ds = GTSDB("gtsdb_train_images.txt", "gtsdb_train.csv")
    dl = DataLoader(ds, batch_size=FRCNN_BATCH, shuffle=True, num_workers=2,
                    collate_fn=collate)
    model = load_frcnn()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=FRCNN_LR, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    for epoch in range(1, FRCNN_EPOCHS + 1):
        model.train()
        tot, n = 0.0, 0
        for imgs, targets in dl:
            imgs = imgs.to(DEVICE)
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        sched.step()
        print(f"[frcnn] epoch {epoch:02d}/{FRCNN_EPOCHS} loss={tot / n:.4f} "
              f"lr={opt.param_groups[0]['lr']:.5f}")
        torch.save(model.state_dict(), WEIGHTS / "frcnn.pt")
    print("FRCNN ->", WEIGHTS / "frcnn.pt")


def predict_frcnn(images):
    model = load_frcnn(WEIGHTS / "frcnn.pt")
    model.eval()
    raw = []
    with torch.no_grad():
        for img in images:
            im = Image.open(IMG_DIR / img).convert("RGB").resize((DET_IMG, DET_IMG))
            x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
            o = model([x.to(DEVICE)])[0]
            m = o["scores"] > 0.05
            b = o["boxes"][m].cpu().clone()
            b[:, [0, 2]] *= W0 / DET_IMG          # retour aux coordonnees 1360x800
            b[:, [1, 3]] *= H0 / DET_IMG
            raw.append({"boxes": b, "scores": o["scores"][m].cpu(),
                        "labels": o["labels"][m].cpu().long()})
    return raw


# ---------------- evaluation commune (EF4) ----------------
def apply_post(raw, conf_thr=CONF_THR, nms_iou=NMS_IOU):
    """Seuil de confiance + NMS maison par classe. Meme code pour les 2 detecteurs."""
    out = []
    for p in raw:
        boxes, scores, labels = p["boxes"].numpy(), p["scores"].numpy(), p["labels"].numpy()
        m = scores >= conf_thr
        boxes, scores, labels = boxes[m], scores[m], labels[m]
        keep = []
        for c in (1, 2, 3):
            idx = np.where(labels == c)[0]
            if idx.size:
                keep += [int(idx[i]) for i in nms(boxes[idx], scores[idx], nms_iou)]
        k = np.array(keep, dtype=int)
        out.append({"boxes": torch.tensor(boxes[k], dtype=torch.float32),
                    "scores": torch.tensor(scores[k], dtype=torch.float32),
                    "labels": torch.tensor(labels[k], dtype=torch.int64)})
    return out


def eval_val(raw, targets, conf_thr=CONF_THR, nms_iou=NMS_IOU):
    preds = apply_post(raw, conf_thr, nms_iou)
    mp = compute_map(preds, targets)
    pr, rc = precision_recall(preds, targets)
    return {"mAP50": round(mp["mAP50"], 3), "mAP50_95": round(mp["mAP50_95"], 3),
            "precision": round(pr, 3), "recall": round(rc, 3),
            "mAP50_par_classe": {SUPER_NAMES.get(int(k), str(k)): round(float(v), 3)
                                 for k, v in mp["per_class"].items() if v >= 0}}


def val_targets(images):
    df = pd.read_csv(SPLITS / "gtsdb_val.csv")
    out = []
    for img in images:
        g = df[df["image"] == img]
        out.append({
            "boxes": torch.tensor(g[["x1", "y1", "x2", "y2"]].to_numpy(),
                                  dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(g["super"].to_numpy(), dtype=torch.int64)})
    return out


def eval_detector(name):
    images = (SPLITS / "gtsdb_val_images.txt").read_text().split()
    targets = val_targets(images)
    raw = predict_yolo(images) if name == "yolo" else predict_frcnn(images)
    rows = []
    for conf in (0.2, 0.3, 0.4, 0.5):
        for iou in (0.3, 0.45, 0.6):
            r = eval_val(raw, targets, conf, iou)
            rows.append({"conf": conf, "nms": iou, "mAP50": r["mAP50"],
                         "precision": r["precision"], "recall": r["recall"]})
    pd.DataFrame(rows).to_csv(RESULTS / f"det_{name}_val_sweep.csv", index=False)
    res = eval_val(raw, targets, CONF_THR, NMS_IOU)
    res["detecteur"] = name
    (RESULTS / f"det_{name}_val.json").write_text(json.dumps(res, indent=2))
    print(f"== {name} (conf={CONF_THR}, nms={NMS_IOU}) :", json.dumps(res))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "yolo"):
        train_yolo()
        eval_detector("yolo")
    if what in ("all", "frcnn"):
        train_frcnn()
        eval_detector("frcnn")
    if what == "val":
        eval_detector("yolo")
        eval_detector("frcnn")