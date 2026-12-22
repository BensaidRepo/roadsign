"""Chapitre 4 : IoU et NMS ecrits a la main (valides par tests) + mAP + P/R.

Tests : python metrics.py
"""
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision


def iou(box, boxes):
    """IoU entre une boite (4,) et N boites (N,4), format xyxy."""
    box = np.asarray(box, dtype=float)
    boxes = np.asarray(boxes, dtype=float)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area(box) + area(boxes) - inter
    return inter / np.maximum(union, 1e-9)


def nms(boxes, scores, thr=0.45):
    """Suppression des non-maxima : renvoie les indices des boites gardees."""
    boxes = np.asarray(boxes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        if rest.size == 0:
            break
        order = rest[iou(boxes[i], boxes[rest]) <= thr]
    return np.array(keep, dtype=int)


def compute_map(preds, targets):
    """preds/targets : une liste par image de dict(boxes[N,4] xyxy, labels) (+ scores pour preds)."""
    m = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
    m.update(preds, targets)
    r = m.compute()
    return {
        "mAP50": float(r["map_50"]),
        "mAP50_95": float(r["map"]),
        "per_class": {int(c): round(float(v), 3)
                      for c, v in zip(r["classes"].tolist(), r["map_per_class"].tolist())},
    }


def precision_recall(preds, targets, iou_thr=0.5):
    """P/R au point de fonctionnement : appariement glouton, meme classe, IoU >= iou_thr."""
    tp = fp = n_gt = 0
    for p, t in zip(preds, targets):
        pb, pl = p["boxes"].numpy(), p["labels"].numpy()
        tb, tl = t["boxes"].numpy(), t["labels"].numpy()
        n_gt += len(tb)
        used = np.zeros(len(pb), dtype=bool)
        for j in range(len(tb)):
            cand = np.where((pl == tl[j]) & (~used))[0]
            if cand.size == 0:
                continue
            ov = iou(tb[j], pb[cand])
            if ov.max() >= iou_thr:
                tp += 1
                used[cand[ov.argmax()]] = True
        fp += int((~used).sum())
    return tp / max(tp + fp, 1), tp / max(n_gt, 1)


if __name__ == "__main__":
    a = np.array([0, 0, 2, 2], float)
    assert abs(iou(a, a[None])[0] - 1.0) < 1e-9                                     # identiques
    assert iou(a, np.array([[5, 5, 7, 7]], float))[0] == 0.0                        # disjointes
    assert abs(iou(a, np.array([[1, 0, 3, 2]], float))[0] - 1 / 3) < 1e-6            # moitie commune
    assert abs(iou(np.array([0, 0, 4, 4], float), np.array([[1, 1, 2, 2]], float))[0] - 1 / 16) < 1e-6
    assert iou(a, np.array([[0, 0, 0, 0]], float))[0] == 0.0

    boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 1.5], [10, 10, 12, 12]], float)
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.45).tolist() == [0, 2]
    boxes2 = np.array([[0, 0, 2, 2], [0, 0, 2, 2]], float)
    assert nms(boxes2, np.array([0.9, 0.8]), 0.45).tolist() == [0]
    assert len(nms(np.zeros((0, 4)), np.zeros(0), 0.5)) == 0

    preds = [{"boxes": torch.tensor([[0., 0., 2., 2.]]), "scores": torch.tensor([0.9]),
              "labels": torch.tensor([1])}]
    targets = [{"boxes": torch.tensor([[0., 0., 2., 2.], [5., 5., 7., 7.]]),
                "labels": torch.tensor([1, 2])}]
    p, r = precision_recall(preds, targets)
    assert abs(p - 1.0) < 1e-9 and abs(r - 0.5) < 1e-9
    print("Tests IoU/NMS/P/R OK")