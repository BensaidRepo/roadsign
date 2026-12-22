"""EF5 : demonstrateur - image -> image annotee + sortie metier JSON.

Usage :
  python demo.py /chemin/image.ppm    # commande : ecrit dans results/demo/
  python demo.py web                  # petite interface Gradio
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from cls import SmallCNN
from config import (CLASS_NAMES, CONF_THR, IMG_SIZE, NMS_IOU, RESULTS,
                    SPEED_LIMITS, SUPER_NAMES, WEIGHTS)
from det import apply_post

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_models():
    from ultralytics import YOLO
    cnn = SmallCNN(0.0)
    cnn.load_state_dict(torch.load(WEIGHTS / "cls_scratch_adam.pt", map_location="cpu"))
    return cnn.to(DEVICE).eval(), YOLO(str(WEIGHTS / "yolo.pt"))


def run(image_path, cnn, yolo):
    """Retourne (image annotee RGB numpy, JSON metier str)."""
    im = cv2.imread(str(image_path))
    r = yolo.predict(im, conf=0.05, iou=1.0, imgsz=640, verbose=False)[0]
    raw = [{"boxes": r.boxes.xyxy.cpu(), "scores": r.boxes.conf.cpu(),
            "labels": r.boxes.cls.cpu().long() + 1}]
    p = apply_post(raw, CONF_THR, NMS_IOU)[0]
    boxes, scores, labels = p["boxes"].numpy(), p["scores"].numpy(), p["labels"].numpy()

    crops = []
    for b in boxes:
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(im.shape[1], int(b[2])), min(im.shape[0], int(b[3]))
        x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
        crop = Image.fromarray(cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)).resize((IMG_SIZE, IMG_SIZE))
        crops.append(torch.from_numpy(np.array(crop)).permute(2, 0, 1).float() / 255.0)

    dets = []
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

    out = {"image": str(image_path), "detections": dets,
           "business": {"n_signs": len(dets), "limit_speed_kmh": lim[0] if lim else None},
           "meta": {"detecteur": "yolov8n", "classifieur": "SmallCNN scratch_adam",
                    "conf_thr": CONF_THR, "nms_iou": NMS_IOU}}

    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(im, f"{d['class_name']} {d['score']:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB), json.dumps(out, indent=2)


if __name__ == "__main__":
    cnn, yolo = load_models()
    arg = sys.argv[1] if len(sys.argv) > 1 else "web"

    if arg == "web":
        import gradio as gr
        gr.Interface(
            fn=lambda path: run(path, cnn, yolo),
            inputs=gr.Image(type="filepath", label="Image d'entree"),
            outputs=[gr.Image(label="Image annotee"), gr.Textbox(label="Sortie metier (JSON)")],
            title="RoadSign - detection et reconnaissance de panneaux",
        ).launch(share=True)
    else:
        (RESULTS / "demo").mkdir(parents=True, exist_ok=True)
        img, js = run(arg, cnn, yolo)
        out_jpg = RESULTS / "demo" / (Path(arg).stem + "_annotee.jpg")
        out_json = RESULTS / "demo" / (Path(arg).stem + ".json")
        Image.fromarray(img).save(out_jpg)
        out_json.write_text(js)
        print(js)
        print("image annotee :", out_jpg)