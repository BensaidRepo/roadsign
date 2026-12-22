"""Constantes du projet RoadSign : seul endroit a modifier."""
from pathlib import Path

ON_COLAB = Path("/content").exists()

if ON_COLAB:  # Colab : donnees extraites dans /content/data
    ROOT = Path("/content/drive/MyDrive/roadsign")
    GTSRB = Path("/content/data/gtsrb")
    GTSDB = Path("/content/data/gtsdb")
else:         # PC Windows : donnees brutes en local, jamais sur Drive
    ROOT = Path(r"G:\My Drive\roadsign")
    GTSRB = Path(r"C:\Users\HP\Desktop\HQ\Projects\2026_gtsrb_cv\roadsign\data\gtsrb")
    GTSDB = Path(r"C:\Users\HP\Desktop\HQ\Projects\2026_gtsrb_cv\roadsign\data\gtsdb")

SPLITS = ROOT / "data" / "splits"
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"

SEED = 42

# --- splits ---
VAL_RATIO = 0.15        # GTSRB : 15 % du train -> validation ; test = Test.csv officiel
VAL_RATIO_DET = 0.20    # GTSDB : 20 % des 600 images train -> validation ; test = 300 officiel

# --- classification ---
IMG_SIZE = 32
BATCH = 128
EPOCHS = 20
# (nom, modele, optimiseur, lr, dropout, weight_decay) : un seul facteur change entre 2 runs
RUNS = [
    # (nom, modele, optimiseur, lr, dropout, weight_decay)
    ("scratch_adam", "scratch",    "adam", 1e-3, 0.0, 1e-4),   # reference
    ("scratch_sgd",  "scratch",    "sgd",  1e-2, 0.0, 1e-4),   # facteur: optimiseur (lr adapte a SGD)
    ("scratch_lr",   "scratch",    "adam", 1e-4, 0.0, 1e-4),   # facteur: lr / 10
    ("scratch_reg",  "scratch",    "adam", 1e-3, 0.4, 1e-3),   # facteur: regularisation (dropout + weight decay)
    ("pretrained",   "pretrained", "adam", 1e-4, 0.0, 1e-4),   # ResNet-18 ImageNet
]

# --- detection ---
DET_IMG = 640
YOLO_EPOCHS = 50
YOLO_BATCH = 16
FRCNN_EPOCHS = 8
FRCNN_BATCH = 2
FRCNN_LR = 0.005
CONF_THR = 0.30      # seuil de confiance, a justifier sur la validation
NMS_IOU = 0.45       # seuil NMS, a justifier sur la validation

# --- GTSRB (43 classes) -> 3 super-classes GTSDB (1, 2, 3 ; 0 = fond) ---
PROHIBITORY = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16]
MANDATORY = [33, 34, 35, 36, 37, 38, 39, 40]
DANGER = [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
SUPER = {}
for _c in PROHIBITORY:
    SUPER[_c] = 1
for _c in MANDATORY:
    SUPER[_c] = 2
for _c in DANGER:
    SUPER[_c] = 3
SUPER_NAMES = {1: "prohibitory", 2: "mandatory", 3: "danger"}

# --- noms des 43 classes (ordre officiel GTSRB) ---
CLASS_NAMES = [
    "speed limit 20", "speed limit 30", "speed limit 50", "speed limit 60",
    "speed limit 70", "speed limit 80", "end speed limit 80", "speed limit 100",
    "speed limit 120", "no passing", "no passing >3.5t", "right of way",
    "priority road", "yield", "stop", "no vehicles", "no vehicles >3.5t",
    "no entry", "general caution", "dangerous curve left", "dangerous curve right",
    "double curve", "bumpy road", "slippery road", "road narrows right", "road work",
    "traffic signals", "pedestrians", "children crossing", "bicycles crossing",
    "beware ice snow", "wild animals", "end all limits", "turn right", "turn left",
    "ahead only", "straight or right", "straight or left", "keep right", "keep left",
    "roundabout", "end no passing", "end no passing >3.5t",
]
SPEED_LIMITS = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}