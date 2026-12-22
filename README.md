# RoadSign — Détection et reconnaissance de panneaux routiers (ADAS)

Mini-projet — Vision par ordinateur avancée avec réseaux de neurones profonds (2026-2027)
Sujet C : RoadSign — client : équipementier d'aide à la conduite.

Pour chaque image de caméra embarquée (1360×800), le système localise les
panneaux, reconnaît leur type parmi 43 classes et renvoie un JSON exploitable
(boîtes, classes, scores, vitesse limite lue).

Chaîne : **YOLOv8n** (3 super-classes) → filtre de confiance 0,30 + **NMS
maison** 0,45 → recadrage → **SmallCNN** (43 classes) → JSON.

## Résultats (test officiel, évalué une seule fois)

| Module | Métrique test | Valeur |
|---|---|---|
| SmallCNN (from scratch) | accuracy / F1 macro | 0,9719 / 0,9511 |
| YOLOv8n | mAP@0,5 / précision / rappel | 0,912 / 0,949 / 0,945 |
| Faster R-CNN R50-FPNv2 (référence) | mAP@0,5 / rappel | 0,951 / 0,974 |
| HOG + SVM (baseline, validation) | accuracy / F1 macro | 0,9048 / 0,9181 |
| Vitesse (T4, batch 1) | cascade complète | ≈ 10,5 ms/image (≈ 95 FPS) |
| Taille | CNN / YOLO | 1,62 Mo / 6,49 Mo |

Détails : `docs/rapport.md` · conception : `docs/conception.md` · cadrage : `docs/cadrage.md`.

## Structure du dépôt

~~~text
config.py      constantes (chemins, hyperparamètres, seuils, mapping 43 -> 3 classes)
prepare.py     EF1 : contrôle qualité, splits sauvegardés, conversion YOLO (JPEG + labels)
classic.py     baseline HOG + SVM linéaire
cls.py         EF2 : CNN maison vs ResNet-18 pré-entraîné (5 runs, métriques par classe)
metrics.py     IoU + NMS maison (+ tests), mAP (torchmetrics), précision/rappel
det.py         EF3 : YOLOv8n (1 étage) et Faster R-CNN (2 étages)
final.py       test unique, mesures ENF2/3/4, JSON par image (EF4)
demo.py        EF5 : CLI ou interface Gradio
docs/          cadrage.md, conception.md, rapport.md
~~~

## Données

- **GTSRB** (classification) : https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
- **GTSDB** (détection) : `FullIJCNN2013.zip` et `gt.txt` sur
  https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html

Arborescence attendue (données brutes locales, non versionnées) :

~~~text
data/gtsrb/   Train/  Test/  Train.csv  Test.csv
data/gtsdb/   00000.ppm ... 00899.ppm  gt.txt
~~~

⚠️ **Utiliser le `gt.txt` complet, celui contenu dans `FullIJCNN2013.zip`
(1 213 boîtes, 741 images).** Le fichier `gt.txt` téléchargé séparément est
incomplet (852 boîtes, 506 images) et laisse le split de test vide.

Les splits, poids et résultats sont dans `MyDrive/roadsign/` (`data/splits/`,
`weights/`, `results/`). `config.py` gère les chemins Colab et PC Windows.

## Installation

~~~bash
git clone https://github.com/BensaidRepo/roadsign.git
cd roadsign
pip install -r requirements.txt
~~~

Environnement de référence : Google Colab, GPU Tesla T4 (16 Go),
Python 3.13.18, torch 2.14.1+cu130, ultralytics 8.4.253 (liste exacte dans
`requirements.txt`).

## Commandes (dans l'ordre d'exécution)

~~~bash
python prepare.py      # EF1 : qualité + splits + conversion YOLO  (rapide)
python classic.py      # baseline HOG+SVM                        (CPU)
python metrics.py      # tests IoU / NMS / P-R                   (instantané)
python cls.py          # 5 runs de classification                (~20 min T4)
python det.py yolo     # entraînement + éval val YOLOv8n         (~10 min)
python det.py frcnn    # entraînement + éval val Faster R-CNN    (~15-20 min)
python final.py        # test unique + ENF + 300 JSON par image  (~3 min)
python demo.py data/gtsdb/<image>.ppm   # image annotée + JSON
python demo.py web                      # interface Gradio
~~~

Avant `cls.py`, `det.py` et `final.py` sur Colab : extraire les zips dans
`/content/data` (GTSRB et GTSDB) et lancer `prepare.py`.

## Reproductibilité

- Graine 42 partout (`config.SEED`), splits rejouables par `prepare.py`.
- Aucun réglage sur le test : sélection des modèles et des seuils sur la
  validation (`results/det_*_val_sweep.csv`), test évalué une seule fois
  par `final.py`.
- Poids livrés : `weights/cls_scratch_adam.pt`, `yolo.pt`, `frcnn.pt`.
- Données brutes et poids non versionnés (`.gitignore`) ; ils sont sur Drive.

## Configuration (`config.py`)

- `RUNS` : 5 expériences de classification (1 facteur à la fois).
- `YOLO_EPOCHS=50`, `FRCNN_EPOCHS=8`, `FRCNN_BATCH=2`, `DET_IMG=640`,
  `IMG_SIZE=32`, `BATCH=128`.
- `CONF_THR=0.30`, `NMS_IOU=0.45` (choisis par balayage sur la validation).
- `SUPER` : mapping des 43 classes GTSRB vers les 3 super-classes GTSDB
  (les classes « other » sont ignorées).

## Pièges connus

- Ultralytics 8.4 n'accepte pas les `.ppm` : `prepare.py` génère des JPEG dans
  `data/gtsdb/yolo/` pour l'entraînement ; l'évaluation reste sur les PPM.
- `demo.py web` bloque la cellule (server) : à lancer seulement pour la démo.