# Dossier de conception — RoadSign

## 1. Architecture du système
Image caméra 1360×800
│
▼
┌─────────────────────────────────────────────┐
│ Détecteur YOLOv8n — 1 étage │ 3 super-classes :
│ sorties brutes (conf ≥ 0,05, NMS désactivé) │ prohibitory / mandatory / danger
└─────────────────────────────────────────────┘
│ boîtes + scores
▼
Post-traitement maison : seuil confiance 0,30 + NMS par classe 0,45 (IoU)
│
▼
Recadrage de chaque boîte → 32×32 → SmallCNN (43 classes) → softmax
│
▼
Sortie JSON par image : boîtes, classe, score + indicateur métier
(« vitesse limite lue » = min. des classes de vitesse détectées avec score max)

Justification de la cascade : sur GTSDB, la plupart des 43 classes ont moins de
10 boîtes d'entraînement (mAP à 43 classes inexploitable, cf. §Données du
cadrage). Le benchmark officiel regroupe les panneaux en 3 catégories ; le
détecteur localise et classe grossièrement, le classifieur entraîné sur GTSRB
(39 209 vignettes) résout les 43 types. Le détecteur à 2 étages (Faster
R-CNN) est entraîné et évalué sur le même protocole comme référence ; il
n'est pas retenu pour la chaîne finale (10× plus lent, 25× plus lourd).

Format des boîtes : `xyxy` en pixels (GTSDB) ; conversion vers YOLO
`classe xc yc w h` normalisés (division par 1360 et 800). Images GTSDB
converties en JPEG q=95 pour l'entraînement YOLO (le format PPM n'est pas
accepté par Ultralytics) ; l'évaluation reste sur les PPM d'origine.

## 2. Baseline classique (chapitre 1)

HOG (orientations=9, cellules 8×8, blocs 2×2 → 324 features) sur vignettes
GTSRB 32×32 en niveaux de gris + SVM linéaire (`LinearSVC`). Mesurée sur la
validation : accuracy 0,9048, F1 macro 0,9181. Les confusions se concentrent
sur les classes visuellement proches (limitations de vitesse, panneaux
ronds). Conclusion : une méthode sans apprentissage profond plafonne sous
les 91 %, et surtout ne résout pas la localisation en scène complète
(petits objets, fond encombré) → recours au CNN justifié.

## 3. CNN maison (chapitres 2 et 3)

Architecture : 4 blocs [Conv k3 p1 → BatchNorm → ReLU → MaxPool 2] puis
adaptive average pooling, dropout (p variable) et une couche dense 43 classes.
Formule des dimensions : n_out = ⌊(n_in + 2p − k)/s⌋ + 1.
Paramètres d'une conv : k²·C_in·C_out + C_out ; d'une BN : 2·C.

| # | Couche | Config | Sortie (C×H×W) | Paramètres |
|---|---|---|---|---|
| 1 | Conv2d | 3→32, k3, p1, s1 | 32×32×32 | 3²·3·32+32 = 896 |
| 2 | BatchNorm2d | 32 | 32×32×32 | 2·32 = 64 |
| 3 | ReLU | — | 32×32×32 | 0 |
| 4 | MaxPool2d | k2, s2 | 32×16×16 | 0 |
| 5 | Conv2d | 32→64, k3, p1 | 64×16×16 | 3²·32·64+64 = 18 496 |
| 6 | BatchNorm2d | 64 | 64×16×16 | 128 |
| 7 | ReLU | — | 64×16×16 | 0 |
| 8 | MaxPool2d | k2, s2 | 64×8×8 | 0 |
| 9 | Conv2d | 64→128, k3, p1 | 128×8×8 | 3²·64·128+128 = 73 856 |
| 10 | BatchNorm2d | 128 | 128×8×8 | 256 |
| 11 | ReLU | — | 128×8×8 | 0 |
| 12 | MaxPool2d | k2, s2 | 128×4×4 | 0 |
| 13 | Conv2d | 128→256, k3, p1 | 256×4×4 | 3²·128·256+256 = 295 168 |
| 14 | BatchNorm2d | 256 | 256×4×4 | 512 |
| 15 | ReLU | — | 256×4×4 | 0 |
| 16 | AdaptiveAvgPool2d | 1×1 | 256×1×1 | 0 |
| 17 | Flatten | — | 256 | 0 |
| 18 | Dropout | p (0 retenu) | 256 | 0 |
| 19 | Linear | 256→43 | 43 | 256·43+43 = 11 051 |
| | **Total** | | | **400 427** |

Vérification par le code : `cls.py` affiche bien la sortie `(1, 43)` pour une
entrée 1×3×32×32 et `params : 400 427`, en accord avec le calcul manuel.

Sortie et perte : 43 classes exclusives → logits en sortie, softmax à
l'inférence, **cross-entropy** à l'entraînement (poids de classes non utilisés,
le jeu étant équilibré à ~1 000 images par classe).

Pré-entraîné : ResNet-18 (poids ImageNet), dernière couche remplacée par
Linear(512→43), fine-tuning complet, 11,2 M paramètres. Même protocole :
même split, même taille 32×32, même normalisation ImageNet, 20 époques,
sélection sur la validation.

### Plan d'expériences contrôlées (un facteur à la fois)

Toutes les expériences : batch 128, 20 époques, AdamW-like (Adam, wd 1e-4),
graine 42, même split train/val, meilleur état choisi sur l'accuracy de
validation.

| Run | Facteur étudié | Configuration | Critère de décision |
|---|---|---|---|
| scratch_adam | référence | Adam, lr 1e-3, dropout 0, wd 1e-4 | baseline CNN |
| scratch_sgd | optimiseur | SGD momentum 0,9, lr 1e-2 (adapté à SGD), reste identique | comparer convergence/vitesse |
| scratch_lr | taux d'apprentissage | Adam, lr 1e-4 | détecter sous-apprentissage |
| scratch_reg | régularisation | Adam, dropout 0,4 + wd 1e-3 | détecter surapprentissage |
| pretrained | pré-entraînement | ResNet-18 ImageNet, Adam lr 1e-4 | comparable au CNN maison |

Diagnostic attendu : écart train/val, courbes de perte ; sous-apprentissage
si la perte d'entraînement reste élevée ou si la validation progresse encore
en fin d'entraînement ; surapprentissage si l'écart train/val se creuse.

## 4. Détecteurs (chapitre 4)

| | YOLOv8n (1 étage) | Faster R-CNN ResNet50-FPNv2 (2 étages) |
|---|---|---|
| famille | convolutionnelle, sans ancres, prédiction dense | RPN + têtes RoI (2 étages) |
| initialisation | pré-entraîné COCO (`yolov8n.pt`) | pré-entraîné COCO |
| entrée | 640 (letterbox) | 640×640 |
| époques / batch | 50 / 16 | 8 / 2 |
| optimiseur | AdamW automatique (lr ≈ 1,4e-3) | SGD 0,005, momentum 0,9, wd 5e-4, StepLR (5 ; ×0,5) |
| augmentation | défauts Ultralytics (mosaic, flip horizontal, HSV) | aucune |
| paramètres / poids | 3,13 M / 6,5 Mo | 43,27 M / 173,4 Mo |

Conversion clients : le détecteur produit des sorties brutes (seuil de score
très bas, NMS interne désactivé pour YOLO via `iou=1.0` et pour Faster R-CNN
via `nms_thresh=1.0`), puis **le même post-traitement maison** est appliqué
aux deux familles : filtre de confiance 0,30, NMS par classe à 0,45, IoU et
P/R calculés par nos fonctions. Évaluation : mAP@0,5 via torchmetrics, même
split de validation (480/120 images), test réservé.

IoU et NMS maison (`metrics.py`), validés par cas de test dans
`python metrics.py` : boîtes identiques → IoU 1 ; disjointes → 0 ;
chevauchement moitié → 1/3 ; emboîtées → 1/16 ; boîte vide → 0 ; NMS :
doublon supprimé, boîte adjacente (IoU 0) conservée, liste vide gérée.

### Seuils proposés (validés par balayage sur la validation)

Seuil de confiance 0,30 et NMS 0,45, choisis par balayage conf ∈ {0,2 ; 0,3 ;
0,4 ; 0,5} × NMS ∈ {0,3 ; 0,45 ; 0,6} sur la validation
(`results/det_*_val_sweep.csv`). Le balayage montre un plateau de mAP entre
0,2 et 0,3 et une quasi-insensibilité au seuil NMS (peu de boîtes denses) ;
0,30 retenu comme compromis précision/rappel, 0,45 valeur standard médiane.

## 5. Objectifs chiffrés ENF et critères d'acceptation

| Exigence | Objectif | Critère d'acceptation |
|---|---|---|
| ENF1 classification | accuracy ≥ 0,97 ; F1 macro ≥ 0,95 | test GTSRB |
| ENF1 détection | mAP@0,5 ≥ 0,85 ; rappel ≥ 0,85 | test GTSDB, point de fonctionnement |
| ENF2 vitesse | cascade ≤ 50 ms/image (≥ 20 FPS) | T4, batch 1, warm-up 20 |
| ENF3 légèreté | classifieur ≤ 5 Mo ; détecteur ≤ 10 Mo | params + taille fichier |
| ENF4 robustesse | écart ≤ 10 pts sur sous-ensembles | petites vignettes, luminance, taille des panneaux |

## 6. Protocole de découverte (rappel)

- Splits sauvegardés (`data/splits/`, graine 42) ; test GTSRB = `Test.csv`
  officiel (12 630) ; test GTSDB = images 00600–00899 (300 images, 273 boîtes).
- Aucun réglage sur le test : sélection des modèles et des seuils sur la
  validation uniquement ; test évalué une seule fois par `final.py`.
- Reproductibilité : graine 42, versions déclarées, poids et splits livrés.