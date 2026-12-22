# Rapport technique — RoadSign
### Détection et reconnaissance de panneaux pour l'aide à la conduite

Client : équipementier ADAS · Module : Vision par ordinateur avancée (2026-2027)
Équipe : Mohamed Amine Bensaid - Badr Amail - Youssef Bellout

---

## 1. Synthèse pour le client

Le système livré prend une image de caméra (1360×800) et renvoie, pour chaque
panneau présent : sa boîte, sa classe parmi 43 types, un score de confiance,
ainsi qu'un indicateur métier (« vitesse limite lue »). Fonctionnement :
un détecteur embarqué **YOLOv8n** (3 catégories : prohibition, obligation,
danger) localise les panneaux, puis un **petit CNN maison** (400 427
paramètres, 1,6 Mo) reconnaît le type exact sur le recadrage de chaque
panneau. Les seuils sont fixés à confiance 0,30 et NMS 0,45.

**Configuration recommandée** : YOLOv8n (6,5 Mo) + SmallCNN (1,6 Mo),
seuils 0,30 / 0,45, entrée 640 px. Sur GPU Tesla T4 : **≈ 10,5 ms par image
(≈ 95 images/s)** pour la chaîne complète. Performances sur les tests
officiels : classification **97,19 %** d'accuracy (F1 macro 0,951) ;
détection **mAP@0,5 = 0,912**, précision 0,949, rappel 0,945.

**Limites à connaître** : les panneaux d'obligation (bleus) sont les moins
bien détectés (mAP 0,683) et les petits panneaux (< 40 px) sont les plus
difficiles (rappel 0,908 contre 0,991 pour les moyens) ; les données
d'entraînement sont toutes de jour (pas de nuit, pluie ou neige) ; le
classifieur est évalué sur vignettes propres et non sur la chaîne
détecteur→classifieur de bout en bout ; une marge de sécurité est à prévoir
sur les classes « piétons », « double virage » et « contournement par la
gauche » (F1 < 0,81). Le système est adapté à une pré-alerte ou une
assistance, pas à une décision autonome sans contrôle.

---

## 2. Données

| | GTSRB (classification) | GTSDB (détection) |
|---|---|---|
| Images | 39 209 train + 12 630 test officiel | 900 images 1360×800 (600 train / 300 test) |
| Classes | 43 types | 43 classes + « other » |
| Annotations | CSV (Width, Height, Roi.*, ClassId, Path) | `gt.txt` : image ; x1 ; y1 ; x2 ; y2 ; classe |
| Objets | vignettes 15×15 à 250×250 px | panneaux 16 à 128 px |

**Contrôles qualité** (`prepare.py`, rapport `data/splits/anomalies.txt`) :

- GTSRB : 0 doublon, 0 boîte invalide ou hors image. Split stratifié
  (graine 42) : 33 327 train / 5 882 validation, 43/43 classes présentes.
- GTSDB : 1 213 boîtes, 741 images annotées, 159 images sans panneau
  (conservées : elles comptent pour la précision). 0 boîte hors image,
  0 doublon, 0 boîte < 4 px, 0 classe hors 0–42.
- **274 boîtes « other » (22,6 %) ignorées** : classes hors des 3 catégories
  du benchmark. Restent 939 boîtes utiles : 542 train (480 images) /
  124 val (120 images) / 273 test (300 images).
- Répartition des super-classes : prohibition 59,3 %, danger 23,3 %,
  obligation 17,4 %.

**Problèmes d'annotation rencontrés**

1. Deux fichiers `gt.txt` circulent pour GTSDB : celui téléchargé
   séparément ne couvre que 506 images (852 boîtes) et laisse le test vide ;
   le `gt.txt` complet (1 213 boîtes, 741 images) est celui du zip
   FullIJCNN2013. Détecté par le contrôle qualité (test : 0 boîte), corrigé.
2. Classes « other » incompatibles avec la tâche : ignorées, comptées.
3. GTSRB est organisé en **pistes** (~30 images du même panneau physique).
   Le split aléatoire place des images quasi identiques en train et en
   validation : la validation est **optimiste** (99,86 % contre 97,19 % au
   test officiel, soit −2,7 pts). Le test officiel reste la seule mesure
   honnête. Un split par piste aurait été plus rigoureux (cf. §7).

**Conversion des formats** : GTSDB → annotations YOLO normalisées (3
super-classes) ; images converties en JPEG q=95 pour l'entraînement YOLO
(Ultralytics n'accepte pas le PPM) ; évaluation sur les PPM d'origine.

**Découpage et gel du test** : splits sauvegardés et rejouables
(`prepare.py`, graine 42). Test GTSRB = `Test.csv` officiel (12 630) ; test
GTSDB = images 00600–00899. Jamais utilisés pour l'entraînement, la sélection
ou les seuils. Le test est évalué **une seule fois** par `final.py`.

---

## 3. Architecture et choix de conception
Image 1360×800 → YOLOv8n (3 super-classes) → confiance 0,30 + NMS maison 0,45
→ recadrage → SmallCNN 43 classes → JSON par image + vitesse limite lue


| Choix | Justification |
|---|---|
| Détecter **3 super-classes**, pas 43 | la plupart des classes GTSDB ont < 10 boîtes d'entraînement ; le benchmark officiel regroupe en 3 catégories ; les 43 classes sont confiées au classifieur GTSRB (39 209 vignettes) |
| Cascade détecteur → classifieur | sépare « où est le panneau » (détection) et « quel type » (classification), chaque module entraîné sur son jeu de référence |
| CNN **maison** 400 k paramètres retenu | meilleure validation (99,86 %) que ResNet-18 pré-entraîné (99,74 %, 11,2 M params, 44,7 Mo) ; convergence rapide avec BatchNorm ; domaine propre |
| Entrée 32×32, sans augmentation | vignettes GTSRB déjà cadrées ; suffisant, entraînement rapide |
| YOLOv8n retenu pour la chaîne | précision 0,926, mAP 0,862 en val, 6,5 Mo, ~10 ms ; Faster R-CNN meilleur mAP mais 173 Mo et 98 ms |
| Seuils 0,30 / 0,45 | balayage val : plateau de mAP entre 0,2 et 0,3, insensibilité au seuil NMS ; 0,30 = compromis P/R (0,50 ferait perdre 3 pts de rappel) |
| IoU et NMS maison | exigence du cours : implantés dans `metrics.py` et validés par cas de test |
| Softmax + cross-entropy | 43 classes exclusives ; logits en sortie |

Protocole de découverte : sélection sur validation uniquement ; aucun réglage
sur le test ; graine 42 ; poids et splits livrés.

---

## 4. Expériences et résultats

### 4.1 Baseline classique (chapitre 1)

HOG (9 orientations, cellules 8×8, blocs 2×2 → 324 features) + SVM linéaire
sur vignettes 32×32 en niveaux de gris. Validation : **accuracy 0,9048, F1
macro 0,9181** (`results/classic_val.json`). Une méthode sans apprentissage
plafonne sous 91 % et ne localise rien en scène complète → recours au CNN
justifié.

### 4.2 Module de classification (EF2)

Split train/val, 20 époques, batch 128, graine 42 ; meilleur état choisi sur
la validation. Un facteur change à la fois :

| Run | Facteur | Val accuracy | F1 macro | Diagnostic |
|---|---|---:|---:|---|
| scratch_adam | référence | **0,9986** | **0,9985** | retenu |
| scratch_sgd | optimiseur (SGD 1e-2, momentum 0,9) | 0,9983 | 0,9982 | convergence plus lente, rattrape à 20 époques |
| scratch_lr | lr ÷ 10 (1e-4) | 0,9900 | 0,9922 | **sous-apprentissage** : train_loss 0,0245 vs 0,0008, encore en progression |
| scratch_reg | dropout 0,4 + wd 1e-3 | 0,9963 | 0,9948 | **régularisation inutile** : pas de surapprentissage, léger coût |
| pretrained | ResNet-18 ImageNet | 0,9974 | 0,9973 | converge plus vite (93,9 % à l'époque 1 vs 80,0 %), mais 11,2 M params / 44,7 Mo |

Diagnostic : pas de surapprentissage (train_loss 0,0008, val 99,86 % ;
pics de val_loss dus à BatchNorm + Adam, le meilleur état est conservé).
Modèle retenu : **scratch_adam**, 400 427 paramètres, 1,62 Mo.

**Test officiel (12 630 images)** : accuracy **0,9719**, F1 macro **0,9511**,
matrice de confusion dans `results/test_confusion_cnn.png`. L'écart avec la
validation est dû aux pistes de GTSRB (§2). Classes les plus faibles :
27 piétons (F1 0,659, rappel 0,500), 21 double virage (0,667), 39
contournement par la gauche (0,810), 30 verglas (0,897), 6 fin de limitation
80 (0,907), 22 dos-d'âne (0,920).

### 4.3 Module de détection (EF3)

Même protocole pour les deux familles (splits 480/120, 3 classes, sorties
brutes, post-traitement maison, mAP@0,5 via torchmetrics) ; test touché une
seule fois.

| | YOLOv8n val | YOLOv8n **test** | Faster R-CNN val | Faster R-CNN **test** |
|---|---:|---:|---:|---:|
| mAP@0,5 | 0,862 | 0,912 | 0,886 | **0,951** |
| mAP@0,5:0,95 | 0,715 | **0,771** | 0,709 | 0,770 |
| précision | **0,926** | **0,949** | 0,871 | 0,855 |
| rappel | 0,903 | 0,945 | **0,927** | **0,974** |
| mAP prohibition | 0,782 | 0,839 | 0,801 | 0,819 |
| mAP obligation | 0,574 | 0,683 | 0,621 | 0,761 |
| mAP danger | **0,787** | **0,793** | 0,706 | 0,729 |
| params / poids | — | 3,14 M / 6,5 Mo | — | 43,27 M / 173,4 Mo |

Lecture : Faster R-CNN garde ~4 pts de mAP et ~3 pts de rappel d'avance,
mais coûte 14× plus de paramètres, 27× plus de poids et 10× plus de temps ;
YOLO est plus précis (0,949 vs 0,855). Les deux atteignent les objectifs
(mAP ≥ 0,85, rappel ≥ 0,85) → **YOLO retenu pour la chaîne embarquée**,
Faster R-CNN conservé comme référence. Le test (mAP supérieur à la
validation) confirme l'absence de surapprentissage des détecteurs.

IoU/NMS maison validés par `python metrics.py` (identiques → 1 ; disjointes →
0 ; moitié → 1/3 ; emboîtées → 1/16 ; vide → 0 ; NMS doublon supprimé,
adjacent conservé, liste vide gérée). Balayage des seuils sur la validation
(`results/det_*_val_sweep.csv`) : mAP stable entre conf 0,2 et 0,3, insensible
au seuil NMS.

### 4.4 Mesures ENF (sur le test, une seule passe)

- ENF2 : CNN 0,8 ms · YOLO 9,7 ms · Faster R-CNN 97,7 ms → cascade ≈ 10,5 ms
  (≈ 95 FPS), Tesla T4, batch 1, warm-up 20, 200/100/50 images.
- ENF3 : CNN 400 427 params / 1,62 Mo · YOLO 3,14 M / 6,49 Mo · Faster
  R-CNN 43,27 M / 173,42 Mo.
- ENF4 classification : petites vignettes (< 50 px) 0,9724 (n = 8 303) contre
  0,9709 (n = 4 327) ; sombres 0,9708 (n = 7 670) contre claires 0,9736
  (n = 4 960) → écart ≤ 0,3 pt.
- ENF4 détection (YOLO) : rappel petits panneaux (< 40 px) 0,908 (n = 153),
  moyens 0,991 (n = 106), grands 1,000 (n = 14) ; images sombres n = 4
  (non interprétable, GTSDB est de jour), claires 0,944 (n = 269).

---

## 5. Tableau de conformité

| ID | Exigence | Valeur mesurée | Objectif / seuil | Statut | Preuve |
|---|---|---|---|---|---|
| EF1 | Chaîne de données, contrôle, conversion, split | splits sauvegardés, rejouables (graine 42) ; rapport d'anomalies | découpage documenté, anomalies rapportées | Atteint | `prepare.py`, `data/splits/anomalies.txt`, `data/splits/*.csv` |
| EF2 | CNN maison vs pré-entraîné, métriques par classe | acc 0,9719 ; F1 macro 0,9511 ; P/R/F1 des 43 classes | même protocole, métriques par classe | Atteint | `results/cls_*_val.json`, `results/test_final.json`, `results/test_confusion_cnn.png` |
| EF3 | 1 étage vs 2 étages, même protocole | YOLO mAP 0,912 ; FRCNN mAP 0,951 (test) | 2 familles comparées | Atteint | `det.py`, `results/det_*_val*.csv`, `results/test_final.json` |
| EF4 | Post-traitement + JSON par image | 300 JSON (boîtes, classes, scores, indicateur métier) ; seuils 0,30/0,45 | JSON par image, seuils justifiés | Atteint | `results/json/`, `results/det_*_val_sweep.csv`, `metrics.py` |
| EF5 | Démonstrateur | CLI + interface Gradio ; image annotée + JSON | image, image annotée, sortie métier | Atteint | `demo.py`, `results/demo/00605.json`, `00605_annotee.jpg` |
| ENF1 | Performance métier | classif. acc 0,9719, F1 0,9511 ; détection mAP 0,912, rappel 0,945 | acc ≥ 0,97, F1 ≥ 0,95 ; mAP ≥ 0,85, rappel ≥ 0,85 | Atteint | `results/test_final.json` |
| ENF2 | Vitesse | cascade 10,5 ms/img ; CNN 0,8 ms ; YOLO 9,7 ms | ≤ 50 ms/img | Atteint | `results/test_final.json` |
| ENF3 | Légèreté | CNN 1,62 Mo ; YOLO 6,49 Mo | CNN ≤ 5 Mo ; détecteur ≤ 10 Mo | Atteint (FRCNN 173,4 Mo = référence non embarquée) | `results/test_final.json` |
| ENF4 | Robustesse | classif. écart ≤ 0,3 pt ; détection petits 0,908 vs 0,991 moyens | écart ≤ 10 pts | Atteint (volet éclairage détection : n = 4, non interprétable) | `results/test_final.json` |
| ENF5 | Intégrité de l'évaluation | test touché 1 fois (`final.py`) ; sélection et seuils sur val | aucun réglage sur le test | Atteint | `final.py`, `data/splits/` |
| ENF6 | Reproductibilité | code, README, requirements, graines 42, splits, poids livrés | exécutable et reproductible | Atteint | dépôt GitHub, Drive, `README.md` |

---

## 6. Analyse des erreurs

**Classification** (matrice `results/test_confusion_cnn.png`) :

| Cause | Exemples | Interprétation |
|---|---|---|
| Pictogrammes très similaires | 21 double virage (F1 0,667) ↔ virages gauche/droite ; 39 keep left ↔ keep right ; 6 fin de limitation 80 ↔ limitations 80/100 | confusion entre formes globalement identiques |
| Instance difficile (petite, sombre, floue, partiellement occultée) | 27 piétons (rappel 0,500) : rappel faible malgré précision 0,968 → panneaux peu visibles | le modèle ne « voit » pas ces panneaux, ne les confond pas |
| Classes proches de forme triangulaire | 30 verglas (0,897), 22 dos-d'âne (0,920) | confusion entre panneaux de danger |

**Détection** :

- Classe **obligation** la plus faible (mAP 0,683) : seulement 89 boîtes
  d'entraînement et 25 de validation, panneaux bleus souvent petits.
- **Petits panneaux** : rappel 0,908 (< 40 px) contre 0,991 (40–80 px) →
  erreurs dus à la résolution.
- Exemple concret (image de test 00605) : deux panneaux 70 détectés ; le
  second, à score détecteur 0,898, n'a qu'une probabilité classifieur de
  0,532 → incertitude du classifieur sur une vignette limite, illustrant le
  besoin d'un seuil de confiance combiné.
- Volet éclairage : seul 4 boîtes dans le sous-ensemble sombre (images de
  jour) → impossible d'évaluer la robustesse à la luminosité en détection.

---

## 7. Limites et recommandations

**Limites**

1. Split GTSRB aléatoire : fuite de pistes entre train et validation →
   validation optimiste ; le test officiel (97,19 %) est la référence.
2. GTSDB est petit (600 images d'entraînement, 939 boîtes utiles) et
   uniquement de jour ; pas de nuit, pluie ou neige.
3. La cascade détecteur → classifieur n'est pas évaluée de bout en bout :
   les 97,19 % portent sur des vignettes GTSRB propres, pas sur des
   recadrages issus du détecteur.
4. Détection limitée à 3 super-classes ; la finesse (43 classes) repose sur
   le classifieur, non mesurée sur GTSDB.
5. Marge faible sur l'objectif ENF1 classification (acc 0,9719 vs 0,97 ;
   F1 macro 0,9511 vs 0,95) ; classes faibles : piétons, double virage,
   keep left.
6. FRCNN (meilleur mAP) exclu de la chaîne embarquée pour sa taille et sa
   latence.

**Recommandations pour une mise en production**

1. Constituer un jeu de validation **par piste** (GTSRB) et un jeu de
   détection plus large (conditions nocturnes, pluie, vue embarquée réelle).
2. Évaluer la cascade de bout en bout sur GTSDB (accord boîte → classe) et
   ajouter un seuil sur la probabilité du classifieur (probabilité 0,532).
3. Choisir le seuil de confiance selon le besoin (rappel prioritaire pour
   l'ADAS) : 0,20 augmente le rappel détection à 0,944 en validation.
4. Quantifier/mettre en production avec ONNX + éventuellement quantification
   INT8 pour réduire la latence (cible < 5 ms/image).
5. Ajouter une temporisation temporelle (plusieurs images consécutives) pour
   la lecture de la vitesse limite avant affichage.
6. Surveillance en exploitation : suivi des scores bas et des classes
   faibles (piétons, double virage, keep left).