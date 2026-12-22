# Note de cadrage — RoadSign

Module : Vision par ordinateur avancée avec réseaux de neurones profonds — 2026-2027
Sujet C : RoadSign — client : équipementier d'aide à la conduite (ADAS)
Équipe : Mohamed Amine Bensaid - Badr Amail - Youssef Bellout

## 1. Besoin reformulé

Le client veut, pour chaque image d'une caméra embarquée, une liste des panneaux
présents (position, classe, score) et une indication métier exploitable : la
vitesse limite lue. Contraintes implicites du domaine ADAS : système léger,
capable de tourner à cadence vidéo sur un calculateur embarqué, et sans erreur
systématique de reconnaissance des panneaux de vitesse.

Besoin formulé en une phrase : « À partir d'une image routière, localiser tous
les panneaux, reconnaître leur type parmi 43 classes et en déduire la vitesse
limite applicable, avec un mAP@0,5 ≥ 0,85, un rappel ≥ 0,85 et une chaîne
~10 ms/image sur GPU. »

## 2. Données

Deux jeux publics allemands, rôles distincts.

| | GTSRB (classification) | GTSDB (détection) |
|---|---|---|
| Images | 39 209 train + 12 630 test officiel | 900 images 1360×800 (600 train / 300 test officiel) |
| Classes | 43 types de panneaux | 43 classes d'origine + « other » |
| Annotations | CSV (Width, Height, Roi.*, ClassId, Path) | `gt.txt` : image ; x1 ; y1 ; x2 ; y2 ; classe |
| Taille des objets | vignettes 15×15 à 250×250 px | panneaux 16 à 128 px |
| Rôle dans le projet | entraîner/évaluer le classifieur 43 classes | entraîner/évaluer les détecteurs (3 super-classes) |

Contrôles qualité (`prepare.py`, rapport complet dans `data/splits/anomalies.txt`) :

- GTSRB : 0 doublon, 0 boîte invalide ou hors image (train et test).
  Découpage train/validation stratifié (graine 42) : 33 327 / 5 882 ;
  les 43 classes sont présentes dans les deux ensembles.
- GTSDB : 1 213 boîtes sur 741 images annotées ; 159 images sans panneau
  (conservées : elles comptent pour la précision). 0 boîte hors image,
  0 doublon, 0 boîte < 4 px, 0 classe hors 0–42.
- 274 boîtes (22,6 %) appartiennent à des classes hors des 3 catégories du
  benchmark (« other ») : **ignorées** et comptées dans le rapport.
  Restent **939 boîtes utiles** : 542 (train, 480 images) + 124 (val, 120
  images) + 273 (test, 300 images).
- Répartition des 3 super-classes retenues : prohibitory 59,3 %, danger 23,3 %,
  mandatory 17,4 %.
- Anomalie détectée : deux fichiers `gt.txt` circulent pour GTSDB. Celui
  téléchargé séparément ne couvre que 506 images (852 boîtes) et laisse le
  test vide ; le `gt.txt` complet (1 213 boîtes, 741 images) est celui du zip
  FullIJCNN2013. Le contrôle qualité l'a détecté (test : 0 boîte) et le bon
  fichier a été retenu.

Conversion de formats : GTSDB est converti en annotations YOLO normalisées
(3 super-classes) et en JPEG q=95 pour l'entraînement YOLO (Ultralytics
n'accepte pas le format PPM d'origine). L'évaluation reste faite sur les
images PPM d'origine.

## 3. Protocole d'évaluation et gel du test

- Découpage **sauvegardé et rejouable** (`prepare.py`, graine 42),
  fichier par fichier (`data/splits/*.csv`, `*_images.txt`).
- **Test GTSRB** = `Test.csv` officiel (12 630 images).
  **Test GTSDB** = images 00600–00899 (300 images, 273 boîtes).
  Ces ensembles ne servent **jamais** à l'entraînement, au choix du modèle
  ni au réglage des seuils.
- Sélection des modèles **sur la validation uniquement** : CNN comparé au
  pré-entraîné et aux 5 runs d'expériences ; détecteurs comparés sur la Val.
- Seuils de post-traitement (confiance 0,30 ; NMS 0,45) choisis par balayage
  sur la validation (`results/det_*_val_sweep.csv`).
- Test évalué **une seule fois**, par `final.py`, à la fin.
- Métriques : classification = accuracy, F1 macro, précision/rappel/F1 par
  classe, matrice de confusion ; détection = mAP@0,5 (torchmetrics), précision,
  rappel, mAP par classe ; IoU et NMS implémentés par l'équipe (`metrics.py`)
  et validés par cas de test.

Objectifs chiffrés proposés (soumis à validation en revue de conception) :

| Exigence | Objectif proposé |
|---|---|
| ENF1 classification | accuracy ≥ 0,97 ; F1 macro ≥ 0,95 ; rappel minimal par classe ≥ 0,90 |
| ENF1 détection | mAP@0,5 ≥ 0,85 ; rappel ≥ 0,85 |
| ENF2 vitesse | cascade ≤ 50 ms/image (≥ 20 FPS) sur T4 |
| ENF3 légèreté | classifieur ≤ 5 Mo ; détecteur embarqué ≤ 10 Mo |
| ENF4 robustesse | écart de performance ≤ 10 pts sur sous-ensembles (petits objets, faible luminance) |

## 4. Risques identifiés et parades

| Risque | Impact | Parade |
|---|---|---|
| GTSDB très petit (600 images d'entraînement) | surapprentissage | backbones pré-entraînés (COCO / ImageNet), sélection sur val |
| 43 classes en détection (certaines < 10 boîtes) | mAP inexploitable | détecter 3 super-classes, les 43 classes par la cascade classifieur |
| Déséquilibre des classes (mandatory 17 %) | mAP faible sur classe rare | métriques par classe, interprétation dédiée |
| Format PPM refusé par Ultralytics | entraînement YOLO impossible | conversion JPEG pour l'entraînement uniquement |
| GTSRB organisé en pistes (~30 images d'un même panneau) | validation optimiste | split aléatoire assumé ; le test officiel est la référence, écart documenté |
| Délai très court (3 jours) | retard | code minimaliste, entraînement T4, rédaction en parallèle |
| Ambiguïté des annotations GTSDB (deux `gt.txt`) | test vide | contrôle qualité automatisé (rapport d'anomalies) |

## 5. Répartition des rôles

- **M1** : données, contrôles qualité, split, baseline classique, classifieur CNN.
- **M2** : détection (YOLO, Faster R-CNN), IoU/NMS.
- **M3** : post-traitement, sortie métier, démonstrateur, évaluation finale, rapport.
- **Tous** : relecture croisée et maîtrise de la chaîne complète (recette
  individuelle).