"""EF1 : controle qualite des annotations + split fige + conversion YOLO.

Usage : python prepare.py
Sorties dans data/splits/ (sur Drive) :
  gtsrb_train.csv, gtsrb_val.csv, gtsrb_test.csv        (colonnes GTSRB d'origine)
  gtsdb_train.csv, gtsdb_val.csv, gtsdb_test.csv        (image,x1,y1,x2,y2,cls,super)
  gtsdb_{train,val,test}_images.txt                     (toutes les images, meme sans panneau)
  anomalies.txt                                         (rapport d'anomalies)
  yolo.yaml, yolo_train.txt, yolo_val.txt               (pour Ultralytics)
  + labels YOLO "00000.txt" ecrits a cote des images GTSDB (train et val seulement)
"""
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from config import GTSRB, GTSDB, SPLITS, SEED, VAL_RATIO, VAL_RATIO_DET, SUPER

SPLITS.mkdir(parents=True, exist_ok=True)
LOG = []


def log(s):
    print(s)
    LOG.append(s)


def gtsrb():
    tr = pd.read_csv(GTSRB / "Train.csv")
    te = pd.read_csv(GTSRB / "Test.csv")
    assert "ClassId" in te.columns, "Test.csv doit contenir ClassId"
    for df in (tr, te):
        df["Path"] = df["Path"].str.lstrip("/")
    log(f"[GTSRB] Train.csv : {len(tr)} lignes | Test.csv : {len(te)} lignes | {tr.ClassId.nunique()} classes")

    def clean(df, name):
        n0 = len(df)
        dup = int(df.duplicated(subset="Path").sum())
        df = df.drop_duplicates(subset="Path").reset_index(drop=True)
        bad = ((df["Roi.X1"] < 0) | (df["Roi.Y1"] < 0) |
               (df["Roi.X2"] > df["Width"]) | (df["Roi.Y2"] > df["Height"]) |
               (df["Roi.X2"] <= df["Roi.X1"]) | (df["Roi.Y2"] <= df["Roi.Y1"]))
        log(f"[GTSRB] {name} : {n0} lignes, doublons={dup}, boites invalides/hors image={int(bad.sum())}")
        return df[~bad].reset_index(drop=True)

    tr = clean(tr, "train")
    te = clean(te, "test")

    tr, va = train_test_split(tr, test_size=VAL_RATIO, stratify=tr["ClassId"], random_state=SEED)
    tr.to_csv(SPLITS / "gtsrb_train.csv", index=False)
    va.to_csv(SPLITS / "gtsrb_val.csv", index=False)
    te.to_csv(SPLITS / "gtsrb_test.csv", index=False)
    log(f"[GTSRB] split : train={len(tr)}, val={len(va)}, test={len(te)} ; classes dans val : {va.ClassId.nunique()}/43")


def gtsdb():
    gt_path = next(GTSDB.rglob("gt.txt"))
    img_dir = next(GTSDB.rglob("00000.ppm")).parent
    files = [f"{i:05d}.ppm" for i in range(900) if (img_dir / f"{i:05d}.ppm").exists()]
    if len(files) != 900:
        log(f"[GTSDB] ATTENTION : {len(files)} images sur 900 trouvees")
    W, H = Image.open(img_dir / files[0]).size
    log(f"[GTSDB] images : {img_dir} ({len(files)}) | taille {W}x{H} | gt : {gt_path}")

    df = pd.read_csv(gt_path, sep=";", header=None,
                     names=["image", "x1", "y1", "x2", "y2", "cls"])
    df["image"] = df["image"].astype(str).str.strip()
    df = df[pd.to_numeric(df["x1"], errors="coerce").notna()].reset_index(drop=True)  # retire un eventuel en-tete
    for c in ["x1", "y1", "x2", "y2", "cls"]:
        df[c] = df[c].astype(int)
    log(f"[GTSDB] gt.txt : {len(df)} boites, {df.image.nunique()} images annotees, "
        f"{len(files) - df.image.nunique()} images sans panneau")

    n0 = len(df)
    bad = ((df["x1"] < 0) | (df["y1"] < 0) | (df["x2"] > W) | (df["y2"] > H) |
           (df["x2"] <= df["x1"]) | (df["y2"] <= df["y1"]))
    n_bad = int(bad.sum())
    df = df[~bad]
    n_hors = int(((df["cls"] < 0) | (df["cls"] > 42)).sum())
    df = df[(df["cls"] >= 0) & (df["cls"] <= 42)]
    n_other = int((~df["cls"].isin(SUPER)).sum())          # classes "other" hors des 3 categories
    df = df[df["cls"].isin(SUPER)]
    n_dup = int(df.duplicated(subset=["image", "x1", "y1", "x2", "y2"]).sum())
    df = df.drop_duplicates(subset=["image", "x1", "y1", "x2", "y2"])
    tiny = ((df["x2"] - df["x1"]) < 4) | ((df["y2"] - df["y1"]) < 4)
    n_tiny = int(tiny.sum())
    df = df[~tiny]
    n_missing = int((~df["image"].isin(files)).sum())
    df = df[df["image"].isin(files)].reset_index(drop=True)
    df["super"] = df["cls"].map(SUPER)
    log(f"[GTSDB] anomalies : {n0} boites au depart -> hors image/invalides={n_bad}, classes hors 0-42={n_hors}, "
        f"classes 'other' ignorees={n_other}, doublons={n_dup}, <4px={n_tiny}, image absente={n_missing}")

    # split officiel : 00000-00599 train (puis 80/20 train/val), 00600-00899 test
    test_imgs = [f for f in files if int(f[:5]) >= 600]
    pool = [f for f in files if int(f[:5]) < 600]
    tr_imgs, va_imgs = train_test_split(pool, test_size=VAL_RATIO_DET, random_state=SEED)
    sets = {"train": tr_imgs, "val": va_imgs, "test": test_imgs}

    for name, imgs in sets.items():
        (SPLITS / f"gtsdb_{name}_images.txt").write_text("\n".join(sorted(imgs)))
        sub = df[df["image"].isin(imgs)]
        sub.to_csv(SPLITS / f"gtsdb_{name}.csv", index=False)
        log(f"[GTSDB] {name} : {len(imgs)} images, {len(sub)} boites, "
            f"super-classes {sub.super.value_counts().sort_index().to_dict()}")

    # --- YOLO : Ultralytics n'accepte pas les .ppm -> JPEG (q=95) + labels .txt ---
    yolo_dir = GTSDB / "yolo"
    for name in ("train", "val"):
        (yolo_dir / "images" / name).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / name).mkdir(parents=True, exist_ok=True)
        for img in sets[name]:
            Image.open(img_dir / img).convert("RGB").save(
                yolo_dir / "images" / name / img.replace(".ppm", ".jpg"), quality=95)
            lines = []
            for _, r in df[df["image"] == img].iterrows():
                lines.append(f"{int(r.super) - 1} "
                             f"{((r.x1 + r.x2) / 2) / W:.6f} {((r.y1 + r.y2) / 2) / H:.6f} "
                             f"{(r.x2 - r.x1) / W:.6f} {(r.y2 - r.y1) / H:.6f}")
            (yolo_dir / "labels" / name / img.replace(".ppm", ".txt")).write_text("\n".join(lines))

    (SPLITS / "yolo.yaml").write_text(
        f"path: {yolo_dir}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: prohibitory\n  1: mandatory\n  2: danger\n"
    )
    (SPLITS / "yolo.yaml").write_text(
        f"path: {img_dir}\n"
        f"train: {SPLITS / 'yolo_train.txt'}\n"
        f"val: {SPLITS / 'yolo_val.txt'}\n"
        "names:\n  0: prohibitory\n  1: mandatory\n  2: danger\n"
    )


if __name__ == "__main__":
    gtsrb()
    gtsdb()
    (SPLITS / "anomalies.txt").write_text("\n".join(LOG))
    print("\nRapport ecrit :", SPLITS / "anomalies.txt")