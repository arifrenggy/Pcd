"""Tune K on VALIDATION, then evaluate once on TEST. Saves model/model.joblib + model/metrics.json."""
import argparse, json, joblib, numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from core.lbp_knn import CLASSES, EXTS, PRESETS, extract, read_image, IMG_SIZE

ap = argparse.ArgumentParser(); ap.add_argument("--source", default="real", choices=["real", "synthetic"])
ap.add_argument("--data", default="dataset")
ap.add_argument("--preset", default="base", choices=list(PRESETS))
args = ap.parse_args(); SRC, CFG, DATA = args.source, PRESETS[args.preset], args.data

def load(split):
    X, y, P = [], [], []
    for c in CLASSES:
        for p in sorted((Path(DATA) / split / c).glob("*")):
            if p.suffix.lower() in EXTS:
                im = read_image(str(p))
                if im is not None: X.append(extract(im, CFG)[0]); y.append(c); P.append(str(p))
    return np.array(X), np.array(y), P

Xtr, ytr, Ptr = load("train"); Xva, yva, _ = load("val"); Xte, yte, _ = load("test")
if len(Xtr) == 0: raise SystemExit("Dataset kosong. Jalankan prepare_dataset.py dulu.")
ks = [3, 5, 7, 9, 11]; kres = []
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(Xtr, ytr)
    kres.append({"k": k, "val_accuracy": float(accuracy_score(yva, m.predict(Xva)))})
best = max(kres, key=lambda r: (r["val_accuracy"], -r["k"]))["k"]        # selected on validation only
final = KNeighborsClassifier(n_neighbors=best, metric="euclidean").fit(Xtr, ytr)
pred = final.predict(Xte)                                                   # test used once
p, r, f, _ = precision_recall_fscore_support(yte, pred, labels=CLASSES, zero_division=0)
pm, rm, fm, _ = precision_recall_fscore_support(yte, pred, labels=CLASSES, average="macro", zero_division=0)
# unknown-image threshold: 95th percentile of train nearest-neighbour distance (self excluded) x 1.5
from sklearn.metrics import pairwise_distances
# ambang "tidak dikenali": persentil-95 jarak val->train terdekat x 1.5 (hemat memori, tidak terpengaruh salinan augmentasi)
thr = float(np.percentile(pairwise_distances(Xva, Xtr).min(axis=1), 95) * 1.5)
joblib.dump({"X": Xtr, "y": ytr, "k": best, "ood_threshold": thr, "cfg": CFG, "paths": Ptr}, "model/model.joblib")
json.dump({
  "data_source": SRC, "best_k": best, "k_results": kres,
  "counts": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
  "params": {"preset": args.preset, "lbp_scales": str(CFG["scales"]), "grid": CFG["grid"], "sqrt": CFG["sqrt"], "clahe": CFG["clahe"], "img_size": IMG_SIZE, "metric": "euclidean"},
  "test": {"accuracy": float(accuracy_score(yte, pred)), "precision_macro": float(pm), "recall_macro": float(rm), "f1_macro": float(fm),
           "per_class": [{"class": c, "precision": float(a), "recall": float(b), "f1": float(d)} for c, a, b, d in zip(CLASSES, p, r, f)],
           "confusion_matrix": confusion_matrix(yte, pred, labels=CLASSES).tolist(), "labels": CLASSES},
}, open("model/metrics.json", "w"), indent=2)
print("K terbaik (validasi):", best, "| Akurasi test:", round(accuracy_score(yte, pred), 4))
