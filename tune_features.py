"""Uji konfigurasi fitur LBP memakai data VALIDASI saja (data uji tidak disentuh).
  python tune_features.py [--data dataset]   lalu   python train.py --preset <terbaik>
Bagian 2 menguji pembobotan jarak, standardisasi, dan PCA pada preset terbaik (hanya informasi; tidak dipakai aplikasi)."""
import argparse, numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from core.lbp_knn import CLASSES, EXTS, PRESETS, extract, read_image

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="dataset"); DATA = ap.parse_args().data
KS = (3, 5, 7, 9, 11)

def load(split):
    ims, y = [], []
    for c in CLASSES:
        for p in sorted((Path(DATA) / split / c).glob("*")):
            if p.suffix.lower() in EXTS:
                im = read_image(str(p))
                if im is not None: ims.append(im); y.append(c)
    return ims, np.array(y)

def best_k(Xtr, ytr, Xva, yva, **kw):
    r = {k: accuracy_score(yva, KNeighborsClassifier(n_neighbors=k, **kw).fit(Xtr, ytr).predict(Xva)) for k in KS}
    k = max(r, key=lambda k: (r[k], -k)); return k, r[k]

tr, ytr = load("train"); va, yva = load("val")
print(f"train={len(tr)} val={len(va)}\n\n[1] Konfigurasi fitur (voting mayoritas, Euclidean)\n{'preset':18s} {'dim':>5s} {'K':>3s} {'akurasi val':>12s}")
best, feats = None, {}
for name, cfg in PRESETS.items():
    Xtr = np.array([extract(i, cfg)[0] for i in tr]); Xva = np.array([extract(i, cfg)[0] for i in va])
    k, acc = best_k(Xtr, ytr, Xva, yva); feats[name] = (Xtr, Xva)
    print(f"{name:18s} {Xtr.shape[1]:5d} {k:3d} {acc:12.4f}", flush=True)
    if best is None or acc > best[0]: best = (acc, name)
Xtr, Xva = feats[best[1]]
print(f"\n[2] Variasi klasifikasi pada preset terbaik ({best[1]}), informasi saja\n{'pengaturan':24s} {'K':>3s} {'akurasi val':>12s}")
for label, post in [("tanpa tambahan", None), ("standardisasi", StandardScaler()), ("PCA 95% varians", PCA(0.95, random_state=0))]:
    A, B = (Xtr, Xva) if post is None else (post.fit_transform(Xtr), post.transform(Xva))
    for w in ("uniform", "distance"):
        k, acc = best_k(A, ytr, B, yva, weights=w); print(f"{label + ' / ' + w:24s} {k:3d} {acc:12.4f}")
print(f"\nSelisih 1-3 poin pada data validasi sekecil ini bisa hanya derau (1 gambar = {100/len(va):.2f} poin).")
print(f"Terbaik di validasi: {best[1]}  ->  python train.py --preset {best[1]}" + ("" if DATA == "dataset" else f" --data {DATA}"))
