"""Bagi ulang 70/15/15 per KELOMPOK, supaya tidak ada kebocoran data.
 - Salinan augmentasi Roboflow (nama sama sebelum '_jpg.rf.') = satu sumber, tidak pernah terpisah antar-split.
 - Foto sumber yang hampir identik (dHash, kelas sama) digabung jadi satu kelompok (foto beruntun kain yang sama).
 - Validasi/uji: 1 gambar per sumber. Latih: semua salinan (tambahkan --no-aug untuk 1 per sumber).
 python split_grouped.py [--src dataset] [--out dataset_split] [--hamming 4] [--no-aug]"""
import argparse, random, re, shutil, cv2, numpy as np
from collections import defaultdict
from pathlib import Path
from core.lbp_knn import CLASSES, EXTS, read_image

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="dataset"); ap.add_argument("--out", default="dataset_split")
ap.add_argument("--hamming", type=int, default=4); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--no-aug", action="store_true")
a = ap.parse_args()
TARGET = {"train": .70, "val": .15, "test": .15}

def source(name):
    return re.split(r"_(?:jpg|jpeg|png|bmp|webp)\.rf\.", name, flags=re.I)[0] if ".rf." in name else Path(name).stem

def dhash(p):
    g = cv2.resize(cv2.cvtColor(read_image(str(p)), cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).ravel()

pool = defaultdict(lambda: defaultdict(list))           # kelas -> sumber -> [path]
for s in ("train", "val", "test"):
    for c in CLASSES:
        for p in sorted((Path(a.src) / s / c).glob("*")):
            if p.suffix.lower() in EXTS: pool[c][source(p.name)].append(p)
random.seed(a.seed); plan, cross = {}, 0
hashes = {}
for c in CLASSES:
    srcs = sorted(pool[c]); H = np.array([dhash(pool[c][s][0]) for s in srcs]); hashes[c] = (srcs, H)
    parent = list(range(len(srcs)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    D = (H[:, None, :] != H[None, :, :]).sum(-1)
    for i, j in zip(*np.where(np.triu(D <= a.hamming, 1))): parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, s in enumerate(srcs): groups[find(i)].append(s)
    gl = list(groups.values()); random.shuffle(gl); gl.sort(key=len, reverse=True)   # kelompok besar dulu
    got, n = {k: 0 for k in TARGET}, len(srcs)
    for g in gl:
        k = max(TARGET, key=lambda k: TARGET[k] * n - got[k]); got[k] += len(g)
        for s in g: plan[(c, s)] = k
    big = max(len(g) for g in gl)
    print(f"{c:10s} sumber={n:4d} kelompok={len(gl):4d} kelompok terbesar={big}" + ("  <- besar, pertimbangkan --hamming lebih kecil" if big > .05 * n else ""))
# konflik label: sumber hampir identik tetapi kelas berbeda
allk = [(c, s) for c in CLASSES for s in hashes[c][0]]; AH = np.array([h for c in CLASSES for h in hashes[c][1]]); cc = np.array([c for c, _ in allk])
Dall = (AH[:, None, :] != AH[None, :, :]).sum(-1); i, j = np.where(np.triu((Dall <= 2) & (cc[:, None] != cc[None, :]), 1))
print(f"\nPasangan sumber hampir identik tetapi BEDA kelas: {len(i)} (kemungkinan label keliru atau foto polos yang mirip). Contoh:")
for x, y in list(zip(i, j))[:8]: print("  ", allk[x], "<->", allk[y])
if Path(a.out).exists(): shutil.rmtree(a.out)
cnt = defaultdict(int)
for (c, s), k in plan.items():
    files = pool[c][s] if (k == "train" and not a.no_aug) else pool[c][s][:1]
    for p in files:
        d = Path(a.out) / k / c; d.mkdir(parents=True, exist_ok=True); shutil.copy(p, d / p.name); cnt[(k, c)] += 1
print(f"\nHasil ke '{a.out}' (gambar per split):")
for k in TARGET: print(f"  {k:5s}", {c: cnt[(k, c)] for c in CLASSES})
print(f"\nLanjut: python tune_features.py --data {a.out}")
