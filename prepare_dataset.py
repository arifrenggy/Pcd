"""raw_dataset/<class>/*.jpg -> dataset/{train,val,test}/<class>/ (70/15/15, stratified, de-duplicated, balanced)."""
import hashlib, random, shutil, sys, cv2, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from core.lbp_knn import CLASSES, EXTS, read_image

RAW, OUT, SEED = Path("raw_dataset"), Path("dataset"), 42

def fingerprint(p):
    """Exact (md5) + near-duplicate (8x8 difference hash) keys."""
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    im = read_image(str(p))
    if im is None: return None, None
    g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return md5, "".join("1" if v else "0" for v in (g[:, 1:] > g[:, :-1]).ravel())

def main():
    seen, per = set(), {}
    for c in CLASSES:
        files = []
        for p in sorted((RAW / c).glob("*")):
            if p.suffix.lower() not in EXTS: continue
            md5, dh = fingerprint(p)
            if md5 is None or md5 in seen or dh in seen: continue
            seen.update([md5, dh]); files.append(p)
        per[c] = files
    n = min(len(v) for v in per.values())
    if n < 20: sys.exit(f"Minimal 20 gambar unik per kelas (sekarang minimum {n}). Isi raw_dataset/<kelas>/.")
    random.seed(SEED)
    X, y = [], []
    for c in CLASSES:
        for p in random.sample(per[c], n): X.append(p); y.append(c)   # balance classes
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
    if OUT.exists(): shutil.rmtree(OUT)
    for name, xs, ys in [("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)]:
        for p, c in zip(xs, ys):
            d = OUT / name / c; d.mkdir(parents=True, exist_ok=True); shutil.copy(p, d / p.name)
        print(name, len(xs))
    print(f"{n} gambar/kelas dipakai. Jalankan: python train.py")

if __name__ == "__main__": main()
