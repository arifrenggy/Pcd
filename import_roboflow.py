"""Impor ekspor Roboflow (format folder per kelas ATAU _classes.csv) -> dataset/{train,val,test}/<kelas>/
Pemakaian:  python import_roboflow.py "D:\\Pengolahan Citra Digital\\Fabric Classification.v2" """
import csv, shutil, sys
from pathlib import Path
from core.lbp_knn import EXTS

ALIASES = {"wool": "wool", "wol": "wool", "silk": "silk", "sutra": "silk", "denim": "denim", "jeans": "denim",
           "cotton": "cotton", "katun": "cotton", "polyester": "polyester"}   # tambah alias bila nama kelas Anda berbeda
SPLITS = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}

def norm(name):
    return ALIASES.get(name.strip().lower().replace("-", "").replace("_", "").replace(" ", ""))

def is_one(v):
    try: return float(v) == 1
    except ValueError: return False

def main():
    if len(sys.argv) < 2: sys.exit('Pakai: python import_roboflow.py "<folder dataset>"')
    src, out = Path(sys.argv[1]), Path("dataset")
    if not src.is_dir(): sys.exit(f"Folder tidak ditemukan: {src}")
    if out.exists(): shutil.rmtree(out)
    count, skipped = {}, {}
    for d in sorted(src.iterdir()):
        if not d.is_dir() or d.name.lower() not in SPLITS: continue
        split, items, csvf = SPLITS[d.name.lower()], [], d / "_classes.csv"
        if csvf.exists():
            with open(csvf, newline="", encoding="utf-8-sig") as f:
                rd = csv.reader(f); head = [h.strip() for h in next(rd)]
                for row in rd:
                    hit = [head[i] for i, v in enumerate(row) if i > 0 and is_one(v)]
                    if hit: items.append((d / row[0].strip(), hit[0]))
        else:
            for sub in d.iterdir():
                if sub.is_dir(): items += [(p, sub.name) for p in sub.iterdir()]
        for p, raw in items:
            c = norm(raw)
            if c is None: skipped[raw] = skipped.get(raw, 0) + 1; continue
            if p.suffix.lower() not in EXTS or not p.exists(): continue
            dest = out / split / c; dest.mkdir(parents=True, exist_ok=True); shutil.copy(p, dest / p.name)
            count[(split, c)] = count.get((split, c), 0) + 1
    print("Jumlah gambar per split dan kelas:")
    for k in sorted(count): print(f"  {k[0]:6s} {k[1]:10s} {count[k]}")
    if skipped: print("\nKelas TIDAK dikenali dan dilewati:", skipped, "\n-> tambahkan ke ALIASES di import_roboflow.py bila ini salah satu dari 5 kain.")
    if not count: print("Tidak ada gambar terimpor. Periksa struktur folder train/valid/test.")
    else: print("\nSelesai. Lanjut: python train.py")

if __name__ == "__main__": main()
