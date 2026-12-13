"""Simpan gambar yang salah prediksi + tetangga terdekatnya ke reports/ dan buat reports/errors.html.
 python analyze_errors.py [--data dataset] [--split test]
Dipakai untuk memeriksa label keliru dan memahami pasangan kelas yang tertukar (bukan untuk memilih parameter)."""
import argparse, html, joblib, shutil
from collections import Counter
from pathlib import Path
from core.lbp_knn import CLASSES, EXTS, extract, knn_predict, read_image

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="dataset"); ap.add_argument("--split", default="test"); a = ap.parse_args()
m = joblib.load("model/model.joblib"); out = Path("reports"); shutil.rmtree(out, ignore_errors=True); (out / "img").mkdir(parents=True)
rows, pairs, total = [], Counter(), 0
for c in CLASSES:
    for p in sorted((Path(a.data) / a.split / c).glob("*")):
        if p.suffix.lower() not in EXTS: continue
        im = read_image(str(p))
        if im is None: continue
        total += 1; r = knn_predict(m, extract(im, m.get("cfg"))[0])
        if r["pred"] != c:
            pairs[(c, r["pred"])] += 1
            nn = Path(m["paths"][r["idx"][0]]) if "paths" in m else None
            f = f"{len(rows):03d}_{c}_jadi_{r['pred']}{p.suffix}"; shutil.copy(p, out / "img" / f)
            fn = ""
            if nn and nn.exists(): fn = f"{len(rows):03d}_nn_{nn.parent.name}{nn.suffix}"; shutil.copy(nn, out / "img" / fn)
            rows.append((f, fn, c, r["pred"], r["votes"], r["confidence"], r["nearest"], nn.parent.name if nn else "-"))
rows.sort(key=lambda x: -x[5])
cards = "".join(f'<div class="c{" s" if r[5] >= .8 else ""}"><img src="img/{r[0]}"><p><b>Aktual: {r[2]}</b><br>Prediksi: {r[3]} ({r[5]*100:.0f}%)<br>Suara: {html.escape(str(r[4]))}<br>Tetangga terdekat: {r[7]} (jarak {r[6]:.3f})</p>' + (f'<img src="img/{r[1]}" title="tetangga terdekat di data latih">' if r[1] else "") + "</div>" for r in rows)
(out / "errors.html").write_text(f'<meta charset="utf-8"><style>body{{font:14px sans-serif;margin:20px}}.c{{display:inline-block;width:240px;margin:6px;padding:8px;border:1px solid #ccd;vertical-align:top}}.s{{border:2px solid #c33}}img{{width:110px;height:110px;object-fit:cover;margin:2px}}</style><h2>Salah prediksi: {len(rows)} dari {total} ({a.split})</h2><p>Bingkai merah = prediksi salah dengan keyakinan tinggi (&ge;80%): periksa apakah label aslinya keliru atau fotonya ambigu. Gambar kecil kanan = tetangga terdekat di data latih.</p>{cards}', encoding="utf-8")
print(f"Salah: {len(rows)} dari {total} ({100 - 100 * len(rows) / max(total, 1):.1f}% benar)\nPasangan tertukar terbanyak (aktual -> prediksi):")
for (x, y), n in pairs.most_common(8): print(f"  {x:10s} -> {y:10s} {n}")
print(f"Yakin tapi salah (>=80%): {sum(r[5] >= .8 for r in rows)}\nBuka: reports/errors.html")
