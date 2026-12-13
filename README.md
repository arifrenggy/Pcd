# Klasifikasi Jenis Kain — LBP + KNN (Citra Digital)

Aplikasi web Flask untuk mengklasifikasikan jenis kain dari foto tekstur menggunakan
**Local Binary Pattern (LBP)** sebagai ekstraksi fitur tekstur dan
**K-Nearest Neighbors (KNN)** sebagai pengklasifikasi. Dibuat untuk mata kuliah
**Citra Digital** — tanpa CNN, seluruh pipeline pengolahan citra klasik dan dapat
dijelaskan langkah demi langkah.

## Kelas kain

| Kelas | Keterangan |
|---|---|
| `wool` | Wol |
| `silk` | Sutra |
| `denim` | Denim |
| `cotton` | Katun |
| `polyester` | Poliester |

## Pipeline

```
Foto kain
  → resize 200×200
  → grayscale
  → LBP uniform multi-skala (P=8,R=1 dan P=16,R=2)
  → histogram global + grid wilayah 2×2 (transformasi akar kuadrat)
  → KNN (jarak Euclidean, voting mayoritas)
  → label kain + keyakinan (suara kelas pemenang / K)
```

Gambar yang hampir tanpa tekstur, atau yang jarak tetangga terdekatnya jauh
melebihi sebaran data latih, ditolak sebagai "tidak dikenali" (heuristik,
bukan jaminan menolak semua gambar non-kain).

## Hasil evaluasi model saat ini

Model dilatih pada dataset nyata (sumber Roboflow, lihat bagian Dataset) dengan
preset fitur `multi_sqrt` dan K terbaik **3** yang dipilih dari akurasi validasi.

| Split | Jumlah gambar |
|---|---:|
| Train | 3.122 |
| Validasi | 279 |
| Test | 277 |

| Metrik (test) | Nilai |
|---|---:|
| Akurasi | **54,15%** |
| Precision macro | 56,46% |
| Recall macro | 53,52% |
| F1 macro | 53,67% |

Detail per kelas dan confusion matrix ada di [`model/metrics.json`](model/metrics.json),
dan analisis gambar yang salah klasifikasi ada di [`reports/errors.html`](reports/errors.html).
Angka ini dilaporkan apa adanya: LBP+KNN adalah baseline klasik, dan kelas yang
teksturnya mirip (mis. katun vs poliester) memang sulit dibedakan hanya dari tekstur.

## Struktur proyek

```
app.py                  Aplikasi web Flask (dashboard, klasifikasi, evaluasi, riwayat, info kain)
train.py                Tuning K di validasi + evaluasi akhir di test
tune_features.py        Pemilihan preset fitur dari data validasi
analyze_errors.py       Laporan gambar salah klasifikasi -> reports/errors.html
prepare_dataset.py      Dedup, penyeimbangan kelas, split stratified 70/15/15
split_grouped.py        Split per kelompok sumber (anti kebocoran antar-split)
import_roboflow.py      Impor dataset Roboflow ke struktur dataset/
make_demo_dataset.py    Dataset SINTETIS, hanya untuk uji pipeline (bukan kain asli)
core/lbp_knn.py         Ekstraksi fitur LBP + prediksi KNN
core/fabric_info.py     Informasi & rekomendasi penggunaan tiap jenis kain
templates/ static/      Antarmuka web
model/metrics.json      Hasil evaluasi model terlatih
```

## Instalasi

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Dependensi: Flask, OpenCV (headless), NumPy, scikit-learn, joblib.

## Dataset

Dataset gambar (±8.000 foto, 78 MB) dan model terlatih `model/model.joblib`
(38 MB) **tidak disimpan di repo ini** agar repo tetap ringan; keduanya ada di
arsip `fabric_app.zip` pada folder Google Drive **Tugas-citra-digital**.
Untuk menjalankan aplikasi dengan model yang sudah terlatih, salin
`model/model.joblib` dari arsip tersebut ke folder `model/`.

Untuk melatih ulang dari dataset Roboflow:

```bash
python import_roboflow.py "<folder dataset Roboflow>"   # -> dataset/ (5 kelas)
python split_grouped.py --src dataset --out dataset_split
python tune_features.py --data dataset_split            # pilih fitur dari VALIDASI
python train.py --preset <terbaik> --data dataset_split
python analyze_errors.py --data dataset_split
```

Atau dari foto sendiri: letakkan foto di `raw_dataset/wool|silk|denim|cotton|polyester/`
(disarankan ≥100 per kelas, seimbang, bervariasi warna/pola/cahaya/sudut), lalu:

```bash
python prepare_dataset.py
python train.py
```

Demo cepat dengan data sintetis (bukan kain asli, hanya uji pipeline):

```bash
python make_demo_dataset.py && python prepare_dataset.py && python train.py --source synthetic
```

## Menjalankan aplikasi

```bash
python app.py        # http://127.0.0.1:5000
```

Fitur web: unggah foto kain, lihat citra asli/grayscale/LBP, hasil klasifikasi
beserta keyakinan, halaman evaluasi model, riwayat klasifikasi (SQLite), dan
halaman informasi tiap jenis kain.

## Catatan metodologi

- K (3, 5, 7, 9, 11) dipilih dari akurasi **validasi**; data test hanya dipakai
  sekali untuk laporan akhir.
- Split dilakukan per kelompok sumber foto agar gambar dari potongan kain yang
  sama tidak bocor antar-split (`split_grouped.py`).
- Keyakinan = suara kelas pemenang / K. Ini bukan probabilitas terkalibrasi.
- Rekomendasi penggunaan kain berasal dari `core/fabric_info.py`, terpisah dari
  proses klasifikasi.
- Atur `SECRET_KEY` lewat environment variable di produksi dan jangan jalankan
  mode debug di server publik.
