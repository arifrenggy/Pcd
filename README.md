# Klasifikasi Jenis Kain: LBP + KNN (Flask)

Lima kelas: wool, silk, denim, cotton, polyester. Pipeline: resize 200x200 -> grayscale -> uniform LBP (P=8, R=1; histogram global + 2x2 wilayah) -> KNN (Euclidean, voting mayoritas). Tanpa CNN, tanpa hasil acak.

## Struktur
app.py (web) | train.py (tuning K di validasi, evaluasi test) | prepare_dataset.py (dedup, balance, split 70/15/15 stratified)
make_demo_dataset.py (SINTETIS, hanya uji pipeline) | core/ (lbp_knn.py, fabric_info.py) | templates/ static/ | model/ instance/ (SQLite)

## Instalasi
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Dataset NYATA (wajib untuk penelitian)
Letakkan foto di `raw_dataset/wool|silk|denim|cotton|polyester/` (disarankan >=100 per kelas, jumlah seimbang, variasi warna, pola,
ketebalan, cahaya, sudut, dan jarak). Gunakan foto milik sendiri atau dataset berlisensi (mis. Kaggle "Fabric/Textile" -- periksa lisensi dan labelnya).
    python prepare_dataset.py
    python train.py
`prepare_dataset.py` membuang duplikat (md5 + difference hash), menyeimbangkan kelas, lalu split stratified sehingga tidak ada gambar sama lintas split.
Untuk beberapa foto dari satu potongan kain yang sama, pisahkan manual per potongan agar tidak bocor antar-split.

## Demo cepat (data sintetis, BUKAN kain asli)
    python make_demo_dataset.py && python prepare_dataset.py && python train.py --source synthetic
Halaman Evaluasi akan menampilkan peringatan bahwa model dilatih pada data sintetis.

## Jalankan
    python app.py   ->  http://127.0.0.1:5000

## Catatan metodologi
- K (3,5,7,9,11) dipilih dari akurasi validasi; data uji hanya dipakai sekali untuk laporan akhir.
- Keyakinan = suara kelas pemenang / K. Ini bukan probabilitas terkalibrasi.
- Gambar tidak dikenali: ditolak bila (a) hampir tanpa tekstur, atau (b) jarak ke tetangga terdekat melebihi 1,5x persentil-95 jarak antar-data latih. Ini heuristik, bukan jaminan menolak semua non-kain.
- Rekomendasi penggunaan berasal dari `core/fabric_info.py`, terpisah dari klasifikasi.
- Set `SECRET_KEY` di lingkungan produksi dan jangan jalankan `debug=True` di server publik.

## Alur untuk dataset Roboflow (disarankan)
    python import_roboflow.py "<folder Fabric Classification.v2>"     # -> dataset/ (5 kelas; Cotton Mixed dan Viscose dilewati)
    python split_grouped.py --src dataset --out dataset_split         # split 70/15/15 per kelompok sumber, tanpa kebocoran
    python tune_features.py --data dataset_split                      # pilih fitur dari VALIDASI
    python train.py --preset <terbaik> --data dataset_split
    python analyze_errors.py --data dataset_split                     # -> reports/errors.html (periksa label keliru)
    python app.py
