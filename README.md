# Analisis Sentimen Ulasan Layanan Publik Digital
Project Akhir Machine Learning, Informatika, Universitas Bengkulu.

**Masalah:** pengelola aplikasi layanan publik menerima ribuan ulasan; sulit melihat mana yang negatif dan apa topik keluhannya.
**Solusi:** klasifikasi sentimen (negatif/netral/positif) + **kontribusi desain**: penjelasan kata pendorong prediksi dan peta aspek keluhan.

## Struktur
- `notebooks/01_eksperimen_sentimen.ipynb`: EDA, baseline, 2 model, evaluasi, analisis error, simpan model
- `sentiment_core.py`: pembersihan teks, kamus aspek, penjelasan prediksi
- `app.py`: prototipe Streamlit
- `data/`: taruh `igar.csv` di sini (tidak disertakan)
- `models/model.joblib`: dibuat oleh notebook

## Data
IGAR: Indonesian Government App Review Dataset (Isnan & Pardamean, Mendeley Data v3, 2025), DOI 10.17632/7zryc6k76z.3, CC BY 4.0.
https://data.mendeley.com/datasets/7zryc6k76z/3
Unduh, simpan sebagai `data/igar.csv`. Jika nama kolom berbeda dari dugaan, atur `TEXT_COL`, `LABEL_COL`, atau `RATING_COL` di sel data.
Tanpa file itu, notebook jalan dalam mode uji coba (IndoNLU SmSA), hanya untuk mengecek kode; **jangan dipakai untuk laporan**.

## Menjalankan
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_eksperimen_sentimen.ipynb   # jalankan semua sel
streamlit run app.py
```

## Protokol uji pengguna (hari 11-12)
1. Siapkan 20 ulasan negatif (CSV). 2 calon pengguna (mis. mahasiswa/staf) diminta menyebutkan 3 keluhan utama.
2. Bandingkan **waktu penyelesaian** dan **kesesuaian dengan daftar aspek acuan** secara manual vs memakai aplikasi.
3. Catat kebingungan dan umpan balik; lakukan minimal satu revisi (mis. perbaiki kamus aspek, ubah tampilan).
4. Jangan menyimpulkan dampak luas dari 2 pengguna; laporkan sebagai uji awal.

## Keterbatasan
Label dapat berasal dari rating (tidak selalu sesuai isi teks); kamus aspek berbasis kata kunci; model tidak memahami sarkasme.

## Penggunaan AI
Kerangka kode dan dokumen dibantu AI generatif (Claude); seluruh hasil harus dijalankan ulang dan diverifikasi kelompok.
