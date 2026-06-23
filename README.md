# 🎬 Hybrid Movie Recommender — MovieLens 1M

Demo web untuk mencoba model **Hybrid Recommender** (Biased SVD++ + NeuMF/NCF + Ridge Meta-Stacker)
yang dilatih pada dataset MovieLens 1M.

Hasil model pada test set (lihat paper terlampir):
- **RMSE: 0.84264**
- **MAE: 0.65916**

mengalahkan model pembanding (RMSE 0.8528, MAE 0.6683).

---

## 📁 Struktur Folder

```
movie_recsys_app/
├── app.py                  # Aplikasi Streamlit utama
├── model_arch.py            # Definisi arsitektur NeuMF + fungsi prediksi SVD++/meta
├── requirements.txt         # Daftar dependency Python
├── model_files/
│   ├── svdpp.pkl             # Bobot model SVD++ (P, Q, Y, bias, dst)
│   ├── neumf_ncf.pt           # State dict model NeuMF/NCF (PyTorch)
│   ├── meta.pkl               # Ridge meta-stacker + scaler + label encoders
│   ├── movie_feat.npy          # Fitur konten film (genre + tahun, ternormalisasi)
│   ├── user_feat.npy           # Fitur konten user (gender + usia + occupation)
│   ├── movie_pop.npy           # Popularitas film (log1p count, distandarisasi)
│   ├── user_count.npy          # Jumlah rating per user (log1p count, distandarisasi)
│   ├── item_mean.npy           # Rata-rata rating per film
│   ├── user_mean.npy           # Rata-rata rating per user
│   ├── movies.dat              # Metadata film MovieLens 1M (judul, genre)
│   └── users.dat               # Metadata user MovieLens 1M (gender, usia, dll)
└── README.md
```

> **Catatan:** `ratings.dat` TIDAK perlu disertakan di repo karena hanya dipakai saat training,
> bukan saat inference/demo.

---

## 🚀 Cara Deploy ke Streamlit Community Cloud (Step by Step)

### 1. Siapkan akun
1. Buat akun di [GitHub](https://github.com) jika belum punya.
2. Buat akun di [Streamlit Community Cloud](https://streamlit.io/cloud) — bisa langsung login pakai akun GitHub.

### 2. Upload project ke GitHub
1. Buat repository baru di GitHub (misalnya bernama `movie-recsys-app`). Pilih **Public** (Streamlit Cloud gratis butuh repo public, kecuali kamu punya paket berbayar).
2. Di komputer kamu, masuk ke folder project ini lalu jalankan:

   ```bash
   cd movie_recsys_app
   git init
   git add .
   git commit -m "Initial commit: hybrid movie recommender app"
   git branch -M main
   git remote add origin https://github.com/USERNAME/movie-recsys-app.git
   git push -u origin main
   ```

   Ganti `USERNAME` dengan username GitHub kamu.

   > File `svdpp.pkl` (~14 MB) dan `neumf_ncf.pt` (~9 MB) ukurannya masih aman untuk
   > GitHub biasa (limit per file 100 MB). Jika nanti model di-retrain jadi lebih besar
   > dan melebihi itu, gunakan [Git LFS](https://git-lfs.github.com/).

### 3. Deploy di Streamlit Community Cloud
1. Buka [share.streamlit.io](https://share.streamlit.io) lalu klik **"New app"**.
2. Pilih repository `movie-recsys-app` yang baru di-push.
3. Isi:
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Klik **Deploy**.
5. Tunggu beberapa menit — Streamlit Cloud akan menginstall dependency dari `requirements.txt`
   lalu menjalankan `app.py`.
6. Setelah selesai, kamu akan mendapat URL publik seperti:
   `https://USERNAME-movie-recsys-app.streamlit.app`

### 4. Update app di kemudian hari
Setiap kali kamu push perubahan baru ke branch `main` di GitHub, Streamlit Cloud akan
otomatis redeploy app-nya. Tidak perlu setup ulang.

---

## 💻 Menjalankan secara lokal (opsional, untuk testing sebelum deploy)

```bash
cd movie_recsys_app
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Lalu buka `http://localhost:8501` di browser.

---

## 🧠 Cara Kerja App

1. User memilih **User ID** (dari user yang ada di dataset MovieLens 1M) dan **judul film**
   (bisa dicari lewat kotak pencarian).
2. App akan:
   - Encode `userId`/`movieId` asli ke index internal model (`LabelEncoder` yang sama dipakai saat training).
   - Menghasilkan prediksi dari **SVD++** dan **NeuMF/NCF** secara paralel.
   - Membangun 17 fitur meta dari kedua prediksi tersebut + bias/statistik tambahan.
   - Memasukkan fitur meta ke **Ridge Meta-Stacker** untuk menghasilkan prediksi akhir.
3. Hasil ditampilkan dalam bentuk rating prediksi (skala 1–5) untuk masing-masing model,
   supaya kamu bisa bandingkan kontribusi tiap komponen.

---

## ⚠️ Batasan

- Model ini di-training dengan **time bin terakhir (`t_bin = 39`)** sebagai default konteks
  "saat ini" untuk user/film yang sudah ada di dataset training. Ini adalah pendekatan
  praktis untuk demo — bukan prediksi untuk user/film baru yang belum pernah dilihat model
  (cold-start tidak didukung di versi ini).
- Karena model dilatih murni dari data historis MovieLens 1M (rilis 2000), film-film yang
  tersedia hanya sampai sekitar akhir tahun 1990-an/2000.
