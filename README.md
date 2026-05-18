# CuacaInsight - Prediksi Tipe Cuaca

Aplikasi Streamlit untuk memprediksi tipe cuaca menggunakan model machine learning XGBoost. Aplikasi menampilkan hasil prediksi, tingkat keyakinan, peluang tiap kelas, alasan prediksi, skor risiko, rekomendasi aktivitas, prediksi batch CSV, riwayat prediksi, dan evaluasi model.

## Struktur Deploy

```txt
app.py
requirements.txt
runtime.txt
weather_classification_data.csv
models/
  metrics.json
  weather_xgboost.joblib
src/
  train_model.py
.streamlit/
  config.toml
```

## Jalankan Lokal

```bash
streamlit run app.py
```

Jika memakai Conda lokal:

```bash
python -m streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Buat repository GitHub baru, misalnya `cuaca-insight`.
2. Upload isi folder proyek ini ke root repository. Jangan upload file `.zip`.
3. Pastikan file berikut ikut ter-upload:
   - `app.py`
   - `requirements.txt`
   - `runtime.txt`
   - `.streamlit/config.toml`
   - `models/weather_xgboost.joblib`
   - `models/metrics.json`
   - `weather_classification_data.csv`
4. Buka `https://share.streamlit.io`.
5. Klik `Create app`, pilih repository GitHub, branch `main`, lalu isi `Main file path`:

```txt
app.py
```

6. Klik `Deploy`.

## Konfigurasi Penting

- Pilih Python `3.11` dari `Advanced settings` saat deploy Streamlit Cloud. Community Cloud tidak memakai `runtime.txt` untuk memilih versi Python.
- `requirements.txt` sudah dikunci pada rentang versi yang cocok untuk model joblib.
- Tidak ada API key atau secrets yang dibutuhkan.
- Jika deploy gagal karena dependency, buka log Streamlit Cloud dan pastikan Python memakai `3.11` serta `scikit-learn` yang terpasang berada di versi `1.8.x`.

## Catatan

Aplikasi ini adalah demo klasifikasi cuaca berdasarkan dataset yang tersedia, bukan pengganti informasi cuaca resmi real-time.
