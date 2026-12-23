# Prediksi Berat Berlian (Tugas Praktikum 10 Data Mining)

Aplikasi Streamlit yang memprediksi **berat berlian (carat)** dari lima ukuran fisik: `x`, `y`, `z`, `depth`, dan `table`.

## Dataset
Dataset *diamonds* (ggplot2 / Rdatasets): https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/ggplot2/diamonds.csv
Baris dengan ukuran 0 atau outlier ekstrem dibuang, sehingga tersisa 53.917 baris.

## Model
Pipeline `StandardScaler` + `HistGradientBoostingRegressor`, disimpan dengan joblib sebagai `model_diamonds_pipeline.pkl`.
Evaluasi pada data uji (20%): MAE 0,0089 · RMSE 0,0226 · R² 0,9977.
Versi library saat pelatihan: scikit-learn 1.6.1, joblib 1.6.0.

## Cara menjalankan
```
pip install -r requirements.txt
streamlit run diamond_app.py
```

## Fitur aplikasi
Caching model, validasi input (ukuran tidak boleh 0 dan peringatan di luar rentang data latih), penanganan error (model tidak ditemukan dan prediksi gagal), informasi model, serta grafik perbandingan input dengan rata-rata dataset.
