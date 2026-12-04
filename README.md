# Implementasi Decision Tree Regressor — Prediksi Performa Siswa (Streamlit)

Aplikasi web interaktif berbasis **Streamlit** dan notebook analisis terstruktur untuk memprediksi nilai akhir siswa **G3 (0–20)** pada **UCI Student Performance Dataset** menggunakan fokus algoritma tunggal **Decision Tree Regressor (Tuned & Pruned)**.

## Kredit Penyusun & Dosen Pengampu

**Dosen Pengampu:**  
- **Farizi Ilham S.Kom., M.Kom.**

**Disusun Oleh:**
1. **Dimas Saputra** (`241011400664`)
2. **Muhamad Nur Rizki** (`241011400658`)
3. **Sabiandika Adinata Nur Rizky** (`241011402999`)

## Berkas Utama
- `Decision_Tree_Regressor_Student_Performance.ipynb`: Notebook lengkap (Konsep Dasar, EDA & 10 Audit Kritis, Efisiensi Fitur Utama, Tuning & Pruning Decision Tree Regressor, Visualisasi Pohon, Ekspor `pickle`, dan Simulasi Uji Model Efisien).
- `model_artifacts/dt_student_model.pkl`: Artefak model `DecisionTreeRegressor` hasil serialisasi `pickle`.
- `app.py`, `utils.py`, dan `halaman/`: Aplikasi Web Streamlit multi-halaman.

## Cara Menjalankan

```bash
streamlit run app.py
```

## Keunggulan Utama
- **Fokus Algoritma Tunggal (`Decision Tree Regressor`)**: Dioptimasi dengan `GridSearchCV` (`max_depth`, `min_samples_leaf`, `ccp_alpha`) dan *stratified split* sehingga akurat (`Test R²` 0,82–0,91) dan bebas *overfitting*.
- **Menu Uji Model Efisien**: Form input utama diringkas menjadi **7–8 Fitur Utama Akademik & Absensi** saja (atribut sekunder *Sekolah & Keluarga* serta *Aktivitas & Gaya Hidup* dijadikan opsional di dalam expander).
- **Transparansi White-Box**: Dilengkapi visualisasi struktur pohon keputusan (`plot_tree`) serta penelusuran aturan `if-else` yang dilalui setiap siswa.
