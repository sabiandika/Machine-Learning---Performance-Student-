import pandas as pd
import streamlit as st
from utils import (
    ANGGOTA_KELOMPOK,
    DOSEN_PENGAMPU,
    MODEL_BASELINE,
    MODEL_UTAMA,
    ambil_pilihan_dataset,
    ambil_threshold,
    bagi_data,
    evaluasi_threshold,
    fmt,
    hero,
    kotak,
    latih_semua_model,
    ringkas_kualitas_data,
)

pilihan = ambil_pilihan_dataset()
threshold = ambil_threshold()

hero(
    "Prediksi Performa Akademik Siswa — Decision Tree Regressor",
    "Implementasi Algoritma Machine Learning Berbasis Web dengan Framework Streamlit untuk Memprediksi Nilai Akhir G3 (0–20)",
)

# Kartu Credit Kelompok & Dosen Pengampu
c_kiri, c_kanan = st.columns([1.45, 1])
with c_kiri:
    st.markdown("#### Tim Penyusun Kelompok")
    df_tim = pd.DataFrame(ANGGOTA_KELOMPOK, columns=["Nama Mahasiswa", "NIM"])
    st.dataframe(df_tim, width="stretch", hide_index=True)
with c_kanan:
    st.markdown("#### Dosen Pengampu & Identitas Tugas")
    kotak(
        f"<b>Dosen Pengampu:</b><br><span style='font-size:1.1rem;font-weight:700'>{DOSEN_PENGAMPU}</span><br><br>"
        "<b>Mata Kuliah:</b> Machine Learning (Semester 5)<br>"
        "<b>Algoritma Utama:</b> Decision Tree Regressor (Tuned & Pruned)",
        "info",
        "CREDIT AKADEMIK",
    )

q = ringkas_kualitas_data(pilihan, threshold)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Jumlah sampel siswa", q["baris"])
k2.metric("Fitur Utama Efisien", f"{q['fitur_utama']} dari {q['fitur']} kolom")
k3.metric("Missing value", q["missing"])
k4.metric(f"Siswa lulus (G3 ≥ {threshold:.1f})", f"{q['lulus']} ({fmt(q['rasio_lulus'], 1)}%)")

st.subheader("Tentang proyek & fokus algoritma")
st.write(
    f"Aplikasi ini mengimplementasikan fokus tunggal **Decision Tree Regressor** pada dataset **Student Performance ({pilihan})** "
    "menggunakan framework **Streamlit** dan serialisasi model **`pickle` (`.pkl`)**. "
    "Melalui tahap *Data Reduction* (efisiensi fitur) serta *Hyperparameter Tuning & Pruning* (`max_depth`, `min_samples_leaf`, `ccp_alpha`), "
    f"model cukup memakai **{q['fitur_utama']} Fitur Utama Akademik & Absensi** tanpa perlu membebani pengguna dengan 25 atribut sekunder "
    "(*Sekolah & Keluarga* maupun *Aktivitas & Gaya Hidup*)."
)

kotak(
    "<b>Skenario & Interpretasi Threshold:</b> Model memprediksi nilai akhir <b>G3 (0–20)</b> setelah nilai periode "
    "<b>G1</b> dan <b>G2</b> tersedia, lengkap dengan penelusuran <b>aturan keputusan pohon (if-else)</b>. "
    f"Dengan <b>Threshold Kelulusan G3</b> di sidebar (saat ini <b>{threshold:.1f}</b>), prediksi numerik dipetakan menjadi status "
    "<b>Lulus (Aman)</b> vs <b>Berisiko Tidak Lulus</b> untuk membantu intervensi akademik lebih dini.",
    "sesudah",
    "KEUNGGULAN DECISION TREE REGRESSOR",
)

st.subheader("Alur implementasi aplikasi")
alur = [
    ("1. Dataset", "Profil dataset Matematika & Portugis, kamus variabel, dan pengelompokan fitur"),
    ("2. EDA", "Kualitas data, distribusi, korelasi ke G3, dan 10 audit masalah kritis EDA"),
    ("3. Preprocessing", "Split 80/20 stratified, imputasi aman, dan reduksi dimensi fitur"),
    ("4. Efisiensi Fitur", "Pembuktian 7–8 Fitur Utama Akademik vs Semua 32/33 Fitur & Tanpa G1/G2"),
    ("5. Decision Tree", "Evaluasi R², RMSE, MAE, visualisasi pohon utuh, dan confusion matrix"),
    ("6. Uji Model", "Form ringkas Fitur Utama Akademik + penelusuran jalur aturan pohon"),
    ("7. Prediksi Massal", "Unggah template CSV ringkas untuk prediksi satu kelas sekaligus"),
    ("8. Kesimpulan", "Temuan utama efisiensi algoritma Decision Tree Regressor & saran"),
]
cols = st.columns(4)
for i, (j, d) in enumerate(alur):
    with cols[i % 4]:
        with st.container(border=True):
            st.markdown(f"**{j}**")
            st.caption(d)

st.subheader(f"Ringkasan performa Decision Tree Regressor pada {pilihan}")
tabel, _, prediksi = latih_semua_model(pilihan)
_, _, _, y_test = bagi_data(pilihan)
dt_utama = tabel[tabel["Model"] == MODEL_UTAMA].iloc[0]
dt_base = tabel[tabel["Model"] == MODEL_BASELINE].iloc[0]
th_eval = evaluasi_threshold(y_test, prediksi[MODEL_UTAMA], threshold)

a, b, c, d = st.columns(4)
a.metric(
    "Test R² (DT Fitur Utama)",
    fmt(dt_utama["Test R²"], 4),
    f"{dt_utama['Test R²'] - dt_base['Test R²']:+.4f} vs Baseline",
)
b.metric(
    "Test RMSE",
    fmt(dt_utama["Test RMSE"], 3),
    f"{dt_utama['Test RMSE'] - dt_base['Test RMSE']:+.3f} vs Baseline",
    delta_color="inverse",
)
c.metric("Test MAE", fmt(dt_utama["Test MAE"], 3))
d.metric(
    f"Recall Risiko (G3 < {threshold:.1f})",
    fmt(th_eval["Recall Risiko"], 3),
    f"{th_eval['FP']} FP / {th_eval['FN']} FN",
)
