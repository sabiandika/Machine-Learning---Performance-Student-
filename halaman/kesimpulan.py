import streamlit as st
from utils import (
    ANGGOTA_KELOMPOK,
    DOSEN_PENGAMPU,
    MODEL_UTAMA,
    ambil_pilihan_dataset,
    ambil_threshold,
    bandingkan_skenario_fitur,
    fmt,
    kotak,
    latih_semua_model,
    ringkas_kualitas_data,
)

pilihan = ambil_pilihan_dataset()
threshold = ambil_threshold()

st.title("Kesimpulan & Saran")
st.caption(f"Ringkasan hasil implementasi **Decision Tree Regressor** pada **{pilihan}** (Threshold aktif: G3 ≥ {threshold:.1f})")

q = ringkas_kualitas_data(pilihan, threshold)
tabel, _, _ = latih_semua_model(pilihan)
df_banding, fitur_utama, _ = bandingkan_skenario_fitur(pilihan)
dt_utama = tabel[tabel["Model"] == MODEL_UTAMA].iloc[0]
row_utama = df_banding.iloc[0]
row_semua = df_banding.iloc[1]
row_early = df_banding.iloc[2]

st.header("Kesimpulan Utama")
c1, c2 = st.columns(2)
with c1:
    kotak(
        f"<b>1. Akurasi & Stabilitas Decision Tree Regressor (Tuned)</b><br>"
        f"Melalui <i>stratified split</i> serta optimasi pruning (<code>{dt_utama['Konfigurasi']}</code>), "
        f"<b>{MODEL_UTAMA}</b> pada <b>{pilihan}</b> mencapai Test R² = "
        f"<b>{fmt(dt_utama['Test R²'], 4)}</b>, RMSE = <b>{fmt(dt_utama['Test RMSE'], 3)}</b>, dan MAE = <b>{fmt(dt_utama['Test MAE'], 3)}</b>.",
        "sesudah",
    )
    kotak(
        f"<b>3. Efisiensi Fitur Utama Terbukti Unggul</b><br>"
        f"Cukup memakai <b>{len(fitur_utama)} Fitur Utama Akademik</b> menghasilkan Test R² <b>{fmt(row_utama['Test R²'], 4)}</b> "
        f"(mengungguli seluruh {int(row_semua['Jumlah Fitur'])} variabel yang mencapai <b>{fmt(row_semua['Test R²'], 4)}</b>), "
        f"sehingga antarmuka input Streamlit jauh lebih ringkas dan efisien.",
        "sesudah",
    )
with c2:
    kotak(
        "<b>2. Transparansi Aturan Keputusan & Integrasi Pickle</b><br>"
        "Model disimpan menggunakan modul <code>pickle</code> (<code>dt_student_model.pkl</code>) dan menyediakan visualisasi pohon "
        "serta penelusuran aturan keputusan <i>if-else</i> per siswa secara transparan.",
        "sesudah",
    )
    kotak(
        f"<b>4. Fleksibilitas Threshold Kelulusan</b><br>"
        f"Threshold G3 ({threshold:.1f}) di sidebar memudahkan sekolah menyeimbangkan deteksi dini siswa berisiko "
        f"(Recall tinggi) terhadap potensi alarm palsu. Tanpa G1 & G2, R² turun menjadi <b>{fmt(row_early['Test R²'], 4)}</b>.",
        "info",
    )

st.header("Keterbatasan & Saran Lanjutan")
a, b = st.columns(2)
with a:
    st.subheader("Keterbatasan")
    st.markdown(
        f"- Prediksi pohon keputusan tunggal bersifat diskrit sesuai rata-rata tiap daun (*leaf node*).\n"
        "- Akurasi tinggi bergantung pada ketersediaan nilai periode `G1` dan `G2`.\n"
        f"- Ukuran sampel pada {pilihan} adalah {q['baris']} siswa dari dua sekolah menengah di Portugal."
    )
with b:
    st.subheader("Saran")
    st.markdown(
        "- Gunakan model khusus tanpa `G1` & `G2` apabila prediksi dibutuhkan di awal tahun ajaran.\n"
        "- Sesuaikan slider *Threshold G3* mengikuti standar KKM dan kuota bimbingan belajar sekolah.\n"
        "- Perbarui berkas `dt_student_model.pkl` secara berkala dengan data kohort tahun ajaran terbaru."
    )

st.divider()
daftar_tim = " | ".join([f"**{nama}** (`{nim}`)" for nama, nim in ANGGOTA_KELOMPOK])
st.caption(f"Disusun oleh: {daftar_tim} — Dosen Pengampu: **{DOSEN_PENGAMPU}**")
