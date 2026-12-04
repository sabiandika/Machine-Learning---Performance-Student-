import numpy as np
import pandas as pd
import streamlit as st
from utils import (
    MODEL_SEMUA_FITUR,
    MODEL_UTAMA,
    ambil_fitur_utama,
    ambil_pilihan_dataset,
    ambil_threshold,
    kotak,
    latih_semua_model,
    prediksi_dengan_interval,
    siapkan_xy,
)

pilihan = ambil_pilihan_dataset()
threshold = ambil_threshold()

st.title("Prediksi Massal Siswa (CSV)")
st.caption(f"Unggah berkas CSV berisi Fitur Utama Akademik untuk memprediksi G3 sekaligus pada **{pilihan}**")

X, _ = siapkan_xy(pilihan)
_, fitted, _ = latih_semua_model(pilihan)
fitur_utama = ambil_fitur_utama(X)

kotak(
    f"<b>Template CSV Efisien:</b> Anda cukup menyiapkan berkas CSV dengan <b>{len(fitur_utama)} kolom Fitur Utama Akademik</b> "
    f"(<code>{', '.join(fitur_utama)}</code>) tanpa harus menyertakan 25 kolom sekunder. "
    "Berkas CSV lengkap (32/33 kolom) juga tetap didukung otomatis.",
    "info",
    "FORMAT CSV RINGKAS",
)

c_dl1, c_dl2 = st.columns(2)
contoh_efisien = X[fitur_utama].head(10).to_csv(index=False).encode("utf-8")
c_dl1.download_button(
    f"Unduh Template Efisien ({len(fitur_utama)} Fitur Utama)",
    data=contoh_efisien,
    file_name="contoh_siswa_fitur_utama.csv",
    mime="text/csv",
    width="stretch",
)
contoh_lengkap = X.head(10).to_csv(index=False).encode("utf-8")
c_dl2.download_button(
    f"Unduh Template Lengkap ({X.shape[1]} Fitur)",
    data=contoh_lengkap,
    file_name="contoh_siswa_lengkap.csv",
    mime="text/csv",
    width="stretch",
)

uploaded = st.file_uploader("Unggah berkas CSV (pemisah koma `,` atau titik koma `;`)", type=["csv"])
if uploaded is not None:
    try:
        df_in = pd.read_csv(uploaded, sep=None, engine="python")
    except Exception as e:
        st.error(f"Gagal membaca CSV: {e}")
        st.stop()

    missing_core = [c for c in fitur_utama if c not in df_in.columns]
    if missing_core:
        st.error(f"Kolom Fitur Utama belum lengkap: {', '.join(missing_core)}")
        st.stop()

    semua_lengkap = all(c in df_in.columns for c in X.columns)
    pakai_lengkap = False
    if semua_lengkap:
        pakai_lengkap = st.checkbox("Gunakan model semua fitur (karena CSV memiliki seluruh 32/33 kolom)", value=False)

    pipe = fitted[MODEL_SEMUA_FITUR if pakai_lengkap else MODEL_UTAMA]
    pred, lo80, hi80, n_leaf = prediksi_dengan_interval(pipe, df_in)

    hasil = df_in.copy()
    hasil["Prediksi_G3"] = np.round(pred, 2)
    hasil["Batas_Bawah_80%"] = np.round(lo80, 2)
    hasil["Batas_Atas_80%"] = np.round(hi80, 2)
    hasil["Sampel_Daun"] = n_leaf
    hasil["Status_Kelulusan"] = np.where(
        pred >= threshold,
        f"Lulus (≥ {threshold:.1f})",
        f"Berisiko (< {threshold:.1f})",
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total siswa diprediksi", len(hasil))
    c2.metric(f"Diprediksi Lulus (≥ {threshold:.1f})", int((pred >= threshold).sum()))
    c3.metric(f"Diprediksi Berisiko (< {threshold:.1f})", int((pred < threshold).sum()))

    st.dataframe(hasil.head(50), width="stretch", hide_index=True)
    st.download_button(
        "Unduh Hasil Prediksi (CSV)",
        data=hasil.to_csv(index=False).encode("utf-8"),
        file_name="hasil_prediksi_decision_tree.csv",
        mime="text/csv",
        type="primary",
    )
