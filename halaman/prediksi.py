import pandas as pd
import streamlit as st
from utils import (
    LABEL_FITUR_UTAMA,
    MODEL_SEMUA_FITUR,
    MODEL_UTAMA,
    WARNA_AMAN,
    WARNA_RISIKO,
    ambil_fitur_utama,
    ambil_pilihan_dataset,
    ambil_threshold,
    fmt,
    kotak,
    latih_semua_model,
    prediksi_dengan_interval,
    siapkan_xy,
    telusuri_aturan_keputusan,
)

pilihan = ambil_pilihan_dataset()
threshold = ambil_threshold()

st.title("Uji Model — Prediksi Nilai Akhir Siswa (G3)")
st.caption(
    f"Implementasi efisien **Decision Tree Regressor (`.pkl`)** pada **{pilihan}** | "
    f"Threshold kelulusan aktif: **G3 ≥ {threshold:.1f}**"
)

X, y = siapkan_xy(pilihan)
tabel, fitted, _ = latih_semua_model(pilihan)
fitur_utama = ambil_fitur_utama(X)
fitur_sekunder_keluarga = [
    c for c in ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian", "nursery", "famsup", "paid"]
    if c in X.columns and c not in fitur_utama
]
fitur_sekunder_gaya = [
    c for c in ["traveltime", "activities", "internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health"]
    if c in X.columns and c not in fitur_utama
]


def ambil_contoh(mask):
    sub = X[mask]
    row = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            row[col] = int(round(sub[col].median()))
        else:
            row[col] = str(sub[col].mode().iloc[0])
    return row


def isi_form(contoh):
    for col, val in contoh.items():
        st.session_state[f"pred_{col}"] = val


if "pred_G1" not in st.session_state or st.session_state.get("pred_ds") != pilihan:
    st.session_state["pred_ds"] = pilihan
    isi_form(ambil_contoh(pd.Series(True, index=X.index)))

kotak(
    f"<b>Form Efisien Berbasis Reduksi Fitur:</b> Anda cukup mengisi <b>{len(fitur_utama)} Fitur Utama Akademik & Absensi</b> "
    "yang terbukti paling menentukan nilai akhir <b>G3</b> pada <i>Decision Tree Regressor</i>. "
    "Atribut sekunder (<i>Sekolah & Keluarga</i> serta <i>Aktivitas & Gaya Hidup</i>) tidak lagi diwajibkan agar "
    "pengujian model jauh lebih ringkas dan cepat.",
    "info",
    "EFISIENSI INPUT MODEL",
)

b1, b2, b3, b4 = st.columns([1, 1, 1, 1.2])
if b1.button("Contoh Siswa Lulus", width="stretch"):
    isi_form(ambil_contoh(y >= threshold))
if b2.button("Contoh Siswa Berisiko", width="stretch"):
    isi_form(ambil_contoh(y < threshold))
if b3.button("Reset Nilai Median/Modus", width="stretch"):
    isi_form(ambil_contoh(pd.Series(True, index=X.index)))
b4.metric("Threshold Kelulusan", f"G3 ≥ {threshold:.1f}", help="Dapat diatur melalui slider di sidebar kiri")

with st.form("form_uji_model_efisien"):
    st.subheader(f"Masukkan Data Akademik Utama Siswa ({len(fitur_utama)} Fitur Inti)")
    grid = st.columns(4)
    for i, col in enumerate(fitur_utama):
        judul_label, bantuan = LABEL_FITUR_UTAMA.get(col, (col, ""))
        with grid[i % 4]:
            if pd.api.types.is_numeric_dtype(X[col]):
                lo, hi = int(X[col].min()), int(X[col].max())
                batas_atas = 93 if col == "absences" else (20 if col in ("G1", "G2") else hi)
                st.number_input(
                    judul_label,
                    min_value=lo,
                    max_value=max(hi, batas_atas),
                    step=1,
                    key=f"pred_{col}",
                    help=bantuan,
                )
            else:
                opts = sorted(X[col].astype(str).unique().tolist())
                st.selectbox(judul_label, opts, key=f"pred_{col}", help=bantuan)

    with st.expander("Opsi Lanjutan (Opsional): Bandingkan dengan Fitur Sekunder (Sekolah, Keluarga, & Gaya Hidup)"):
        st.caption(
            "Secara default prediksi memakai **Model Efisien Fitur Utama**. Centang opsi di bawah hanya bila ingin "
            "menguji model 32/33 fitur penuh beserta atribut *Sekolah & Keluarga* dan *Aktivitas & Gaya Hidup*."
        )
        pakai_semua = st.checkbox("Gunakan model semua fitur (32/33 kolom termasuk Sekolah, Keluarga, & Gaya Hidup)", value=False)
        t_kel, t_gaya = st.tabs(["Sekolah & Keluarga (Sekunder)", "Aktivitas & Gaya Hidup (Sekunder)"])
        with t_kel:
            g_k = st.columns(4)
            for idx, col in enumerate(fitur_sekunder_keluarga):
                with g_k[idx % 4]:
                    if pd.api.types.is_numeric_dtype(X[col]):
                        st.number_input(col, min_value=int(X[col].min()), max_value=int(X[col].max()), step=1, key=f"pred_{col}")
                    else:
                        st.selectbox(col, sorted(X[col].astype(str).unique().tolist()), key=f"pred_{col}")
        with t_gaya:
            g_g = st.columns(4)
            for idx, col in enumerate(fitur_sekunder_gaya):
                with g_g[idx % 4]:
                    if pd.api.types.is_numeric_dtype(X[col]):
                        st.number_input(col, min_value=int(X[col].min()), max_value=int(X[col].max()), step=1, key=f"pred_{col}")
                    else:
                        st.selectbox(col, sorted(X[col].astype(str).unique().tolist()), key=f"pred_{col}")

    tombol_prediksi = st.form_submit_button("Prediksi Nilai Akhir G3", type="primary", width="stretch")

if tombol_prediksi:
    nama_model_aktif = MODEL_SEMUA_FITUR if pakai_semua else MODEL_UTAMA
    pipe = fitted[nama_model_aktif]
    r2_info = float(tabel.loc[tabel["Model"] == nama_model_aktif, "Test R²"].iloc[0])

    input_row = pd.DataFrame([{col: st.session_state[f"pred_{col}"] for col in X.columns}])
    pred, lo80, hi80, n_leaf = prediksi_dengan_interval(pipe, input_row)
    nilai_g3 = float(pred[0])
    lulus = nilai_g3 >= threshold

    st.subheader("Hasil Prediksi Decision Tree Regressor")
    a, b = st.columns([1.15, 1.25])
    with a:
        if lulus:
            kotak(
                f"<h2 style='margin:0;color:{WARNA_AMAN}'>LULUS / AMAN</h2>"
                f"Prediksi G3: <b>{fmt(nilai_g3, 2)}</b> / 20 (Threshold ≥ {threshold:.1f})<br>"
                f"<small>Model aktif: {nama_model_aktif}</small>",
                "sesudah",
                "STATUS KELULUSAN",
            )
        else:
            kotak(
                f"<h2 style='margin:0;color:{WARNA_RISIKO}'>BERISIKO TIDAK LULUS</h2>"
                f"Prediksi G3: <b>{fmt(nilai_g3, 2)}</b> / 20 (di bawah Threshold {threshold:.1f})<br>"
                f"<small>Model aktif: {nama_model_aktif}</small>",
                "sebelum",
                "STATUS KELULUSAN",
            )
    with b:
        m1, m2 = st.columns(2)
        m1.metric("Rentang Daun Keputusan (80%)", f"{fmt(float(lo80[0]), 2)} – {fmt(float(hi80[0]), 2)}")
        m2.metric("Siswa Serupa di Daun Pohon", f"{n_leaf[0]} siswa")
        st.progress(
            min(max(nilai_g3 / 20.0, 0.0), 1.0),
            text=f"Skor prediksi {fmt(nilai_g3, 2)} / 20 | Test R² Model = {fmt(r2_info, 4)}",
        )

    langkah_aturan = telusuri_aturan_keputusan(pipe, input_row)
    with st.expander("Lihat Jalur Aturan Keputusan Pohon (If-Else) untuk Siswa Ini", expanded=True):
        for nomor, aturan in enumerate(langkah_aturan, start=1):
            st.markdown(f"{nomor}. `{aturan}`")

    st.info(
        "Hasil prediksi merupakan estimasi statistik berbasis Decision Tree Regressor sebagai alat bantu keputusan akademik.",
        icon=":material/info:",
    )
