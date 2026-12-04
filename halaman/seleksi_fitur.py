import plotly.express as px
import streamlit as st
from utils import (
    WARNA_AMAN,
    WARNA_NETRAL,
    WARNA_RISIKO,
    ambil_pilihan_dataset,
    bandingkan_skenario_fitur,
    fmt,
    hitung_kepentingan_fitur,
    kotak,
    tata_letak_plotly,
)

pilihan = ambil_pilihan_dataset()

st.title("Efisiensi Fitur Utama vs Fitur Sekunder")
st.caption(f"Pembuktian mengapa form uji model cukup fokus pada Fitur Utama Akademik pada **{pilihan}**")

df_imp = hitung_kepentingan_fitur(pilihan)
df_banding, fitur_utama, _ = bandingkan_skenario_fitur(pilihan)

kotak(
    f"<b>Mengapa 25 fitur <i>Sekolah & Keluarga</i> serta <i>Aktivitas & Gaya Hidup</i> diringkas?</b><br>"
    f"Pada <b>Decision Tree Regressor</b>, hanya <b>{len(fitur_utama)} Fitur Utama Akademik & Absensi</b> "
    f"(<code>{', '.join(fitur_utama)}</code>) yang memberikan sinyal prediksi dominan. Membuang 25 fitur sekunder tidak hanya "
    "membuat form aplikasi Streamlit 4× lebih ringkas, tetapi juga <b>menekan noise percabangan sehingga Test R² meningkat</b>.",
    "sesudah",
    "BUKTI REDUKSI FITUR (DATA REDUCTION)",
)

row_utama = df_banding.iloc[0]
row_semua = df_banding.iloc[1]
row_early = df_banding.iloc[2]

st.subheader("Pilih skenario perbandingan")
b1, b2, b3 = st.columns(3)
if "mode_fitur" not in st.session_state:
    st.session_state["mode_fitur"] = "semua_skenario"

if b1.button(f"Fitur Utama Efisien ({len(fitur_utama)} Fitur)", width="stretch", type="primary" if st.session_state["mode_fitur"] == "penting" else "secondary"):
    st.session_state["mode_fitur"] = "penting"
if b2.button(f"Semua Variabel ({int(row_semua['Jumlah Fitur'])} Fitur)", width="stretch", type="primary" if st.session_state["mode_fitur"] == "semua" else "secondary"):
    st.session_state["mode_fitur"] = "semua"
if b3.button("Bandingkan Ketiga Skenario (+ Tanpa G1/G2)", width="stretch", type="primary" if st.session_state["mode_fitur"] == "semua_skenario" else "secondary"):
    st.session_state["mode_fitur"] = "semua_skenario"

mode = st.session_state["mode_fitur"]

if mode == "penting":
    st.markdown(f"### Mode Produksi: Fitur Utama Akademik ({int(row_utama['Jumlah Fitur'])} fitur)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test R²", fmt(row_utama["Test R²"], 4), f"{row_utama['Test R²'] - row_semua['Test R²']:+.4f} vs Semua Fitur")
    c2.metric("CV R² Mean", fmt(row_utama["CV R² Mean"], 4), f"{row_utama['CV R² Mean'] - row_semua['CV R² Mean']:+.4f} vs Semua Fitur")
    c3.metric("Test RMSE", fmt(row_utama["Test RMSE"], 3), f"{row_utama['Test RMSE'] - row_semua['Test RMSE']:+.3f} vs Semua Fitur", delta_color="inverse")
    c4.metric("Test MAE", fmt(row_utama["Test MAE"], 3), f"{row_utama['Test MAE'] - row_semua['Test MAE']:+.3f} vs Semua Fitur", delta_color="inverse")
    st.write("**Daftar Fitur Utama Akademik yang dipakai pada menu Uji Model:**")
    st.code(row_utama["Daftar Fitur"], language="text")

elif mode == "semua":
    st.markdown(f"### Mode Pembanding: Semua Variabel Lengkap ({int(row_semua['Jumlah Fitur'])} fitur)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test R²", fmt(row_semua["Test R²"], 4))
    c2.metric("CV R² Mean", fmt(row_semua["CV R² Mean"], 4))
    c3.metric("Test RMSE", fmt(row_semua["Test RMSE"], 3))
    c4.metric("Test MAE", fmt(row_semua["Test MAE"], 3))
    st.write("**Seluruh variabel (termasuk Sekolah & Keluarga serta Aktivitas & Gaya Hidup):**")
    st.code(row_semua["Daftar Fitur"], language="text")

else:
    st.markdown("### Perbandingan Lengkap: Fitur Utama Akademik vs Semua Variabel vs Tanpa G1 & G2")
    st.dataframe(
        df_banding[["Skenario", "Jumlah Fitur", "CV R² Mean", "Test R²", "Test RMSE", "Test MAE"]].style.format({
            "CV R² Mean": "{:.4f}",
            "Test R²": "{:.4f}",
            "Test RMSE": "{:.3f}",
            "Test MAE": "{:.3f}",
        }).highlight_max(subset=["CV R² Mean", "Test R²"], color="#b7e4c7").highlight_min(subset=["Test RMSE", "Test MAE"], color="#b7e4c7"),
        width="stretch",
        hide_index=True,
    )

    fig_cmp = px.bar(
        df_banding,
        x="Skenario",
        y="Test R²",
        color="Skenario",
        text=df_banding["Test R²"].map(lambda v: fmt(v, 4)),
        color_discrete_sequence=[WARNA_AMAN, WARNA_NETRAL, WARNA_RISIKO],
        title="Perbandingan Test R² Decision Tree Regressor Antar Skenario Fitur",
    )
    fig_cmp.update_layout(showlegend=False, yaxis=dict(range=[0, 1.05]))
    st.plotly_chart(tata_letak_plotly(fig_cmp, 350), width="stretch")

    st.caption(
        f"Dengan hanya **{len(fitur_utama)} Fitur Utama Akademik**, Decision Tree Regressor mencapai Test R² **{fmt(row_utama['Test R²'], 4)}** "
        f"(mengungguli **{fmt(row_semua['Test R²'], 4)}** saat memakai seluruh {int(row_semua['Jumlah Fitur'])} variabel). "
        f"Sebaliknya, tanpa `G1` dan `G2` (skenario early warning murni), Test R² turun ke **{fmt(row_early['Test R²'], 4)}**."
    )

st.divider()
st.subheader("Peringkat Feature Importance pada Decision Tree Regressor")
df_nonzero = df_imp.head(12).sort_values("Importance")
fig_imp = px.bar(
    df_nonzero,
    x="Importance",
    y="Variabel",
    orientation="h",
    color="Kelompok",
    color_discrete_map={"Fitur Utama (Akademik)": WARNA_AMAN, "Fitur Sekunder": WARNA_NETRAL},
    title="12 Variabel Teratas Berdasarkan Kontribusi Pengurangan MSE pada Decision Tree",
)
st.plotly_chart(tata_letak_plotly(fig_imp, 410), width="stretch")

with st.expander("Lihat tabel kepentingan seluruh variabel"):
    st.dataframe(df_imp.round(4), width="stretch", hide_index=True)
