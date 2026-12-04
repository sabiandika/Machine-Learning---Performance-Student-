import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.tree import export_text, plot_tree
from utils import (
    MODEL_BASELINE,
    MODEL_SEMUA_FITUR,
    MODEL_UTAMA,
    WARNA_AKSEN,
    WARNA_AMAN,
    WARNA_RISIKO,
    ambil_pilihan_dataset,
    ambil_threshold,
    bagi_data,
    evaluasi_threshold,
    fmt,
    kotak,
    latih_semua_model,
    tata_letak_plotly,
)

pilihan = ambil_pilihan_dataset()
threshold = ambil_threshold()

st.title("Pemodelan Decision Tree Regressor & Evaluasi (R²)")
st.caption(f"Fokus algoritma tunggal **Decision Tree Regressor** (Baseline vs Tuned Semua Fitur vs Tuned Fitur Utama) pada **{pilihan}**")

_, X_test, _, y_test = bagi_data(pilihan)
tabel, fitted, prediksi = latih_semua_model(pilihan)

t1, t2, t3, t4, t5 = st.tabs([
    "Konsep & Konfigurasi",
    "Evaluasi R², RMSE, MAE",
    "Visualisasi Pohon Keputusan",
    "Aktual vs Prediksi & Residual",
    f"Evaluasi Threshold (G3 ≥ {threshold:.1f})",
])

with t1:
    st.subheader("Konsep Dasar & Skenario Optimasi Decision Tree Regressor")
    st.latex(r"\text{MSE}(t) = \frac{1}{N_t}\sum_{i \in t}(y_i - \bar{y}_t)^2")
    st.write(
        "**Decision Tree Regressor** membagi sampel siswa secara rekursif berdasarkan fitur dan nilai ambang (*threshold*) "
        "yang menghasilkan penurunan *Mean Squared Error (MSE)* terbesar. Untuk mencegah *overfitting* pada pohon tunggal, "
        "dilakukan optimasi parameter (*pre-pruning* & *cost-complexity pruning*) menggunakan `GridSearchCV` 5-Fold."
    )

    skenario_info = [
        (
            MODEL_UTAMA,
            "Model utama aplikasi Streamlit (disimpan ke `.pkl`). Hanya memakai 7–8 Fitur Utama Akademik & Absensi sehingga bebas dari noise 25 atribut sekunder.",
            tabel.loc[tabel["Model"] == MODEL_UTAMA, "Konfigurasi"].iloc[0],
        ),
        (
            MODEL_SEMUA_FITUR,
            "Decision Tree hasil tuning yang tetap menyertakan seluruh 32/33 kolom (termasuk Sekolah & Keluarga serta Aktivitas & Gaya Hidup).",
            tabel.loc[tabel["Model"] == MODEL_SEMUA_FITUR, "Konfigurasi"].iloc[0],
        ),
        (
            MODEL_BASELINE,
            "Konfigurasi awal sebelum tuning komprehensif sebagai titik acuan peningkatan akurasi dan penurunan overfitting.",
            tabel.loc[tabel["Model"] == MODEL_BASELINE, "Konfigurasi"].iloc[0],
        ),
    ]
    for nama, desk, konf in skenario_info:
        with st.container(border=True):
            st.markdown(f"**{nama}**")
            st.write(desk)
            st.caption(f"Parameter pohon: `{konf}` | Feature scaling: Tidak diperlukan")

    kotak(
        "<b>Mengapa satu fokus algoritma Decision Tree Regressor sudah sangat kuat?</b><br>"
        "Setelah di-<i>pruning</i> dan difokuskan pada fitur utama akademik, selisih <i>Train R²</i> dan <i>Test R²</i> menjadi sangat kecil "
        "(tidak lagi overfitting), nilai <b>Test R² menembus > 0,82–0,91</b>, dan seluruh aturan keputusannya dapat divisualisasikan secara transparan.",
        "sesudah",
        "JUSTIFIKASI ALGORITMA",
    )

with t2:
    st.subheader(f"Tabel Evaluasi Skenario Decision Tree Regressor ({len(y_test)} siswa data uji)")
    st.dataframe(
        tabel[[
            "Model", "Jml Fitur", "CV R² Mean", "CV R² Std", "Test R²", "Train R²", "Test RMSE", "Test MAE", "Konfigurasi"
        ]].style.format({
            "CV R² Mean": "{:.4f}",
            "CV R² Std": "{:.4f}",
            "Test R²": "{:.4f}",
            "Train R²": "{:.4f}",
            "Test RMSE": "{:.3f}",
            "Test MAE": "{:.3f}",
        })
        .highlight_max(subset=["CV R² Mean", "Test R²"], color="#b7e4c7")
        .highlight_min(subset=["Test RMSE", "Test MAE"], color="#b7e4c7"),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    fig_r2 = px.bar(
        tabel.sort_values("Test R²"),
        x="Test R²",
        y="Model",
        orientation="h",
        text=tabel.sort_values("Test R²")["Test R²"].map(lambda v: fmt(v, 4)),
        color="Test R²",
        color_continuous_scale="Tealgrn",
        title="Perbandingan Test R² Antar Konfigurasi Decision Tree",
    )
    fig_r2.update_layout(coloraxis_showscale=False, xaxis=dict(range=[0, 1.05]))
    c1.plotly_chart(tata_letak_plotly(fig_r2, 330), width="stretch")

    fig_rmse = px.bar(
        tabel.sort_values("Test RMSE", ascending=False),
        x="Test RMSE",
        y="Model",
        orientation="h",
        text=tabel.sort_values("Test RMSE", ascending=False)["Test RMSE"].map(lambda v: fmt(v, 3)),
        color="Test RMSE",
        color_continuous_scale="Reds",
        title="Perbandingan Test RMSE (Lebih Kecil Lebih Akurat)",
    )
    fig_rmse.update_layout(coloraxis_showscale=False)
    c2.plotly_chart(tata_letak_plotly(fig_rmse, 330), width="stretch")

with t3:
    st.subheader("Visualisasi Struktur Pohon Keputusan (`plot_tree`)")
    pilih_pohon = st.selectbox("Pilih konfigurasi pohon untuk divisualisasikan", [MODEL_UTAMA, MODEL_SEMUA_FITUR, MODEL_BASELINE])
    kedalaman_tampil = st.slider("Batas kedalaman tampilan pohon (agar teks tetap terbaca jelas)", 2, 5, 3)

    pipe_vis = fitted[pilih_pohon]
    dt_vis = pipe_vis.named_steps["model"]
    fnames_vis = pipe_vis.named_steps["preprocess"].get_feature_names_out()

    fig_mpl, ax_mpl = plt.subplots(figsize=(18, 7.5))
    plot_tree(
        dt_vis,
        feature_names=fnames_vis,
        max_depth=kedalaman_tampil,
        filled=True,
        rounded=True,
        precision=2,
        fontsize=9,
        ax=ax_mpl,
    )
    ax_mpl.set_title(f"Struktur Pohon Keputusan — {pilih_pohon} (Menampilkan hingga kedalaman {kedalaman_tampil})")
    st.pyplot(fig_mpl, clear_figure=True)

    with st.expander("Lihat representasi teks aturan keputusan (`if-else`)"):
        st.code(export_text(dt_vis, feature_names=list(fnames_vis), max_depth=kedalaman_tampil), language="text")

with t4:
    model_pilih = st.selectbox("Pilih model untuk inspeksi residual", tabel["Model"].tolist(), index=0)
    y_pred = prediksi[model_pilih]
    residual = y_test.to_numpy() - y_pred

    c1, c2 = st.columns(2)
    fig_act = go.Figure()
    fig_act.add_scatter(x=y_test, y=y_pred, mode="markers", marker=dict(color=WARNA_AKSEN, opacity=0.65), name="Sampel Uji")
    fig_act.add_scatter(x=[0, 20], y=[0, 20], mode="lines", line=dict(color=WARNA_RISIKO, dash="dash"), name="Ideal (y = x)")
    fig_act.update_layout(title=f"G3 Aktual vs Prediksi ({model_pilih})", xaxis_title="G3 Aktual", yaxis_title="G3 Prediksi")
    c1.plotly_chart(tata_letak_plotly(fig_act, 380), width="stretch")

    fig_res = go.Figure()
    fig_res.add_scatter(x=y_pred, y=residual, mode="markers", marker=dict(color=WARNA_AMAN, opacity=0.65), name="Residual")
    fig_res.add_hline(y=0, line_dash="dash", line_color=WARNA_RISIKO)
    fig_res.update_layout(title=f"Residual Plot ({model_pilih})", xaxis_title="G3 Prediksi", yaxis_title="Residual (Aktual - Prediksi)")
    c2.plotly_chart(tata_letak_plotly(fig_res, 380), width="stretch")

    err_df = X_test[["G1", "G2", "absences", "failures"]].copy()
    if "subject" in X_test.columns:
        err_df.insert(0, "subject", X_test["subject"])
    err_df["G3 Aktual"] = y_test.to_numpy()
    err_df["G3 Prediksi"] = np.round(y_pred, 2)
    err_df["Absolute Error"] = np.round(np.abs(residual), 2)
    st.markdown("**10 selisih prediksi terbesar pada data uji**")
    st.dataframe(err_df.sort_values("Absolute Error", ascending=False).head(10), width="stretch", hide_index=True)

with t5:
    st.subheader(f"Evaluasi Status Kelulusan Berbasis Threshold (G3 ≥ {threshold:.1f})")
    th_rows = []
    for nama in tabel["Model"]:
        m = evaluasi_threshold(y_test, prediksi[nama], threshold)
        th_rows.append({"Model": nama, **m})
    df_th = pd.DataFrame(th_rows)
    st.dataframe(
        df_th.style.format({
            "Accuracy": "{:.4f}",
            "Recall Risiko": "{:.4f}",
            "Precision Risiko": "{:.4f}",
            "F1 Risiko": "{:.4f}",
        }).highlight_max(subset=["Recall Risiko", "F1 Risiko"], color="#b7e4c7"),
        width="stretch",
        hide_index=True,
    )

    model_cm = st.selectbox("Tampilkan Confusion Matrix untuk konfigurasi:", tabel["Model"].tolist(), index=0, key="cm_model")
    m_sel = evaluasi_threshold(y_test, prediksi[model_cm], threshold)
    cm_mat = np.array([[m_sel["TN"], m_sel["FP"]], [m_sel["FN"], m_sel["TP"]]])
    cA, cB = st.columns([1.1, 1])
    fig_cm = px.imshow(
        cm_mat,
        text_auto=True,
        x=[f"Prediksi Lulus (≥{threshold:.1f})", f"Prediksi Berisiko (<{threshold:.1f})"],
        y=[f"Aktual Lulus (≥{threshold:.1f})", f"Aktual Berisiko (<{threshold:.1f})"],
        color_continuous_scale="Blues",
        title=f"Confusion Matrix — {model_cm}",
    )
    fig_cm.update_layout(coloraxis_showscale=False)
    cA.plotly_chart(tata_letak_plotly(fig_cm, 340), width="stretch")

    with cB:
        st.metric("Recall Siswa Berisiko", fmt(m_sel["Recall Risiko"], 4))
        st.metric("False Negative (Berisiko tapi diprediksi Lulus)", m_sel["FN"])
        st.metric("False Positive (Lulus tapi ditandai Berisiko)", m_sel["FP"])
        st.caption("Atur slider Threshold G3 di sidebar untuk menyesuaikan sensitivitas deteksi siswa berisiko.")
