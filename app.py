"""
Website Prediksi Performa Siswa (Student Performance) - Decision Tree Regressor.
Jalankan:  streamlit run app.py      lalu buka  http://localhost:8501
"""
import streamlit as st

st.set_page_config(
    page_title="Prediksi Performa Siswa — Decision Tree Regressor",
    page_icon=":school:",
    layout="wide",
)

from utils import (  # noqa: E402
    ANGGOTA_KELOMPOK,
    DOSEN_PENGAMPU,
    PILIHAN_DATASET,
    ambil_pilihan_dataset,
    ambil_threshold,
    pasang_tema,
)

pasang_tema()

halaman = {
    "Pengantar": [
        st.Page("halaman/beranda.py", title="Beranda & Credit", icon=":material/home:", default=True),
        st.Page("halaman/dataset.py", title="Tentang Dataset", icon=":material/database:"),
        st.Page("halaman/eda.py", title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page("halaman/preprocessing.py", title="Preprocessing & Reduksi", icon=":material/tune:"),
        st.Page("halaman/seleksi_fitur.py", title="Efisiensi Fitur Utama", icon=":material/compare_arrows:"),
        st.Page("halaman/modelling.py", title="Decision Tree & Evaluasi", icon=":material/account_tree:"),
    ],
    "Uji Model & Penerapan": [
        st.Page("halaman/prediksi.py", title="Uji Model (Prediksi Siswa)", icon=":material/person_search:"),
        st.Page("halaman/massal.py", title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page("halaman/kesimpulan.py", title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
}

nav = st.navigation(halaman)

with st.sidebar:
    st.markdown("### Pengaturan Global")
    st.selectbox(
        "Pilih Dataset",
        PILIHAN_DATASET,
        index=0,
        key="dataset_pilihan",
        help="Ganti antara data gabungan, Matematika saja, atau Bahasa Portugis saja.",
    )

    st.slider(
        "Threshold kelulusan G3",
        min_value=4.0,
        max_value=16.0,
        value=10.0,
        step=0.5,
        key="threshold_g3",
    )
    st.caption(
        "Mengatur batas lulus nilai akhir G3. Threshold lebih tinggi meningkatkan Recall deteksi siswa berisiko, "
        "sedangkan threshold lebih rendah melonggarkan standar kelulusan."
    )

    st.divider()
    st.markdown("**Fokus Algoritma**")
    st.caption(
        "**Decision Tree Regressor (Tuned & Pruned)**\n\n"
        "- Kriteria: Mean Squared Error (MSE)\n"
        "- Optimasi: GridSearchCV (`max_depth`, `min_samples_leaf`, `ccp_alpha`)\n"
        "- Input Efisien: 7–8 Fitur Utama Akademik\n"
        "- Serialisasi: `pickle` (`.pkl`)"
    )

    st.divider()
    st.markdown("**Disusun Oleh:**")
    daftar_anggota = "  \n".join([f"- {nama} (`{nim}`)" for nama, nim in ANGGOTA_KELOMPOK])
    st.caption(f"{daftar_anggota}\n\n**Dosen Pengampu:**  \n{DOSEN_PENGAMPU}")

    st.divider()
    st.caption(f"Dataset aktif: **{ambil_pilihan_dataset()}**  \nThreshold aktif: **G3 ≥ {ambil_threshold():.1f}**")

nav.run()
