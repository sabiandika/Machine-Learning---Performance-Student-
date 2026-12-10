"""
Fungsi bersama untuk aplikasi Prediksi Performa Siswa (Student Performance) - Streamlit.
Fokus Algoritma Tunggal: Decision Tree Regressor (Tuned & Efisien Fitur Utama Akademik).
"""
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DATA_DIR = BASE / "data"
MAT_PATH = DATA_DIR / "student-mat.csv" if (DATA_DIR / "student-mat.csv").exists() else ROOT / "student-mat.csv"
POR_PATH = DATA_DIR / "student-por.csv" if (DATA_DIR / "student-por.csv").exists() else ROOT / "student-por.csv"
PICKLE_PATH = BASE / "model_artifacts" / "dt_student_model.pkl"
RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Identitas Credit Kelompok & Dosen Pengampu
# --------------------------------------------------------------------------- #
DOSEN_PENGAMPU = "Farizi Ilham S.Kom., M.Kom."
ANGGOTA_KELOMPOK = [
    ("Dimas Saputra", "241011400664"),
    ("Muhamad Nur Rizki", "241011400658"),
    ("Sabiandika Adinata Nur Rizky", "241011402999"),
]

WARNA_AMAN = "#2a9d8f"
WARNA_RISIKO = "#e63946"
WARNA_AKSEN = "#4361ee"
WARNA_NETRAL = "#6c757d"

PILIHAN_DATASET = [
    "Gabungan (Matematika + Portugis)",
    "Matematika (student-mat.csv)",
    "Portugis (student-por.csv)",
]

MODEL_UTAMA = "Decision Tree (Tuned — Fitur Utama)"
MODEL_SEMUA_FITUR = "Decision Tree (Tuned — Semua Fitur)"
MODEL_BASELINE = "Decision Tree (Baseline — Sebelum Tuning)"

FITUR_UTAMA_DASAR = ["G1", "G2", "failures", "absences", "studytime", "schoolsup", "higher"]

LABEL_FITUR_UTAMA = {
    "subject": ("Mata Pelajaran", "Pilih mata pelajaran siswa pada dataset gabungan"),
    "G1": ("Nilai Ujian Periode 1 — G1 (0–20)", "Nilai akademik periode pertama"),
    "G2": ("Nilai Ujian Periode 2 — G2 (0–20)", "Nilai akademik periode kedua (prediktor terkuat G3)"),
    "failures": ("Riwayat Gagal Kelas Sebelumnya (0–4)", "Jumlah ketidaklulusan mata pelajaran terdahulu"),
    "absences": ("Jumlah Ketidakhadiran / Absensi (hari)", "Total hari tidak hadir sekolah (0–93)"),
    "studytime": ("Waktu Belajar Mingguan (1–4)", "1: <2 jam | 2: 2–5 jam | 3: 5–10 jam | 4: >10 jam"),
    "schoolsup": ("Bimbingan Tambahan Sekolah", "Apakah mendapat les/dukungan akademik sekolah ('yes'/'no')"),
    "higher": ("Rencana Lanjut Perguruan Tinggi", "Apakah berencana kuliah ('yes'/'no')"),
}

DESKRIPSI_FITUR = {
    "school": ("Kategorikal", "Sekolah siswa ('GP' = Gabriel Pereira, 'MS' = Mousinho da Silveira)"),
    "sex": ("Kategorikal", "Jenis kelamin ('F' = Perempuan, 'M' = Laki-laki)"),
    "age": ("Numerik", "Usia siswa (15–22 tahun)"),
    "address": ("Kategorikal", "Tipe tempat tinggal ('U' = Urban/Kota, 'R' = Rural/Desa)"),
    "famsize": ("Kategorikal", "Ukuran keluarga ('LE3' <= 3 orang, 'GT3' > 3 orang)"),
    "Pstatus": ("Kategorikal", "Status tinggal orang tua ('T' = Bersama, 'A' = Terpisah)"),
    "Medu": ("Numerik", "Pendidikan ibu (0: tidak sekolah s.d. 4: pendidikan tinggi)"),
    "Fedu": ("Numerik", "Pendidikan ayah (0: tidak sekolah s.d. 4: pendidikan tinggi)"),
    "Mjob": ("Kategorikal", "Pekerjaan ibu ('teacher', 'health', 'services', 'at_home', 'other')"),
    "Fjob": ("Kategorikal", "Pekerjaan ayah ('teacher', 'health', 'services', 'at_home', 'other')"),
    "reason": ("Kategorikal", "Alasan memilih sekolah ('home', 'reputation', 'course', 'other')"),
    "guardian": ("Kategorikal", "Wali siswa ('mother', 'father', 'other')"),
    "traveltime": ("Numerik", "Waktu tempuh rumah ke sekolah (1: <15 mnt s.d. 4: >1 jam)"),
    "studytime": ("Numerik", "Waktu belajar mingguan (1: <2 jam s.d. 4: >10 jam)"),
    "failures": ("Numerik", "Jumlah ketidaklulusan mata pelajaran sebelumnya (0–4)"),
    "schoolsup": ("Kategorikal", "Dukungan belajar tambahan dari sekolah ('yes'/'no')"),
    "famsup": ("Kategorikal", "Dukungan belajar dari keluarga ('yes'/'no')"),
    "paid": ("Kategorikal", "Mengikuti les tambahan berbayar ('yes'/'no')"),
    "activities": ("Kategorikal", "Aktivitas ekstrakurikuler ('yes'/'no')"),
    "nursery": ("Kategorikal", "Pernah mengikuti pendidikan prasekolah/TK ('yes'/'no')"),
    "higher": ("Kategorikal", "Berencana melanjutkan ke perguruan tinggi ('yes'/'no')"),
    "internet": ("Kategorikal", "Akses internet di rumah ('yes'/'no')"),
    "romantic": ("Kategorikal", "Sedang menjalin hubungan romantis ('yes'/'no')"),
    "famrel": ("Numerik", "Kualitas hubungan keluarga (1: sangat buruk s.d. 5: sangat baik)"),
    "freetime": ("Numerik", "Waktu luang setelah sekolah (1: sangat sedikit s.d. 5: sangat banyak)"),
    "goout": ("Numerik", "Frekuensi keluar bersama teman (1: sangat jarang s.d. 5: sangat sering)"),
    "Dalc": ("Numerik", "Konsumsi alkohol hari kerja (1: sangat rendah s.d. 5: sangat tinggi)"),
    "Walc": ("Numerik", "Konsumsi alkohol akhir pekan (1: sangat rendah s.d. 5: sangat tinggi)"),
    "health": ("Numerik", "Kondisi kesehatan saat ini (1: sangat buruk s.d. 5: sangat baik)"),
    "absences": ("Numerik", "Jumlah ketidakhadiran sekolah (0–93 hari)"),
    "G1": ("Numerik", "Nilai periode ke-1 (0–20)"),
    "G2": ("Numerik", "Nilai periode ke-2 (0–20)"),
    "subject": ("Kategorikal", "Mata pelajaran ('mathematics' atau 'portuguese') — ada pada dataset gabungan"),
}


# --------------------------------------------------------------------------- #
# Tema & Komponen UI
# --------------------------------------------------------------------------- #
def pasang_tema():
    st.markdown(
        f"""
        <style>
        .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }}
        h1 {{ letter-spacing: -0.5px; }}
        [data-testid="stMetric"] {{
            background: rgba(128,128,128,0.08);
            border: 1px solid rgba(128,128,128,0.20);
            border-left: 5px solid {WARNA_AKSEN};
            padding: 0.8rem 1rem; border-radius: 10px;
        }}
        .kotak {{
            border-radius: 10px; padding: 0.9rem 1.1rem; margin: 0.5rem 0 1rem 0;
            border: 1px solid rgba(128,128,128,0.25); background: rgba(128,128,128,0.07);
        }}
        .kotak.sebelum {{ border-left: 5px solid {WARNA_RISIKO}; }}
        .kotak.sesudah {{ border-left: 5px solid {WARNA_AMAN}; }}
        .kotak.info    {{ border-left: 5px solid {WARNA_AKSEN}; }}
        .kotak b.tag   {{ font-size: 0.75rem; letter-spacing: 1px; }}
        .hero {{
            padding: 2rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;
            background: linear-gradient(135deg, {WARNA_AKSEN} 0%, #3a0ca3 100%); color: white;
        }}
        .hero h1 {{ color: white; margin: 0 0 .3rem 0; }}
        .hero p  {{ color: rgba(255,255,255,.92); margin: 0; font-size: 1.05rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero(judul, subjudul):
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{subjudul}</p></div>', unsafe_allow_html=True)


def kotak(isi, jenis="info", tag=None):
    label = f'<b class="tag">{tag}</b><br>' if tag else ""
    st.markdown(f'<div class="kotak {jenis}">{label}{isi}</div>', unsafe_allow_html=True)


def tata_letak_plotly(fig, tinggi=380):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def fmt(x, d=4):
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{x:.{d}f}".replace(".", ",")


def ambil_pilihan_dataset():
    return st.session_state.get("dataset_pilihan", PILIHAN_DATASET[0])


def ambil_threshold():
    return float(st.session_state.get("threshold_g3", 10.0))


def kunci_dataset(pilihan):
    if pilihan.startswith("Matematika"):
        return "Matematika"
    if pilihan.startswith("Portugis"):
        return "Portugis"
    return "Gabungan"


def ambil_fitur_utama(X_df):
    cols = (["subject"] if "subject" in X_df.columns else []) + FITUR_UTAMA_DASAR
    return [c for c in cols if c in X_df.columns]


# --------------------------------------------------------------------------- #
# Pemuatan Data
# --------------------------------------------------------------------------- #
@st.cache_data
def muat_data(pilihan=PILIHAN_DATASET[0]):
    mat = pd.read_csv(MAT_PATH, sep=";").assign(subject="mathematics")
    por = pd.read_csv(POR_PATH, sep=";").assign(subject="portuguese")
    if pilihan.startswith("Matematika"):
        return mat.drop(columns=["subject"]).reset_index(drop=True)
    if pilihan.startswith("Portugis"):
        return por.drop(columns=["subject"]).reset_index(drop=True)
    return pd.concat([mat, por], ignore_index=True)


@st.cache_data
def siapkan_xy(pilihan=PILIHAN_DATASET[0]):
    df = muat_data(pilihan)
    y = df["G3"].astype(float)
    X = df.drop(columns=["G3"])
    return X, y


@st.cache_data
def bagi_data(pilihan=PILIHAN_DATASET[0]):
    X, y = siapkan_xy(pilihan)
    grade_bin = pd.cut(y, bins=[-1, 9, 14, 20], labels=["low", "medium", "high"])
    return train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=grade_bin)


@st.cache_data
def ringkas_kualitas_data(pilihan=PILIHAN_DATASET[0], threshold=10.0):
    df = muat_data(pilihan)
    X, y = siapkan_xy(pilihan)
    num_cols = X.select_dtypes(include=np.number).columns
    q1, q3 = df["absences"].quantile([0.25, 0.75])
    upper_iqr = q3 + 1.5 * (q3 - q1)
    skewed = (X[num_cols].skew().abs() > 1).sum()
    n_lulus = int((y >= threshold).sum())
    n_risiko = int((y < threshold).sum())
    return {
        "baris": len(df),
        "kolom": df.shape[1],
        "fitur": X.shape[1],
        "fitur_utama": len(ambil_fitur_utama(X)),
        "numerik": len(num_cols),
        "kategorikal": X.shape[1] - len(num_cols),
        "missing": int(df.isna().sum().sum()),
        "duplikat": int(df.duplicated().sum()),
        "g3_nol": int((df["G3"] == 0).sum()),
        "absences_outlier": int((df["absences"] > upper_iqr).sum()),
        "upper_iqr": float(upper_iqr),
        "miring": int(skewed),
        "lulus": n_lulus,
        "risiko": n_risiko,
        "rasio_lulus": n_lulus / len(df) * 100,
        "mean_g3": float(y.mean()),
        "std_g3": float(y.std()),
    }


# --------------------------------------------------------------------------- #
# Pipeline & Modelling Fokus Tunggal: Decision Tree Regressor
# --------------------------------------------------------------------------- #
def buat_preprocessor(X_sample, scale_numeric=False):
    num_cols = X_sample.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X_sample.select_dtypes(exclude=np.number).columns.tolist()
    transformers = [("numeric", SimpleImputer(strategy="median"), num_cols)]
    if cat_cols:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


@st.cache_resource
def muat_artefak_pickle():
    """Membaca model Decision Tree Regressor yang disimpan dari notebook (.pkl)."""
    if PICKLE_PATH.exists():
        with open(PICKLE_PATH, "rb") as f_in:
            return pickle.load(f_in)
    return None


def _hitung_leaf_stats(pipe_fitted, X_sub, y_ser):
    Xt = pipe_fitted.named_steps["preprocess"].transform(X_sub)
    leaves = pipe_fitted.named_steps["model"].apply(Xt)
    stats_leaf = {}
    for lid in np.unique(leaves):
        vals = y_ser.to_numpy()[leaves == lid]
        stats_leaf[int(lid)] = {
            "p10": float(np.quantile(vals, 0.10)),
            "p90": float(np.quantile(vals, 0.90)),
            "n": int(len(vals)),
        }
    return stats_leaf


@st.cache_resource
def latih_semua_model(pilihan=PILIHAN_DATASET[0]):
    """
    Melatih & mengevaluasi fokus tunggal Decision Tree Regressor dalam 3 skenario:
    1. Decision Tree (Tuned — Fitur Utama) [Model Utama Efisien]
    2. Decision Tree (Tuned — Semua Fitur)
    3. Decision Tree (Baseline — Sebelum Tuning)
    """
    X_train, X_test, y_train, y_test = bagi_data(pilihan)
    fitur_utama = ambil_fitur_utama(X_train)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    artefak = muat_artefak_pickle()
    ds_key = kunci_dataset(pilihan)

    param_grid = {
        "model__max_depth": [3, 4, 5, 6],
        "model__min_samples_leaf": [4, 6, 8, 10, 12],
        "model__ccp_alpha": [0.0, 0.01, 0.02, 0.05],
    }

    b = artefak.get("datasets", {}).get(ds_key) if artefak is not None else None
    if isinstance(b, dict) and "core_pipeline" in b and "all_pipeline" in b:
        pipe_core = b["core_pipeline"]
        pipe_all = b["all_pipeline"]
    else:
        g_core = GridSearchCV(
            Pipeline([("preprocess", buat_preprocessor(X_train[fitur_utama])), ("model", DecisionTreeRegressor(random_state=RANDOM_STATE))]),
            param_grid, cv=cv, scoring="r2", n_jobs=-1,
        ).fit(X_train[fitur_utama], y_train)
        pipe_core = g_core.best_estimator_

        g_all = GridSearchCV(
            Pipeline([("preprocess", buat_preprocessor(X_train)), ("model", DecisionTreeRegressor(random_state=RANDOM_STATE))]),
            param_grid, cv=cv, scoring="r2", n_jobs=-1,
        ).fit(X_train, y_train)
        pipe_all = g_all.best_estimator_

    pipe_base = Pipeline([
        ("preprocess", buat_preprocessor(X_train)),
        ("model", DecisionTreeRegressor(max_depth=5, min_samples_leaf=3, random_state=RANDOM_STATE)),
    ])

    kandidat = [
        (MODEL_UTAMA, pipe_core, fitur_utama),
        (MODEL_SEMUA_FITUR, pipe_all, list(X_train.columns)),
        (MODEL_BASELINE, pipe_base, list(X_train.columns)),
    ]

    rows = []
    fitted = {}
    prediksi = {}

    for nama, pipe, cols in kandidat:
        Xtr_c, Xte_c = X_train[cols], X_test[cols]
        cv_res = cross_validate(
            pipe,
            Xtr_c,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "neg_rmse": "neg_root_mean_squared_error",
                "neg_mae": "neg_mean_absolute_error",
            },
        )
        pipe.fit(Xtr_c, y_train)
        pipe._required_cols = cols
        pipe._leaf_stats = _hitung_leaf_stats(pipe, Xtr_c, y_train)
        y_pred = np.clip(pipe.predict(Xte_c), 0, 20)
        y_pred_tr = np.clip(pipe.predict(Xtr_c), 0, 20)
        fitted[nama] = pipe
        prediksi[nama] = y_pred
        dt_est = pipe.named_steps["model"]
        rows.append({
            "Model": nama,
            "Jml Fitur": len(cols),
            "CV R² Mean": float(cv_res["test_r2"].mean()),
            "CV R² Std": float(cv_res["test_r2"].std()),
            "CV RMSE": float(-cv_res["test_neg_rmse"].mean()),
            "CV MAE": float(-cv_res["test_neg_mae"].mean()),
            "Test R²": float(r2_score(y_test, y_pred)),
            "Train R²": float(r2_score(y_train, y_pred_tr)),
            "Test RMSE": float(root_mean_squared_error(y_test, y_pred)),
            "Test MAE": float(mean_absolute_error(y_test, y_pred)),
            "Konfigurasi": f"max_depth={dt_est.max_depth}, min_samples_leaf={dt_est.min_samples_leaf}, ccp_alpha={dt_est.ccp_alpha}",
        })

    tabel = pd.DataFrame(rows).sort_values("Test R²", ascending=False).reset_index(drop=True)
    return tabel, fitted, prediksi


@st.cache_data
def hitung_kepentingan_fitur(pilihan=PILIHAN_DATASET[0]):
    """Menghitung feature importance dari Decision Tree Regressor (Semua Fitur) agar peringkat 32/33 kolom terlihat utuh."""
    X_train, _, _, _ = bagi_data(pilihan)
    _, fitted, _ = latih_semua_model(pilihan)
    dt_pipe = fitted[MODEL_SEMUA_FITUR]
    prep = dt_pipe.named_steps["preprocess"]
    model = dt_pipe.named_steps["model"]
    feat_names = prep.get_feature_names_out()
    importances = model.feature_importances_

    asal_scores = {col: 0.0 for col in X_train.columns}
    for fname, imp in zip(feat_names, importances):
        matched = None
        for col in sorted(X_train.columns, key=len, reverse=True):
            if fname == col or fname.startswith(f"{col}_"):
                matched = col
                break
        if matched:
            asal_scores[matched] += float(imp)

    fitur_inti_set = set(ambil_fitur_utama(X_train))
    df_imp = (
        pd.DataFrame([{"Variabel": k, "Importance": v} for k, v in asal_scores.items()])
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    df_imp["Kumulatif (%)"] = df_imp["Importance"].cumsum() * 100
    df_imp["Kelompok"] = df_imp["Variabel"].map(lambda c: "Fitur Utama (Akademik)" if c in fitur_inti_set else "Fitur Sekunder")
    df_imp["Tipe"] = df_imp["Variabel"].map(lambda c: DESKRIPSI_FITUR.get(c, ("Lainnya", ""))[0])
    df_imp["Deskripsi"] = df_imp["Variabel"].map(lambda c: DESKRIPSI_FITUR.get(c, ("", "-"))[1])
    return df_imp


@st.cache_data
def bandingkan_skenario_fitur(pilihan=PILIHAN_DATASET[0]):
    """Membandingkan performa Decision Tree Regressor pada: Fitur Utama Akademik vs Semua Variabel vs Tanpa G1 & G2."""
    X_train, X_test, y_train, y_test = bagi_data(pilihan)
    _, fitted, _ = latih_semua_model(pilihan)
    fitur_utama = ambil_fitur_utama(X_train)
    fitur_tanpa_g12 = [c for c in X_train.columns if c not in ("G1", "G2")]

    pipe_early = Pipeline([
        ("preprocess", buat_preprocessor(X_train[fitur_tanpa_g12])),
        ("model", DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, ccp_alpha=0.02, random_state=RANDOM_STATE)),
    ])

    skenario = [
        (f"Fitur Utama Akademik ({len(fitur_utama)} fitur)", fitur_utama, fitted[MODEL_UTAMA]),
        (f"Semua Variabel ({X_train.shape[1]} fitur)", list(X_train.columns), fitted[MODEL_SEMUA_FITUR]),
        (f"Tanpa G1 & G2 / Early Warning ({len(fitur_tanpa_g12)} fitur)", fitur_tanpa_g12, pipe_early),
    ]
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    hasil = []
    pred_map = {}

    for label, cols, pipe in skenario:
        Xtr_sub = X_train[cols]
        Xte_sub = X_test[cols]
        cv_res = cross_validate(
            pipe, Xtr_sub, y_train, cv=cv,
            scoring={"r2": "r2", "neg_rmse": "neg_root_mean_squared_error"},
        )
        pipe.fit(Xtr_sub, y_train)
        pred = np.clip(pipe.predict(Xte_sub), 0, 20)
        pred_map[label] = pred
        hasil.append({
            "Skenario": label,
            "Jumlah Fitur": len(cols),
            "CV R² Mean": float(cv_res["test_r2"].mean()),
            "Test R²": float(r2_score(y_test, pred)),
            "Test RMSE": float(root_mean_squared_error(y_test, pred)),
            "Test MAE": float(mean_absolute_error(y_test, pred)),
            "Daftar Fitur": ", ".join(cols),
        })

    return pd.DataFrame(hasil), fitur_utama, pred_map


def evaluasi_threshold(y_true, y_pred, threshold):
    """
    Mengubah prediksi regresi G3 menjadi klasifikasi biner berbasis threshold:
    Kelas Positif (1) = Berisiko Tidak Lulus (G3 < threshold)
    Kelas Negatif (0) = Lulus / Aman (G3 >= threshold)
    """
    aktual_risiko = (np.asarray(y_true) < threshold).astype(int)
    pred_risiko = (np.asarray(y_pred) < threshold).astype(int)
    tp = int(((aktual_risiko == 1) & (pred_risiko == 1)).sum())
    fn = int(((aktual_risiko == 1) & (pred_risiko == 0)).sum())
    fp = int(((aktual_risiko == 0) & (pred_risiko == 1)).sum())
    tn = int(((aktual_risiko == 0) & (pred_risiko == 0)).sum())
    return {
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "Accuracy": float(accuracy_score(aktual_risiko, pred_risiko)),
        "Recall Risiko": float(recall_score(aktual_risiko, pred_risiko, zero_division=0)),
        "Precision Risiko": float(precision_score(aktual_risiko, pred_risiko, zero_division=0)),
        "F1 Risiko": float(f1_score(aktual_risiko, pred_risiko, zero_division=0)),
    }


def prediksi_dengan_interval(pipe, new_data):
    """Prediksi G3 beserta rentang 80% berdasarkan distribusi sampel historis pada leaf node Decision Tree."""
    req_cols = getattr(pipe, "_required_cols", list(new_data.columns))
    X_in = new_data[req_cols]
    point = np.clip(pipe.predict(X_in), 0, 20)
    Xt = pipe.named_steps["preprocess"].transform(X_in)
    leaves = pipe.named_steps["model"].apply(Xt)
    leaf_stats = getattr(pipe, "_leaf_stats", {})

    lo_list, hi_list, n_list = [], [], []
    for p_val, lid in zip(point, leaves):
        st_leaf = leaf_stats.get(int(lid))
        if st_leaf:
            lo_list.append(st_leaf["p10"])
            hi_list.append(st_leaf["p90"])
            n_list.append(st_leaf["n"])
        else:
            lo_list.append(max(0.0, float(p_val) - 1.5))
            hi_list.append(min(20.0, float(p_val) + 1.5))
            n_list.append(0)
    return point, np.clip(lo_list, 0, 20), np.clip(hi_list, 0, 20), n_list


def telusuri_aturan_keputusan(pipe, single_row_df):
    """Mengembalikan daftar langkah aturan keputusan (if-else) yang dilalui satu siswa pada Decision Tree."""
    req_cols = getattr(pipe, "_required_cols", list(single_row_df.columns))
    X_in = single_row_df[req_cols]
    Xt = pipe.named_steps["preprocess"].transform(X_in)
    feat_names = pipe.named_steps["preprocess"].get_feature_names_out()
    tree_ = pipe.named_steps["model"].tree_
    node_indicator = pipe.named_steps["model"].decision_path(Xt)
    node_index = node_indicator.indices[node_indicator.indptr[0] : node_indicator.indptr[1]]

    langkah = []
    for node_id in node_index:
        if tree_.children_left[node_id] == tree_.children_right[node_id]:
            langkah.append(
                f"Daun Keputusan #{node_id}: Prediksi G3 = {tree_.value[node_id][0][0]:.2f} "
                f"(berdasarkan {tree_.n_node_samples[node_id]} sampel latih serupa)"
            )
            continue
        f_idx = tree_.feature[node_id]
        nama_f = feat_names[f_idx]
        ambang = tree_.threshold[node_id]
        nilai_siswa = Xt[0, f_idx]
        tanda = "≤" if nilai_siswa <= ambang else ">"
        langkah.append(f"{nama_f} = {nilai_siswa:.2f} ({tanda} {ambang:.2f})")
    return langkah
