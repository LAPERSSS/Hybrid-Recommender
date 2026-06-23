"""
Streamlit demo — Hybrid Movie Recommender (Biased SVD++ + NeuMF/NCF + Ridge Meta-Stacker)
Dataset: MovieLens 1M

Cara pakai:
    streamlit run app.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import torch

from model_arch import (
    NeuMF,
    svdpp_predict_single,
    make_meta_features_single,
    RATING_MIN,
    RATING_MAX,
    N_TBINS,
)

MODEL_DIR = "model_files"

st.set_page_config(
    page_title="Hybrid Movie Recommender — MovieLens 1M",
    page_icon="🎬",
    layout="centered",
)


# ----------------------------------------------------------------------
# LOAD DATA & MODEL (di-cache supaya hanya jalan sekali per server)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat data film & user...")
def load_lookup_tables():
    movies = pd.read_csv(
        os.path.join(MODEL_DIR, "movies.dat"),
        sep="::", engine="python", header=None,
        names=["movieId", "title", "genres"],
        encoding="latin-1",
    )
    users = pd.read_csv(
        os.path.join(MODEL_DIR, "users.dat"),
        sep="::", engine="python", header=None,
        names=["userId", "gender", "age", "occupation", "zip"],
    )
    return movies, users


@st.cache_resource(show_spinner="Memuat model SVD++, NCF, dan Meta-Stacker...")
def load_models():
    with open(os.path.join(MODEL_DIR, "svdpp.pkl"), "rb") as f:
        svd_state = pickle.load(f)

    with open(os.path.join(MODEL_DIR, "meta.pkl"), "rb") as f:
        meta_bundle = pickle.load(f)

    movie_feat = np.load(os.path.join(MODEL_DIR, "movie_feat.npy"))
    user_feat = np.load(os.path.join(MODEL_DIR, "user_feat.npy"))
    movie_pop = np.load(os.path.join(MODEL_DIR, "movie_pop.npy"))
    user_count = np.load(os.path.join(MODEL_DIR, "user_count.npy"))
    item_mean = np.load(os.path.join(MODEL_DIR, "item_mean.npy"))
    user_mean = np.load(os.path.join(MODEL_DIR, "user_mean.npy"))

    n_users = svd_state["n_users"]
    n_movies = svd_state["n_movies"]

    ncf_model = NeuMF(
        n_users=n_users,
        n_movies=n_movies,
        user_dim=user_feat.shape[1],
        movie_dim=movie_feat.shape[1],
        global_mean=svd_state["global_mean"],
    )
    state_dict = torch.load(os.path.join(MODEL_DIR, "neumf_ncf.pt"), map_location="cpu")
    ncf_model.load_state_dict(state_dict)
    ncf_model.eval()

    return {
        "svd_state": svd_state,
        "meta": meta_bundle["meta"],
        "scaler": meta_bundle["scaler"],
        "user_enc": meta_bundle["user_enc"],
        "movie_enc": meta_bundle["movie_enc"],
        "movie_feat": movie_feat,
        "user_feat": user_feat,
        "movie_pop": movie_pop,
        "user_count": user_count,
        "item_mean": item_mean,
        "user_mean": user_mean,
        "ncf_model": ncf_model,
    }


def predict_rating(models, raw_user_id: int, raw_movie_id: int, t_bin: int = N_TBINS - 1):
    """Prediksi rating end-to-end: SVD++ -> NCF -> Meta-Stacker."""
    user_enc = models["user_enc"]
    movie_enc = models["movie_enc"]

    u_idx = int(user_enc.transform([raw_user_id])[0])
    i_idx = int(movie_enc.transform([raw_movie_id])[0])

    svd_state = models["svd_state"]
    svd_pred = svdpp_predict_single(svd_state, u_idx, i_idx, t_bin)

    ncf_model = models["ncf_model"]
    with torch.no_grad():
        u_t = torch.tensor([u_idx], dtype=torch.long)
        i_t = torch.tensor([i_idx], dtype=torch.long)
        t_t = torch.tensor([t_bin], dtype=torch.long)
        uf_t = torch.tensor(models["user_feat"][u_idx:u_idx + 1], dtype=torch.float32)
        mf_t = torch.tensor(models["movie_feat"][i_idx:i_idx + 1], dtype=torch.float32)
        uc_t = torch.tensor(models["user_count"][u_idx:u_idx + 1], dtype=torch.float32)
        mp_t = torch.tensor(models["movie_pop"][i_idx:i_idx + 1], dtype=torch.float32)
        um_t = torch.tensor(models["user_mean"][u_idx:u_idx + 1], dtype=torch.float32)
        im_t = torch.tensor(models["item_mean"][i_idx:i_idx + 1], dtype=torch.float32)

        raw_ncf_pred = ncf_model(u_t, i_t, t_t, uf_t, mf_t, uc_t, mp_t, um_t, im_t).item()
        ncf_pred = float(np.clip(raw_ncf_pred, RATING_MIN, RATING_MAX))

    X = make_meta_features_single(
        svd_pred, ncf_pred, svd_state, u_idx, i_idx, t_bin,
        models["movie_pop"], models["user_count"], models["item_mean"], models["user_mean"],
    )
    X_scaled = models["scaler"].transform(X)
    meta_pred = float(np.clip(models["meta"].predict(X_scaled)[0], RATING_MIN, RATING_MAX))

    return {
        "svd": svd_pred,
        "ncf": ncf_pred,
        "average": (svd_pred + ncf_pred) / 2.0,
        "meta": meta_pred,
    }


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("🎬 Hybrid Movie Recommender")
st.caption("Biased SVD++ + NeuMF/NCF + Ridge Meta-Stacker — dilatih pada MovieLens 1M")

movies_df, users_df = load_lookup_tables()
models = load_models()

with st.expander("ℹ️ Tentang model ini", expanded=False):
    st.markdown(
        """
Model ini menggabungkan tiga komponen:
- **Biased SVD++** dengan bias temporal (menangkap pola rating linear + implicit feedback)
- **NeuMF/NCF** yang diperkaya fitur genre, tahun rilis, dan demografi user (menangkap pola non-linear)
- **Ridge Meta-Stacker** yang mempelajari kombinasi optimal dari kedua prediksi di atas

Hasil pada test set (dari paper): **RMSE 0.84264, MAE 0.65916** — mengalahkan model pembanding (RMSE 0.8528, MAE 0.6683).
        """
    )

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("1️⃣ Pilih User")
    user_ids = sorted(users_df["userId"].unique().tolist())
    selected_user = st.selectbox(
        "User ID",
        options=user_ids,
        index=0,
        help="Pilih salah satu user yang ada di dataset MovieLens 1M.",
    )
    user_row = users_df[users_df["userId"] == selected_user].iloc[0]
    gender_label = "Laki-laki" if user_row["gender"] == "M" else "Perempuan"
    st.caption(f"Gender: {gender_label} · Usia: {user_row['age']} · Kode pekerjaan: {user_row['occupation']}")

with col2:
    st.subheader("2️⃣ Pilih Film")
    search_term = st.text_input("Cari judul film", placeholder="contoh: Toy Story")
    if search_term:
        filtered_movies = movies_df[movies_df["title"].str.contains(search_term, case=False, na=False)]
    else:
        filtered_movies = movies_df

    if filtered_movies.empty:
        st.warning("Tidak ada film yang cocok dengan pencarian. Menampilkan semua film.")
        filtered_movies = movies_df

    movie_options = filtered_movies[["movieId", "title"]].sort_values("title")
    selected_movie_label = st.selectbox(
        "Judul film",
        options=movie_options["title"].tolist(),
        index=0,
    )
    selected_movie_id = int(movie_options[movie_options["title"] == selected_movie_label]["movieId"].iloc[0])
    genres = movies_df[movies_df["movieId"] == selected_movie_id]["genres"].iloc[0]
    st.caption(f"Genre: {genres.replace('|', ', ')}")

st.divider()

st.subheader("3️⃣ Prediksi Rating")
st.write(
    f"Memprediksi seberapa besar kemungkinan **User {selected_user}** akan memberi rating "
    f"untuk film **{selected_movie_label}**."
)

if st.button("🔮 Prediksi Rating", type="primary", use_container_width=True):
    with st.spinner("Menghitung prediksi dari SVD++, NCF, dan Meta-Stacker..."):
        result = predict_rating(models, selected_user, selected_movie_id)

    st.success("Prediksi selesai!")

    final_col, _ = st.columns([1, 2])
    with final_col:
        st.metric("⭐ Rating Akhir (Meta-Stacker)", f"{result['meta']:.2f} / 5.0")

    st.markdown("##### Rincian per model")
    detail_df = pd.DataFrame(
        {
            "Model": ["Biased SVD++", "NeuMF/NCF", "Rata-rata Sederhana", "Meta-Stacker (Final)"],
            "Prediksi Rating": [
                f"{result['svd']:.3f}",
                f"{result['ncf']:.3f}",
                f"{result['average']:.3f}",
                f"{result['meta']:.3f}",
            ],
        }
    )
    st.table(detail_df)

    st.caption(
        "Catatan: prediksi menggunakan bin waktu terakhir (paling baru) sebagai asumsi konteks "
        "'sekarang', karena model ini sensitif terhadap dinamika temporal."
    )

st.divider()
st.caption(
    "Dibangun dengan Streamlit · Dataset MovieLens 1M (GroupLens) · "
    "Model: Biased SVD++ + NeuMF/NCF + Ridge Meta-Stacking"
)
