"""
Definisi arsitektur model yang dipakai saat training (main.py) — HARUS sama
persis dengan training agar state_dict NeuMF bisa di-load dengan benar.
"""

import numpy as np
import torch
import torch.nn as nn

# Harus sama dengan cfg di main.py training
EMB_DIM = 96
N_TBINS = 40
NCF_HIDDEN = (512, 256, 128, 64)
RATING_MIN = 1.0
RATING_MAX = 5.0


class NeuMF(nn.Module):
    def __init__(self, n_users, n_movies, user_dim, movie_dim, global_mean):
        super().__init__()
        k = EMB_DIM
        self.global_mean = global_mean

        self.u_gmf = nn.Embedding(n_users, k)
        self.i_gmf = nn.Embedding(n_movies, k)
        self.u_mlp = nn.Embedding(n_users, k)
        self.i_mlp = nn.Embedding(n_movies, k)
        self.t_emb = nn.Embedding(N_TBINS, k // 4)

        self.u_bias = nn.Embedding(n_users, 1)
        self.i_bias = nn.Embedding(n_movies, 1)

        self.user_proj = nn.Sequential(
            nn.Linear(user_dim, k), nn.GELU(), nn.Dropout(0.05), nn.Linear(k, k // 2), nn.GELU()
        )
        self.movie_proj = nn.Sequential(
            nn.Linear(movie_dim, k), nn.GELU(), nn.Dropout(0.05), nn.Linear(k, k // 2), nn.GELU()
        )

        mlp_in = k + k + (k // 4) + (k // 2) + (k // 2) + 4
        layers = []
        prev = mlp_in
        for h in NCF_HIDDEN:
            layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.18)])
            prev = h
        self.mlp = nn.Sequential(*layers)

        self.out = nn.Sequential(
            nn.Linear(k + NCF_HIDDEN[-1], 96),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(96, 1),
        )

    def forward(self, u, i, t, uf, mf, uc, mp, um, im):
        gmf = self.u_gmf(u) * self.i_gmf(i)
        up = self.user_proj(uf)
        mpj = self.movie_proj(mf)

        x = torch.cat([
            self.u_mlp(u), self.i_mlp(i), self.t_emb(t), up, mpj,
            uc.unsqueeze(1), mp.unsqueeze(1), um.unsqueeze(1), im.unsqueeze(1),
        ], dim=1)

        h = self.mlp(x)
        raw = self.out(torch.cat([gmf, h], dim=1)).squeeze(1)
        pred = raw + self.u_bias(u).squeeze(1) + self.i_bias(i).squeeze(1) + self.global_mean
        return pred


def svdpp_predict_single(svd_state, u_idx, i_idx, t_idx):
    """Prediksi rating SVD++ untuk satu pasangan (user_idx, movie_idx, t_bin)."""
    P, Q, bu, bi, but, bit, U_impl = (
        svd_state["P"], svd_state["Q"], svd_state["bu"], svd_state["bi"],
        svd_state["but"], svd_state["bit"], svd_state["U_impl"],
    )
    global_mean = svd_state["global_mean"]

    pu = P[u_idx] + U_impl[u_idx]
    qi = Q[i_idx]
    pred = global_mean + bu[u_idx] + bi[i_idx] + but[u_idx, t_idx] + bit[i_idx, t_idx] + float(np.dot(qi, pu))
    return float(np.clip(pred, RATING_MIN, RATING_MAX))


def make_meta_features_single(svd_pred, ncf_pred, svd_state, u_idx, i_idx, t_idx,
                                movie_pop, user_count, item_mean, user_mean):
    """Bangun 17 fitur meta untuk satu sampel — identik dengan make_meta_features di main.py."""
    avg = (svd_pred + ncf_pred) / 2.0
    diff = svd_pred - ncf_pred

    X = np.array([[
        svd_pred,
        ncf_pred,
        avg,
        diff,
        abs(diff),
        diff ** 2,
        svd_pred ** 2,
        ncf_pred ** 2,
        svd_pred * ncf_pred,
        svd_state["bu"][u_idx],
        svd_state["bi"][i_idx],
        svd_state["but"][u_idx, t_idx],
        svd_state["bit"][i_idx, t_idx],
        user_count[u_idx],
        movie_pop[i_idx],
        user_mean[u_idx],
        item_mean[i_idx],
    ]], dtype=np.float32)
    return X
