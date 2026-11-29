"""models/tsne_benchmark.py - so sánh các cài đặt t-SNE có sẵn trong thư viện theo kích thước n.

Chỉ dùng thư viện: openTSNE (Barnes-Hut, FFT) và scikit-learn (Barnes-Hut, exact).
t-SNE viết tay (CustomTSNE) của đồ án vẫn nằm riêng ở models/dimensionality_reduction_cpu.py.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from models.evaluation_cpu import calculate_continuity, calculate_knn_preservation, calculate_trustworthiness

METHODS = {
    "openTSNE · Barnes-Hut": ("opentsne", "bh"),
    "openTSNE · FFT": ("opentsne", "fft"),
    "sklearn · Barnes-Hut": ("sklearn", "barnes_hut"),
    "sklearn · exact": ("sklearn", "exact"),
}
# n lớn nhất mỗi phương pháp được chạy (exact là O(n²) nên rất chậm)
MAX_N = {"openTSNE · Barnes-Hut": 100000, "openTSNE · FFT": 100000,
         "sklearn · Barnes-Hut": 100000, "sklearn · exact": 3000}


def run_one(X: np.ndarray, method: str, n_iter: int = 500, perplexity: float = 30.0, seed: int = 0,
            theta: float | None = None, n_interpolation_points: int | None = None) -> dict:
    lib, kind = METHODS[method]
    t0 = time.perf_counter()
    if lib == "opentsne":
        from openTSNE import TSNE
        kw = {}
        if theta is not None:
            kw["theta"] = theta
        if n_interpolation_points is not None:
            kw["n_interpolation_points"] = n_interpolation_points
        emb = TSNE(perplexity=perplexity, n_iter=n_iter, negative_gradient_method=kind, random_state=seed,
                   n_jobs=-1, verbose=False, **kw).fit(X)
        Y, kl = np.asarray(emb), float(getattr(emb, "kl_divergence", np.nan))
    else:
        from sklearn.manifold import TSNE
        model = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter, method=kind, init="pca",
                     random_state=seed, n_jobs=-1, **({"angle": theta} if theta is not None else {}))
        Y = model.fit_transform(X)
        kl = float(model.kl_divergence_)
    return {"embedding": Y, "runtime_s": time.perf_counter() - t0, "kl": kl}


def quality(X, Y, labels=None, n_eval=3000, seed=0) -> dict:
    """Chất lượng bản đồ trên mẫu con (các thước đo này tốn O(n²))."""
    idx = np.random.default_rng(seed).choice(len(X), min(n_eval, len(X)), replace=False)
    out = {"trustworthiness": calculate_trustworthiness(X[idx], Y[idx], 10),
           "continuity": calculate_continuity(X[idx], Y[idx], 10),
           "knn_preservation": calculate_knn_preservation(X[idx], Y[idx], 10)}
    if labels is not None:
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        pred = KMeans(len(np.unique(labels)), n_init=5, random_state=0).fit_predict(Y)
        out["kmeans_ari_on_map"] = float(adjusted_rand_score(labels, pred))
    return out


def benchmark(X, labels=None, sizes=(1000, 3000, 10000, 30000, 100000), n_iter=500, seed=0, log=print,
              skip=frozenset()) -> pd.DataFrame:
    """Chạy từng (n, phương pháp). `skip` = tập (n, method) đã có kết quả (để chạy bổ sung)."""
    rows = []
    for n in sizes:
        if n > len(X):
            continue
        idx = np.random.default_rng(seed + n).choice(len(X), n, replace=False)
        Xs, ls = X[idx], (None if labels is None else labels[idx])
        for m in METHODS:
            if n > MAX_N[m] or (n, m) in skip:
                continue
            r = run_one(Xs, m, n_iter=n_iter, seed=seed)
            row = {"n": n, "method": m, "runtime_s": r["runtime_s"], "kl": r["kl"],
                   **quality(Xs, r["embedding"], ls)}
            rows.append(row); log(row)
    return pd.DataFrame(rows)


def sweep_params(X, n=5000, n_iter=500, seed=0, log=print) -> pd.DataFrame:
    """Ảnh hưởng của θ (Barnes-Hut) và số điểm nội suy (FFT) lên thời gian và KL ở n cố định."""
    Xs = X[np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False)]
    rows = []
    for th in (0.2, 0.5, 0.8, 1.2):
        r = run_one(Xs, "openTSNE · Barnes-Hut", n_iter=n_iter, seed=seed, theta=th)
        rows.append({"method": "openTSNE · Barnes-Hut", "param": "theta", "value": th, "runtime_s": r["runtime_s"], "kl": r["kl"]}); log(rows[-1])
    for p in (1, 3, 5):
        r = run_one(Xs, "openTSNE · FFT", n_iter=n_iter, seed=seed, n_interpolation_points=p)
        rows.append({"method": "openTSNE · FFT", "param": "n_interpolation_points", "value": p, "runtime_s": r["runtime_s"], "kl": r["kl"]}); log(rows[-1])
    return pd.DataFrame(rows)
