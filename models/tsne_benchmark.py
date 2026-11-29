"""models/tsne_benchmark.py - so sánh Exact / Barnes-Hut / FIt-SNE (viết tay) và openTSNE theo kích thước n."""
from __future__ import annotations

import time

import numpy as np
import p"""models/tsne_benchmark.py - so sánh các cài đặt t-SNE có sẵn trong thư viện theo kích thước n.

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
MAX_N = {"openTSNE · Barnes-Hut": 30000, "openTSNE · FFT": 100000,
         "sklearn · Barnes-Hut": 10000, "sklearn · exact": 3000}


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


def benchmark(X, labels=None, sizes=(1000, 3000, 10000, 30000, 100000), n_iter=500, seed=0, log=print) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        if n > len(X):
            continue
        idx = rng.choice(len(X), n, replace=False)
        Xs, ls = X[idx], (None if labels is None else labels[idx])
        for m in METHODS:
            if n > MAX_N[m]:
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
andas as pd

from models import tsne_scalable as T
from models.evaluation_cpu import calculate_continuity, calculate_knn_preservation, calculate_trustworthiness


def quality_metrics(X: np.ndarray, Y: np.ndarray, labels: np.ndarray | None, n_eval: int = 3000, seed: int = 0) -> dict:
    """Chất lượng bản đồ trên mẫu con (các thước đo này tốn O(n²))."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_eval, len(X)), replace=False)
    out = {
        "trustworthiness": calculate_trustworthiness(X[idx], Y[idx], 10),
        "continuity": calculate_continuity(X[idx], Y[idx], 10),
        "knn_preservation": calculate_knn_preservation(X[idx], Y[idx], 10),
    }
    if labels is not None:
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        k = len(np.unique(labels))
        out["kmeans_ari_on_map"] = float(adjusted_rand_score(labels, KMeans(k, n_init=5, random_state=0).fit_predict(Y)))
    return out


def _run_opentsne(X, method, n_iter, perplexity, seed):
    from openTSNE import TSNE
    t0 = time.perf_counter()
    emb = TSNE(perplexity=perplexity, n_iter=n_iter, negative_gradient_method="bh" if method == "bh" else "fft",
               random_state=seed, n_jobs=-1, verbose=False).fit(X)
    return np.asarray(emb), time.perf_counter() - t0


def benchmark_methods(X, labels=None, sizes=(1000, 3000, 10000, 30000), n_iter=500, perplexity=30.0,
                      exact_max=4000, opentsne_max=30000, seed=0, log=print) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        idx = rng.choice(len(X), n, replace=False) if n < len(X) else np.arange(len(X))
        Xs, ls = X[idx], (None if labels is None else labels[idx])
        P, perp, _ = T.compute_affinities(Xs, perplexity, seed)   # P dùng chung -> so sánh công bằng
        for m in T.METHODS:
            if m == "exact" and n > exact_max:
                continue
            r = T.fit_tsne(Xs, m, perplexity=perp, n_iter=n_iter, P=P, random_state=seed)
            row = {"n": n, "method": f"tự viết · {m}", "runtime_s": r["timing"]["optimize"],
                   "repulsion_s": r["timing"]["repulsion"], "kl": r["kl_divergence"],
                   **quality_metrics(Xs, r["embedding"], ls)}
            rows.append(row); log(row)
        if n <= opentsne_max:
            for m in ("bh", "fft"):
                Y, sec = _run_opentsne(Xs, m, n_iter, perp, seed)
                row = {"n": n, "method": f"openTSNE · {m}", "runtime_s": sec, "repulsion_s": np.nan, "kl": np.nan,
                       **quality_metrics(Xs, Y, ls)}
                rows.append(row); log(row)
    return pd.DataFrame(rows)


def sweep_theta(X, n=3000, thetas=(0.0, 0.2, 0.5, 0.8, 1.2, 2.0), perplexity=30.0, seed=0) -> pd.DataFrame:
    """Sai số gradient & thời gian lực đẩy của BH theo θ, tại một bản đồ trung gian (sau 200 vòng)."""
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    P, _, _ = T.compute_affinities(Xs, perplexity, seed)
    Y = T.fit_tsne(Xs, "barnes_hut", n_iter=200, P=P)["embedding"]
    ge, _ = T.gradient(Y, P, "exact")
    rows = []
    for th in thetas:
        t0 = time.perf_counter(); g, _ = T.gradient(Y, P, "barnes_hut", theta=th); dt = time.perf_counter() - t0
        rows.append({"theta": th, "rel_grad_error": float(np.linalg.norm(g - ge) / np.linalg.norm(ge)), "seconds": dt})
    return pd.DataFrame(rows)


def sweep_interpolation(X, n=3000, points=(1, 2, 3, 4, 5, 7), perplexity=30.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    P, _, _ = T.compute_affinities(Xs, perplexity, seed)
    Y = T.fit_tsne(Xs, "barnes_hut", n_iter=200, P=P)["embedding"]
    ge, _ = T.gradient(Y, P, "exact")
    rows = []
    for p in points:
        t0 = time.perf_counter(); g, _ = T.gradient(Y, P, "fft", n_interpolation_points=p); dt = time.perf_counter() - t0
        rows.append({"n_interpolation_points": p, "rel_grad_error": float(np.linalg.norm(g - ge) / np.linalg.norm(ge)), "seconds": dt})
    return pd.DataFrame(rows)


def repulsion_scaling(X, sizes=(1000, 2000, 5000, 10000, 20000, 50000, 100000), exact_max=10000, seed=0) -> pd.DataFrame:
    """Thời gian MỘT lần tính lực đẩy theo n (không tính kNN) - thể hiện O(n²) / O(n log n) / O(n)."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        if n > len(X):
            continue
        Y = T._initial_embedding(X[rng.choice(len(X), n, replace=False)], "pca", seed) * 1e4 * 0.1
        for m in T.METHODS:
            if m == "exact" and n > exact_max:
                continue
            T.repulsive_forces(Y[:200], m)  # khởi động JIT
            t0 = time.perf_counter(); T.repulsive_forces(Y, m); rows.append({"n": n, "method": m, "seconds": time.perf_counter() - t0})
    return pd.DataFrame(rows)
