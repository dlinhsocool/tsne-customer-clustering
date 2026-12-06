"""
models/clustering.py
====================
Người phụ trách: Duy Lĩnh (mô hình hóa & thực nghiệm)

NHIỆM VỤ FILE: chạy K-Means, GMM, DBSCAN trên một không gian đặc trưng
("original" | "pca" | "umap" | "tsne") và trả về định dạng ClusteringResult thống nhất.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from utils.constants import (
    DEFAULT_PARAMS,
    FEATURE_SPACES,

    NOISE_LABEL,
    RANDOM_STATE,
    SUPPORTS_PREDICT,
)


def estimate_dbscan_eps(
    X: np.ndarray,
    min_samples: int = 5,
    quantile: float = 90.0,
) -> float:
    """Ước lượng eps phù hợp cho từng không gian dựa trên k-distance graph."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or len(X_arr) < 2:
        return 0.5
    n_neighbors = max(1, min(int(min_samples) - 1, len(X_arr) - 1))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean").fit(X_arr)
    dists = nn.kneighbors(return_distance=True)[0][:, -1]
    eps = float(np.percentile(dists, quantile))
    if not np.isfinite(eps) or eps <= 0:
        pos = dists[dists > 0]
        eps = float(np.median(pos)) if len(pos) > 0 else 0.5
    return round(eps, 4)


def make_clustering_result(
    algorithm: str,
    model: Any,
    labels: np.ndarray,
    params: dict,
    runtime_seconds: float | None = None,
    cluster_centers: np.ndarray | None = None,
    probabilities: np.ndarray | None = None,
    extra: dict | None = None,
) -> dict:
    """Đóng gói kết quả phân cụm theo đúng hợp đồng."""
    if algorithm not in SUPPORTS_PREDICT:
        raise ValueError(f"algorithm phải thuộc {list(SUPPORTS_PREDICT)}, nhận '{algorithm}'")
    labels = np.asarray(labels).astype(int)
    unique, counts = np.unique(labels, return_counts=True)
    sizes = {int(u): int(c) for u, c in zip(unique, counts)}
    n_noise = int(sizes.get(NOISE_LABEL, 0))
    n_clusters = int(len([u for u in unique if u != NOISE_LABEL]))
    full_extra = {"inertia": None, "bic": None, "aic": None, "core_sample_indices": None}
    full_extra.update(extra or {})
    return {
        "algorithm": algorithm,
        "model": model,
        "labels": labels,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "cluster_sizes": sizes,
        "cluster_centers": cluster_centers,
        "probabilities": probabilities,
        "params": dict(params),
        "feature_space": None,
        "supports_predict": SUPPORTS_PREDICT[algorithm],
        "runtime_seconds": runtime_seconds,
        "extra": full_extra,
    }


def run_clustering(
    X: np.ndarray,
    algorithm: str,
    params: dict | None = None,
    feature_space: str = "original",
    random_state: int = RANDOM_STATE,
) -> dict:
    """Hàm điều phối phân cụm trên không gian 'original' | 'pca' | 'umap' | 'tsne'."""
    if algorithm not in DEFAULT_PARAMS:
        raise ValueError(f"algorithm phải thuộc {list(DEFAULT_PARAMS)}, nhận '{algorithm}'")

    normalized_space = "original" if feature_space == "scaled" else feature_space
    if normalized_space not in FEATURE_SPACES:
        raise ValueError(
            f"feature_space phải thuộc {list(FEATURE_SPACES)}, nhận '{feature_space}'"
        )

    merged = {**DEFAULT_PARAMS[algorithm], **(params or {})}
    if algorithm == "kmeans":
        result = run_kmeans(X, random_state=random_state, **merged)
    elif algorithm == "gmm":
        result = run_gmm(X, random_state=random_state, **merged)
    else:
        if merged.get("eps") is None:
            merged["eps"] = estimate_dbscan_eps(X, min_samples=int(merged.get("min_samples", 5)))
        result = run_dbscan(X, **merged)

    result["feature_space"] = normalized_space
    return result


def run_kmeans(
    X: np.ndarray,
    n_clusters: int = 5,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int = 42,
) -> dict:
    """K-Means."""
    t0 = time.perf_counter()
    model = KMeans(
        n_clusters=int(n_clusters),
        n_init=int(n_init),
        max_iter=int(max_iter),
        random_state=int(random_state),
    ).fit(X)
    runtime = time.perf_counter() - t0

    params = {
        "n_clusters": int(n_clusters),
        "n_init": int(n_init),
        "max_iter": int(max_iter),
        "random_state": int(random_state),
    }
    return make_clustering_result(
        "kmeans",
        model,
        model.labels_,
        params,
        runtime,
        cluster_centers=model.cluster_centers_,
        probabilities=None,
        extra={"inertia": float(model.inertia_)},
    )


def run_gmm(
    X: np.ndarray,
    n_components: int = 5,
    covariance_type: str = "full",
    max_iter: int = 100,
    random_state: int = 42,
) -> dict:
    """Gaussian Mixture Model."""
    t0 = time.perf_counter()
    model = GaussianMixture(
        n_components=int(n_components),
        covariance_type=covariance_type,
        max_iter=int(max_iter),
        random_state=int(random_state),
    ).fit(X)
    labels = model.predict(X)
    probs = model.predict_proba(X)
    runtime = time.perf_counter() - t0

    params = {
        "n_components": int(n_components),
        "covariance_type": covariance_type,
        "max_iter": int(max_iter),
        "random_state": int(random_state),
    }
    return make_clustering_result(
        "gmm",
        model,
        labels,
        params,
        runtime,
        cluster_centers=model.means_,
        probabilities=probs,
        extra={"bic": float(model.bic(X)), "aic": float(model.aic(X))},
    )


def run_dbscan(
    X: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 5,
) -> dict:
    """DBSCAN. Nhãn noise = -1; không có predict (supports_predict=False)."""
    t0 = time.perf_counter()
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit(X)
    runtime = time.perf_counter() - t0

    params = {"eps": float(eps), "min_samples": int(min_samples)}
    return make_clustering_result(
        "dbscan",
        model,
        model.labels_,
        params,
        runtime,
        cluster_centers=None,
        probabilities=None,
        extra={"core_sample_indices": model.core_sample_indices_},
    )


def scan_k_range(
    X: np.ndarray,
    algorithm: str,
    k_values,
    params: dict | None = None,
    random_state: int = RANDOM_STATE,
    silhouette_sample_size: int | None = 10000,
) -> dict:
    """Thử lần lượt từng K và trả về các chỉ số để chọn K.

    K-Means được đề xuất theo Silhouette cao nhất; GMM theo BIC thấp nhất.
    Davies-Bouldin, Inertia/AIC và thời gian chạy được trả về để đối chiếu.
    """
    if algorithm not in ("kmeans", "gmm"):
        raise ValueError("scan_k_range chỉ hỗ trợ 'kmeans' và 'gmm'.")

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 3 or X_arr.shape[1] < 1:
        raise ValueError("X phải có ít nhất 3 mẫu và 1 đặc trưng để quét K.")
    if not np.isfinite(X_arr).all():
        raise ValueError("X chứa NaN hoặc Inf.")

    ks = sorted({int(k) for k in k_values})
    if not ks:
        raise ValueError("k_values không được để trống.")
    if any(k < 2 or k >= len(X_arr) for k in ks):
        raise ValueError("Mỗi K phải nằm trong [2, n_samples - 1].")

    config = dict(params or {})
    config.pop("n_clusters" if algorithm == "kmeans" else "n_components", None)
    config.pop("random_state", None)
    rows = []

    for k in ks:
        row = {
            "k": int(k),
            "n_clusters": None,
            "silhouette_score": None,
            "davies_bouldin_score": None,
            "inertia": None,
            "bic": None,
            "aic": None,
            "runtime_seconds": None,
            "error": None,
        }
        try:
            if algorithm == "kmeans":
                result = run_kmeans(
                    X_arr, n_clusters=k, random_state=int(random_state), **config
                )
            else:
                result = run_gmm(
                    X_arr, n_components=k, random_state=int(random_state), **config
                )

            labels = np.asarray(result["labels"], dtype=int)
            unique = np.unique(labels)
            row["n_clusters"] = int(len(unique))
            row["runtime_seconds"] = float(result["runtime_seconds"] or 0.0)
            extra = result.get("extra", {})
            row["inertia"] = extra.get("inertia")
            row["bic"] = extra.get("bic")
            row["aic"] = extra.get("aic")

            if 2 <= len(unique) < len(labels):
                try:
                    if silhouette_sample_size and len(labels) > int(silhouette_sample_size):
                        row["silhouette_score"] = float(silhouette_score(
                            X_arr, labels, sample_size=int(silhouette_sample_size),
                            random_state=int(random_state),
                        ))
                    else:
                        row["silhouette_score"] = float(silhouette_score(X_arr, labels))
                except (ValueError, FloatingPointError):
                    row["silhouette_score"] = None
                try:
                    row["davies_bouldin_score"] = float(davies_bouldin_score(X_arr, labels))
                except (ValueError, FloatingPointError):
                    row["davies_bouldin_score"] = None
        except Exception as exc:  # noqa: BLE001 - lưu lỗi riêng cho K này, tiếp tục các K còn lại
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    successful = [r for r in rows if r["error"] is None]
    if algorithm == "gmm":
        scored = [r for r in successful if r["bic"] is not None and np.isfinite(r["bic"])]
        criterion = "BIC thấp nhất"
        best = min(scored, key=lambda r: r["bic"]) if scored else None
    else:
        scored = [
            r for r in successful
            if r["silhouette_score"] is not None and np.isfinite(r["silhouette_score"])
        ]
        criterion = "Silhouette cao nhất"
        best = max(scored, key=lambda r: r["silhouette_score"]) if scored else None

    if best is None:
        scored = [
            r for r in successful
            if r["silhouette_score"] is not None and np.isfinite(r["silhouette_score"])
        ]
        best = max(scored, key=lambda r: r["silhouette_score"]) if scored else None
        criterion = "Silhouette cao nhất (dự phòng)"

    return {
        "algorithm": algorithm,
        "metrics": rows,
        "best_k": None if best is None else int(best["k"]),
        "recommendation_metric": criterion,
    }

