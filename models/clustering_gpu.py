"""CUDA-first clustering backend with CPU fallbacks.

K-Means and GMM are implemented with PyTorch CUDA. DBSCAN uses cuML when
it is available and otherwise falls back to the original scikit-learn estimator.
GMM retains a scikit-learn CPU fallback if CUDA execution fails.

All public function names, signatures, and result keys match clustering_cpu.py.
"""
from __future__ import annotations

import math
import time
import warnings
from typing import Any

import numpy as np
import torch
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score

from utils.constants import (
    DEFAULT_PARAMS,
    FEATURE_SPACES,
    NOISE_LABEL,
    RANDOM_STATE,
    SUPPORTS_PREDICT,
)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA khong kha dung cho clustering_gpu.")
    return torch.device("cuda")


def _to_numpy(value: Any, dtype=None) -> np.ndarray:
    """Convert NumPy/CuPy/cuDF/PyTorch results to a host NumPy array."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "to_numpy"):
        value = value.to_numpy()
    elif hasattr(value, "get"):
        value = value.get()
    return np.asarray(value, dtype=dtype)



def _validate_input(X: np.ndarray, min_samples: int = 2) -> np.ndarray:
    """
    Kiểm tra ma trận đầu vào.

    min_samples=2: dùng khi huấn luyện phân cụm.
    min_samples=1: dùng khi dự đoán một khách hàng mới.
    """
    X_arr = np.asarray(X, dtype=np.float64)

    if (
        X_arr.ndim != 2
        or X_arr.shape[0] < min_samples
        or X_arr.shape[1] < 1
    ):
        raise ValueError(
            f"X phải có shape (n_samples >= {min_samples}, n_features >= 1)."
        )

    if not np.isfinite(X_arr).all():
        raise ValueError("X chứa NaN hoặc Inf.")

    return X_arr



def estimate_dbscan_eps(
    X: np.ndarray,
    min_samples: int = 5,
    quantile: float = 90.0,
) -> float:
    """Estimate DBSCAN eps using chunked CUDA k-NN distances.

    The calculation preserves the CPU implementation's neighbor-count
    convention and percentile rule while avoiding a full n x n allocation.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or len(X_arr) < 2:
        return 0.5
    if not 0.0 <= float(quantile) <= 100.0:
        raise ValueError("quantile phai nam trong [0, 100].")
    try:
        device = _require_cuda()
        xt = torch.as_tensor(X_arr, dtype=torch.float64, device=device)
        n = len(X_arr)
        k = max(1, min(int(min_samples) - 1, n - 1))
        # Bound temporary memory to roughly chunk_size * n distances.
        chunk_size = max(1, min(2048, int(8_000_000 // max(n, 1))))
        kth_parts: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, n, chunk_size):
                stop = min(start + chunk_size, n)
                distances = torch.cdist(xt[start:stop], xt, p=2)
                row_ids = torch.arange(start, stop, device=device)
                local_ids = torch.arange(stop - start, device=device)
                distances[local_ids, row_ids] = float("inf")
                nearest = torch.topk(distances, k=k, dim=1, largest=False).values
                kth_parts.append(nearest[:, -1].detach().cpu().numpy())
        dists = np.concatenate(kth_parts)
        eps = float(np.percentile(dists, quantile))
        if not np.isfinite(eps) or eps <= 0:
            positive = dists[dists > 0]
            eps = float(np.median(positive)) if len(positive) else 0.5
        return round(eps, 4)
    except Exception as exc:
        warnings.warn(
            f"Uoc luong DBSCAN eps tren GPU that bai ({exc}); dung ban CPU.",
            RuntimeWarning,
        )
        from .clustering_cpu import estimate_dbscan_eps as _cpu_estimate
        return _cpu_estimate(X_arr, min_samples=min_samples, quantile=quantile)


class _TorchKMeansModel:
    """Small sklearn-like model wrapper returned by the PyTorch K-Means."""
    def __init__(self, centers: np.ndarray, labels: np.ndarray, inertia: float, n_iter: int):
        self.cluster_centers_ = np.asarray(centers, dtype=np.float64)
        self.labels_ = np.asarray(labels, dtype=np.int32)
        self.inertia_ = float(inertia)
        self.n_iter_ = int(n_iter)
        self.n_features_in_ = int(self.cluster_centers_.shape[1])

    
def predict(self, X: np.ndarray) -> np.ndarray:
    """
    Dự đoán nhãn cụm.
    Cho phép dự đoán chỉ một khách hàng mới.
    """
    # Chỉ cần ít nhất 1 dòng khi predict.
    X_arr = _validate_input(X, min_samples=1)

    # Kiểm tra số đặc trưng phải khớp lúc huấn luyện.
    if X_arr.shape[1] != self.n_features_in_:
        raise ValueError(
            f"Số đặc trưng không khớp: "
            f"mô hình cần {self.n_features_in_}, "
            f"nhưng nhận được {X_arr.shape[1]}."
        )

    device = _require_cuda()

    with torch.no_grad():
        xt = torch.as_tensor(
            X_arr,
            dtype=torch.float64,
            device=device
        )

        centers = torch.as_tensor(
            self.cluster_centers_,
            dtype=xt.dtype,
            device=device
        )

        labels = torch.cdist(xt, centers).argmin(dim=1)

    return labels.cpu().numpy().astype(int)


    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        raise AttributeError("Model result da fit; hay dung labels_ hoac predict().")


def _kmeans_plus_plus(Xt: torch.Tensor, n_clusters: int, generator: torch.Generator) -> torch.Tensor:
    n_samples = Xt.shape[0]
    first = int(torch.randint(n_samples, (1,), generator=generator, device=Xt.device).item())
    selected = [first]
    centers = [Xt[first]]
    closest_sq = torch.sum((Xt - Xt[first]) ** 2, dim=1)

    for _ in range(1, n_clusters):
        total = closest_sq.sum()
        if torch.isfinite(total) and float(total.item()) > 0.0:
            probs = closest_sq / total
            next_idx = int(torch.multinomial(probs, 1, generator=generator).item())
        else:
            remaining = [i for i in range(n_samples) if i not in selected]
            if remaining:
                choice = int(torch.randint(len(remaining), (1,), generator=generator, device=Xt.device).item())
                next_idx = remaining[choice]
            else:
                next_idx = selected[-1]
        selected.append(next_idx)
        centers.append(Xt[next_idx])
        candidate_sq = torch.sum((Xt - Xt[next_idx]) ** 2, dim=1)
        closest_sq = torch.minimum(closest_sq, candidate_sq)
    return torch.stack(centers, dim=0)


def _fit_torch_kmeans_once(
    Xt: torch.Tensor,
    n_clusters: int,
    max_iter: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    generator = torch.Generator(device=Xt.device)
    generator.manual_seed(int(seed))
    centers = _kmeans_plus_plus(Xt, n_clusters, generator)
    n_samples = Xt.shape[0]
    labels = torch.zeros(n_samples, dtype=torch.long, device=Xt.device)
    previous_inertia = None

    for iteration in range(1, max_iter + 1):
        distances = torch.cdist(Xt, centers, p=2)
        labels = distances.argmin(dim=1)
        min_distances = distances.gather(1, labels[:, None]).squeeze(1)
        counts = torch.bincount(labels, minlength=n_clusters)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, labels, Xt)
        new_centers = sums / counts.clamp_min(1).to(Xt.dtype)[:, None]

        empty = torch.nonzero(counts == 0, as_tuple=False).flatten()
        if empty.numel():
            farthest = torch.argsort(min_distances, descending=True)
            for offset, cluster_idx in enumerate(empty.tolist()):
                sample_idx = int(farthest[offset % len(farthest)].item())
                new_centers[cluster_idx] = Xt[sample_idx]

        shift = torch.max(torch.sum((centers - new_centers) ** 2, dim=1))
        centers = new_centers
        inertia_tensor = torch.sum(min_distances ** 2)
        inertia_value = float(inertia_tensor.item())
        if float(shift.item()) <= 1e-10:
            break
        if previous_inertia is not None and abs(previous_inertia - inertia_value) <= 1e-12 * max(1.0, previous_inertia):
            break
        previous_inertia = inertia_value

    final_distances = torch.cdist(Xt, centers, p=2)
    labels = final_distances.argmin(dim=1)
    inertia = torch.sum(final_distances.gather(1, labels[:, None]).squeeze(1) ** 2)
    return centers, labels, inertia, iteration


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
    """Pack clustering results using exactly the CPU result contract."""
    if algorithm not in SUPPORTS_PREDICT:
        raise ValueError(f"algorithm phai thuoc {list(SUPPORTS_PREDICT)}, nhan '{algorithm}'")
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
        "cluster_centers": None if cluster_centers is None else _to_numpy(cluster_centers, np.float64),
        "probabilities": None if probabilities is None else _to_numpy(probabilities, np.float64),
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
    """CUDA-first dispatcher for K-Means, GMM and DBSCAN."""
    if algorithm not in DEFAULT_PARAMS:
        raise ValueError(f"algorithm phai thuoc {list(DEFAULT_PARAMS)}, nhan '{algorithm}'")
    normalized_space = "original" if feature_space == "scaled" else feature_space
    if normalized_space not in FEATURE_SPACES:
        raise ValueError(f"feature_space phai thuoc {list(FEATURE_SPACES)}, nhan '{feature_space}'")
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
    """K-Means using a PyTorch CUDA implementation with CPU fallback."""
    X_arr = _validate_input(X)
    n_clusters = int(n_clusters)
    n_init = int(n_init)
    max_iter = int(max_iter)
    if not 1 <= n_clusters <= len(X_arr):
        raise ValueError("n_clusters phai nam trong [1, n_samples].")
    if n_init < 1 or max_iter < 1:
        raise ValueError("n_init va max_iter phai >= 1.")

    t0 = time.perf_counter()
    try:
        device = _require_cuda()
        torch.manual_seed(int(random_state))
        torch.cuda.manual_seed_all(int(random_state))
        Xt = torch.as_tensor(X_arr, dtype=torch.float64, device=device)
        best = None
        for init_index in range(n_init):
            candidate = _fit_torch_kmeans_once(
                Xt, n_clusters, max_iter, int(random_state) + init_index
            )
            if best is None or float(candidate[2].item()) < float(best[2].item()):
                best = candidate
        centers_t, labels_t, inertia_t, n_iter_used = best
        model = _TorchKMeansModel(
            centers_t.detach().cpu().numpy(),
            labels_t.detach().cpu().numpy(),
            float(inertia_t.item()),
            n_iter_used,
        )
        backend_name = "pytorch-cuda"
    except Exception as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        warnings.warn(f"K-Means CUDA that bai ({exc}); chuyen sang scikit-learn CPU.", RuntimeWarning)
        from .clustering_cpu import run_kmeans as _cpu_run_kmeans
        return _cpu_run_kmeans(
            X_arr, n_clusters=n_clusters, n_init=n_init,
            max_iter=max_iter, random_state=random_state,
        )
    runtime = time.perf_counter() - t0
    params = {
        "n_clusters": n_clusters,
        "n_init": n_init,
        "max_iter": max_iter,
        "random_state": int(random_state),
    }
    result = make_clustering_result(
        "kmeans", model, model.labels_, params, runtime,
        cluster_centers=model.cluster_centers_,
        probabilities=None,
        extra={"inertia": float(model.inertia_)},
    )
    return result


def _gmm_covariance_matrices(
    covariances: torch.Tensor, covariance_type: str, n_features: int
) -> torch.Tensor:
    """Chuẩn hóa mọi kiểu covariance về tensor (K, D, D) để tính Gaussian."""
    if covariance_type == "full":
        return covariances
    if covariance_type == "tied":
        return covariances.unsqueeze(0)
    if covariance_type == "diag":
        return torch.diag_embed(covariances)
    if covariance_type == "spherical":
        return torch.diag_embed(covariances[:, None].expand(-1, n_features))
    raise ValueError("covariance_type phải là full, tied, diag hoặc spherical.")


def _gmm_log_joint(
    X: torch.Tensor,
    weights: torch.Tensor,
    means: torch.Tensor,
    covariances: torch.Tensor,
    covariance_type: str,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Log p(x, component) tính bằng torch trên device của X."""
    n_samples, n_features = X.shape
    cov_full = _gmm_covariance_matrices(covariances, covariance_type, n_features)
    if covariance_type == "tied":
        cov_full = cov_full.expand(means.shape[0], -1, -1)
    chol = torch.linalg.cholesky(cov_full)
    diagonal = torch.diagonal(chol, dim1=-2, dim2=-1)
    log_det = 2.0 * torch.log(diagonal).sum(dim=-1)
    log_weights = torch.log(weights.clamp_min(torch.finfo(X.dtype).tiny))
    const = float(n_features) * math.log(2.0 * math.pi)

    if batch_size is None:
        batch_size = max(128, min(8192, 2_000_000 // max(means.shape[0] * n_features, 1)))
    outputs = []
    for begin in range(0, n_samples, batch_size):
        xb = X[begin:begin + batch_size]
        diff = xb.unsqueeze(0) - means.unsqueeze(1)  # (K, B, D)
        solved = torch.linalg.solve_triangular(chol, diff.transpose(1, 2), upper=False)
        mahalanobis = solved.square().sum(dim=1).transpose(0, 1)  # (B, K)
        log_gaussian = -0.5 * (const + log_det.unsqueeze(0) + mahalanobis)
        outputs.append(log_gaussian + log_weights.unsqueeze(0))
    return torch.cat(outputs, dim=0)


def _gmm_estimate_covariances(
    X: torch.Tensor,
    responsibilities: torch.Tensor,
    means: torch.Tensor,
    covariance_type: str,
    reg_covar: float,
) -> torch.Tensor:
    """M-step covariance update cho bốn covariance_type của GaussianMixture."""
    n_samples, n_features = X.shape
    n_components = means.shape[0]
    nk = responsibilities.sum(dim=0).clamp_min(torch.finfo(X.dtype).eps)
    eye = torch.eye(n_features, dtype=X.dtype, device=X.device)

    if covariance_type in ("diag", "spherical"):
        variances = []
        for component in range(n_components):
            diff = X - means[component]
            weighted_variance = (
                diff.square() * responsibilities[:, component:component + 1]
            ).sum(dim=0) / nk[component]
            variances.append(weighted_variance.clamp_min(reg_covar))
        diagonal = torch.stack(variances, dim=0)
        if covariance_type == "diag":
            return diagonal
        return diagonal.mean(dim=1).clamp_min(reg_covar)

    if covariance_type == "tied":
        scatter_total = torch.zeros((n_features, n_features), dtype=X.dtype, device=X.device)
        for component in range(n_components):
            diff = X - means[component]
            weighted_diff = diff * responsibilities[:, component:component + 1]
            scatter_total += diff.transpose(0, 1) @ weighted_diff
        covariance = scatter_total / float(n_samples)
        covariance = 0.5 * (covariance + covariance.transpose(0, 1))
        return covariance + reg_covar * eye

    covariances = []
    for component in range(n_components):
        diff = X - means[component]
        weighted_diff = diff * responsibilities[:, component:component + 1]
        covariance = diff.transpose(0, 1) @ weighted_diff / nk[component]
        covariance = 0.5 * (covariance + covariance.transpose(0, 1))
        covariances.append(covariance + reg_covar * eye)
    return torch.stack(covariances, dim=0)

def _fit_torch_gmm_once(
    X: torch.Tensor,
    n_components: int,
    covariance_type: str,
    max_iter: int,
    tol: float,
    reg_covar: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int, bool]:
    """Một lượt EM GMM chạy hoàn toàn trên CUDA."""
    generator = torch.Generator(device=X.device)
    generator.manual_seed(int(seed))
    means = _kmeans_plus_plus(X, n_components, generator).clone()
    weights = torch.full(
        (n_components,), 1.0 / n_components, dtype=X.dtype, device=X.device
    )
    centered = X - X.mean(dim=0)
    global_cov = centered.transpose(0, 1) @ centered / max(len(X), 1)
    global_cov = global_cov + reg_covar * torch.eye(
        X.shape[1], dtype=X.dtype, device=X.device
    )
    if covariance_type == "full":
        covariances = global_cov.unsqueeze(0).repeat(n_components, 1, 1)
    elif covariance_type == "tied":
        covariances = global_cov
    elif covariance_type == "diag":
        covariances = torch.diagonal(global_cov).unsqueeze(0).repeat(n_components, 1)
    else:
        base_variance = torch.diagonal(global_cov).mean()
        covariances = base_variance.repeat(n_components)

    previous_bound = None
    converged = False
    lower_bound = float("-inf")
    for iteration in range(1, max_iter + 1):
        log_joint = _gmm_log_joint(X, weights, means, covariances, covariance_type)
        log_norm = torch.logsumexp(log_joint, dim=1)
        lower_bound = float(log_norm.mean().item())
        if previous_bound is not None and abs(lower_bound - previous_bound) < tol:
            converged = True
            break

        responsibilities = torch.exp(log_joint - log_norm[:, None])
        nk = responsibilities.sum(dim=0).clamp_min(torch.finfo(X.dtype).eps)
        weights = nk / nk.sum()
        means = (responsibilities.transpose(0, 1) @ X) / nk[:, None]
        covariances = _gmm_estimate_covariances(
            X, responsibilities, means, covariance_type, reg_covar
        )
        previous_bound = lower_bound

    # Đánh giá lại sau M-step cuối cùng để metrics phản ánh đúng model được trả về.
    final_log_joint = _gmm_log_joint(X, weights, means, covariances, covariance_type)
    final_log_norm = torch.logsumexp(final_log_joint, dim=1)
    lower_bound = float(final_log_norm.mean().item())
    return weights, means, covariances, lower_bound, iteration, converged


class _TorchGaussianMixtureModel:
    """Scikit-learn-like GMM model; parameters are retained on host, inference runs on CUDA."""
    def __init__(
        self,
        weights: torch.Tensor,
        means: torch.Tensor,
        covariances: torch.Tensor,
        covariance_type: str,
        lower_bound: float,
        n_iter: int,
        converged: bool,
    ):
        self.weights_ = _to_numpy(weights, np.float64)
        self.means_ = _to_numpy(means, np.float64)
        self.covariances_ = _to_numpy(covariances, np.float64)
        self.covariance_type = covariance_type
        self.lower_bound_ = float(lower_bound)
        self.n_iter_ = int(n_iter)
        self.converged_ = bool(converged)
        self.n_features_in_ = int(self.means_.shape[1])
        self.n_components = int(self.means_.shape[0])
        self._n_samples_fit = None

    def _log_joint(self, X: np.ndarray) -> torch.Tensor:
        X_arr = _validate_input(X, min_samples=1)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError("Số đặc trưng của X không khớp GMM đã huấn luyện.")
        device = _require_cuda()
        xt = torch.as_tensor(X_arr, dtype=torch.float64, device=device)
        weights = torch.as_tensor(self.weights_, dtype=xt.dtype, device=device)
        means = torch.as_tensor(self.means_, dtype=xt.dtype, device=device)
        covariances = torch.as_tensor(self.covariances_, dtype=xt.dtype, device=device)
        return _gmm_log_joint(xt, weights, means, covariances, self.covariance_type)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            log_joint = self._log_joint(X)
            probs = torch.exp(log_joint - torch.logsumexp(log_joint, dim=1, keepdim=True))
        return _to_numpy(probs, np.float64)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1).astype(int)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            scores = torch.logsumexp(self._log_joint(X), dim=1)
        return _to_numpy(scores, np.float64)

    def score(self, X: np.ndarray) -> float:
        scores = self.score_samples(X)
        return float(np.mean(scores))

    def _n_parameters(self) -> int:
        k, d = self.n_components, self.n_features_in_
        covariance_parameters = {
            "full": k * d * (d + 1) // 2,
            "tied": d * (d + 1) // 2,
            "diag": k * d,
            "spherical": k,
        }[self.covariance_type]
        return (k - 1) + k * d + covariance_parameters

    def aic(self, X: np.ndarray) -> float:
        return float(-2.0 * self.score_samples(X).sum() + 2.0 * self._n_parameters())

    def bic(self, X: np.ndarray) -> float:
        return float(
            -2.0 * self.score_samples(X).sum()
            + self._n_parameters() * math.log(max(len(X), 1))
        )


def run_gmm(
    X: np.ndarray,
    n_components: int = 5,
    covariance_type: str = "full",
    max_iter: int = 100,
    random_state: int = 42,
    n_init: int = 1,
    tol: float = 1e-3,
    reg_covar: float = 1e-6,
) -> dict:
    """Gaussian Mixture Model; EM trên CUDA bằng PyTorch, sklearn chỉ là fallback."""
    X_arr = _validate_input(X)
    n_components = int(n_components)
    n_init = int(n_init)
    max_iter = int(max_iter)
    if not 1 <= n_components <= len(X_arr):
        raise ValueError("n_components phải nằm trong [1, n_samples].")
    if covariance_type not in ("full", "tied", "diag", "spherical"):
        raise ValueError("covariance_type phải là full, tied, diag hoặc spherical.")
    if n_init < 1 or max_iter < 1 or tol < 0 or reg_covar <= 0:
        raise ValueError("n_init/max_iter phải >= 1, tol >= 0 và reg_covar > 0.")

    t0 = time.perf_counter()
    backend_name = "pytorch-cuda"
    backend_error = None
    try:
        device = _require_cuda()
        Xt = torch.as_tensor(X_arr, dtype=torch.float64, device=device)
        best = None
        for init_idx in range(n_init):
            candidate = _fit_torch_gmm_once(
                Xt, n_components, covariance_type, max_iter, float(tol),
                float(reg_covar), int(random_state) + init_idx,
            )
            if best is None or candidate[3] > best[3]:
                best = candidate
        weights_t, means_t, covariances_t, lower_bound, n_iter_used, converged = best
        model = _TorchGaussianMixtureModel(
            weights_t, means_t, covariances_t, covariance_type,
            lower_bound, n_iter_used, converged,
        )
        model._n_samples_fit = int(len(X_arr))
        labels = model.predict(X_arr)
        probs = model.predict_proba(X_arr)
        bic = model.bic(X_arr)
        aic = model.aic(X_arr)
    except Exception as exc:
        backend_error = f"{type(exc).__name__}: {exc}"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        warnings.warn(
            f"GMM PyTorch-CUDA that bai ({exc}); chuyen sang scikit-learn CPU.",
            RuntimeWarning,
            stacklevel=2,
        )
        model = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            max_iter=max_iter,
            random_state=int(random_state),
            n_init=n_init,
            tol=float(tol),
            reg_covar=float(reg_covar),
        ).fit(X_arr)
        labels = model.predict(X_arr)
        probs = model.predict_proba(X_arr)
        bic = float(model.bic(X_arr))
        aic = float(model.aic(X_arr))
        backend_name = "sklearn-cpu-fallback"

    runtime = time.perf_counter() - t0
    params = {
        "n_components": n_components,
        "covariance_type": covariance_type,
        "max_iter": max_iter,
        "random_state": int(random_state),
        "n_init": n_init,
        "tol": float(tol),
        "reg_covar": float(reg_covar),
    }
    extra = {"bic": bic, "aic": aic, "backend": backend_name}
    if backend_error is not None:
        extra["backend_error"] = backend_error
    return make_clustering_result(
        "gmm", model, labels, params, runtime,
        cluster_centers=model.means_, probabilities=probs,
        extra=extra,
    )

def _core_sample_indices_torch(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Calculate DBSCAN core indices in bounded CUDA chunks."""
    device = _require_cuda()
    xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    n = len(X)
    chunk_size = max(1, min(1024, int(4_000_000 // max(n, 1))))
    core_parts = []
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            d = torch.cdist(xt[start:stop], xt, p=2)
            is_core = torch.sum(d <= float(eps), dim=1) >= int(min_samples)
            core_parts.append(is_core.detach().cpu().numpy())
    return np.flatnonzero(np.concatenate(core_parts)).astype(int)


def run_dbscan(
    X: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 5,
) -> dict:
    """DBSCAN uses cuML when available; otherwise uses sklearn CPU."""
    X_arr = _validate_input(X)
    t0 = time.perf_counter()
    backend_name = "scikit-learn-cpu-fallback"
    model = None
    labels = None
    core_indices = None

    try:
        _require_cuda()
        from cuml.cluster import DBSCAN as CuMLDBSCAN
        # cuML is more predictable with float32 input and lower VRAM use.
        X_gpu = X_arr.astype(np.float32, copy=False)
        model = CuMLDBSCAN(eps=float(eps), min_samples=int(min_samples))
        model.fit(X_gpu)
        labels_value = getattr(model, "labels_", None)
        if labels_value is None:
            labels_value = model.fit_predict(X_gpu)
        labels = _to_numpy(labels_value).astype(int)
        core_value = getattr(model, "core_sample_indices_", None)
        if core_value is not None:
            core_indices = _to_numpy(core_value).astype(int)
        else:
            core_indices = _core_sample_indices_torch(X_arr, eps, min_samples)
        backend_name = "cuml-cuda"
    except ImportError:
        from sklearn.cluster import DBSCAN as SklearnDBSCAN
        model = SklearnDBSCAN(eps=float(eps), min_samples=int(min_samples)).fit(X_arr)
        labels = np.asarray(model.labels_, dtype=int)
        core_indices = np.asarray(model.core_sample_indices_, dtype=int)
    except Exception as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        warnings.warn(f"DBSCAN GPU khong kha dung ({exc}); chuyen sang scikit-learn CPU.", RuntimeWarning)
        from sklearn.cluster import DBSCAN as SklearnDBSCAN
        model = SklearnDBSCAN(eps=float(eps), min_samples=int(min_samples)).fit(X_arr)
        labels = np.asarray(model.labels_, dtype=int)
        core_indices = np.asarray(model.core_sample_indices_, dtype=int)

    runtime = time.perf_counter() - t0
    params = {"eps": float(eps), "min_samples": int(min_samples)}
    result = make_clustering_result(
        "dbscan", model, labels, params, runtime,
        cluster_centers=None, probabilities=None,
        extra={"core_sample_indices": core_indices},
    )
    return result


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
                # Ưu tiên bộ đánh giá GPU đang dùng ở evaluation_gpu; nếu không nạp được
                # thì giữ phép tính sklearn làm phương án dự phòng.
                gpu_scores = None
                try:
                    from models import evaluation_gpu as m_eval_gpu
                    gpu_scores = m_eval_gpu.evaluate_clustering(
                        X_arr, labels, runtime_seconds=row["runtime_seconds"]
                    )
                except Exception:
                    gpu_scores = None

                if gpu_scores is not None:
                    row["silhouette_score"] = gpu_scores.get("silhouette_score")
                    row["davies_bouldin_score"] = gpu_scores.get("davies_bouldin_score")

                if row["silhouette_score"] is None:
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
                if row["davies_bouldin_score"] is None:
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

