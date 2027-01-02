"""So sánh các cài đặt t-SNE của thư viện theo n; ghi CSV + PNG vào results/tsne_scaling/.

Dùng: python run_tsne_scaling_experiment.py [--quick]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from models.data_processing import preprocess_data, scale_data
from models.tsne_benchmark import benchmark, run_one, sweep_params
from utils.constants import RECOMMENDED_FEATURES

OUT = Path("results/tsne_scaling")
SRC = Path("data/raw/synthetic_customers_11cols.csv")


def load():
    df = pd.read_csv(SRC)
    prep = preprocess_data(df, feature_columns=list(RECOMMENDED_FEATURES), drop_duplicates=False)
    return np.asarray(scale_data(prep["X"])["X_scaled"], float)


def main(quick):
    OUT.mkdir(parents=True, exist_ok=True)
    X = load()
    sizes = (1000, 3000) if quick else (1000, 3000, 10000, 20000, 30000, 100000)
    old = pd.read_csv(OUT / "benchmark.csv") if (OUT / "benchmark.csv").exists() and not quick else None
    skip = set() if old is None else set(zip(old["n"], old["method"]))
    # chỉ so sánh Barnes-Hut với FFT (cùng thư viện openTSNE); bỏ các cài đặt scikit-learn
    skip |= {(n, m) for n in sizes for m in ("sklearn · Barnes-Hut", "sklearn · exact")}
    new = benchmark(X, sizes=sizes, n_iter=300 if quick else 500, skip=skip)
    bm = pd.concat([old, new], ignore_index=True) if old is not None else new
    bm = bm.sort_values(["method", "n"]).reset_index(drop=True); bm.to_csv(OUT / "benchmark.csv", index=False)
    if not (OUT / "param_sweep.csv").exists() or quick:
        sweep_params(X, n=2000 if quick else 5000, n_iter=300 if quick else 500).to_csv(OUT / "param_sweep.csv", index=False)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for m, g in bm.groupby("method"):
        axs[0].loglog(g.n, g.runtime_s, "o-", label=m)
        axs[1].plot(g.n, g.trustworthiness, "o-", label=m)
        axs[2].plot(g.n, g.knn_preservation, "o-", label=m)
    axs[0].set(xlabel="n", ylabel="giây", title="Thời gian chạy"); axs[1].set(xlabel="n", title="Trustworthiness")
    axs[2].set(xlabel="n", title="Bảo toàn kNN"); axs[0].legend(fontsize=7)
    for a in axs: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "benchmark.png", dpi=150); plt.close(fig)

    n_map = 2000 if quick else 10000
    idx = np.random.default_rng(1).choice(len(X), n_map, replace=False)
    # Bộ dữ liệu không có nhãn thật: tô màu theo cụm K-Means (K=5) trên dữ liệu gốc, chỉ để minh họa
    labels = KMeans(5, n_init=10, random_state=0).fit_predict(X[idx])
    names = ["openTSNE · Barnes-Hut", "openTSNE · FFT"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
    for a, m in zip(axs, names):
        r = run_one(X[idx], m, n_iter=300 if quick else 500)
        a.scatter(*r["embedding"].T, c=labels, s=2, cmap="tab10"); a.axis("off")
        a.set_title(f"{m} ({r['runtime_s']:.0f}s)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "maps.png", dpi=150); plt.close(fig)
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); main(ap.parse_args().quick)
