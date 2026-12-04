"""pages/model_evaluation.py - Trang 5: Thực nghiệm Benchmark 4 không gian × 3 thuật toán."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from models import evaluation as m_eval
from utils import interface
from utils import visualization as viz
from utils.constants import (
    ALGORITHMS,
    DEFAULT_PARAMS,
    FEATURE_SPACES,
    PCA_DEFAULT_VARIANCE,
    SK,
    TSNE_DEFAULTS,
    UMAP_DEFAULTS,
)


def _sample_benchmark_data(sample_n: int, seed: int) -> tuple[np.ndarray, pd.DataFrame]:
    scale = interface.get(SK.SCALE)
    prep = interface.get(SK.PREP)
    Xs = np.asarray(scale["X_scaled"])
    df_clean = prep["df_clean"].reset_index(drop=True)

    if sample_n > 0 and len(Xs) > sample_n:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(Xs), size=int(sample_n), replace=False))
        return Xs[idx], df_clean.iloc[idx].reset_index(drop=True)
    return Xs, df_clean


def _build_representations(
    X_bench: np.ndarray,
    seed: int,
    pca_dim,
    umap_dim: int,
    tsne_perp: float,
    tsne_iter: int,
    warn: bool = True,
    tsne_result: dict | None = None,
) -> dict[str, dict]:
    """Tạo 4 không gian (original, PCA, UMAP, t-SNE 2D) từ cùng một mẫu."""
    reps: dict[str, dict] = {
        "original": {"X": X_bench, "reduction_runtime": 0.0, "n_components": X_bench.shape[1]},
    }
    pca_res = interface.run_pca(X_bench, n_components=pca_dim, random_state=seed)
    reps["pca"] = {
        "X": pca_res["X_pca"], "reduction_runtime": pca_res["runtime_seconds"],
        "n_components": pca_res["n_components"], "raw_result": pca_res,
    }
    try:
        umap_res = interface.run_umap(
            X_bench, n_components=max(2, int(umap_dim)),
            n_neighbors=UMAP_DEFAULTS["n_neighbors"], min_dist=UMAP_DEFAULTS["min_dist"], random_state=seed,
        )
        reps["umap"] = {
            "X": umap_res["embedding"], "reduction_runtime": umap_res["runtime_seconds"],
            "n_components": umap_res["n_components"], "raw_result": umap_res,
        }
    except Exception as exc:  # noqa: BLE001
        if warn:
            st.warning(f"Bỏ qua UMAP do lỗi: {exc}")
    # t-SNE luôn là 2D ở cả hai chế độ nên có thể tái sử dụng cùng embedding.
    # Điều này tránh chạy t-SNE hai lần trong một lượt Benchmark.
    tsne_res = tsne_result
    if tsne_res is None:
        tsne_res = interface.run_tsne(
            X_bench,
            n_components=2,
            perplexity=float(tsne_perp),
            learning_rate=TSNE_DEFAULTS["learning_rate"],
            n_iter=int(tsne_iter),
            random_state=seed,
        )
    reps["tsne"] = {
        "X": tsne_res["embedding"], "reduction_runtime": tsne_res["runtime_seconds"],
        "n_components": 2, "raw_result": tsne_res,
    }
    return reps


def _add_dbcv_scores(
    benchmark_output: dict,
    representations: dict[str, dict],
) -> tuple[dict, bool]:
    """Tính DBCV cho từng cặp (không gian, thuật toán) trong Benchmark."""
    table = benchmark_output["table"].copy()
    scores: list[float | None] = []
    missing_hdbscan = False

    for _, row in table.iterrows():
        space = row["space"]
        algorithm = row["algorithm"]
        X_space = np.asarray(representations[space]["X"])
        labels = np.asarray(benchmark_output["results"][space][algorithm]["labels"])
        try:
            score = m_eval.calculate_dbcv_score(X_space, labels)
        except ImportError:
            missing_hdbscan = True
            scores.extend([None] * (len(table) - len(scores)))
            break
        except (ValueError, FloatingPointError):
            score = None
        scores.append(score)

    table["dbcv_score"] = scores
    result = dict(benchmark_output)
    result["table"] = table
    return result, missing_hdbscan


def _aggregate_seeds(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Trung bình ± độ lệch chuẩn qua các seed cho từng (không gian, thuật toán)."""
    all_rows = pd.concat([t.assign(_seed=i) for i, t in enumerate(tables)], ignore_index=True)
    metrics = ["dbcv_score", "silhouette_original", "davies_bouldin_original", "n_clusters", "noise_ratio", "total_runtime"]
    for m in metrics:
        all_rows[m] = pd.to_numeric(all_rows[m], errors="coerce")
    grp = all_rows.groupby(["space", "algorithm"], sort=False)[metrics].agg(["mean", "std"])
    grp.columns = [f"{a}_{b}" for a, b in grp.columns]
    return grp.reset_index()


def render() -> None:
    st.title("Model Evaluation & Comparison")
    if not interface.require(
        SK.SCALE,
        message="Chưa có dữ liệu chuẩn hóa X_scaled. Hãy chạy bước 1 ở trang Preprocessing & t-SNE trước.",
    ):
        return

    scale = interface.get(SK.SCALE)
    Xs_full = np.asarray(scale["X_scaled"])
    seed = int(interface.get(SK.RANDOM_STATE))

    st.caption(
        "Luồng thực nghiệm độc lập: đánh giá chất lượng giảm chiều (Original / PCA / UMAP / t-SNE) "
        "và so sánh 12 tổ hợp phân cụm (4 không gian × 3 thuật toán) trên cùng một tập mẫu."
    )

    with st.expander("Cấu hình thí nghiệm Benchmark", expanded=True):
        c1, c2, c3 = st.columns(3)
        max_n = len(Xs_full)
        default_sample = min(1500, max_n)
        bench_n = c1.number_input(
            "Số mẫu thực nghiệm (dùng chung cho cả 4 không gian)",
            min_value=min(50, max_n),
            max_value=max_n,
            value=default_sample,
            step=100,
        )
        c2.markdown("**Chế độ đánh giá**")
        c2.info(
            "Một lần chạy sẽ tự động đánh giá cả hai chế độ: "
            "Tiêu chuẩn và Ép đồng đều 2D. Tab B và Tab C luôn dùng chế độ tiêu chuẩn."
        )
        k_clusters = c3.slider("Số cụm K (cho K-Means & GMM)", 2, 10, DEFAULT_PARAMS["kmeans"]["n_clusters"])

        c4, c5, c6 = st.columns(3)
        tsne_perp = c4.slider("t-SNE Perplexity", 5, 50, int(TSNE_DEFAULTS["perplexity"]))
        tsne_iter = c5.number_input("t-SNE Iterations", 250, 2000, 500, step=250)
        run_stability = c6.checkbox(
            "Đo Stability (chạy 3 seeds — chậm hơn)",
            value=False,
            help="Chạy lặp lại với 3 random_state để tính độ ổn định của embedding.",
        )
        n_repeats = st.slider(
            "Số lần lặp toàn bộ thí nghiệm với seed khác nhau (báo cáo trung bình ± độ lệch chuẩn)",
            1, 5, 1,
            help="t-SNE/UMAP phụ thuộc seed nên một lần chạy chưa đủ để kết luận. 3 lần trở lên là hợp lý.",
        )


    if st.button("Chạy cả hai chế độ Benchmark", type="primary"):
        # Xóa kết quả Benchmark cũ trước khi chạy lượt mới.
        interface.reset_from("benchmark")

        X_bench, df_bench = _sample_benchmark_data(int(bench_n), seed)

        if X_bench.ndim != 2 or X_bench.shape[1] < 2:
            st.error("Benchmark cần ít nhất 2 đặc trưng sau tiền xử lý.")
            return
        if len(X_bench) < 50:
            st.error("Benchmark cần ít nhất 50 mẫu để chạy các chỉ số hiện tại.")
            return

        # -------------------------------------------------------------
        # Chế độ tiêu chuẩn:
        # PCA giữ 95% phương sai, UMAP tối đa 5D, t-SNE 2D.
        # Đây là bộ biểu diễn duy nhất được dùng cho Tab B và Tab C.
        # -------------------------------------------------------------
        pca_dim_standard = PCA_DEFAULT_VARIANCE
        umap_dim_standard = min(
            UMAP_DEFAULTS["n_components"],
            max(2, X_bench.shape[1] - 1),
        )

        # -------------------------------------------------------------
        # Chế độ ép đồng đều 2D:
        # PCA 2D, UMAP 2D, t-SNE 2D.
        # Chỉ dùng cho bảng/biểu đồ đánh giá ở Tab A.
        # -------------------------------------------------------------
        pca_dim_2d = 2
        umap_dim_2d = 2

        with st.spinner("Đang chạy chế độ tiêu chuẩn (PCA, UMAP, t-SNE)..."):
            reps_standard = _build_representations(
                X_bench,
                seed,
                pca_dim_standard,
                umap_dim_standard,
                tsne_perp,
                int(tsne_iter),
            )

        with st.spinner("Đang chạy chế độ ép đồng đều 2D (PCA 2D, UMAP 2D)..."):
            reps_2d = _build_representations(
                X_bench,
                seed,
                pca_dim_2d,
                umap_dim_2d,
                tsne_perp,
                int(tsne_iter),
                warn=False,
                # t-SNE đã là 2D trong chế độ tiêu chuẩn, dùng lại đúng embedding đó.
                tsne_result=reps_standard["tsne"]["raw_result"],
            )

        # -------------------------------------------------------------
        # Đánh giá giảm chiều riêng cho từng chế độ.
        # -------------------------------------------------------------
        def _make_precomputed(representations: dict[str, dict]) -> dict[str, dict]:
            return {
                method: {
                    "embedding": representations[method]["X"],
                    "runtime_seconds": representations[method]["reduction_runtime"],
                }
                for method in ("pca", "umap", "tsne")
                if method in representations
            }

        stability_seeds = (
            (seed, seed + 1, seed + 2) if run_stability else (seed,)
        )
        common_eval_kwargs = {
            "n_components": 2,
            "n_neighbors": 10,
            "random_states": stability_seeds,
            "tsne_params": {
                "perplexity": float(tsne_perp),
                "max_iter": int(tsne_iter),
            },
            "sample_size": len(X_bench),
            "random_state": seed,
            "compute_stability": run_stability,
        }

        with st.spinner("Đang đánh giá chất lượng giảm chiều ở cả hai chế độ..."):
            dr_table_standard = interface.compare_dimensionality_reduction_method(
                X_bench,
                precomputed=_make_precomputed(reps_standard),
                **common_eval_kwargs,
            )
            dr_table_2d = interface.compare_dimensionality_reduction_method(
                X_bench,
                precomputed=_make_precomputed(reps_2d),
                **common_eval_kwargs,
            )

        # -------------------------------------------------------------
        # Clustering chỉ chạy trên bộ biểu diễn TIÊU CHUẨN.
        # Tuyệt đối không truyền reps_2d vào Tab B / Tab C.
        # -------------------------------------------------------------
        clust_params = {
            "kmeans": {"n_clusters": int(k_clusters)},
            "gmm": {"n_components": int(k_clusters)},
            "dbscan": {"eps": None, "min_samples": 5},
        }

        with st.spinner("Đang chạy Clustering Benchmark trên chế độ tiêu chuẩn (4 không gian × 3 thuật toán)..."):
            bench_out = interface.benchmark_clustering_spaces(
                reps_standard,
                clustering_params=clust_params,
                X_original=X_bench,
                random_state=seed,
            )
            bench_out, dbcv_missing_hdbscan = _add_dbcv_scores(bench_out, reps_standard)

        # Các lần lặp bổ sung của Tab B cũng luôn sử dụng chế độ tiêu chuẩn.
        repeat_tables = [bench_out["table"]]
        if n_repeats > 1:
            for extra in range(1, int(n_repeats)):
                repeat_seed = seed + extra
                with st.spinner(
                    f"Lặp Clustering Benchmark với seed {repeat_seed} "
                    f"({extra + 1}/{n_repeats})..."
                ):
                    reps_i = _build_representations(
                        X_bench,
                        repeat_seed,
                        pca_dim_standard,
                        umap_dim_standard,
                        tsne_perp,
                        int(tsne_iter),
                        warn=False,
                    )
                    out_i = interface.benchmark_clustering_spaces(
                        reps_i,
                        clustering_params=clust_params,
                        X_original=X_bench,
                        random_state=repeat_seed,
                    )
                    out_i, repeat_missing_hdbscan = _add_dbcv_scores(out_i, reps_i)
                    dbcv_missing_hdbscan = dbcv_missing_hdbscan or repeat_missing_hdbscan
                    repeat_tables.append(out_i["table"])

        if dbcv_missing_hdbscan:
            st.warning("Chưa thể tính DBCV vì thiếu thư viện hdbscan. Cài đặt bằng `pip install hdbscan` để bật chỉ số này.")

        # Lưu riêng hai chế độ để Tab A không ảnh hưởng Tab B / Tab C.
        interface.put(SK.BENCHMARK_SAMPLE, {"X": X_bench, "df": df_bench})
        interface.put(SK.BENCHMARK_REPRESENTATIONS, reps_standard)
        interface.put(SK.BENCHMARK_REDUCTION_TABLE, dr_table_standard)
        interface.put(SK.BENCHMARK_REPRESENTATIONS_2D, reps_2d)
        interface.put(SK.BENCHMARK_REDUCTION_TABLE_2D, dr_table_2d)
        interface.put(SK.BENCHMARK_CLUSTER_TABLE, bench_out["table"])
        interface.put(SK.BENCHMARK_CLUSTER_RESULTS, bench_out["results"])
        interface.put(SK.BENCHMARK_REPEATS, repeat_tables)

    dr_table_standard = interface.get(SK.BENCHMARK_REDUCTION_TABLE)
    dr_table_2d = interface.get(SK.BENCHMARK_REDUCTION_TABLE_2D)
    bench_table = interface.get(SK.BENCHMARK_CLUSTER_TABLE)

    # Tab B và Tab C luôn dùng representations tiêu chuẩn.
    reps = interface.get(SK.BENCHMARK_REPRESENTATIONS, {})
    # reps_2d chỉ dành cho Tab A.
    reps_2d = interface.get(SK.BENCHMARK_REPRESENTATIONS_2D, {})

    bench_results = interface.get(SK.BENCHMARK_CLUSTER_RESULTS, {})
    bench_sample = interface.get(SK.BENCHMARK_SAMPLE)
    repeat_tables = interface.get(SK.BENCHMARK_REPEATS) or []

    # Tính bổ sung DBCV cho kết quả đang lưu từ phiên chạy trước khi nâng cấp trang.
    if bench_table is not None and "dbcv_score" not in bench_table.columns:
        saved_output, dbcv_missing_hdbscan = _add_dbcv_scores(
            {"table": bench_table, "results": bench_results}, reps
        )
        bench_table = saved_output["table"]
        interface.put(SK.BENCHMARK_CLUSTER_TABLE, bench_table)
        if dbcv_missing_hdbscan:
            st.warning("Chưa thể tính DBCV vì thiếu thư viện hdbscan. Cài đặt bằng `pip install hdbscan` để bật chỉ số này.")
        repeat_tables = [
            table if "dbcv_score" in table.columns else table.assign(dbcv_score=np.nan)
            for table in repeat_tables
        ]
        interface.put(SK.BENCHMARK_REPEATS, repeat_tables)

    if dr_table_standard is None or dr_table_2d is None or bench_table is None:
        st.info("Bấm nút **Chạy cả hai chế độ Benchmark** ở trên để thực hiện thí nghiệm.")
        return

    tab_a, tab_b, tab_c = st.tabs([
        "Tab A — Dimensionality Reduction",
        "Tab B — Clustering Benchmark (4×3)",
        "Tab C — Visualization",
    ])

    # -----------------------------------------------------------------------
    # TAB A: DIMENSIONALITY REDUCTION - HIỂN THỊ CẢ HAI CHẾ ĐỘ
    # -----------------------------------------------------------------------
    with tab_a:
        st.subheader("A.1 — Đánh giá theo cấu hình tiêu chuẩn")
        st.caption(
            "PCA giữ 95% phương sai, UMAP tối đa 5 chiều và t-SNE 2 chiều. "
            "Đây là chế độ tiêu chuẩn được dùng cho Tab B và Tab C."
        )

        def _display_reduction_table(table: pd.DataFrame) -> None:
            show_dr = table.copy()
            show_dr["method"] = show_dr["method"].map(FEATURE_SPACES).fillna(show_dr["method"])
            show_dr = show_dr.rename(columns={
                "method": "Phương pháp",
                "n_components": "Số chiều",
                "runtime_seconds": "Thời gian (s)",
                "trustworthiness": "Trustworthiness",
                "continuity": "Continuity",
                "knn_preservation": "k-NN Preservation",
                "spearman_rank_correlation": "Spearman",
                "stability_score": "Stability",
                "note": "Ghi chú",
            })
            numeric_columns = [
                "Thời gian (s)", "Trustworthiness", "Continuity",
                "k-NN Preservation", "Spearman", "Stability",
            ]
            for column in numeric_columns:
                if column in show_dr.columns:
                    show_dr[column] = pd.to_numeric(show_dr[column], errors="coerce")

            st.dataframe(
                show_dr.drop(columns=["n_samples", "n_neighbors"], errors="ignore").style.format(
                    {column: "{:.3f}" for column in numeric_columns if column in show_dr.columns},
                    na_rep="N/A",
                ),
                hide_index=True,
                width="stretch",
            )

        _display_reduction_table(dr_table_standard)

        standard_embeddings_2d = {
            method: reps[method]["X"]
            for method in ("pca", "umap", "tsne")
            if method in reps and np.asarray(reps[method]["X"]).ndim == 2
            and np.asarray(reps[method]["X"]).shape[1] >= 2
        }
        ref_labels = bench_results.get("original", {}).get("kmeans", {}).get("labels")
        st.plotly_chart(
            viz.plot_reduction_comparison(standard_embeddings_2d, labels=ref_labels),
            width="stretch",
        )

        if "pca" in reps and "raw_result" in reps["pca"]:
            with st.expander("Chi tiết phương sai giải thích của PCA tiêu chuẩn (Scree Plot)"):
                var_df = interface.get_explained_variance(reps["pca"]["raw_result"])
                st.plotly_chart(
                    viz.plot_scree(var_df, target=PCA_DEFAULT_VARIANCE),
                    width="stretch",
                )

        st.divider()
        st.subheader("A.2 — Đánh giá khi ép đồng đều về 2D")
        st.caption(
            "PCA, UMAP và t-SNE đều được đưa về 2 chiều. "
            "Original vẫn giữ nguyên số chiều ban đầu và chỉ đóng vai trò không gian tham chiếu."
        )
        _display_reduction_table(dr_table_2d)

        equal_2d_embeddings = {
            method: reps_2d[method]["X"]
            for method in ("pca", "umap", "tsne")
            if method in reps_2d and np.asarray(reps_2d[method]["X"]).ndim == 2
            and np.asarray(reps_2d[method]["X"]).shape[1] >= 2
        }
        st.plotly_chart(
            viz.plot_reduction_comparison(equal_2d_embeddings, labels=ref_labels),
            width="stretch",
        )

        if "pca" in reps_2d and "raw_result" in reps_2d["pca"]:
            with st.expander("Chi tiết phương sai giải thích của PCA 2D"):
                var_df_2d = interface.get_explained_variance(reps_2d["pca"]["raw_result"])
                st.plotly_chart(
                    viz.plot_scree(var_df_2d, target=None),
                    width="stretch",
                )

    # -----------------------------------------------------------------------
    # TAB B: CLUSTERING BENCHMARK (12 TRƯỜNG HỢP)
    # -----------------------------------------------------------------------
    with tab_b:
        st.subheader("Bảng so sánh 12 cấu hình — chế độ tiêu chuẩn")
        st.caption(
            "**Cách đọc:** **Silhouette / DB (Original)**: "
            "nhãn cụm của từng cấu hình được đo lại trên cùng một không gian gốc `X_scaled`, nên so sánh được giữa "
            "các không gian. **Silhouette (Space)** đo trong chính không gian giảm chiều đó nên *không so sánh được*: "
            "embedding 2D luôn gom điểm thành khối nên điểm này cao ngay cả với dữ liệu ngẫu nhiên."
        )
        show_b = bench_table.drop(columns=["ari_score"], errors="ignore").copy()
        show_b["space"] = show_b["space"].map(
            {"original": "Original", "pca": "PCA", "umap": "UMAP", "tsne": "t-SNE"}
        ).fillna(show_b["space"])
        show_b["algorithm"] = show_b["algorithm"].map(ALGORITHMS).fillna(show_b["algorithm"])
        show_b["noise_ratio"] = show_b["noise_ratio"] * 100.0
        show_b = show_b.rename(columns={
            "space": "Không gian",
            "algorithm": "Thuật toán",
            "n_features": "Số chiều",
            "n_clusters": "Số cụm",
            "n_noise": "Noise",
            "noise_ratio": "Tỷ lệ Noise (%)",
            "reduction_runtime": "T_giảm chiều (s)",
            "clustering_runtime": "T_phân cụm (s)",
            "total_runtime": "Tổng T (s)",
            "silhouette_space": "Silhouette (Space)",
            "davies_bouldin_space": "DB (Space)",
            "silhouette_original": "Silhouette (Original)",
            "davies_bouldin_original": "DB (Original)",
            "dbcv_score": "DBCV (Space)",
            "note": "Ghi chú",
        })
        fmt_cols = {
            "Tỷ lệ Noise (%)": "{:.1f}%",
            "T_giảm chiều (s)": "{:.3f}",
            "T_phân cụm (s)": "{:.3f}",
            "Tổng T (s)": "{:.3f}",
            "Silhouette (Space)": "{:.3f}",
            "DB (Space)": "{:.3f}",
            "Silhouette (Original)": "{:.3f}",
            "DB (Original)": "{:.3f}",
            "DBCV (Space)": "{:.3f}",
        }
        for c in fmt_cols:
            show_b[c] = pd.to_numeric(show_b[c], errors="coerce")
        main_cols = ["Không gian", "Thuật toán", "Số chiều", "Số cụm", "DBCV (Space)", "Silhouette (Original)", "DB (Original)"]
        rest_cols = [c for c in show_b.columns if c not in main_cols and c != "n_samples"]
        st.dataframe(
            show_b[[c for c in main_cols if c in show_b.columns] + rest_cols].style.format(fmt_cols, na_rep="N/A"),
            hide_index=True,
            width="stretch",
        )

        if len(repeat_tables) > 1:
            st.markdown(f"**Trung bình ± độ lệch chuẩn qua {len(repeat_tables)} seed**")
            agg = _aggregate_seeds(repeat_tables)
            agg["space"] = agg["space"].map({"original": "Original", "pca": "PCA", "umap": "UMAP", "tsne": "t-SNE"}).fillna(agg["space"])
            agg["algorithm"] = agg["algorithm"].map(ALGORITHMS).fillna(agg["algorithm"])

            def _pm(mean, std, nd=3):
                if pd.isna(mean):
                    return "N/A"
                return f"{mean:.{nd}f} ± {0.0 if pd.isna(std) else std:.{nd}f}"

            agg_show = pd.DataFrame({
                "Không gian": agg["space"],
                "Thuật toán": agg["algorithm"],
                "Số cụm": [_pm(m, sd, 1) for m, sd in zip(agg["n_clusters_mean"], agg["n_clusters_std"])],
                "Silhouette (Original)": [_pm(m, sd) for m, sd in zip(agg["silhouette_original_mean"], agg["silhouette_original_std"])],
                "DB (Original)": [_pm(m, sd) for m, sd in zip(agg["davies_bouldin_original_mean"], agg["davies_bouldin_original_std"])],
                "DBCV (Space)": [_pm(m, sd) for m, sd in zip(agg["dbcv_score_mean"], agg["dbcv_score_std"])],
            })
            st.dataframe(agg_show, hide_index=True, width="stretch")

        st.plotly_chart(viz.plot_runtime_comparison(bench_table), width="stretch")

        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            st.plotly_chart(
                viz.plot_benchmark_heatmap(
                    bench_table,
                    metric="silhouette_original",
                    title="Silhouette trên dữ liệu gốc (càng cao càng tốt)",
                ),
                width="stretch",
                theme=None,
            )
        with c_right:
            if bench_table["dbcv_score"].notna().any():
                st.plotly_chart(
                    viz.plot_benchmark_heatmap(
                        bench_table,
                        metric="dbcv_score",
                        title="DBCV theo không gian & thuật toán (càng cao càng tốt)",
                    ),
                    width="stretch",
                    theme=None,
                )
            else:
                st.info("DBCV chưa có giá trị để hiển thị.")

        st.plotly_chart(
            viz.plot_metric_by_space(
                bench_table,
                metric="silhouette_original",
                title="So sánh Silhouette (Original) giữa các thuật toán trên từng không gian",
            ),
            width="stretch",
            theme=None,
        )

    # -----------------------------------------------------------------------
    # TAB C: VISUALIZATION TỪNG CẤU HÌNH
    # -----------------------------------------------------------------------
    with tab_c:
        st.subheader("Trực quan hóa từng cấu hình — chế độ tiêu chuẩn")
        avail_spaces = list(bench_results.keys())
        sel_col1, sel_col2, sel_col3 = st.columns(3)
        sel_space = sel_col1.selectbox(
            "Không gian dữ liệu",
            avail_spaces,
            format_func=lambda s: FEATURE_SPACES.get(s, s),
        )
        sel_algo = sel_col2.selectbox(
            "Thuật toán phân cụm",
            list(ALGORITHMS.keys()),
            format_func=lambda a: ALGORITHMS[a],
        )
        view_options = [s for s in ("tsne", "umap", "pca") if s in reps and np.asarray(reps[s]["X"]).shape[1] >= 2]
        view_space = sel_col3.selectbox(
            "Tọa độ hiển thị 2D",
            view_options,
            format_func=lambda s: s.upper(),
        )

        res_item = bench_results[sel_space][sel_algo]
        row_info = bench_table[(bench_table["space"] == sel_space) & (bench_table["algorithm"] == sel_algo)].iloc[0]

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Số cụm", int(res_item["n_clusters"]))
        m2.metric("Tỷ lệ Noise", f"{row_info['noise_ratio'] * 100:.1f}%")
        m3.metric("DBCV (Space)", "N/A" if pd.isna(row_info["dbcv_score"]) else f"{row_info['dbcv_score']:.3f}")
        m4.metric("Silhouette (Original)", "N/A" if pd.isna(row_info["silhouette_original"]) else f"{row_info['silhouette_original']:.3f}")
        m5.metric("Tổng thời gian", f"{row_info['total_runtime']:.3f} s")

        left_v, right_v = st.columns([1, 2], gap="large")
        with left_v:
            st.plotly_chart(viz.plot_cluster_sizes(res_item["cluster_sizes"]), width="stretch")
        with right_v:
            coords = np.asarray(reps[view_space]["X"])
            hover = interface.hover_dataframe(bench_sample["df"]) if bench_sample else None
            st.plotly_chart(
                viz.plot_scatter_2d(
                    coords,
                    labels=res_item["labels"],
                    hover_df=hover,
                    axis_prefix=view_space.upper(),
                    title=f"Nhãn {ALGORITHMS[sel_algo]} trên {sel_space.upper()} (vẽ trên {view_space.upper()})",
                ),
                width="stretch",
            )