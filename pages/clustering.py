"""pages/clustering.py - Trang 4: Phân cụm trên dữ liệu gốc đã chuẩn hóa (X_scaled)."""
from __future__ import annotations

import hashlib
import numpy as np

import pandas as pd
import plotly.express as px
import streamlit as st

from models import clustering as m_clustering
from utils import interface
from utils import visualization as viz
from utils.constants import ALGORITHMS, DEFAULT_PARAMS, SK, SUPPORTS_PREDICT

_ALGO_NOTES = {
    "kmeans": "Chia thành K cụm hình cầu trên X_scaled bằng cách cực tiểu tổng bình phương khoảng cách tới tâm.",
    "gmm": "Mô hình hỗn hợp Gauss (GMM) trên X_scaled; cho phép cụm hình elip và trả về xác suất thuộc cụm.",
    "dbscan": "Phân cụm theo mật độ trên X_scaled; không cần chọn trước K; điểm lẻ loi có nhãn Noise (-1).",
}


def _params_form(algo: str) -> dict:
    d = DEFAULT_PARAMS[algo]
    if algo == "kmeans":
        a, b = st.columns(2)
        return {
            "n_init": a.number_input("n_init", 1, 50, d["n_init"]),
            "max_iter": b.number_input("max_iter", 50, 1000, d["max_iter"], step=50),
        }
    if algo == "gmm":
        a, b = st.columns(2)
        return {
            "covariance_type": a.selectbox(
                "Covariance",
                ["full", "tied", "diag", "spherical"],
                index=["full", "tied", "diag", "spherical"].index(d["covariance_type"]),
            ),
            "max_iter": b.number_input("max_iter", 20, 1000, d["max_iter"], step=20),
        }
    a, b, c = st.columns(3)
    auto_eps = a.checkbox("Tự động ước lượng eps (k-NN)", value=True)
    eps_val = b.slider("eps thủ công", 0.1, 8.0, 2.5, step=0.1, disabled=auto_eps)
    min_s = c.slider("min_samples", 2, 50, d["min_samples"])
    return {"eps": None if auto_eps else float(eps_val), "min_samples": int(min_s)}


def _scan_k_candidates(
    X,
    algo: str,
    k_values: list[int],
    params: dict,
    random_state: int,
) -> dict:
    """Dùng scanner của backend đang được ứng dụng nạp; có fallback qua interface."""
    scanner = getattr(m_clustering, "scan_k_range", None)
    if callable(scanner):
        return scanner(
            X,
            algo,
            k_values,
            params=params,
            random_state=random_state,
        )

    # Fallback bảo đảm trang vẫn hoạt động nếu runtime đang dùng module clustering cũ.
    rows = []
    for k in k_values:
        row = {
            "k": int(k), "n_clusters": None, "silhouette_score": None,
            "davies_bouldin_score": None, "inertia": None, "bic": None,
            "aic": None, "runtime_seconds": None, "error": None,
        }
        try:
            config = dict(params)
            config["n_clusters" if algo == "kmeans" else "n_components"] = int(k)
            result = interface.run_clustering(
                X, algo, config, feature_space="original", random_state=random_state
            )
            scores = interface.evaluate_clustering(
                X, result["labels"], runtime_seconds=result.get("runtime_seconds")
            )
            extra = result.get("extra", {})
            row.update({
                "n_clusters": int(scores["n_clusters"]),
                "silhouette_score": scores["silhouette_score"],
                "davies_bouldin_score": scores["davies_bouldin_score"],
                "inertia": extra.get("inertia"),
                "bic": extra.get("bic"),
                "aic": extra.get("aic"),
                "runtime_seconds": result.get("runtime_seconds"),
            })
        except Exception as exc:  # noqa: BLE001 - cho phép các K khác tiếp tục
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    if algo == "gmm":
        scored = [r for r in rows if r["error"] is None and r["n_clusters"] and r["n_clusters"] >= 2 and r["bic"] is not None]
        best = min(scored, key=lambda r: r["bic"]) if scored else None
        criterion = "BIC thấp nhất"
    else:
        scored = [r for r in rows if r["error"] is None and r["silhouette_score"] is not None]
        best = max(scored, key=lambda r: r["silhouette_score"]) if scored else None
        criterion = "Silhouette cao nhất"
    return {
        "algorithm": algo,
        "metrics": rows,
        "best_k": None if best is None else int(best["k"]),
        "recommendation_metric": criterion,
    }


def _show_k_scan(scan: dict, algo: str) -> int | None:
    metrics = pd.DataFrame(scan.get("metrics", []))
    if metrics.empty:
        st.warning("Không có kết quả quét K.")
        return None

    st.subheader("Kết quả thử nghiệm từng K")
    best_k = scan.get("best_k")
    criterion = scan.get("recommendation_metric", "chỉ số đánh giá")
    if best_k is not None:
        st.success(f"K đề xuất: **{best_k}** — theo tiêu chí {criterion}.")
    else:
        st.warning("Chưa tìm được K đề xuất tự động; hãy kiểm tra bảng chỉ số và lỗi từng K.")

    metric_titles = [
        ("silhouette_score", "Silhouette (càng cao càng tốt)"),
        ("davies_bouldin_score", "Davies-Bouldin (càng thấp càng tốt)"),
    ]
    if algo == "kmeans":
        metric_titles.append(("inertia", "Inertia — quan sát điểm khuỷu tay (Elbow)"))
    else:
        metric_titles.extend([
            ("bic", "BIC (càng thấp càng tốt)"),
            ("aic", "AIC (càng thấp càng tốt)"),
        ])
    metric_titles.append(("runtime_seconds", "Thời gian chạy (giây)"))

    visible_metrics = [
        (column, title) for column, title in metric_titles
        if column in metrics and pd.to_numeric(metrics[column], errors="coerce").notna().any()
    ]
    for start in range(0, len(visible_metrics), 2):
        chart_cols = st.columns(2)
        for slot, (column, title) in enumerate(visible_metrics[start:start + 2]):
            fig = px.line(metrics, x="k", y=column, markers=True, title=title)
            chart_cols[slot].plotly_chart(fig, width="stretch")

    display = metrics.rename(columns={
        "k": "K",
        "n_clusters": "Số cụm thực tế",
        "silhouette_score": "Silhouette",
        "davies_bouldin_score": "Davies-Bouldin",
        "inertia": "Inertia",
        "bic": "BIC",
        "aic": "AIC",
        "runtime_seconds": "Thời gian (s)",
        "error": "Lỗi",
    })
    st.dataframe(
        display.style.format({
            "Silhouette": "{:.4f}",
            "Davies-Bouldin": "{:.4f}",
            "Inertia": "{:,.4f}",
            "BIC": "{:,.4f}",
            "AIC": "{:,.4f}",
            "Thời gian (s)": "{:.3f}",
        }, na_rep="N/A"),
        hide_index=True,
        width="stretch",
    )
    st.download_button(
        "Tải bảng chỉ số quét K (CSV)",
        data=metrics.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"k_scan_{algo}.csv",
        mime="text/csv",
    )

    valid_ks = [
        int(row["k"])
        for row in scan.get("metrics", [])
        if row.get("error") is None
    ]
    if not valid_ks:
        return None
    default_k = int(best_k) if best_k in valid_ks else valid_ks[0]
    return int(st.select_slider(
        "Chọn K cuối cùng để chạy phân cụm và chuyển sang đánh giá",
        options=valid_ks,
        value=default_k,
        key=f"selected_k_for_final_{algo}_{valid_ks[0]}_{valid_ks[-1]}",
    ))


def render() -> None:
    st.title("Clustering")
    if not interface.require(
        SK.SCALE,
        message="Chưa có dữ liệu chuẩn hóa X_scaled. Hãy chạy bước 1 ở trang Preprocessing & t-SNE.",
    ):
        return

    st.caption(
        "Luồng ứng dụng chính luôn phân cụm trên dữ liệu gốc đã chuẩn hóa (X_scaled) và chiếu kết quả "
        "lên bản đồ t-SNE để quan sát."
    )

    algo = st.radio("Thuật toán", list(ALGORITHMS), format_func=lambda k: ALGORITHMS[k], horizontal=True)
    st.info(_ALGO_NOTES[algo])
    params = _params_form(algo)

    X_orig = interface.matrix_for_space("original")
    random_state = int(interface.get(SK.RANDOM_STATE))
    matrix_signature = hashlib.sha256(
        np.ascontiguousarray(X_orig).view(np.uint8)
    ).hexdigest() if X_orig is not None else None

    if algo in ("kmeans", "gmm"):
        if X_orig is None or len(X_orig) < 3:
            st.error("Cần ít nhất 3 mẫu để thử các giá trị K.")
            return

        k_max_limit = min(20, len(X_orig) - 1)
        default_k_max = min(10, k_max_limit)
        if k_max_limit == 2:
            st.caption("Chỉ có thể thử K = 2 với số mẫu hiện tại.")
        k_from_col, k_to_col = st.columns(2)
        k_min = k_from_col.number_input(
            "K bắt đầu (từ)",
            min_value=2,
            max_value=k_max_limit,
            value=2,
            step=1,
            key=f"k_scan_start_{len(X_orig)}",
        )
        k_max = k_to_col.number_input(
            "K kết thúc (đến)",
            min_value=2,
            max_value=k_max_limit,
            value=default_k_max,
            step=1,
            key=f"k_scan_end_{len(X_orig)}",
        )
        k_range_valid = int(k_min) <= int(k_max)
        if not k_range_valid:
            st.error("K bắt đầu phải nhỏ hơn hoặc bằng K kết thúc.")
        k_values = list(range(int(k_min), int(k_max) + 1)) if k_range_valid else []

        if st.button(
            "Quét K và tính các chỉ số",
            type="primary",
            disabled=not k_range_valid,
        ):
            with st.spinner(f"Đang thử {len(k_values)} giá trị K cho {ALGORITHMS[algo]}..."):
                scan = _scan_k_candidates(
                    X_orig, algo, k_values, params, random_state
                )
            st.session_state["clustering_k_scan"] = {
                "algorithm": algo,
                "k_values": k_values,
                "params": dict(params),
                "random_state": random_state,
                "n_samples": len(X_orig),
                "matrix_signature": matrix_signature,
                "scan": scan,
            }

        saved_scan = st.session_state.get("clustering_k_scan")
        scan_matches = bool(
            saved_scan
            and saved_scan.get("algorithm") == algo
            and saved_scan.get("k_values") == k_values
            and saved_scan.get("params") == dict(params)
            and saved_scan.get("random_state") == random_state
            and saved_scan.get("n_samples") == len(X_orig)
            and saved_scan.get("matrix_signature") == matrix_signature
        )
        selected_k = None
        if scan_matches:
            selected_k = _show_k_scan(saved_scan["scan"], algo)
            if selected_k is not None and st.button(
                f"Chạy {ALGORITHMS[algo]} với K = {selected_k}",
                type="primary",
                key=f"run_selected_k_{algo}",
            ):
                final_params = dict(params)
                final_params["n_clusters" if algo == "kmeans" else "n_components"] = int(selected_k)
                interface.reset_from("main_cluster")
                with st.spinner(f"Đang chạy {ALGORITHMS[algo]} với K = {selected_k}..."):
                    res = interface.run_clustering(
                        X_orig,
                        algo,
                        final_params,
                        feature_space="original",
                        random_state=random_state,
                    )
                interface.get(SK.CLUSTER_RESULTS)[algo] = res
                interface.get(SK.PROFILES).pop(algo, None)
                interface.put(SK.ACTIVE_ALGO, algo)
        elif saved_scan:
            st.info("Cấu hình đã thay đổi so với lần quét trước. Hãy quét K lại để cập nhật các chỉ số.")
        else:
            st.info("Hãy quét K trước, xem các biểu đồ và bảng chỉ số, rồi chọn K để chạy mô hình cuối cùng.")
    else:
        if st.button("Run Clustering", type="primary"):
            interface.reset_from("main_cluster")
            with st.spinner(f"Đang chạy {ALGORITHMS[algo]} trên X_scaled..."):
                res = interface.run_clustering(
                    X_orig,
                    algo,
                    params,
                    feature_space="original",
                    random_state=random_state,
                )
            interface.get(SK.CLUSTER_RESULTS)[algo] = res
            interface.get(SK.PROFILES).pop(algo, None)
            interface.put(SK.ACTIVE_ALGO, algo)

    results = interface.get(SK.CLUSTER_RESULTS)
    if algo not in results:
        st.caption("Chưa chạy thuật toán này.")
        return
    res = results[algo]
    st.divider()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Số cụm", res["n_clusters"])
    m2.metric("Điểm noise", f"{res['n_noise']:,}")
    rt = res["runtime_seconds"]
    m3.metric("Thời gian chạy", "N/A" if rt is None else f"{rt:.3f} s")
    m4.metric("Có predict()", "Có" if SUPPORTS_PREDICT[algo] else "Không")
    st.caption(f"Tham số đã dùng: `{res['params']}`")
    backend_name = (res.get("extra") or {}).get("backend")
    if algo == "gmm" and backend_name:
        if backend_name == "pytorch-cuda":
            st.success("GMM backend: PyTorch CUDA (GPU)")
        else:
            reason = (res.get("extra") or {}).get("backend_error")
            message = f"GMM backend: {backend_name} — đã fallback CPU."
            if reason:
                message += f" Lý do: {reason}"
            st.warning(message)

    if res["n_clusters"] < 2:
        st.warning("Chỉ có dưới 2 cụm: các chỉ số đánh giá sẽ không tính được. Hãy điều chỉnh tham số.")

    left, right = st.columns([1, 2], gap="large")
    with left:
        st.markdown("**Số khách hàng từng cụm**")
        st.plotly_chart(viz.plot_cluster_sizes(res["cluster_sizes"]), width="stretch")
    with right:
        hover = interface.hover_dataframe()
        tab2, tab3 = st.tabs(["Bản đồ t-SNE 2D", "Bản đồ t-SNE 3D"])
        for tab, dims in ((tab2, 2), (tab3, 3)):
            with tab:
                coords, source = interface.get_view_coordinates(dims, "t-SNE")
                if coords is None:
                    st.info("Chưa có tọa độ t-SNE. Hãy chạy t-SNE ở trang Preprocessing & t-SNE.")
                    continue
                fn = viz.plot_scatter_2d if dims == 2 else viz.plot_scatter_3d
                st.plotly_chart(
                    fn(coords, labels=res["labels"], hover_df=hover, axis_prefix=source),
                    width="stretch",
                )