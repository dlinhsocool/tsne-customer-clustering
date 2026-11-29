"""pages/tsne_scaling.py - Mở rộng: so sánh các cài đặt t-SNE của thư viện (openTSNE, scikit-learn)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results" / "tsne_scaling"


def _csv(name: str) -> pd.DataFrame | None:
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def render() -> None:
    st.title("Mở rộng: so sánh các cài đặt t-SNE")
    st.markdown(
        "t-SNE chính xác tốn **O(n²)**. Thư viện có hai cách xấp xỉ: **Barnes-Hut** (quadtree, O(n log n)) và "
        "**FFT** (nội suy lưới + FFT, gần O(n)). Trang này so sánh openTSNE (BH, FFT) và scikit-learn "
        "(Barnes-Hut, exact) trên cùng dữ liệu. t-SNE viết tay của đồ án (`CustomTSNE`) vẫn là bản mặc định."
    )
    bm, sw = _csv("benchmark.csv"), _csv("param_sweep.csv")
    if bm is None:
        st.warning("Chưa có số liệu. Chạy `python run_tsne_scaling_experiment.py` rồi tải lại trang.")
        return

    st.subheader("1. Thời gian chạy theo số khách hàng")
    st.plotly_chart(px.line(bm, x="n", y="runtime_s", color="method", markers=True, log_x=True, log_y=True,
                            labels={"runtime_s": "giây", "n": "số khách hàng"}), use_container_width=True)

    st.subheader("2. Chất lượng bản đồ")
    metric = st.selectbox("Thước đo", ["trustworthiness", "continuity", "knn_preservation", "kmeans_ari_on_map"])
    st.plotly_chart(px.line(bm.dropna(subset=[metric]), x="n", y=metric, color="method", markers=True, log_x=True),
                    use_container_width=True)
    st.caption("KL của openTSNE và scikit-learn không so sánh trực tiếp được (cách tính khác nhau).")
    st.dataframe(bm.round(4), use_container_width=True)

    if sw is not None:
        st.subheader("3. Tham số xấp xỉ")
        a, b = st.columns(2)
        for col, param, title in ((a, "theta", "Barnes-Hut: θ"), (b, "n_interpolation_points", "FFT: số điểm nội suy")):
            g = sw[sw.param == param]
            col.markdown(f"**{title}**")
            col.dataframe(g[["value", "runtime_s", "kl"]].round(3), hide_index=True, use_container_width=True)

    if (RESULTS / "maps.png").exists():
        st.subheader("4. Bản đồ cạnh nhau")
        st.image(str(RESULTS / "maps.png"))
