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
        _live_demo()
        return

    st.subheader("1. Thời gian chạy theo số khách hàng")
    fig = px.line(bm, x="n", y="runtime_s", color="method", markers=True, log_x=True, log_y=True,
                  labels={"runtime_s": "giây", "n": "số khách hàng"})
    ex = bm[bm.method == "sklearn · exact"].sort_values("n")
    if len(ex):
        n0, t0 = float(ex.n.iloc[-1]), float(ex.runtime_s.iloc[-1])
        ns = [n0, 10000, 30000, 100000]
        fig.add_scatter(x=ns, y=[t0 * (n / n0) ** 2 for n in ns], mode="lines", line={"dash": "dot", "color": "#aaaaaa"},
                        name="exact: ước tính O(n²), không chạy")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Mỗi đường chạy đến n lớn nhất khả thi. **sklearn exact dừng ở 3.000 điểm** vì O(n²): đường chấm là ước tính "
        "theo n² từ điểm cuối (khoảng 10 phút ở 10.000 điểm, hàng chục giờ ở 100.000), không phải kết quả đo. "
        "Các đường Barnes-Hut và FFT được chạy đến 100.000 điểm."
    )

    st.subheader("2. Chất lượng bản đồ")
    metric = st.selectbox("Thước đo", ["trustworthiness", "continuity", "knn_preservation"])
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

    _live_demo()


def _live_demo() -> None:
    st.subheader("5. Chạy thử trực tiếp")
    st.caption("Mẫu ngẫu nhiên từ dữ liệu của đồ án. Dùng thư viện (openTSNE, scikit-learn), 300 vòng lặp.")
    a, b = st.columns(2)
    n = a.slider("Số điểm", 500, 5000, 1500, step=500)
    method = b.selectbox("Phương pháp", ["openTSNE · Barnes-Hut", "openTSNE · FFT", "sklearn · Barnes-Hut"])
    if st.button("Chạy t-SNE"):
        import numpy as np

        from models.tsne_benchmark import run_one

        from models.data_processing import preprocess_data, scale_data
        from utils.constants import RECOMMENDED_FEATURES
        from utils.interface import load_sample_dataset

        prep = preprocess_data(load_sample_dataset(), feature_columns=list(RECOMMENDED_FEATURES),
                               sample_size=n, drop_duplicates=False)
        X = np.asarray(scale_data(prep["X"])["X_scaled"], float)
        with st.spinner("Đang chạy..."):
            r = run_one(X, method, n_iter=300)
        st.write(f"Thời gian: {r['runtime_s']:.1f} giây")
        st.plotly_chart(px.scatter(x=r["embedding"][:, 0], y=r["embedding"][:, 1]),
                        use_container_width=True)
