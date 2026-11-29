# Mở rộng t-SNE: so sánh các cài đặt trong thư viện

Mã: `models/tsne_benchmark.py`, `run_tsne_scaling_experiment.py` (kết quả ở `results/tsne_scaling/`), trang
**t-SNE Scaling** trên giao diện. Không có mã t-SNE viết tay mới; `CustomTSNE` vẫn là bản mặc định của đồ án.

## Ý tưởng
Gradient KL có lực hút (P thưa, rẻ) và lực đẩy (n² cặp, đắt). Hai cách xấp xỉ lực đẩy:
- **Barnes-Hut** (openTSNE `bh`, scikit-learn `barnes_hut`): quadtree, gộp ô xa thành khối tâm theo tham số θ, O(n log n).
- **FFT** (openTSNE `fft`, kiểu FIt-SNE): nội suy lên lưới đều, tích chập bằng FFT, gần O(n).
- **Exact** (scikit-learn `exact`): O(n²), dùng làm mốc.

## Thiết kế thí nghiệm
Dữ liệu: 13 đặc trưng chuẩn hóa của bộ mô phỏng 100k. Cùng số vòng lặp (500), perplexity 30, seed 0.
Các phương pháp Barnes-Hut và FFT chạy đến 100.000 điểm. scikit-learn exact chỉ chạy đến 3.000 điểm vì O(n²) (ước tính khoảng 10 phút ở 10.000 điểm); biểu đồ vẽ thêm đường chấm ước tính theo n², không phải số đo.
Thước đo: thời gian, Trustworthiness, Continuity, kNN preservation (trên mẫu 3.000 điểm), ARI của K-Means trên bản đồ.

## Lưu ý
- KL của openTSNE và scikit-learn không so sánh trực tiếp.
- Chỉ một seed, nên chênh lệch nhỏ chưa đủ kết luận.
- Thời gian phụ thuộc máy (thí nghiệm chạy trên 2 nhân CPU).
