"""Build the Vietnamese experiment report from saved scores and frozen metrics."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from experiments.train_binary import metrics

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/binary_v1"


def main():
    results = json.loads((REPORTS / "validation_results.json").read_text(encoding="utf-8"))
    test = json.loads((REPORTS / "test_results.json").read_text(encoding="utf-8"))
    train_y = pd.read_csv(ROOT / "data/processed/train.csv", usecols=["diabetes_reported"])
    val_y = pd.read_csv(ROOT / "data/processed/validation.csv", usecols=["diabetes_reported"])
    prior = float(train_y.diabetes_reported.mean())
    baseline = metrics(val_y.diabetes_reported.to_numpy(), np.full(len(val_y), prior), 0.5)
    (REPORTS / "validation_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    rows = ["| Cấu hình | AP | ROC-AUC | Recall | Precision | Ngưỡng | Được chọn mô hình |",
            "|---|---:|---:|---:|---:|---:|---|",
            f"| Luôn chọn lớp 0 | {baseline['ap']:.4f} | 0.5000 | 0.0% | 0.0% | 0.5000 | Mốc |"]
    for result in sorted(results, key=lambda r: r["validation"]["ap"], reverse=True):
        m = result["validation"]
        role = "Ứng viên" if result["selection_eligible"] else "Đo dao động seed"
        rows.append(f"| {result['model_id']} | {m['ap']:.4f} | {m['roc_auc']:.4f} | "
                    f"{m['recall']:.1%} | {m['precision']:.1%} | {result['threshold']:.6f} | {role} |")
    seed_rows = []
    for mode in ["plain", "balanced"]:
        values = pd.Series([r["validation"]["ap"] for r in results
                            if r["family"] == "mlp" and mode in r["model_id"]])
        seed_rows.append(f"- MLP {mode}, AP trung bình {values.mean():.4f}, độ lệch chuẩn mẫu {values.std():.4f} "
                         f"qua ba seed 2025, 2026, 2027.")
    subgroup_rows = ["| Nhóm test | Hồ sơ | Dương tính | Nhận ra đúng | Recall |",
                     "|---|---:|---:|---:|---:|"]
    for row in test["subgroups"]:
        subgroup_rows.append(f"| {row['group']} | {row['rows']} | {row['positive']} | "
                             f"{row['true_positive']} | {row['recall']:.1%} |")
    m = test["metrics"]
    tn, fp = m["confusion"][0]
    fn, tp = m["confusion"][1]
    note = "đạt" if m["recall"] >= 0.75 else "thấp hơn"
    report = f"""# Kết quả huấn luyện nhị phân BRFSS 2025

## Thiết kế và dữ liệu

Đã huấn luyện 14 cấu hình gồm 6 Logistic Regression, 2 HistGradientBoosting và 6 MLP. MLP dùng 64 và 32 nút ẩn, ReLU, dropout 0,2, Adam, batch 512, tối đa 50 epoch, dừng sớm theo AP validation với patience 5. Seed 2025 là lượt chính để chọn mô hình. Seed 2026 và 2027 chỉ đo độ dao động.

Train có 252.368 hồ sơ, validation có 49.950 hồ sơ, test có 50.387 hồ sơ. Các bang/vùng lãnh thổ giữa ba tập tách biệt. Dữ liệu gồm 11 đặc trưng và nhãn tự khai từng được chẩn đoán đái tháo đường. Nhãn 0 gồm người trả lời không và người khai tiền đái tháo đường. Thống kê dưới đây tính trên hồ sơ, không dùng trọng số suy rộng dân số. Các biến sức khỏe tổng quát và tiền sử bệnh có thể phản ánh cả tình trạng sau chẩn đoán. Cần thu thập dữ liệu theo dõi trước chẩn đoán nếu muốn nghiên cứu mắc mới.

Các câu trả lời mã hóa được xử lý theo codebook CDC. Logistic Regression và MLP dùng trung vị train cho tuổi/BMI, chuẩn hóa hai biến đó và one-hot các biến phân loại với nhóm thiếu riêng. HistGradientBoosting hỗ trợ giá trị thiếu trực tiếp. Tất cả tham số tiền xử lý được học từ train. Xem nguồn [CDC BRFSS 2025](https://www.cdc.gov/brfss/annual_data/annual_2025.html).

## So sánh trên validation

Quét chính xác các điểm số dự đoán để chọn ngưỡng có precision cao nhất với recall ≥ 75%. Nếu precision bằng nhau, ưu tiên recall cao hơn. So sánh các ứng viên bằng precision tại ngưỡng đó, rồi AP và độ đơn giản. Mốc recall 75% là tiêu chí thực nghiệm đã đặt cho đồ án.

{chr(10).join(rows)}

{chr(10).join(seed_rows)}

## Mô hình đã khóa và kết quả test

Mô hình được chọn là **{test['model_id']}**, ngưỡng **{test['threshold']:.8f}**. Gói bộ tiền xử lý, trọng số và metadata được lưu tại models/binary_v1/selected. Mô hình và ngưỡng đã được khóa bằng validation trước khi chạy trên test. Các cấu hình còn lại được so sánh bằng validation.

| Chỉ số test | Giá trị |
|---|---:|
| Average Precision | {m['ap']:.4f} |
| ROC-AUC | {m['roc_auc']:.4f} |
| Recall | {m['recall']:.2%} |
| Precision | {m['precision']:.2%} |
| Specificity | {m['specificity']:.2%} |
| Accuracy | {m['accuracy']:.2%} |
| Tỷ lệ bị gắn cờ | {m['flag_rate']:.2%} |
| Cảnh báo sai trên 100 hồ sơ | {m['false_alarms_per_100']:.2f} |
| Brier score | {m['brier']:.4f} |

Mô hình nhận ra {tp:,} trong {tp + fn:,} hồ sơ dương tính và bỏ sót {fn:,}. Có {fp:,} cảnh báo sai trong {tn + fp:,} hồ sơ âm tính. Recall test {note} mốc 75% đặt trên validation. Tỷ lệ dương tính test là {test['positive'] / test['test_rows']:.2%}. Mô hình luôn chọn lớp 0 đạt accuracy {test['constant_baseline']['accuracy']:.2%}, recall 0%.

| Nhãn khảo sát | Dự đoán 0 | Dự đoán 1 |
|---|---:|---:|
| 0 | {tn} | {fp} |
| 1 | {fn} | {tp} |

## Nhóm tuổi và giới tính

{chr(10).join(subgroup_rows)}

Các nhóm có số dương tính khác nhau. Số liệu mô tả hiệu năng trên tập khảo sát hiện có. Việc chuyển sang đối tượng người dùng Việt Nam cần có đánh giá ngoài tập này.

## Điểm mô hình và suy luận

Điểm hiện tại được công bố là uncalibrated_model_score. Biểu đồ calibration và Brier score được lưu để kiểm tra độ phù hợp của điểm với tỷ lệ quan sát. Demo dùng điểm, ngưỡng và cờ sàng lọc. Đánh giá hiệu chỉnh xác suất riêng sẽ cần dữ liệu hiệu chỉnh ngoài mẫu từ train và quy trình lựa chọn mới.

Chạy từ thư mục dự án với môi trường trong requirements-ml.txt.

```powershell
python -m experiments.train_binary train
python -m experiments.train_binary evaluate
python -m experiments.verify_training
python -m src.prediction.predict --input experiments/example_profile.json
```

Lệnh train sử dụng checkpoint cấu hình đã hoàn thành khi manifest khớp. Lệnh evaluate đọc báo cáo đã lưu sau lần đánh giá thành công. Các mã băm dữ liệu và mô hình được ghi trong training_manifest.json và test_results.json.

Các tệp đi kèm gồm validation_comparison.csv, validation_results.json, test_predictions.csv, test_calibration.csv, test_evaluation.png và verification.json. Mỗi cấu hình lưu điểm validation, bảng ngưỡng, thời gian chạy và metadata trong thư mục mô hình riêng. MLP có thêm lịch sử epoch và checkpoint tốt nhất.
"""
    (REPORTS / "ket_qua_huan_luyen.md").write_text(report, encoding="utf-8")
    print(REPORTS / "ket_qua_huan_luyen.md")


if __name__ == "__main__":
    main()
