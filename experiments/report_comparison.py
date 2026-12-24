"""Report the controlled comparison using saved validation predictions."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from experiments.compare_models import ROOT, RUN, REPORT, ADDITIONS, FEATURES, load_data, key, prepare, load_model
from experiments.train_binary import sha256, write_json


def main():
    results = json.loads((REPORT / "results.json").read_text(encoding="utf-8"))
    selected = json.loads((RUN / "selected.json").read_text(encoding="utf-8"))
    old = json.loads((ROOT / "models/binary_v1/hgb_balanced/result.json").read_text(encoding="utf-8"))
    assert len([r for r in results if r["family"] == "hgb" and not r["extended"]]) == 6
    assert len([r for r in results if r["family"] == "catboost" and not r["extended"]]) == 6
    table = ["| Cấu hình | Đặc trưng | AP | ROC-AUC | Precision | Recall chung | Recall 18–44 | Giây |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for result in sorted(results, key=key, reverse=True):
        m = result["validation"]
        table.append(f"| {result['id']} | {len(result['features'])} | {m['ap']:.4f} | {m['roc_auc']:.4f} | "
                     f"{m['precision']:.2%} | {m['recall']:.2%} | {result['young_recall']:.2%} | {result['seconds']:.1f} |")
    notes = []
    for result in results:
        if result["extended"]:
            base = next(r for r in results if r["id"] == result["id"].removesuffix("_extended"))
            diff = 100 * (result["validation"]["precision"] - base["validation"]["precision"])
            age_diff = 100 * (result["young_recall"] - base["young_recall"])
            notes.append(f"- {result['family']}, thêm 5 đặc trưng với cùng cấu hình làm precision thay đổi "
                         f"{diff:+.2f} điểm phần trăm và recall người trẻ thay đổi {age_diff:+.2f} điểm phần trăm.")
    train, val = load_data()
    record = val[selected["features"]].loc[val.BMI.isna()].iloc[0]
    profile = json.loads(record.to_json())
    write_json(REPORT / "example_profile.json", profile)
    frame, _ = prepare(pd.DataFrame([profile]), selected["features"], selected["family"])
    sample_score = float(load_model(selected).predict_proba(frame)[0, 1])
    write_json(REPORT / "example_prediction.json", {"score": sample_score,
               "threshold": selected["threshold"], "flagged": sample_score >= selected["threshold"]})
    winner = selected["validation"]
    gain = 100 * (winner["precision"] - old["validation"]["precision"])
    chosen_scores = pd.read_csv(RUN / selected["id"] / "validation_scores.csv")
    old_scores = pd.read_csv(ROOT / "models/binary_v1/hgb_balanced/validation_scores.csv")
    old_flags = old_scores.score.ge(old["threshold"]).to_numpy()
    new_flags = chosen_scores.score.ge(selected["threshold"]).to_numpy()
    codes = val.diabetes_reported.to_numpy() * 4 + old_flags * 2 + new_flags
    counts = np.bincount(codes.astype(int), minlength=8)
    draws = np.random.default_rng(2025).multinomial(len(val), counts / len(val), size=5000)
    old_precision = draws[:, [6, 7]].sum(axis=1) / draws[:, [2, 3, 6, 7]].sum(axis=1)
    new_precision = draws[:, [5, 7]].sum(axis=1) / draws[:, [1, 3, 5, 7]].sum(axis=1)
    interval = np.quantile(100 * (new_precision - old_precision), [0.025, 0.975])
    write_json(REPORT / "precision_difference_bootstrap.json", {"replicates": 5000, "seed": 2025,
               "delta_precision_pp": gain, "conditional_95_percentile_interval_pp": interval.tolist(),
               "scope": "Paired row bootstrap of fixed validation predictions; selection uncertainty excluded"})
    manifest = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["old_test_report_sha256"] == sha256(ROOT / "reports/binary_v1/test_results.json")
    assert manifest["script_sha256"] == sha256(ROOT / "experiments/compare_models.py")
    for name, digest in manifest["data"].items():
        assert digest == sha256(ROOT / f"data/processed/{name}.csv")
    diagnostics = json.loads((REPORT / "young_error_analysis.json").read_text(encoding="utf-8"))
    write_json(REPORT / "artifact_audit.json", {"configurations": len(results), "saved_inference_score": sample_score,
               "input_data_and_code_hashes_match": True,
               "original_test_report_hash_matches": True, "selected": selected["id"]})
    plot_results = [max([r for r in results if r["family"] == f and r["extended"] == e], key=key)
                    for e in [False, True] for f in ["hgb", "catboost"]
                    if any(r["family"] == f and r["extended"] == e for r in results)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = [r["family"] + (" + 5 features" if r["extended"] else " (11 features)") for r in plot_results]
    for axis, values, title in [(axes[0], [r["validation"]["precision"] * 100 for r in plot_results], "Precision at recall >= 75%"),
                                 (axes[1], [r["young_recall"] * 100 for r in plot_results], "Recall ages 18-44")]:
        axis.barh(labels, values, color="#35648A")
        for i, value in enumerate(values):
            axis.text(value + 0.2, i, f"{value:.2f}%", va="center")
        axis.set_xlim(0, max(values) + 7)
        axis.set_title(title)
    fig.tight_layout()
    fig.savefig(REPORT / "comparison.png", dpi=150)
    plt.close(fig)
    report = f"""# So sánh CatBoost, tối ưu HGB và bổ sung đặc trưng

Đã hoàn thành {len(results)} cấu hình. Ứng viên đứng đầu theo precision tại recall ≥ 75% là **{selected['id']}**. Precision validation đạt **{winner['precision']:.2%}**, thay đổi **{gain:+.2f} điểm phần trăm** so với HGB đã chọn ở vòng trước. AP đạt {winner['ap']:.4f}, recall nhóm 18–44 tuổi đạt {selected['young_recall']:.2%} trên 554 hồ sơ dương tính của nhóm này.

Bootstrap ghép cặp 5.000 lần trên dự đoán validation đã cố định cho khoảng phân vị 95% của thay đổi precision từ {interval[0]:+.2f} đến {interval[1]:+.2f} điểm phần trăm. Khoảng này chỉ phản ánh việc lấy mẫu lại hồ sơ với mô hình và ngưỡng cố định. Sai số do chọn mô hình và ngưỡng trên validation cần được đánh giá riêng.

## Giao thức so sánh

Hai họ mô hình được thử 6 cấu hình mỗi họ, cùng train 252.368 dòng và validation 49.950 dòng, cùng 11 đặc trưng. Mỗi họ có ba mức độ phức tạp và hai lựa chọn trọng số lớp. CatBoost dùng depth 4/6/8, 400 vòng, learning rate 0,05. HGB dùng max_leaf_nodes 15/63/255, 200 vòng, learning rate 0,05. Ngân sách bằng nhau về số cấu hình. Thời gian và số phép tính mỗi cấu hình khác nhau.

Ngưỡng được quét trên validation để tối đa precision với recall chung ≥ 75%. Chọn cấu hình bằng precision rồi AP. Seed là 2025. Thí nghiệm này dùng validation đã được khai thác ở vòng trước, nên kết quả là kết quả phát triển mô hình. Cần đánh giá ngoài mẫu độc lập để xác nhận cải thiện. Báo cáo test đã công bố ở vòng đầu được lưu nguyên trạng.

## Kết quả validation

{chr(10).join(table)}

## Thử thêm đặc trưng

Ngưỡng kích hoạt lượt thử đặc trưng đặt trước là precision tốt nhất trên 11 cột ≤ 33%. Giữ nguyên cấu hình thắng của từng họ và thêm 5 cột để đo thay đổi.

| Cột | Cách hiểu và xử lý |
|---|---|
| SLEPTIM1 | Giờ ngủ trong 24 giờ, từ 1–24. Mã 77/99 thành thiếu. |
| PHYSHLTH | Ngày sức khỏe thể chất kém trong 30 ngày. Mã 88 thành 0 ngày, 77/99 thành thiếu. |
| MENTHLTH | Ngày sức khỏe tinh thần kém trong 30 ngày. Mã 88 thành 0 ngày, 77/99 thành thiếu. |
| DIFFWALK | Khó đi lại hoặc leo cầu thang, 1 có, 2 không. Mã 7/9 thành thiếu. |
| EDUCA | Trình độ học vấn từ mã 1–6 của CDC. Mã 9 thành thiếu. |

{chr(10).join(notes)}

Các biến được đối chiếu codebook CDC và nối đúng thứ tự bản ghi với split gốc. CatBoost nhận biến phân loại dưới dạng chuỗi mã và nhóm thiếu riêng. Biến liên tục giữ NaN. HGB khai báo biến phân loại và hỗ trợ NaN. Mục tiêu vẫn là chẩn đoán tự khai. Khó đi lại và số ngày sức khỏe kém có thể phản ánh cả hậu quả sau chẩn đoán. Trình độ học vấn sử dụng mã khảo sát Hoa Kỳ và cần ánh xạ phù hợp nếu triển khai cho người dùng Việt Nam. [Codebook CDC](../../data/raw/codebook25_llcp-v2-508.html)

## Đánh giá và lựa chọn cho vòng tiếp theo

Mức tăng precision của ứng viên đứng đầu so với bản gốc là khoảng 0,30 điểm phần trăm. So với HGB tốt nhất cùng 11 đặc trưng, khoảng cách còn nhỏ hơn. Recall người trẻ của CatBoost mở rộng giảm so với CatBoost dùng 11 đặc trưng. Kết quả này cho thấy đổi mô hình và thêm nhóm biến vừa thử mới đem lại cải thiện hạn chế theo mục tiêu đã chọn.

Đề xuất tiếp tục dùng HGB làm mốc triển khai và dùng CatBoost mở rộng làm ứng viên nghiên cứu. Vòng tiếp theo nên tập trung vào phân tích hồ sơ trẻ bị bỏ sót và kiểm chứng nhóm đặc trưng khác theo ý nghĩa y khoa. Tối ưu và đánh giá theo nhóm cần thực hiện trên train/validation, kèm nguồn đánh giá độc lập để xác nhận kết quả.

Các số giây trong bảng là thời gian thực của từng lượt chạy, có thể gồm thời gian máy tạm ngưng hoặc chia sẻ tài nguyên. Có một lượt CatBoost ghi nhận khoảng 8.076 giây, khác biệt rõ so với các lượt khác. Bảng thời gian phục vụ nhật ký thực nghiệm. Đánh giá tốc độ cần đo lại trong điều kiện tài nguyên được kiểm soát.

## Phân tích nhóm trẻ

Ứng viên đứng đầu bỏ sót {diagnostics['missed']['rows']} và nhận ra {diagnostics['detected']['rows']} trong 554 hồ sơ dương tính nhóm 18–44 trên validation. Xem young_error_analysis.json để đối chiếu trung vị tuổi, BMI, giấc ngủ và số ngày sức khỏe kém giữa hai nhóm. Các chênh lệch quan sát cần được kiểm chứng bằng dữ liệu khác.

## Bàn giao và chạy lại

Mỗi cấu hình lưu mô hình, tham số, ngưỡng, điểm validation và thời gian trong models/comparison_v2. selected.json trỏ tới ứng viên thắng của vòng này. Các artifact gốc của vòng 1 tiếp tục phục vụ PredictionAgent mặc định. Ứng viên vòng 2 có lệnh suy luận riêng để kiểm tra và tích hợp sau đánh giá.

```powershell
python -m pip install --target .ml_deps -r requirements-comparison.txt
python -m experiments.compare_models
python -m experiments.report_comparison
python -m experiments.compare_models --profile reports/comparison_v2/example_profile.json
```

Checkpoint được dùng lại khi mã băm script và dữ liệu khớp. verification.json ghi kiểm tra tải lại tất cả mô hình và ngưỡng. artifact_audit.json ghi kiểm tra đầu vào, mã và suy luận với hồ sơ thiếu BMI. Các điểm vẫn được công bố là uncalibrated_model_score.
"""
    (REPORT / "ket_qua_so_sanh.md").write_text(report, encoding="utf-8")
    print(selected["id"], winner, "young_recall", selected["young_recall"], "gain_pp", gain)


if __name__ == "__main__":
    main()
