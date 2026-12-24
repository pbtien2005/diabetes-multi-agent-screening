"""Generate the feature expansion report from its saved results."""
import json
import numpy as np
import pandas as pd
from experiments.expand_features import OUT, MODELS, SETS, ROOT
from experiments.train_binary import sha256, write_json


def main():
    results=pd.read_csv(OUT/'comparison.csv')
    base=results.loc[results.name.eq('base11')].iloc[0]
    feasible=results.loc[results.recall.ge(.8)]
    best=feasible.sort_values('precision').iloc[-1] if len(feasible) else results.sort_values('precision_at_80').iloc[-1]
    passed=bool(best.recall>=.8 and best.precision>=.4)
    table=['| Nhóm biến | Số biến | Recall | Precision | Recall trẻ | Precision trẻ | Brier |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for r in results.itertuples():
        table.append(f'| {r.name} | {r.features} | {r.recall:.2%} | {r.precision:.2%} | {r.young_recall:.2%} | {r.young_precision:.2%} | {r.brier:.4f} |')
    intervals=json.loads((OUT/f'{best["name"]}_intervals.json').read_text())
    state=pd.read_csv(OUT/'by_state.csv')
    state=state.loc[state.name.eq(best['name'])]
    gate={'candidate':best['name'],'joint_80_40_passed_on_validation':passed,
          'recall':best.recall,'precision':best.precision,'precision_gap_pp':max(0.,100*(.4-best.precision)),
          'independent_final_evaluation':'pending'}
    write_json(OUT/'benchmark_gate.json',gate)
    prior=pd.read_csv(ROOT/'reports/benchmark_80_40/locked.csv').query('factor == 1.5').iloc[0]
    np.testing.assert_allclose(base[['recall','precision','brier']].astype(float),prior[['recall','precision','brier']].astype(float),atol=1e-10)
    manifest=json.loads((MODELS/'manifest.json').read_text())
    assert manifest['script_sha256']==sha256(ROOT/'experiments/expand_features.py')
    assert manifest['old_test_sha256']==sha256(ROOT/'reports/binary_v1/test_results.json')
    report=f'''# Kết quả bổ sung đặc trưng với mục tiêu 80% / 40%

Ứng viên có precision cao nhất trong các cấu hình đạt recall 80% là **{best['name']}**, recall **{best.recall:.2%}**, precision **{best.precision:.2%}** trên validation. So với đối chứng 11 biến, precision thay đổi {100*(best.precision-base.precision):+.2f} điểm phần trăm. Còn thiếu {max(0.,100*(.4-best.precision)):.2f} điểm precision để đạt mốc 40%. Cờ nghiệm thu đồng thời hai chỉ số là **{passed}**.

## Thiết kế

Dùng HGB 200 vòng, 63 nút lá, learning rate 0,05, cân bằng lớp và trọng số bổ sung 1,5 cho hồ sơ dương tính 18–44 tuổi. Bốn nhóm biến lồng nhau dùng đúng cùng 252.368 hồ sơ train và 49.950 validation. Tạo dự đoán ngoài mẫu từ 5 fold theo bang trong train, học bộ hiệu chỉnh sigmoid và chọn ngưỡng recall 80% từ train ngoài mẫu. Fit lại mô hình trên toàn bộ train rồi áp dụng bộ hiệu chỉnh và ngưỡng cố định cho validation. Không loại các hồ sơ thiếu biến bổ sung.

{chr(10).join(table)}

Số liệu trên validation đã qua nhiều vòng khai thác, phục vụ phát triển mô hình. Các trường bổ sung được đối chiếu codebook tại data/raw/codebook25_llcp-v2-508.html. Giữ số thứ tự bản ghi và xác minh nhãn để nối với split gốc. Mô hình đối chứng tái lập đúng recall, precision và Brier của vòng trước.

## Các nhóm được kiểm tra

- base11 gồm 11 biến gốc.
- lifestyle20 thêm giấc ngủ, ngày sức khỏe thể chất/tinh thần kém, khó đi lại, học vấn, tình trạng hút thuốc, uống rượu nhiều và lượng rau/quả trung bình ngày.
- social23 thêm thu nhập, việc làm, hôn nhân.
- history27 thêm tiền sử bệnh thận, khoảng thời gian từ lần khám định kỳ, chi phí cản trở khám bệnh và thuốc điều trị tăng huyết áp.

INCOME3 có mã 7/9 hợp lệ cho mức thu nhập, EMPLOY1 có mã 7 hợp lệ cho nghỉ hưu. Các biến này được làm sạch theo mã riêng của từng câu hỏi. Tổng rau/quả có hai chữ số thập phân ngầm và được chia 100. Lượng thiếu từng biến trên train/validation được ghi ở missingness.csv.

Nhóm history27 nghiên cứu thêm khả năng dự đoán trạng thái chẩn đoán tự khai. Khám định kỳ và tiền sử điều trị có thể phản ánh mức tiếp cận chăm sóc hoặc thông tin sau chẩn đoán. Suy luận về bệnh chưa phát hiện hoặc nguy cơ mắc mới cần bộ dữ liệu có thời điểm đo và nhãn phù hợp. Thu nhập và học vấn cần ánh xạ theo bối cảnh nếu triển khai ngoài Hoa Kỳ.

## Độ ổn định của ứng viên

Recall từng bang dao động {state.recall.min():.2%}–{state.recall.max():.2%}, precision {state.precision.min():.2%}–{state.precision.max():.2%}. Khoảng phân vị bootstrap theo cụm bang 95% là {intervals['recall'][0]:.2%}–{intervals['recall'][1]:.2%} cho recall và {intervals['precision'][0]:.2%}–{intervals['precision'][1]:.2%} cho precision. Có bảy bang và 5.000 lượt lấy mẫu. Khoảng này điều kiện theo mô hình cố định, chưa tính lựa chọn cấu hình.

Brier xác suất hằng dùng tỷ lệ dương tính train là {best.constant_brier:.4f}. Ứng viên đạt Brier {best.brier:.4f}. Recall trẻ {best.young_recall:.2%} cần được đọc cùng precision trẻ {best.young_precision:.2%}. Các khoảng và điểm của từng bang được ghi trong các tệp CSV/JSON kèm báo cáo.

## Quyết định

Chỉ công bố đạt benchmark khi cả recall ≥80% và precision ≥40% cùng đạt, cùng ngưỡng và cùng tập đánh giá. Kết quả hiện tại cho thấy lợi ích của nhóm biến vừa thử nhưng vẫn còn khoảng cách cần giải quyết. Nếu tiếp tục mục tiêu 80%/40%, cần kiểm chứng tín hiệu bổ sung có giá trị dự báo cao hơn và chất lượng nhãn trước một vòng đánh giá độc lập. Việc đạt Brier tốt hơn đối chứng và tăng recall trẻ là hai kết quả riêng.

Tái lập bằng python -m experiments.expand_features rồi python -m experiments.report_feature_expansion. Mỗi thư mục mô hình lưu bundle.joblib gồm bộ phân loại, bộ hiệu chỉnh, danh sách cột và ngưỡng. validation_predictions.csv cho phép kiểm tra lại số liệu. benchmark_gate.json ghi trạng thái mục tiêu. Các tệp threshold/precision_at_80/recall_at_40 trong comparison.csv là phân tích ngưỡng tốt nhất trên validation; locked_threshold cùng các chỉ số chính sử dụng ngưỡng lấy từ train. Biểu đồ tại calibration.png.
'''
    (OUT/'ket_qua.md').write_text(report,encoding='utf-8')
    print(gate)


if __name__=='__main__':
    main()
