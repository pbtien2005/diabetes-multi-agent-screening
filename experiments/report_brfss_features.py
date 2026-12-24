"""Summarize the actual XPT and codebook audit of the three BRFSS years."""
import json
from pathlib import Path
import pandas as pd
from experiments.audit_brfss_features import ROOT, OUT, BASE, FEATURES


def main():
    a=json.loads((OUT/'audit.json').read_text())
    coverage=pd.read_csv(OUT/'coverage.csv')
    common=[c for c in FEATURES if all(c in a[str(y)]['columns'] for y in [2021,2023,2025])]
    assert len(common)==22
    assert all(c in common for c in BASE)
    strict={str(y):{c:c for c in common} for y in [2021,2023,2025]}
    config={'raw_features_baseline11':BASE,'raw_features_common22':common,
            'source_mapping_common22':strict,'transform':{'BMI':'_BMI5 / 100',
            'PHYSHLTH_and_MENTHLTH':'88 -> 0 days; 77/99 -> missing'},
            'label':'DIABETE4=1 -> 1; DIABETE4 in [3,4] -> 0; otherwise excluded',
            'excluded_missing_years':['SLEPTIM1','_FRUTSU1','_VEGESU1'],
            'caution_aliases':{'heavy_drinking':{'2021':'_RFDRHV7','2023':'_RFDRHV8','2025':'_RFDRHV9'},
                              'bp_meds':{'2021':'BPMEDS','2023':'BPMEDS1','2025':'BPMEDS1'}},
            'status':'Audited schema proposal; no merged training dataset created by this check'}
    (OUT/'common_schema.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    table=['| Biến theo 2025 | 2021 | 2023 | 2025 | Nhận xét |','|---|---|---|---|---|']
    for c in FEATURES:
        sources=[]
        for year in [2021,2023,2025]:
            row=coverage.loc[coverage.feature.eq(c)&coverage.year.eq(year)].iloc[0]
            sources.append(str(row.source_name) if row.present else 'Thiếu trong tệp')
        note='Cùng tên, câu hỏi tương đương' if c in common else 'Cần xử lý riêng'
        if c=='BPMEDS1': note='2021 hỏi thuốc nói chung; 2023/2025 hỏi thuốc kê đơn'
        if c=='_RFDRHV9': note='Cùng ngưỡng >14 đơn vị/tuần ở nam, >7 ở nữ; công thức/biến nguồn thay đổi'
        table.append('| '+ ' | '.join([c,*sources,note])+' |')
    cov=coverage.loc[coverage.feature.isin(common)].pivot(index='feature',columns='year',values='valid_fraction')
    cov=cov.reindex(common)
    ct=['| Biến | 2021 hợp lệ | 2023 hợp lệ | 2025 hợp lệ |','|---|---:|---:|---:|']
    for c,row in cov.iterrows():
        ct.append(f'| {c} | {row[2021]:.2%} | {row[2023]:.2%} | {row[2025]:.2%} |')
    total=sum(a[str(y)]['retained_rows'] for y in [2021,2023,2025])
    report=f'''# Đối chiếu BRFSS 2021, 2023, 2025

Đã tải và đọc trực tiếp các tệp XPT của ba năm, đối chiếu câu hỏi trong codebook và đếm giá trị hợp lệ trên toàn bộ các hồ sơ có nhãn nhị phân dùng được. Các dữ liệu gộp và mô hình nhiều năm sẽ được tạo ở bước tiếp theo.

| Năm | Dòng thô trong XPT | Cột thực tế trong XPT | Hồ sơ dùng được nhãn nhị phân |
|---|---:|---:|---:|
| 2021 | {a['2021']['raw_rows']:,} | {a['2021']['column_count']} | {a['2021']['retained_rows']:,} |
| 2023 | {a['2023']['raw_rows']:,} | {a['2023']['column_count']} | {a['2023']['retained_rows']:,} |
| 2025 | {a['2025']['raw_rows']:,} | {a['2025']['column_count']} | {a['2025']['retained_rows']:,} |

Số cột lấy từ tệp tải về tại lần kiểm tra này, có thể khác số công bố của phiên bản tài liệu. Giao tên biến của ba XPT là {len(a['common_exact_names'])}. Đây gồm cả các trường khảo sát, định danh, thiết kế và biến suy diễn. Danh sách X dùng cho học máy cần chọn theo ý nghĩa, độ phủ và nguy cơ tiết lộ nhãn.

## Kết luận đối với các mô hình hiện tại

- Cả 11 biến đầu vào gốc đều có ở ba năm, cùng tên và ý nghĩa câu hỏi tương đương. _BMI5 đều có hai chữ số thập phân ngầm, đổi thành BMI bằng chia 100.
- Trong bộ 27 biến từng thử, có 22 biến trùng tên ở cả ba năm và câu hỏi tương đương. CHECKUP1 năm 2021 có thêm phần giải thích về khám định kỳ. Khác biệt định dạng ký tự trong một số câu hỏi được xem riêng với khác biệt nội dung.
- SLEPTIM1 thiếu trong tệp 2021 và 2023. _FRUTSU1 và _VEGESU1 thiếu trong tệp 2023, và không tìm thấy các cột câu hỏi rau/quả để tính lại trong tệp này. Dùng nhóm 22 biến chung sẽ tránh thêm cột thiếu toàn năm cho ba trường này.
- _RFDRHV7 / _RFDRHV8 / _RFDRHV9 cùng mô tả uống nhiều với ngưỡng 14/7 theo giới. Công thức và các biến nguồn có thay đổi, gồm cách sử dụng giới tính/giới tính lúc sinh và thang biến lượng uống. Nên thử việc ánh xạ này trong một thí nghiệm riêng hoặc tính lại theo quy tắc nguồn đã được xác minh.
- BPMEDS năm 2021 hỏi đang dùng thuốc điều trị huyết áp. BPMEDS1 năm 2023/2025 thêm điều kiện thuốc kê đơn. Đây là thay đổi nội dung, cần ghi rõ nếu gộp thành một biến. Bộ 22 biến đề xuất để bắt đầu loại trường này.

## Ma trận 27 biến

{chr(10).join(table)}

## Kiểm tra nhãn

DIABETE4 có cùng cấu trúc câu hỏi và mã ở cả ba codebook. Mã 1 là có đái tháo đường, 2 là chỉ khi mang thai, 3 là không, 4 là tiền đái tháo đường/ranh giới, 7 không biết, 9 từ chối và thiếu. Quy tắc nhị phân hiện tại giữ mã 1/3/4. Tổng ba năm có {total:,} hồ sơ hợp lệ theo nhãn, trước giới hạn các bang train và trước chia tập.

## Độ phủ trên hồ sơ nhãn hợp lệ

Tỷ lệ hợp lệ đã loại các mã không biết/từ chối theo quy tắc từng biến. PHYSHLTH/MENTHLTH mã 88 được tính hợp lệ vì biểu thị 0 ngày. INCOME3 mã 7/9 và EMPLOY1 mã 7 được tính hợp lệ vì mang ý nghĩa trả lời thực. Hợp lệ thấp vẫn cần xử lý missing và kiểm tra sự thay đổi theo bang.

{chr(10).join(ct)}

## Áp dụng cho lượt gộp

Lượt đối chứng dùng 11 biến gốc, lượt mở rộng dùng 22 biến chung. Giữ các lượt huấn luyện một năm và nhiều năm cùng bộ cột. common_schema.json lưu tên biến và quy tắc. Metadata năm/bang và mã nguồn dùng quản lý split và kiểm tra rò rỉ. Một biến thiếu hoàn toàn do năm không thu thập cần được xử lý như khác biệt thiết kế khảo sát.

Các nguồn chính thức gồm [2021](https://www.cdc.gov/brfss/annual_data/annual_2021.html), [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html), [2025](https://www.cdc.gov/brfss/annual_data/annual_2025.html). audit.json ghi mã băm các ZIP và toàn bộ tên cột. all_columns.csv chứa ma trận hiện diện mọi cột. codebook_evidence.json lưu câu hỏi và trích phần mã trả lời, coverage.csv lưu số giá trị hợp lệ và mã quan sát. Tái lập bằng python -m experiments.audit_brfss_features rồi python -m experiments.report_brfss_features.
'''
    (OUT/'ket_qua_doi_chieu.md').write_text(report,encoding='utf-8')
    print('Baseline',len(BASE),'strict common',len(common),'eligible',total)


if __name__=='__main__':
    main()
