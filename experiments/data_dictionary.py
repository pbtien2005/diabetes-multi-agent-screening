"""Meaning, type and values of every input attribute in data/processed/brfss_v3.

The 19 model inputs take their wording from the form schema, so the report and the
demo never disagree. The other 28 attributes were candidates in the input selection.
"""
import pandas as pd

from src.data.profile import FEATURE_SCHEMA, SCREENING19

NUMBER, BINARY, ORDERED, NOMINAL = 'Số', 'Nhị phân', 'Thứ bậc', 'Danh mục'
YES_NO = {1: 'Có', 2: 'Không'}
ORDERED_INPUTS = {'GENHLTH', 'CHECKUP1'}
# Survey wording that is more precise than the short label on the form.
SURVEY_WORDING = {
    'TOLDHI3': 'Từng được thông báo cholesterol cao (chỉ hỏi người từng đo cholesterol)',
    'EXERANY2': 'Có vận động hoặc tập thể dục ngoài công việc trong 30 ngày qua',
    'DIFFWALK': 'Rất khó đi lại hoặc leo cầu thang',
    'HAVARTH': 'Từng được thông báo viêm khớp hoặc bệnh tương tự (gút, lupus, đau cơ xơ hóa)',
}
CANDIDATES = {
    'CVDSTRK3': ('Từng được thông báo đột quỵ', BINARY, YES_NO),
    'ADDEPEV3': ('Từng được thông báo rối loạn trầm cảm', BINARY, YES_NO),
    'ASTHMA3': ('Từng được thông báo hen suyễn', BINARY, YES_NO),
    'SKIN_CANCER': ('Từng được thông báo ung thư da (từ 2023 không tính u hắc tố)', BINARY, YES_NO),
    'OTHER_CANCER': ('Từng được thông báo ung thư khác (từ 2023 gồm cả u hắc tố)', BINARY, YES_NO),
    'PHYSHLTH': ('Số ngày sức khỏe thể chất kém trong 30 ngày qua', NUMBER, '0–30 ngày'),
    'POORHLTH': ('Số ngày sức khỏe thể chất hoặc tinh thần kém làm cản trở sinh hoạt trong 30 ngày qua', NUMBER, '0–30 ngày'),
    'DEAF': ('Điếc hoặc rất khó nghe', BINARY, YES_NO),
    'DECIDE': ('Rất khó tập trung, ghi nhớ hoặc ra quyết định do vấn đề sức khỏe', BINARY, YES_NO),
    'DIFFDRES': ('Khó tự mặc quần áo hoặc tắm rửa', BINARY, YES_NO),
    'DIFFALON': ('Khó tự ra ngoài làm việc cần thiết như đi khám, mua sắm', BINARY, YES_NO),
    'HTIN4': ('Chiều cao', NUMBER, '36–95 inch'),
    'WTKG3': ('Cân nặng', NUMBER, 'Khoảng 23–295 kg'),
    'PREGNANT': ('Đang mang thai (chỉ hỏi phụ nữ 18–49 tuổi)', BINARY, YES_NO),
    'SMOKE100': ('Đã hút ít nhất 100 điếu thuốc trong đời', BINARY, YES_NO),
    'USENOW3': ('Dùng thuốc lá không khói', ORDERED, {1: 'Mỗi ngày', 2: 'Thỉnh thoảng', 3: 'Không dùng'}),
    'ALC_AVG': ('Số ly rượu bia trung bình trong một ngày có uống', NUMBER, '0–76 ly'),
    'BINGE': ('Số lần uống từ 5 ly (nam) hoặc 4 ly (nữ) trở lên trong một dịp, 30 ngày qua', NUMBER, '0–76 lần'),
    'MAX_DRINKS': ('Số ly nhiều nhất trong một dịp uống, 30 ngày qua', NUMBER, '0–76 ly'),
    'HIVTST7': ('Từng xét nghiệm HIV (không tính khi hiến máu)', BINARY, YES_NO),
    'EDUCA': ('Trình độ học vấn', ORDERED, {
        1: 'Chưa đi học hoặc chỉ mẫu giáo', 2: 'Lớp 1–8', 3: 'Lớp 9–11', 4: 'Tốt nghiệp THPT hoặc tương đương',
        5: 'Đại học, cao đẳng hoặc trường nghề 1–3 năm', 6: 'Đại học từ 4 năm trở lên'}),
    'INCOME3': ('Thu nhập hộ gia đình mỗi năm', ORDERED, {
        1: 'Dưới 10.000 USD', 2: '10.000–15.000', 3: '15.000–20.000', 4: '20.000–25.000', 5: '25.000–35.000',
        6: '35.000–50.000', 7: '50.000–75.000', 8: '75.000–100.000', 9: '100.000–150.000',
        10: '150.000–200.000', 11: 'Từ 200.000 trở lên'}),
    'MARITAL': ('Tình trạng hôn nhân', NOMINAL, {1: 'Đã kết hôn', 2: 'Ly hôn', 3: 'Góa', 4: 'Ly thân',
                                                 5: 'Chưa từng kết hôn', 6: 'Sống chung không kết hôn'}),
    'RENTHOM1': ('Hình thức nhà ở', NOMINAL, {1: 'Sở hữu', 2: 'Thuê', 3: 'Khác'}),
    'VETERAN3': ('Từng tại ngũ trong quân đội Hoa Kỳ', BINARY, YES_NO),
    'INSURANCE': ('Nguồn bảo hiểm y tế chính', NOMINAL, {
        1: 'Qua chủ lao động hoặc công đoàn', 2: 'Tư nhân tự mua', 3: 'Medicare', 4: 'Medigap', 5: 'Medicaid',
        6: 'Bảo hiểm trẻ em (CHIP)', 7: 'Quân đội, cựu chiến binh', 8: 'Dịch vụ y tế cho người Mỹ bản địa',
        9: 'Chương trình của bang', 10: 'Chương trình khác của chính phủ', 88: 'Không có bảo hiểm'}),
    '_URBSTAT': ('Khu vực sinh sống', BINARY, {1: 'Thành thị', 2: 'Nông thôn'}),
    'CHILDREN': ('Số trẻ dưới 18 tuổi sống trong hộ', NUMBER, '0–87 trẻ'),
}


def dictionary():
    """One row per attribute: name, meaning, type, allowed values, whether the model uses it."""
    rows = []
    for name in SCREENING19:
        spec = FEATURE_SCHEMA[name]
        if spec['kind'] == 'category':
            kind = ORDERED if name in ORDERED_INPUTS else BINARY if len(spec['choices']) == 2 else NOMINAL
            values = spec['choices']
        else:
            kind = NUMBER
            values = {'_AGE80': '18–80 tuổi, 80 là từ 80 trở lên', 'BMI': '0,01–99,99 kg/m²'}.get(name, '0–30 ngày')
        rows.append((name, SURVEY_WORDING.get(name, spec['label']), kind, values, True))
    rows += [(name, *entry, False) for name, entry in CANDIDATES.items()]
    return pd.DataFrame(rows, columns=['name', 'meaning', 'kind', 'values', 'used']).set_index('name')


def number(value, digits=1):
    return f'{value:.{digits}f}'.rstrip('0').rstrip('.').replace('.', ',') if digits else f'{value:.0f}'


def describe(frame, used=True):
    """Vietnamese attribute table. Shares are computed on the known answers of `frame`."""
    table = dictionary().query('used == @used')
    rows = []
    for name, row in table.iterrows():
        known = frame[name].dropna()
        if row.kind == NUMBER:
            low, middle, high = known.quantile([.25, .5, .75])
            summary = f'Trung vị {number(middle)}; một nửa số người từ {number(low)} đến {number(high)}'
        else:
            share = known.value_counts(normalize=True) * 100
            labels = row['values'] if isinstance(row['values'], dict) else {}
            code = 1 if labels == YES_NO else share.index[0]
            summary = f'{labels.get(int(code), f"Mức {int(code)}")}: {number(share.get(code, 0))}%'
        values = row['values'] if isinstance(row['values'], str) else '; '.join(f'{k} = {v}' for k, v in row['values'].items())
        rows.append((name, row.meaning, row.kind, values, number(100 * frame[name].isna().mean()) + '%', summary))
    return pd.DataFrame(rows, columns=['Thuộc tính', 'Ý nghĩa', 'Loại', 'Giá trị', 'Thiếu', 'Đặc điểm trong train'])


def show(table):
    """Left-aligned table that keeps the full text of every cell."""
    left = [{'selector': 'th, td', 'props': [('text-align', 'left'), ('vertical-align', 'top')]}]
    return table.style.hide(axis='index').set_table_styles(left)
