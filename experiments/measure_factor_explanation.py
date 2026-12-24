"""Which way does each risk factor of src/factors.py move the model score? Validation split only.

    python -m experiments.measure_factor_explanation

The survey file has no family history, gestational diabetes or earlier test result, so only the
factors the model reads are measured. Nothing is tuned here and the locked test split is not read.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.special import logit

from experiments.study_v3 import DATA, ROOT, SEED
from src.data.profile import MINIMUM_KNOWN, SCREENING19, validate_profile
from src.factors import BY_ID, comparisons, person_factors
from src.prediction.registry import load_registered_predictor

OUT = ROOT / 'reports/factor_explanation'
FEATURES = list(SCREENING19)
FACTORS = [key for key, factor in BY_ID.items() if factor.without]
GROUPS = {'all': 'Tất cả', '18-44': '18-44 tuổi', '45+': 'Từ 45 tuổi'}
MARGIN = .05  # smallest logit difference shown as "raises the score"
OTHER_REFERENCES = {'bmi': {'BMI': 22.9}, 'age': {'_AGE80': 44}}
CHECKED, RANKED, PERMUTATIONS = 200, 300, 300
# Answers the model reads that must never become advice: (people, answer they are compared with).
NOT_ADVICE = {'CHECKUP1': ((3, 4, 8), 1), 'ALC_DAYS': (range(8, 31), 0)}


def read_data():
    data = pd.read_csv(DATA / 'validation.csv', usecols=[*FEATURES, 'target'])
    ready = data._AGE80.notna() & data.BMI.notna() & (data[FEATURES].notna().sum(axis=1) >= MINIMUM_KNOWN)
    return data[ready].reset_index(drop=True), len(data)


def score_function(predictor):
    def score(frame):
        return logit(np.clip(predictor.model.predict_proba(frame[FEATURES].astype(float))[:, 1], 1e-8, 1 - 1e-8))
    return score


def members(data):
    """Vectorised Factor.applies(); an unknown answer never counts."""
    return pd.DataFrame({
        'bmi': data.BMI.ge(23), 'inactivity': data.EXERANY2.eq(2), 'smoking': data._SMOKER3.isin([1, 2]),
        'hypertension': data.BPHIGH6.eq(1), 'cholesterol': data.TOLDHI3.eq(1),
        'heart': data.CVDINFR4.eq(1) | data.CVDCRHD4.eq(1), 'age': data._AGE80.ge(45), 'kidney': data.CHCKDNY2.eq(1),
    })[FACTORS]


def change(data, base, mask, answers, score):
    """Score of the real answers minus the score with ``answers`` instead, for the people in ``mask``."""
    out = np.full(len(data), np.nan)
    if mask.any():
        out[mask] = base[mask] - score(data.loc[mask, FEATURES].assign(**answers))
    return out


def describe(difference, mask):
    values = difference[mask]
    if not len(values):
        return {'n': 0, 'raises_share': None, 'positive_share': None, 'median': None}
    return {'n': len(values), 'raises_share': float((values > MARGIN).mean()),
            'positive_share': float((values > 0).mean()), 'median': float(np.median(values))}


def check_single_people(predictor, data, has, new, flagged):
    """The table above must equal what the app computes for one person at a time."""
    # The survey converts weekly drinking to a monthly number that may be fractional; the form takes whole days.
    whole = np.flatnonzero(data.ALC_DAYS.isna() | data.ALC_DAYS.mod(1).eq(0))
    rows = np.random.default_rng(SEED).choice(whole, CHECKED, replace=False)
    largest = 0.
    for row in rows:
        values = {name: None if pd.isna(value) else float(value) for name, value in data.loc[row, FEATURES].items()}
        assert validate_profile(values).ready
        assert [key for key in FACTORS if has.loc[row, key]] == person_factors(values), f'row {row} differs'
        result = predictor.predict(values)
        assert result.flagged == flagged[row]
        for key, answers in comparisons(person_factors(values)).items():
            single = logit(result.model_score) - logit(predictor.predict({**values, **answers}).model_score)
            largest = max(largest, abs(single - new[key][row]))
    assert largest < 1e-3
    return {'rows': CHECKED, 'largest_difference': float(largest)}


def shapley(person, background, score, seed):
    """Permutation estimate for one person, relative to people without the label."""
    rng, width = np.random.default_rng(seed), len(FEATURES)
    orders = np.array([rng.permutation(width) for _ in range(PERMUTATIONS)])
    rows = np.repeat(background[rng.integers(0, len(background), PERMUTATIONS)][:, None, :], width + 1, axis=1)
    for i, order in enumerate(orders):
        for step, column in enumerate(order):
            rows[i, step + 1:, column] = person[column]
    values = score(pd.DataFrame(rows.reshape(-1, width), columns=FEATURES)).reshape(PERMUTATIONS, width + 1)
    total = np.zeros(width)
    for order, value in zip(orders, np.diff(values, axis=1)):
        total[order] += value
    return dict(zip(FEATURES, total / PERMUTATIONS))


def ranking(data, base, has, new, flagged, score):
    """Does the factor with the largest change stay first under other fair ways of comparing?"""
    candidates = np.flatnonzero(flagged & (has.sum(axis=1).to_numpy() >= 2))
    other = {**new, **{key: change(data, base, has[key].to_numpy(), answers, score)
                       for key, answers in OTHER_REFERENCES.items()}}
    first = lambda table: np.array(FACTORS)[np.nanargmax(np.column_stack([table[key][candidates] for key in FACTORS]), axis=1)]
    same_reference = float((first(new) == first(other)).mean())
    complete = data[data.target.eq(0) & data[FEATURES].notna().all(axis=1)][FEATURES].to_numpy(float)
    sample = np.random.default_rng(SEED).choice(candidates, RANKED, replace=False)
    top = sign = signs = 0
    for row in sample:
        parts = shapley(data.loc[row, FEATURES].to_numpy(float), complete, score, int(row))
        mine = {key: new[key][row] for key in FACTORS if has.loc[row, key]}
        theirs = {key: sum(parts[name] for name in BY_ID[key].without) for key in mine}
        top += max(mine, key=mine.get) == max(theirs, key=theirs.get)
        sign += sum((mine[key] > 0) == (theirs[key] > 0) for key in mine)
        signs += len(mine)
    return {'candidates': len(candidates), 'sample': RANKED, 'permutations': PERMUTATIONS, 'seed': SEED,
            'same_first_as_shapley': top / RANKED, 'same_direction_as_shapley': sign / signs,
            'other_references': OTHER_REFERENCES, 'same_first_with_other_references': same_reference}


def measure():
    predictor = load_registered_predictor(ROOT / 'models/screening19/registry.json')
    score = score_function(predictor)
    data, total = read_data()
    base = score(data)
    flagged = base >= logit(predictor.manifest.threshold)
    has, young = members(data), data._AGE80.lt(45).to_numpy()
    groups = {'all': np.full(len(data), True), '18-44': young, '45+': ~young}
    new, old, rows = {}, {}, {}
    for key in FACTORS:
        mask, answers = has[key].to_numpy(), comparisons([key])[key]
        new[key] = change(data, base, mask, answers, score)
        old[key] = change(data, base, mask, dict.fromkeys(answers, np.nan), score)
        rows[key] = {name: {'without_factor': describe(new[key], mask & part), 'marked_unknown': describe(old[key], mask & part)}
                     for name, part in groups.items()}
    number = has.sum(axis=1).clip(upper=3)
    counts = {name: {str(n): int((part & number.eq(n).to_numpy()).sum()) for n in range(4)}
              for name, part in {'flagged': flagged, 'not_flagged': ~flagged}.items()}
    not_advice = {}
    for name, (people, reference) in NOT_ADVICE.items():
        mask = data[name].isin(people).to_numpy()
        values = change(data, base, mask, {name: reference}, score)[mask]
        not_advice[name] = {'n': int(mask.sum()), 'falls_share': float((values < 0).mean()), 'median': float(np.median(values))}
    return {'split': 'validation', 'rows_in_split': total, 'rows_scored': len(data), 'young': int(young.sum()),
            'flagged': int(flagged.sum()), 'margin': MARGIN, 'factors': rows, 'factor_counts': counts,
            'not_advice': not_advice, 'single_person_check': check_single_people(predictor, data, has, new, flagged),
            'ranking': ranking(data, base, has, new, flagged, score)}


def pct(value):
    return '-' if value is None else f'{100 * value:.1f}%'.replace('.', ',')


def count(value):
    return f'{value:,}'.replace(',', '.')


def table(header, rows):
    return '\n'.join('| ' + ' | '.join(row) + ' |' for row in [header, ['---'] * len(header), *rows])


def report(r):
    title = {key: BY_ID[key].title for key in FACTORS}
    main_rows = table(['Yếu tố', 'Số người có', 'Cách cũ: chuyển thành "Chưa rõ"', 'Cách mới: so với câu trả lời không có yếu tố'],
                      [[title[key], count(v['all']['without_factor']['n']), pct(v['all']['marked_unknown']['raises_share']),
                        pct(v['all']['without_factor']['raises_share'])] for key, v in r['factors'].items()])
    ages = table(['Yếu tố', *(f'{GROUPS[g]}: {what}' for g in ('18-44', '45+') for what in ('số người', 'làm tăng điểm'))],
                 [[title[key], *(cell for g in ('18-44', '45+') for cell in
                                 (count(v[g]['without_factor']['n']), pct(v[g]['without_factor']['raises_share'])))]
                  for key, v in r['factors'].items()])
    counts = table(['Nhóm', 'Không có yếu tố', '1 yếu tố', '2 yếu tố', 'Từ 3 yếu tố'],
                   [[label, *(f'{count(n)} ({pct(n / sum(r["factor_counts"][key].values()))})' for n in r['factor_counts'][key].values())]
                    for key, label in (('flagged', 'Bị gắn cờ'), ('not_flagged', 'Không bị gắn cờ'))])
    visit, alcohol, rank = r['not_advice']['CHECKUP1'], r['not_advice']['ALC_DAYS'], r['ranking']
    smoking = r['factors']['smoking']['all']['without_factor']
    return f"""# Mỗi yếu tố làm điểm của mô hình thay đổi thế nào?

Đo trên {count(r['rows_scored'])} hồ sơ của tập validation mà web chấm điểm được, trong tổng số {count(r['rows_in_split'])}. Không dùng tập test.
Câu nào người trả lời để trống thì vẫn giữ là "Chưa rõ".
Số liệu khớp với cách web tính cho từng người trên {r['single_person_check']['rows']} hồ sơ chọn ngẫu nhiên.

## Cách so sánh mới rõ hơn cách cũ

Mỗi ô là tỷ lệ người có yếu tố mà mô hình cho điểm cao hơn vì yếu tố đó.

{main_rows}

- Cách cũ giả sử một câu trả lời là "Chưa rõ". Cách mới so với một người trả lời giống hệt nhưng không có yếu tố đó.
- Mốc so sánh: BMI 22, 35 tuổi, có tập thể dục, chưa từng hút thuốc, và "Không" với các bệnh còn lại.
- Chỉ tính là "tăng điểm" khi chênh lệch lớn hơn {str(r['margin']).replace('.', ',')} trên thang logit.

## Theo nhóm tuổi

{ages}

## Mỗi người có bao nhiêu yếu tố

{counts}

## Những điều web không được biến thành lời khuyên

- **Lâu không đi khám:** {pct(visit['falls_share'])} trong {count(visit['n'])} người chưa khám từ 2 năm trở lên có điểm thấp hơn so với khi khám trong 1 năm.
- **Uống rượu bia từ 8 ngày mỗi tháng:** {pct(alcohol['falls_share'])} trong {count(alcohol['n'])} người có điểm thấp hơn so với khi không uống.
- **Đang hút thuốc:** mô hình chỉ tăng điểm cho {pct(smoking['raises_share'])} trong {count(smoking['n'])} người hút thuốc, dù tài liệu y khoa coi đây là yếu tố nguy cơ.

Đây là mối liên quan trong khảo sát, không phải nguyên nhân. Vì vậy lời khuyên trên web chỉ lấy từ tài liệu y khoa.

## Vì sao web không nói "yếu tố quan trọng nhất"

Yếu tố đứng đầu phụ thuộc vào cách so sánh:

- Trên {rank['sample']} người bị gắn cờ chọn ngẫu nhiên, có từ 2 yếu tố, yếu tố đứng đầu trùng với giá trị Shapley ở {pct(rank['same_first_as_shapley'])} số người.
- Trên {count(rank['candidates'])} người như vậy, khi đổi mốc sang BMI 22,9 và 44 tuổi, yếu tố đứng đầu giữ nguyên ở {pct(rank['same_first_with_other_references'])} số người.
- Hướng tăng hay giảm ổn định hơn: trùng với Shapley ở {pct(rank['same_direction_as_shapley'])} số lần so sánh.

Vì vậy web chỉ nói yếu tố có làm tăng điểm hay không.

## Giới hạn

- Dữ liệu không có câu hỏi về người thân mắc bệnh, đái tháo đường thai kỳ và kết quả xét nghiệm trước. Mô hình không dùng ba câu này nên không đo được.
- Dữ liệu là câu trả lời tự khai của người Mỹ, không phải số liệu của người Việt Nam.
- Phép đo cho biết mô hình phản ứng thế nào, không cho biết yếu tố gây bệnh hay thay đổi yếu tố sẽ giảm nguy cơ bao nhiêu.
- Khi đổi một câu trả lời và giữ các câu khác, có thể tạo ra tổ hợp hiếm gặp ngoài đời.
- Giá trị Shapley được ước lượng bằng {rank['permutations']} thứ tự ngẫu nhiên cho mỗi người, so với người không có nhãn bệnh (hạt giống {rank['seed']}).
"""


def main():
    start = time.perf_counter()
    result = measure()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (OUT / 'ket_qua.md').write_text(report(result), encoding='utf-8')
    print(f'{time.perf_counter() - start:.1f} s')


if __name__ == '__main__':
    main()
