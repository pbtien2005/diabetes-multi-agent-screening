"""What do the fixed rules in src/screening.py add to the model? Reads the locked test split, tunes nothing.

    python -m experiments.measure_screening_rule

The survey file has no family history or gestational diabetes answer, so only age, BMI,
blood pressure, heart disease and exercise count here.
"""
import json
import time

import numpy as np
import pandas as pd

from experiments.study_v3 import DATA, ROOT, SEED
from src.screening import HEADLINES, RISK_ANSWERS, recommend

OUT = ROOT / 'reports/screening_rule'
SCORES = ROOT / 'reports/dataset_v3/mlp_test_predictions.csv'
MODELS = ROOT / 'models/screening19'
LEVELS = ['test_soon', 'test_routine', 'consider_testing', 'no_immediate_need']
COLUMNS = ['_AGE80', 'BMI', 'SEXVAR', *(name for name, _, _ in RISK_ANSWERS)]
KEYS = ['survey_year', 'source_row', 'state']
CHECKED, BOOTSTRAPS = 3000, 2000
GROUPS = {'all': 'Tất cả', '18-44': '18-44 tuổi', '45+': 'Từ 45 tuổi'}
METHODS = {'model': 'Chỉ mô hình', 'criteria': 'Chỉ tiêu chí Bộ Y tế', 'either': 'Một trong hai'}


def read_data():
    folder = json.loads((MODELS / 'registry.json').read_text(encoding='utf-8'))['artifact_directory']
    manifest = json.loads((MODELS / folder / 'manifest.json').read_text(encoding='utf-8'))
    test = pd.read_csv(DATA / 'test.csv', usecols=[*KEYS, *COLUMNS, 'target'])
    scores = pd.read_csv(SCORES, usecols=[*KEYS, 'label', 'score'])
    assert len(test) == len(scores) and (test[KEYS].to_numpy() == scores[KEYS].to_numpy()).all()
    assert (test.target.to_numpy() == scores.label.to_numpy()).all()
    return test, scores.score.to_numpy() >= manifest['threshold'], manifest['threshold']


def criteria(test):
    """Vectorised moh_reasons(); a missing answer never counts as a risk factor."""
    factor = np.logical_or.reduce([test[name].eq(risky) for name, risky, _ in RISK_ANSWERS])
    return (test._AGE80.ge(45) | (test.BMI.ge(23) & factor)).to_numpy()


def check_against_rules(test, flagged, level):
    rows = np.random.default_rng(SEED).choice(len(test), CHECKED, replace=False)
    for row, values in zip(rows, test.iloc[rows][COLUMNS].to_dict('records')):
        values = {name: None if pd.isna(value) else value for name, value in values.items()}
        assert recommend(values, bool(flagged[row])).level == level[row], f'row {row} differs'
    return {name: int((level[rows] == name).sum()) for name in LEVELS}


def recall_interval(caught):
    """Recall only depends on the positive rows, so those are resampled."""
    draws = np.random.default_rng(SEED).integers(0, len(caught), (BOOTSTRAPS, len(caught)))
    return [float(v) for v in np.percentile(caught[draws].mean(axis=1), [2.5, 97.5])]


def with_bmi(test, young, label, flagged, met, level):
    """Young people the web app could score: it gives no model score without a BMI."""
    known = young & test.BMI.notna().to_numpy()
    consider = known & (level == 'consider_testing')
    return {'n': int(known.sum()), 'positives': int((known & label).sum()),
            'model_recall': float(flagged[known & label].mean()), 'either_recall': float((met | flagged)[known & label].mean()),
            'either_advised_share': float((met | flagged)[known].mean()),
            'consider_testing_n': int(consider.sum()), 'consider_testing_positive_share': float(label[consider].mean())}


def measure():
    test, flagged, threshold = read_data()
    label, met = test.target.to_numpy() == 1, criteria(test)
    level = np.select([met & flagged, met, flagged], LEVELS[:3], LEVELS[3])
    checked = check_against_rules(test, flagged, level)
    young = test._AGE80.lt(45).to_numpy()
    advised = {'model': flagged, 'criteria': met, 'either': met | flagged}
    groups = {}
    for name, mask in {'all': np.full(len(test), True), '18-44': young, '45+': ~young}.items():
        positives = int((mask & label).sum())
        groups[name] = {
            'n': int(mask.sum()), 'positives': positives,
            'methods': {key: {'advised_share': float(on[mask].mean()), 'recall': float(on[mask & label].mean()),
                              'precision': float(label[mask & on].mean())} for key, on in advised.items()},
            'levels': {key: {'n': int(part.sum()), 'share': float(part.sum() / mask.sum()),
                             'positive_share': float(label[part].mean()) if part.any() else None,
                             'share_of_positives': float((part & label).sum() / positives)}
                       for key in LEVELS for part in [mask & (level == key)]}}
    missed = young & label & ~flagged
    return {
        'threshold': threshold, 'checked_rows': CHECKED, 'checked_levels': checked, 'different_levels': 0,
        'groups': groups,
        'young_missed_by_model': int(missed.sum()), 'young_missed_caught_by_criteria': int((missed & met).sum()),
        'young_recall_ci95': {key: recall_interval(advised[key][young & label]) for key in ('model', 'either')},
        'bootstraps': BOOTSTRAPS, 'seed': SEED, 'missing_bmi': int(test.BMI.isna().sum()),
        'missing_bmi_young': int((test.BMI.isna() & young).sum()),
        'young_with_bmi': with_bmi(test, young, label, flagged, met, level)}


def pct(value):
    return '-' if value is None else f'{100 * value:.1f}%'.replace('.', ',')


def count(value):
    return f'{value:,}'.replace(',', '.')


def table(header, rows):
    return '\n'.join('| ' + ' | '.join(row) + ' |' for row in [header, ['---'] * len(header), *rows])


def report(r):
    groups, young, old = r['groups'], r['groups']['18-44'], r['groups']['45+']
    methods = table(['Nhóm', 'Số người', 'Có nhãn bệnh', 'Cách khuyên', 'Được khuyên xét nghiệm', 'Tìm ra', 'Đúng trong số được khuyên'],
                    [[GROUPS[g], count(v['n']), count(v['positives']), METHODS[m], pct(x['advised_share']), pct(x['recall']), pct(x['precision'])]
                     for g, v in groups.items() for m, x in v['methods'].items()])
    levels = table(['Nhóm', 'Kết luận trên web', 'Số người', 'Tỷ lệ trong nhóm', 'Tỷ lệ có nhãn bệnh'],
                   [[GROUPS[g], HEADLINES[k], count(x['n']), pct(x['share']), pct(x['positive_share'])]
                    for g, v in groups.items() for k, x in v['levels'].items()])
    model, either = young['methods']['model'], young['methods']['either']
    ci = {key: ' đến '.join(map(pct, value)) for key, value in r['young_recall_ci95'].items()}
    soon, routine = old['levels']['test_soon'], old['levels']['test_routine']
    consider, known = young['levels']['consider_testing'], r['young_with_bmi']
    return f"""# Quy tắc của Bộ Y tế thêm được gì cho mô hình?

Đo trên {count(groups['all']['n'])} hồ sơ của tập test đã khóa. Ngưỡng của mô hình là {str(round(r['threshold'], 4)).replace('.', ',')}, đọc từ gói mô hình đang dùng.
Kết luận tính trong script khớp với `src/screening.py` trên {count(r['checked_rows'])} hồ sơ chọn ngẫu nhiên.

## So sánh ba cách khuyên

{methods}

- "Tìm ra": trong số người có nhãn bệnh, bao nhiêu người được khuyên xét nghiệm (recall).
- "Đúng trong số được khuyên": trong số người được khuyên, bao nhiêu người có nhãn bệnh (precision).
- "Một trong hai": được khuyên nếu mô hình gắn cờ hoặc đạt tiêu chí Bộ Y tế.

**Nhóm 18-44 tuổi:** thêm tiêu chí thì tỷ lệ tìm ra tăng từ {pct(model['recall'])} (khoảng tin cậy 95%: {ci['model']}) lên {pct(either['recall'])} ({ci['either']}).
Trong {count(r['young_missed_by_model'])} người có nhãn bệnh mà mô hình bỏ sót, tiêu chí tìm thêm được {count(r['young_missed_caught_by_criteria'])} người.
Đổi lại, số người được khuyên xét nghiệm tăng từ {pct(model['advised_share'])} lên {pct(either['advised_share'])}, và tỷ lệ đúng giảm từ {pct(model['precision'])} xuống {pct(either['precision'])}.

**Nhóm từ 45 tuổi:** tiêu chí khuyên tất cả mọi người. Tìm ra 100% ở đây không phải là thành tích, vì không ai bị loại ra.

## Từng mức kết luận

{levels}

- Với người từ 45 tuổi, chỉ mức ưu tiên mang thông tin từ mô hình. Nhóm "{HEADLINES['test_soon']}" có {pct(soon['positive_share'])} người có nhãn bệnh, nhóm "{HEADLINES['test_routine']}" có {pct(routine['positive_share'])}.
- "{HEADLINES['consider_testing']}" chỉ xuất hiện ở người 18-44 tuổi. Trong nhóm này {pct(consider['positive_share'])} có nhãn bệnh.
- "{HEADLINES['no_immediate_need']}" không loại trừ bệnh. {pct(young['levels']['no_immediate_need']['share_of_positives'])} số người 18-44 tuổi có nhãn bệnh vẫn nằm ở mức này.

## Giới hạn

- Nhãn là chẩn đoán đã có, do người Mỹ tự khai trong khảo sát. Đây không phải ca bệnh mới phát hiện và không phải số liệu của người Việt Nam.
- Dữ liệu thiếu hai tiêu chí mà web có hỏi: người thân mắc bệnh và đái tháo đường thai kỳ. Vì vậy trên web số người đạt tiêu chí có thể cao hơn.
- {count(r['missing_bmi'])} hồ sơ thiếu BMI ({count(r['missing_bmi_young'])} người 18-44 tuổi). Phép đo vẫn dùng điểm mô hình của các hồ sơ này, còn tiêu chí BMI thì tính là không đạt. Trên web, thiếu BMI thì mô hình không cho điểm.
  Nếu chỉ tính {count(known['n'])} người 18-44 tuổi có BMI: mô hình tìm ra {pct(known['model_recall'])}, một trong hai tìm ra {pct(known['either_recall'])} và khuyên {pct(known['either_advised_share'])} số người. Mức "{HEADLINES['consider_testing']}" còn {count(known['consider_testing_n'])} người, {pct(known['consider_testing_positive_share'])} có nhãn bệnh.
- Quy tắc lấy từ Quyết định 5481/QĐ-BYT và được cố định trước, không chỉnh theo tập test này.
- Khoảng tin cậy lấy từ {count(r['bootstraps'])} lần chọn lại mẫu (bootstrap), chỉ tính cho tỷ lệ tìm ra ở nhóm 18-44 tuổi.
"""


def main():
    start = time.perf_counter()
    result = measure()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (OUT / 'ket_qua.md').write_text(report(result), encoding='utf-8')
    print(json.dumps(result, indent=1), f'{time.perf_counter() - start:.1f} s', sep='\n')


if __name__ == '__main__':
    main()
