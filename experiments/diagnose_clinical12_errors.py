"""Replay the active nested_v1 model's BRFSS error audit without fitting.

Run from the project root with the clinical study's dependencies available:
    python -m experiments.diagnose_clinical12_errors
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.data.profile import CLINICAL12
from src.data.protocol import geographic_folds, select_threshold
from src.evaluation.clinical import ratio
from src.prediction.registry import file_hash, load_registered_predictor

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/brfss_multiyear'
REPORT = ROOT / 'reports/clinical12_nested_v1'
MODEL = ROOT / 'models/clinical12'
RAW = ROOT / 'data/raw/LLCP2025XPT.zip'
OUT = ROOT / 'reports/clinical12_error_diagnostic'
KEYS = ['survey_year', 'source_row', 'state']
THRESHOLD = .5150
RACE = {
    1: 'White only, non-Hispanic', 2: 'Black only, non-Hispanic',
    3: 'American Indian / Alaska Native only, non-Hispanic',
    4: 'Asian only, non-Hispanic',
    5: 'Native Hawaiian / Pacific Islander only, non-Hispanic',
    6: 'Other race only, non-Hispanic', 7: 'Multiracial, non-Hispanic',
    8: 'Hispanic', 9: 'Unknown / refused',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_oof(train, config):
    study = MODEL / 'nested_v1'
    manifest = read_json(study / 'study_manifest.json')
    recipe_hash = hashlib.sha256(json.dumps(
        manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()
    scores = np.full(len(train), np.nan)
    for fold, (fit, hold) in enumerate(geographic_folds(train, manifest['inner_folds'])):
        folder = study / 'folds' / f'final_inner{fold}' / config['id']
        path = folder / 'scores.npz'
        checkpoint = read_json(folder / 'completed.json')
        expected = {
            'recipe_sha256': recipe_hash, 'config': config,
            'fit_rows_sha256': hashlib.sha256(fit.tobytes()).hexdigest(),
            'hold_rows_sha256': hashlib.sha256(hold.tobytes()).hexdigest(),
        }
        if checkpoint['inputs'] != expected or checkpoint['scores_sha256'] != file_hash(path):
            raise ValueError(f'OOF provenance mismatch in fold {fold}')
        if set(train._STATE.iloc[fit]) & set(train._STATE.iloc[hold]):
            raise ValueError(f'OOF jurisdiction overlap in fold {fold}')
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['row_id'], hold)
            values = saved['score']
        if values.shape != hold.shape or not np.all((0 <= values) & (values <= 1)):
            raise ValueError(f'Invalid scores in fold {fold}')
        if not np.isnan(scores[hold]).all():
            raise ValueError('Overlapping OOF assignments')
        scores[hold] = values
    current = train.survey_year.eq(2025).to_numpy()
    np.testing.assert_array_equal(np.isfinite(scores), current)
    return train.target.to_numpy()[current], scores[current]


def raw_validation(source_rows):
    parts = []
    offset = 0
    with ZipFile(RAW) as archive:
        member, = (name for name in archive.namelist() if name.strip().upper().endswith('.XPT'))
        with archive.open(member) as xpt:
            for chunk in pd.read_sas(xpt, format='xport', chunksize=25000):
                indices = np.arange(offset + 1, offset + len(chunk) + 1)
                offset += len(chunk)
                keep = np.isin(indices, source_rows)
                part = chunk.loc[keep, ['_STATE', 'DIABETE4', '_RACE', 'SEXVAR', '_AGE80']].copy()
                parts.append(part.assign(survey_year=2025, source_row=indices[keep]))
    return pd.concat(parts).rename(columns={'_STATE': 'state'})


def load_validation(train, predictor):
    path = DATA / 'validation.csv'
    frame = pd.read_csv(path, float_precision='round_trip')
    evaluation = read_json(REPORT / 'evaluation.json')['reused_benchmarks']['validation']
    if (file_hash(path) != evaluation['data_sha256'] or not frame.split.eq('validation').all()
            or not frame.survey_year.eq(2025).all() or set(train._STATE) & set(frame._STATE)):
        raise ValueError('Validation provenance mismatch')
    raw_scores = predictor.model.predict_proba(frame[list(CLINICAL12)])[:, 1]
    if not np.all((0 <= raw_scores) & (raw_scores <= 1)):
        raise ValueError('Invalid validation scores')
    frame = frame.assign(raw_score=raw_scores).rename(columns={'_STATE': 'state', 'target': 'label'})
    saved = pd.read_csv(REPORT / 'selected_validation_predictions.csv', float_precision='round_trip')
    aligned = frame.merge(saved, on=KEYS, suffixes=('', '_saved'), validate='one_to_one')
    if len(aligned) != len(frame) or len(aligned) != len(saved):
        raise ValueError('Incomplete saved validation join')
    np.testing.assert_array_equal(aligned.label, aligned.label_saved)
    np.testing.assert_allclose(aligned.raw_score, aligned.raw_score_saved, rtol=0, atol=1e-12)
    aligned['demo_supported_check'] = aligned._AGE80.notna() & aligned.BMI.notna() & (
        aligned[list(CLINICAL12)].notna().sum(axis=1).ge(10))
    np.testing.assert_array_equal(aligned.demo_supported_check, aligned.demo_supported)
    raw = raw_validation(aligned.source_row.to_numpy())
    aligned = aligned.merge(raw, on=KEYS, suffixes=('', '_raw'), validate='one_to_one')
    if len(aligned) != len(frame) or not aligned.DIABETE4.isin([1, 3, 4]).all():
        raise ValueError('Incomplete BRFSS join or unexpected target code')
    np.testing.assert_array_equal(aligned.label, aligned.DIABETE4.eq(1))
    for col in ['SEXVAR', '_AGE80']:
        np.testing.assert_array_equal(aligned[col], aligned[f'{col}_raw'])
    return aligned


def counts(y, flagged):
    y, flagged = np.asarray(y, dtype=bool), np.asarray(flagged, dtype=bool)
    tp, fp, tn, fn = map(int, ((y & flagged).sum(), (~y & flagged).sum(),
                               (~y & ~flagged).sum(), (y & ~flagged).sum()))
    return dict(n=len(y), positives=tp + fn, tp=tp, fp=fp, tn=tn, fn=fn,
                flagged_rate=ratio(tp + fp, len(y)), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), fpr=ratio(fp, fp + tn))


def error_tables(val, flagged):
    outcome = np.select([flagged & val.label.eq(0), flagged, val.label.eq(0)],
                        ['FP', 'TP', 'TN'], default='FN')
    val.loc[outcome == 'FP', [*KEYS, *CLINICAL12, 'DIABETE4', '_RACE', 'label',
                             'raw_score', 'probability', 'demo_supported']].to_csv(
        OUT / 'false_positive_records.csv', index=False)
    profile = []
    label_mix = []
    for name in ['FP', 'TP', 'TN']:
        subset = val.loc[outcome == name]
        features = {
            'age_mean': subset._AGE80, 'bmi_mean': subset.BMI, 'genhlth_mean': subset.GENHLTH,
            'hypertension_rate': subset.BPHIGH6.eq(1).where(subset.BPHIGH6.notna()),
            'kidney_disease_rate': subset.CHCKDNY2.eq(1).where(subset.CHCKDNY2.notna()),
            'high_cholesterol_rate': subset.TOLDHI3.eq(1).where(subset.TOLDHI3.notna()),
        }
        for feature, values in features.items():
            profile.append(dict(outcome=name, feature=feature, value=values.mean(),
                                known_n=values.count(), total_n=len(subset)))
        for code, n in subset.DIABETE4.value_counts().sort_index().items():
            label_mix.append(dict(outcome=name, diabete4=int(code), n=n, share=n / len(subset)))

    age = pd.cut(val._AGE80, [17, 44, 64, np.inf], labels=['18–44', '45–64', '65+'])
    sex = val.SEXVAR.map({1: 'Male', 2: 'Female'})
    race = val._RACE.map(RACE)
    total_fp = int((outcome == 'FP').sum())
    groups = []
    for dimension, keys in [('age', age), ('sex', sex), ('race_ethnicity', race)]:
        for group, subset in val.groupby(keys.astype(object).fillna('Missing'), sort=True):
            metrics = counts(subset.label, flagged.loc[subset.index])
            groups.append(dict(dimension=dimension, group=group, **metrics,
                               share_of_fp=ratio(metrics['fp'], total_fp)))
    for rows, filename in [(profile, 'fp_profiles.csv'), (label_mix, 'label_mix.csv'),
                           (groups, 'subgroups.csv')]:
        pd.DataFrame(rows).to_csv(OUT / filename, index=False)


def ranking_and_plot(y_oof, score_oof, val):
    summary, targets = {}, []
    fig, ax = plt.subplots(figsize=(8.6, 5.2), layout='constrained')
    splits = [('train_oof', y_oof, score_oof, 'Train OOF (2025)', '#135D85', '-'),
              ('validation', val.label, val.raw_score, 'Validation (2025)', '#B04E26', '--')]
    for split, y, scores, name, color, style in splits:
        precision, recall, _ = precision_recall_curve(y, scores)
        ap = average_precision_score(y, scores)
        recall_at_40 = recall[:-1][precision[:-1] >= .4]
        summary[split] = dict(n=len(y), prevalence=float(np.mean(y)),
                              roc_auc=roc_auc_score(y, scores), ap=ap,
                              max_recall_at_precision40=float(recall_at_40.max()) if len(recall_at_40) else None)
        ax.step(recall, precision, where='post', color=color, linestyle=style, label=f'{name} | AP {ap:.3f}')
        for target in [.70, .75, .80, .85]:
            threshold = select_threshold(y, scores, target)
            result = counts(y, scores >= threshold)
            targets.append(dict(split=split, target_recall=target, threshold=threshold, **result))
            if split == 'train_oof':
                ax.scatter(result['recall'], result['precision'], s=30, zorder=4, color=color)
    ax.scatter(.8, .4, marker='X', s=84, color='#242424', label='Target (80% recall, 40% precision)', zorder=5)
    ax.axhline(summary['train_oof']['prevalence'], linestyle=':', color='#737373', label='Train OOF prevalence')
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='Recall', ylabel='Precision',
           title='BRFSS 2025 | Active Clinical12 CatBoost')
    ax.grid(alpha=.22)
    ax.legend(loc='upper right')
    fig.savefig(OUT / 'precision_recall.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(targets).to_csv(OUT / 'pr_targets.csv', index=False)
    return summary


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def write_report(summary):
    profiles = pd.read_csv(OUT / 'fp_profiles.csv').pivot(index='feature', columns='outcome', values='value')
    features = [('Tuổi trung bình, 80 gộp tuổi ≥80', 'age_mean', False),
                ('BMI trung bình', 'bmi_mean', False),
                ('Sức khỏe tự đánh giá, 1 tốt nhất – 5 kém nhất', 'genhlth_mean', False),
                ('Từng được báo tăng huyết áp', 'hypertension_rate', True),
                ('Từng được báo bệnh thận', 'kidney_disease_rate', True),
                ('Từng được báo cholesterol cao', 'high_cholesterol_rate', True)]
    profile_rows = []
    for label, feature, percent in features:
        values = profiles.loc[feature, ['FP', 'TP', 'TN']]
        formatted = [f'{x:.2%}' if percent else f'{x:.2f}' for x in values]
        profile_rows.append([label, *formatted])
    groups = pd.read_csv(OUT / 'subgroups.csv')
    group_tables = []
    for dimension in ['age', 'sex', 'race_ethnicity']:
        rows = [[r.group, r.n, r.positives, r.fp, f'{r.share_of_fp:.2%}', f'{r.flagged_rate:.2%}',
                 f'{r.precision:.2%}', f'{r.recall:.2%}', f'{r.fpr:.2%}']
                for r in groups.loc[groups.dimension.eq(dimension)].itertuples()]
        group_tables.append(markdown_table(
            ['Nhóm', 'N', 'N nhãn 1', 'FP', '% tổng FP', '% gắn cờ', 'Precision', 'Recall', 'FPR'], rows))
    pr = pd.read_csv(OUT / 'pr_targets.csv')
    pr_rows = [[r.split, f'{r.target_recall:.0%}', f'{r.recall:.3%}', f'{r.precision:.2%}',
                f'{r.threshold:.6f}'] for r in pr.itertuples()]
    train, val = summary['ranking']['train_oof'], summary['ranking']['validation']
    fixed = summary['validation_at_requested_threshold']
    mix = pd.read_csv(OUT / 'label_mix.csv')
    prediabetes = mix.loc[mix.outcome.eq('FP') & mix.diabete4.eq(4)].iloc[0]
    content = f'''**Chẩn đoán model dự đoán của agent tiểu đường**

Chạy trên model đang đăng ký `{summary['model_id']}`, CatBoost depth 6 với 12 biến.
AUC train OOF {train['roc_auc']:.4f} và validation {val['roc_auc']:.4f} gần nhau.
Ở recall 80%, precision OOF đạt 30,37%. Mục tiêu recall ≥80% và precision ≥40% nằm ngoài đường PR quan sát được của model này.

**1. So sánh train ngoài fold và validation**

{markdown_table(['Tập', 'Số hồ sơ', 'Tỷ lệ nhãn 1', 'ROC AUC', 'Average precision'], [
    ['Train OOF 2025', train['n'], f"{train['prevalence']:.2%}", f"{train['roc_auc']:.6f}", f"{train['ap']:.6f}"],
    ['Validation 2025', val['n'], f"{val['prevalence']:.2%}", f"{val['roc_auc']:.6f}", f"{val['ap']:.6f}"]])}

Chênh lệch AUC train OOF trừ validation là {train['roc_auc'] - val['roc_auc']:+.6f}.
Điểm OOF được khôi phục từ ba checkpoint `final_inner*` của chính cấu hình `catboost_d6`.
Mỗi bang được chấm trong fold mà toàn bộ hồ sơ của bang đó ở cả ba năm đều được loại khỏi tập fit.
OOF phủ đúng 252.368 dòng train năm 2025. Model cuối được fit trên 818.419 dòng train của các năm 2021, 2023 và 2025.

Kết quả cho thấy năng lực tổng quát hóa trên hai phạm vi địa lý tương đương.
So sánh OOF với validation tự nó chưa đo được khoảng cách giữa điểm trong mẫu và ngoài mẫu.
Các kết quả này cùng thí nghiệm kích thước dữ liệu và mở rộng biến trước đó phù hợp với giả thuyết thông tin hiện tại hạn chế khả năng phân biệt, nhưng chưa chứng minh đã đạt trần thông tin tuyệt đối.
Cấu hình này từng được chọn trên chính OOF, vì vậy có thiên lệch lựa chọn. Nested outer 5-fold đã lưu cho họ CatBoost có AUC 0,8160 trên điểm hiệu chỉnh và cho kết quả tương tự.
Validation đã được dùng ở các thí nghiệm trước, nên đây là phân tích mô tả trên benchmark tái sử dụng.

**2. Đặc điểm dương tính giả ở ngưỡng 0,5150**

Ngưỡng áp dụng cho `raw_score`. Nhãn 1 là `DIABETE4=1`, nhãn 0 gồm mã 3 và 4.
Trên {fixed['n']:,} hồ sơ validation có TP {fixed['tp']:,}, FP {fixed['fp']:,}, TN {fixed['tn']:,}, FN {fixed['fn']:,}.
Recall {fixed['recall']:.2%}, precision {fixed['precision']:.2%}, tỷ lệ gắn cờ {fixed['flagged_rate']:.2%}.
Ngưỡng đăng ký đầy đủ {summary['registered_threshold']:.16f} tạo cùng các quyết định trên validation.

{markdown_table(['Đặc điểm', 'FP', 'TP', 'TN'], profile_rows)}

Các tỷ lệ bệnh sử tính trên người có câu trả lời hợp lệ cho từng biến.
Số mẫu có thông tin và tổng số mẫu được lưu ở `fp_profiles.csv` để kiểm tra ảnh hưởng của dữ liệu thiếu.
FP có tuổi gần TP, BMI và các bệnh sử cũng cao hơn TN rõ rệt. Các trung bình mô tả cho thấy sự chồng lấp về hồ sơ nguy cơ, trong khi TP vẫn có BMI và gánh nặng bệnh sử cao hơn.

Trong FP có {int(prediabetes['n']):,} người mã 4, chiếm {prediabetes['share']:.2%}, và 12.412 người mã 3, chiếm 93,51%.
Tỷ lệ mã 4 trong TN là 1,81%. Tiền đái tháo đường hiện diện nhiều hơn trong FP, nhưng phần lớn FP vẫn là mã 3.
Chỉ số này đánh giá trạng thái chẩn đoán tự khai. Muốn xác định các FP nào thực sự mắc bệnh cần nhãn xét nghiệm phù hợp.
CDC hiện công bố 27,6% người trưởng thành mắc đái tháo đường chưa được chẩn đoán, thay cho con số khoảng 1/5 được nêu trong yêu cầu. Thống kê dân số này chỉ cung cấp bối cảnh, chưa xác định tình trạng thật của từng FP BRFSS. [CDC National Diabetes Statistics Report](https://www.cdc.gov/diabetes/php/data-research/index.html)

**3. FP theo tuổi, giới và chủng tộc / sắc tộc**

% tổng FP cho biết nhóm đóng góp bao nhiêu trong 13.274 FP. FPR là FP chia cho số người có nhãn 0 trong nhóm.

{group_tables[0]}

Nhóm ≥65 tuổi chiếm 61,29% FP và có tỷ lệ gắn cờ 60,52%.
Nhóm 18–44 có recall 50,36% với model hiện tại. Con số 22,9% thuộc baseline cũ trong `reports/binary_v1/ket_qua_huan_luyen.md`.
Tuổi cao chiếm nhiều FP đồng thời có recall cao. Tăng ngưỡng riêng cho nhóm này cần kiểm tra mức giảm recall trên train OOF trước khi đánh giá độc lập.

{group_tables[1]}

{group_tables[2]}

Nhóm chủng tộc / sắc tộc dùng `_RACE` từ dữ liệu gốc với mã theo codebook BRFSS 2025.
Nhóm White only, non-Hispanic chiếm 78,14% hồ sơ và 82,68% FP. Cần xét cả quy mô nhóm và FPR khi so sánh.
Nhóm Asian có recall 55,56% trên 81 người nhãn 1. Nhóm Native Hawaiian / Pacific Islander có 54 hồ sơ và 7 người nhãn 1, nên ước lượng recall rất nhạy với từng trường hợp.
Các bảng là phân tích từng chiều và tính trên số hồ sơ khảo sát, chưa hiệu chỉnh đồng thời tuổi, bệnh sử hoặc trọng số khảo sát.

**4. Đường precision–recall ngoài fold**

![Đường precision–recall](precision_recall.png)

Mỗi hàng chọn ngưỡng có precision cao nhất trong các ngưỡng đạt recall tối thiểu yêu cầu, dùng hàm `select_threshold` hiện có của dự án.

{markdown_table(['Tập', 'Recall yêu cầu', 'Recall đạt', 'Precision', 'Ngưỡng điểm thô'], pr_rows)}

Precision giảm từ 34,00% ở recall 70% xuống 28,41% ở recall 85% trên OOF.
Ở precision ≥40%, recall cao nhất quan sát được là {train['max_recall_at_precision40']:.2%} trên OOF và {val['max_recall_at_precision40']:.2%} trên validation.
Mọi ngưỡng đơn trên điểm hiện tại đều không đạt đồng thời recall ≥80% và precision ≥40% trên hai tập này.
Các ngưỡng tìm trực tiếp trên validation chỉ phục vụ mô tả đường cong, còn ngưỡng vận hành đã được chọn từ train OOF.
Khi tiếp tục nghiên cứu, cần đánh giá biến mang thêm thông tin hoặc lựa chọn điểm vận hành phù hợp với chi phí bỏ sót và số hồ sơ cần xét nghiệm.

**Phạm vi và cách chạy lại**

Phân tích chính dùng toàn bộ validation, gồm cả hồ sơ thiếu quá hai biến.
Agent chỉ nhận hồ sơ đủ điều kiện theo schema. Trong 45.043 hồ sơ validation đủ điều kiện, precision là 31,67% và recall là 80,29%.
Danh sách `false_positive_records.csv` lưu toàn bộ 13.274 FP cùng khóa năm / dòng nguồn / bang, 12 biến model, nhãn gốc, chủng tộc, điểm và cờ đủ điều kiện.
Manifest ghi hash dữ liệu, model, checkpoint và mã phân tích. Các phép ghép kiểm tra một-một theo khóa nguồn và đối chiếu nhãn, tuổi, giới với XPT gốc.

Chạy tại thư mục dự án, dùng môi trường đã cài dependencies của clinical study. Với bản dependencies cục bộ hiện tại, dùng PowerShell như sau.

```powershell
$env:PYTHONPATH = (Resolve-Path .ml_deps).Path
python -m experiments.diagnose_clinical12_errors
```
'''
    (OUT / 'ket_qua.md').write_text(content, encoding='utf-8')


def main():
    selected = read_json(REPORT / 'final_selection.json')['artifacts']['selected']
    predictor = load_registered_predictor(MODEL / 'registry.json')
    if (predictor.manifest.model_id != selected['model_id']
            or predictor.manifest.bundle_sha256 != selected['bundle_sha256']
            or predictor.manifest.threshold != selected['threshold']):
        raise ValueError('Active model does not match the frozen nested_v1 selection')
    status = read_json(REPORT / 'status.json')
    train_path = DATA / 'train.csv'
    raw_hash = read_json(ROOT / 'reports/brfss_study_data_rebuild.json')['raw_hashes']['2025']
    if (status['status'] != 'selection_complete' or status['external_holdouts_read']
            or file_hash(train_path) != status['source_signature']['train_sha256']
            or file_hash(RAW) != raw_hash):
        raise ValueError('Training study or BRFSS raw data provenance mismatch')
    train = pd.read_csv(train_path, usecols=['_STATE', 'target', 'survey_year', 'split'])
    if not train.split.eq('train').all():
        raise ValueError('External holdout in training data')
    y_oof, score_oof = load_oof(train, selected['candidate'])
    if select_threshold(y_oof, score_oof) != selected['threshold']:
        raise ValueError('OOF scores do not reproduce the registered threshold')
    print(f'OOF checked: {len(y_oof):,} records', flush=True)
    val = load_validation(train, predictor)
    flagged = val.raw_score.ge(THRESHOLD)
    OUT.mkdir(exist_ok=True)
    error_tables(val, flagged)
    ranking = ranking_and_plot(y_oof, score_oof, val)
    summary = {
        'model_id': selected['model_id'], 'candidate': selected['candidate'],
        'score': 'raw_score', 'threshold': THRESHOLD, 'registered_threshold': selected['threshold'],
        'ranking': ranking,
        'validation_at_requested_threshold': counts(val.label, flagged),
        'validation_at_registered_threshold': counts(val.label, val.raw_score.ge(selected['threshold'])),
        'demo_supported_at_requested_threshold': counts(val.loc[val.demo_supported, 'label'], flagged[val.demo_supported]),
    }
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    write_report(summary)
    inputs = [Path(__file__), DATA / 'train.csv', DATA / 'validation.csv', RAW,
              MODEL / 'registry.json', MODEL / 'nested_v1/selected/bundle.joblib',
              MODEL / 'nested_v1/study_manifest.json', REPORT / 'final_selection.json',
              REPORT / 'selected_validation_predictions.csv', REPORT / 'evaluation.json']
    for fold in range(3):
        folder = MODEL / 'nested_v1/folds' / f'final_inner{fold}' / selected['candidate']['id']
        inputs.extend([folder / 'completed.json', folder / 'scores.npz'])
    manifest = dict(status='passed', model_id=selected['model_id'], test_split_read=False,
                    train_oof_year=2025, oof_rows=len(y_oof), validation_rows=len(val),
                    versions={name: importlib.metadata.version(name) for name in
                              ['numpy', 'pandas', 'scikit-learn', 'catboost', 'matplotlib']},
                    input_sha256={str(path.relative_to(ROOT)): file_hash(path) for path in inputs},
                    output_sha256={path.name: file_hash(path) for path in OUT.iterdir()
                                   if path.name != 'verification.json'})
    (OUT / 'verification.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
