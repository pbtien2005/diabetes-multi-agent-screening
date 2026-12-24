"""Verify and report permutation importance and retrained feature ablations."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from experiments.select_brfss_features import DATA, OUT, MODELS, SCHEMA, GROUPS
from experiments.train_binary import ROOT, sha256, write_json
from experiments.benchmark_80_40 import frontier, totals, summarize

MEANING={'_AGE80':'Tuổi','BMI':'Chỉ số khối cơ thể','SEXVAR':'Giới tính khảo sát',
         'GENHLTH':'Sức khỏe tự đánh giá','BPHIGH6':'Tiền sử tăng huyết áp','TOLDHI3':'Tiền sử cholesterol cao',
         'EXERANY2':'Vận động 30 ngày','SMOKE100':'Từng hút ít nhất 100 điếu',
         'CVDINFR4':'Tiền sử nhồi máu cơ tim','CVDCRHD4':'Tiền sử bệnh mạch vành','CVDSTRK3':'Tiền sử đột quỵ',
         'PHYSHLTH':'Ngày sức khỏe thể chất kém','MENTHLTH':'Ngày sức khỏe tinh thần kém',
         'DIFFWALK':'Khó đi lại','EDUCA':'Học vấn','_SMOKER3':'Tình trạng hút thuốc',
         'INCOME3':'Nhóm thu nhập','EMPLOY1':'Tình trạng việc làm','MARITAL':'Hôn nhân',
         'CHCKDNY2':'Tiền sử bệnh thận','CHECKUP1':'Thời gian từ lần khám định kỳ','MEDCOST1':'Khó tiếp cận khám do chi phí'}


def evaluate_test(selected):
    path=OUT/'selected_test.json'
    model_path=MODELS/selected['name']/'bundle.joblib'
    if path.exists():
        stored=json.loads(path.read_text())
        assert stored['bundle_sha256']==sha256(model_path)
        assert stored['test_sha256']==sha256(DATA/'test.csv')
        return stored
    test=pd.read_csv(DATA/'test.csv')
    train=pd.read_csv(DATA/'train.csv',usecols=['target'])
    b=joblib.load(model_path)
    s=b['model'].predict_proba(test[b['columns']])[:,1]
    from scipy.special import logit
    p=b['calibrator'].predict_proba(logit(np.clip(s,1e-8,1-1e-8)).reshape(-1,1))[:,1]
    y=test.target.to_numpy(); young=test._AGE80.le(44).to_numpy()
    m=summarize(np.array(totals(y,p,s>=b['threshold'],young,train.target.mean())))
    result=dict(name=selected['name'],features=b['columns'],threshold=b['threshold'],
                ap=average_precision_score(y,s),metrics=m,rows=len(test),positive=int(y.sum()),
                bundle_sha256=sha256(model_path),test_sha256=sha256(DATA/'test.csv'),
                role='Previously examined BRFSS 2025 test; excluded from current feature selection')
    pd.DataFrame({'label':y,'score':s,'probability':p,'flagged':s>=b['threshold']}).to_csv(OUT/'selected_test_predictions.csv',index=False)
    write_json(path,result)
    return result


def main():
    results=json.loads((OUT/'ablation_results.json').read_text())
    selected=json.loads((MODELS/'selected.json').read_text())
    baseline=results[0]
    ranking=pd.read_csv(OUT/'ranking.csv')
    importance=pd.read_csv(OUT/'permutation_summary.csv')
    repeated=pd.read_csv(OUT/'permutation_repeats.csv')
    validation=pd.read_csv(DATA/'validation.csv')
    counts=pd.read_csv(OUT/'data_counts.csv')
    manifest=json.loads((MODELS/'manifest.json').read_text())
    assert manifest['code_sha256']==sha256(ROOT/'experiments/select_brfss_features.py')
    assert manifest['schema_sha256']==sha256(SCHEMA)
    assert len(ranking)==22 and len(results)==7
    assert repeated.groupby(['feature','scope','state']).size().eq(5).all()
    young_rank=importance.loc[importance.scope.eq('age18_44')].set_index('feature')
    state_importance=importance.loc[importance.scope.eq('state')]
    stable=state_importance.assign(positive=state_importance['mean']>0).groupby('feature').positive.sum()
    rank_rows=['| Biến | Ý nghĩa | AP giảm toàn tập (điểm %) | Độ lệch chuẩn | AP giảm nhóm trẻ (điểm %) | Bang có AP giảm dương |',
               '|---|---|---:|---:|---:|---:|']
    for r in ranking.itertuples():
        rank_rows.append(f'| {r.feature} | {MEANING[r.feature]} | {100*r.mean:.3f} | {100*r.std:.3f} | '
                         f'{100*young_rank.loc[r.feature,"mean"]:.3f} | {stable[r.feature]}/7 |')
    comparison=[]
    val_baseline=pd.read_csv(MODELS/'full22/validation_predictions.csv',float_precision='round_trip')
    for r in results:
        saved=pd.read_csv(MODELS/r['name']/'validation_predictions.csv',float_precision='round_trip')
        np.testing.assert_array_equal(saved.label,validation.target)
        bundle=joblib.load(MODELS/r['name']/'bundle.joblib')
        np.testing.assert_allclose(bundle['model'].predict_proba(validation[bundle['columns']].iloc[:128])[:,1],saved.score.iloc[:128],atol=1e-12)
        front=frontier(saved.label,saved.score)
        comparison.append(dict(name=r['name'],n_features=len(r['columns']),ap=r['ap'],precision=r['precision'],
             recall=r['recall'],young_recall=r['young_recall'],young_precision=r['young_precision'],
             diagnostic_precision_at80=front['precision_at_80'],brier=r['brier']))
    pd.DataFrame(comparison).to_csv(OUT/'ablation_comparison.csv',index=False)
    table=['| Cấu hình | Biến | AP | Precision tại ngưỡng train | Recall | Recall trẻ | Precision trẻ | Precision@recall≥80% trên validation |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in comparison:
        table.append(f"| {r['name']} | {r['n_features']} | {r['ap']:.4f} | {r['precision']:.2%} | {r['recall']:.2%} | {r['young_recall']:.2%} | {r['young_precision']:.2%} | {r['diagnostic_precision_at80']:.2%} |")
    test=evaluate_test(selected)
    fig,axes=plt.subplots(1,2,figsize=(12,8),sharey=True)
    ordered=ranking.iloc[::-1]
    for ax,scope,title in [(axes[0],'all','All validation respondents'),(axes[1],'age18_44','Ages 18-44')]:
        stats=importance.loc[importance.scope.eq(scope)].set_index('feature').loc[ordered.feature]
        ax.barh(ordered.feature,stats['mean']*100,xerr=stats['std']*100,color='#35648A',capsize=2)
        ax.axvline(0,color='gray',linewidth=.7)
        ax.set_title(title); ax.set_xlabel('Average Precision decrease (percentage points)')
    fig.tight_layout(); fig.savefig(OUT/'permutation_importance.png',dpi=150); plt.close(fig)
    write_json(OUT/'verification.json',{'train_rows':int(counts.loc[counts['split'].eq('train'),'count'].sum()),
               'validation_rows':len(validation),'features_ranked':22,'permutation_repeats_per_scope':5,
               'models_reloaded':len(results),'selection':selected['name'],
               'test_model_sha256':test['bundle_sha256'],'model_selection_used_test':False})
    report=f'''# Feature quan trọng trên BRFSS gộp ba năm

Đã tạo train gồm {int(counts.loc[counts['split'].eq('train'),'count'].sum()):,} hồ sơ thuộc năm 2021, 2023, 2025 và chỉ các bang train đã chốt. Validation gồm {len(validation):,} hồ sơ 2025 thuộc bảy bang riêng. Mục tiêu giữ nhãn chẩn đoán đái tháo đường tự khai, mã 1 so với mã 3/4 của DIABETE4. Chỉ số là chỉ số dự đoán trên hồ sơ, không áp trọng số suy rộng dân số.

## Cách đo

HGB dùng 200 vòng, 63 nút lá, learning rate 0,05, cân bằng lớp và trọng số bổ sung 1,5 cho ca dương tính 18–44 tuổi. Cột có mã thiếu được xử lý đúng từng codebook. Chỉ số năm, bang và mã nguồn là metadata.

Mô hình đầy đủ 22 biến được fit trên train gộp. Với mỗi biến, xáo trộn giá trị giữa các hồ sơ cùng bang validation, lặp năm lần. Vì xáo trộn trong bang, thứ hạng đo mức phụ thuộc còn lại sau khi giữ phân bố feature theo bang. Tính mức giảm AP toàn tập, AP trong nhóm tuổi gốc 18–44 và từng bang. Giá trị giảm AP dương lớn nghĩa là mô hình phụ thuộc nhiều vào biến đó. Độ lệch chuẩn thể hiện dao động giữa các lần xáo trộn, khác với khoảng tin cậy tổng quát.

Nhóm hút thuốc được xáo trộn chung SMOKE100 và _SMOKER3 bằng cùng thứ tự tráo để giữ quan hệ nội bộ. Cũng thử các nhóm tiền sử tim mạch và thông tin xã hội. Không cộng các mức quan trọng thành phần trăm đóng góp. Các biến tương quan có thể thay thế thông tin cho nhau. Mức quan trọng phụ thuộc mô hình, tập đánh giá và metric. [Phương pháp scikit-learn](https://scikit-learn.org/stable/modules/permutation_importance.html)

## Thứ hạng

{chr(10).join(rank_rows)}

Toàn bộ số liệu từng lần và từng bang có tại permutation_repeats.csv, permutation_summary.csv. Một biến có ảnh hưởng lớn ở nhóm trẻ hoặc ở một số bang cần được xem xét trước khi loại, kể cả khi mức giảm toàn tập nhỏ. Tiền sử bệnh, số ngày sức khỏe kém và khám định kỳ có thể phản ánh thông tin sau chẩn đoán; thứ hạng này mô tả tín hiệu cho nhãn khảo sát đang dùng.

## Xác nhận bằng huấn luyện lại

Đã huấn luyện lại ba bộ bỏ nhóm và ba bộ top-k. Mỗi cấu hình học bộ hiệu chỉnh và ngưỡng từ dự đoán ngoài mẫu của ba fold train theo bang, cùng bang luôn thuộc cùng fold qua mọi năm. Ngưỡng tối đa precision với recall ngoài mẫu ≥80%, sau đó áp dụng nguyên ngưỡng cho validation.

{chr(10).join(table)}

Cột cuối là mức precision cao nhất nếu quét lại ngưỡng trên validation với recall ≥80%, phục vụ đối chiếu. Các cột precision/recall trước đó là kết quả tại ngưỡng đã học từ train. Ngưỡng vận hành được lưu trong bundle của từng cấu hình.

Quy tắc chọn đặt trước trong manifest là giữ bộ nhỏ nhất có AP giảm ≤0,005, precision giảm ≤0,005, recall trẻ giảm ≤0,02, recall chung ≥80%, và mức giảm AP ở bang yếu nhất ≤0,01 so với đầy đủ. Nếu mọi bộ rút gọn đều thất bại, giữ 22 biến. Kết quả chọn là **{selected['name']}** với **{len(selected['columns'])} biến**.

Danh sách được chọn là {', '.join(selected['columns'])}.

Quy tắc trên lựa chọn bộ biến đủ gần đối chứng theo dung sai thực nghiệm, chưa phải chứng minh thống kê về tính tương đương. Thứ hạng và top-k cùng dựa trên validation đã dùng nhiều vòng. Bảng ablation_by_state.csv cho phép xem độ ổn định của AP qua bảy địa bàn.

## Đánh giá sau chọn

Chỉ mô hình đã chọn được chấm test 2025 sau khi ghi selected.json. Tập này đã được xem ở vòng phát triển trước đây, nên kết quả là mốc so sánh đã biết. Test có {test['rows']:,} hồ sơ, precision {test['metrics']['precision']:.2%}, recall {test['metrics']['recall']:.2%}, recall trẻ {test['metrics']['young_recall']:.2%}, precision trẻ {test['metrics']['young_precision']:.2%}. Các metric và mã băm mô hình/tập test nằm ở selected_test.json.

## Tái lập và bàn giao

```powershell
python -m experiments.select_brfss_features
python -m experiments.report_brfss_selection
```

Train/validation/test gộp nằm tại data/processed/brfss_multiyear. Mỗi dòng có survey_year, _STATE và source_row làm khóa metadata. Mỗi mô hình lưu bundle gồm bộ phân loại, bộ hiệu chỉnh, ngưỡng và danh sách cột. Các checkpoint ngoài mẫu cho phép tiếp tục khi code và dữ liệu khớp manifest. Các kiểm tra xác minh lại số hồ sơ, nhãn và 11 biến đánh giá với split 2025 gốc, kiểm tra địa bàn tách biệt, tính duy nhất khóa nguồn, tải lại bảy mô hình, và số lần hoán vị. Biểu đồ ở permutation_importance.png.

Phân tích này chọn biến trên mô hình huấn luyện ba năm. Tác dụng riêng của việc tăng số dòng cần thí nghiệm một năm và ba năm với cùng tập cột, mô hình và người đánh giá theo kế hoạch gộp.
'''
    (OUT/'ket_qua.md').write_text(report,encoding='utf-8')
    print('TOP FEATURES',ranking.feature.iloc[:10].tolist())
    print('SELECTED',selected['name'],selected['columns'])
    print('TEST',test['metrics'])


if __name__=='__main__':
    main()
