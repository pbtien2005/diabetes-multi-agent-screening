"""Standalone HTML with escaped text, explicit score meanings and print styles."""
from html import escape

from src.contracts import PredictionResult
from src.data.profile import FEATURE_SCHEMA, SCREENING19
from src.factors import BY_ID, EFFECTS, GROUPS, MODEL_ANSWERS
from src.retrieval.ingestion import validate_source_url
from src.screening import MOH_SOURCE


NO_FACTORS=('Chưa thấy yếu tố đáng lưu ý trong các câu bạn đã trả lời. Điều này không loại trừ bệnh.')
SUMMARY_NOTE='Đoạn này do AI viết và đã được đối chiếu với các nguồn bên dưới. Đây không phải lời khuyên của bác sĩ.'
COMPARISON_NOTE=('Đây là so sánh bên trong mô hình. Nó không dự báo điều gì sẽ xảy ra nếu bạn thay đổi một yếu tố.')
OTHER_ANSWERS_NOTE=('Mô hình cũng dùng các câu trả lời khác: '
    +'; '.join(label[0].lower()+label[1:] for label in
               (FEATURE_SCHEMA[name]['label'] for name in SCREENING19 if name not in MODEL_ANSWERS))
    +'. Đây chỉ là mối liên quan thấy trong khảo sát, không phải lời khuyên. '
     'Đừng thay đổi thói quen, như uống rượu bia hoặc đi khám định kỳ, dựa trên các mục này.')


def source_address(source):
    """The link of one source, checked against the curated list. The ministry's decision is outside the corpus."""
    url = source['url']
    if url != MOH_SOURCE['url']:
        validate_source_url(url)
    page = source.get('pdf_page')
    return f'{url}#page={page}' if type(page) is int and page > 0 else url


def distinct_sources(sources):
    """Two passages of one page are one link for the reader."""
    pages={(item['url'],item.get('pdf_page')):item for item in reversed(sources)}
    return [item for item in sources if pages[(item['url'],item.get('pdf_page'))] is item]


def factor_groups(report):
    """(heading, factors) of every group that has factors, in display order."""
    factors=report.get('factors') or []
    rows=[(title,[item for item in factors if item['group']==group]) for group,title in GROUPS.items()]
    return [(title,items) for title,items in rows if items]


def comparison_lines(report):
    """One sentence per compared factor; empty for reports made before this comparison existed."""
    explanation=report.get('model_explanation') or {}
    if explanation.get('method')!='factor_reference_comparison':return []
    changed={'bmi':'có BMI 22','age':'35 tuổi'}
    return ['Người có câu trả lời giống bạn nhưng '
            +changed.get(item['factor'],f'không có yếu tố “{BY_ID[item["factor"]].title}”')
            +f' có điểm {item["score_without"]:.2f}.' for item in explanation['items']]


def cited_parts(answer):
    """Sentences with their source numbers, and the sources in the order they are first cited.

    Passages of one page share a number.
    """
    by_id,pages,sources={item['chunk_id']:item for item in answer.get('citations',[])},[],[]
    parts=[]
    for claim in answer.get('claims',[]):
        numbers=set()
        for key in claim['citation_ids']:
            if key not in by_id:continue
            page=(by_id[key]['url'],by_id[key].get('pdf_page'))
            if page not in pages:
                pages.append(page);sources.append(by_id[key])
            numbers.add(pages.index(page)+1)
        parts.append((claim['statement'],sorted(numbers)))
    return parts,sources


def report_html(report):
    def e(value):return escape(str(value),quote=True)
    parts=['<!doctype html><html lang="vi"><meta charset="utf-8">',
           '<title>Báo cáo sàng lọc BRFSS</title><style>',
           'body{font:16px/1.6 system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 24px;color:#17333b}',
           'h1,h2{line-height:1.25}article{padding:16px;border:1px solid #cbd8d9;margin:14px 0;border-radius:8px}',
           'p{white-space:pre-wrap}a{color:#15616d;overflow-wrap:anywhere}',
           '@media print{body{margin:0;font-size:11pt}article{break-inside:avoid}a{color:inherit}}',
           '</style><body><h1>Báo cáo sàng lọc BRFSS</h1>',
           '<p>Mã báo cáo: '+e(report.get('assessment_id',''))+' · Trạng thái: '+e(report['status'])+'</p>',
           '<p>Mô hình học nhãn chẩn đoán tự khai. Lớp âm tính có cả tiền đái tháo đường. Điểm mô hình không xác nhận chẩn đoán cá nhân.</p>']
    recommendation=report.get('recommendation')
    if recommendation:
        parts.append('<h2>Kết luận</h2><article><p><strong>'+e(recommendation['headline'])+'</strong></p>')
        for title,texts in [('Lý do',[reason['text'] for reason in recommendation['reasons']]),
                            ('Lưu ý',recommendation['notes'])]:
            if texts:
                parts.append('<p>'+title+'</p><ul>'+''.join('<li>'+e(text)+'</li>' for text in texts)+'</ul>')
        if any(reason['source']=='moh' for reason in recommendation['reasons']):
            parts.append('<p>Nguồn: <a href="'+e(MOH_SOURCE['url'])+'" rel="noopener noreferrer">'+e(MOH_SOURCE['title'])+'</a></p>')
        parts.append('</article>')
    def link(source):
        try:url=source_address(source)
        except ValueError:return '<p>URL nguồn không đạt kiểm tra.</p>'
        return '<p>Nguồn: <a href="'+e(url)+'" rel="noopener noreferrer">'+e(source['title'])+'</a></p>'
    if report.get('prediction') and 'factors' in report:
        parts.append('<h2>Yếu tố đáng lưu ý của bạn</h2>')
        if not report['factors']:parts.append('<p>'+e(NO_FACTORS)+'</p>')
        for title,factors in factor_groups(report):
            parts.append('<h3>'+e(title)+'</h3>')
            for item in factors:
                parts.append('<article><p><strong>'+e(item['title'])+'</strong></p><p>'+e(item['text'])+'</p>')
                if item.get('caution'):parts.append('<p>'+e(item['caution'])+'</p>')
                parts.append('<p><small>'+e(EFFECTS[item['model_effect']])+'</small></p>')
                parts+=[link(source) for source in distinct_sources(item['sources'])]
                parts.append('</article>')
    summary=report.get('summary') or {}
    if summary.get('claims'):
        sentences,sources=cited_parts(summary)
        parts.append('<h2>Tóm tắt</h2><article>')
        for text,numbers in sentences:
            parts.append('<p>'+e(text)+e(''.join(f' [{n}]' for n in numbers))+'</p>')
        parts.append('<p><small>'+e(SUMMARY_NOTE)+'</small></p>')
        for number,source in enumerate(sources,1):
            parts.append(link({**source,'title':f'[{number}] {source["title"]}'}))
        parts.append('</article>')
    if report.get('prediction'):
        p=PredictionResult.model_validate(report['prediction'])
        parts+=['<h2>Kết quả mô hình</h2><article>',
                '<p>Điểm thô (0–1): '+e(f'{p.model_score:.6f}')+' · Ngưỡng thô: '+e(f'{p.threshold:.6f}')+'</p>',
                '<p>Kết quả gắn cờ: '+('Có' if p.flagged else 'Không')+'</p>',
                '<p>Điểm hiệu chỉnh theo nhãn khảo sát: '+e(f'{p.calibrated_score:.2%}' if p.calibrated_score is not None else 'Chưa có')+'</p>',
                '<p>Mô hình: '+e(p.model_id)+' · phiên bản '+e(p.model_version)+'</p></article>']
    lines=comparison_lines(report)
    if lines:
        parts.append('<h2>So sánh trong mô hình</h2><ul>'+''.join('<li>'+e(line)+'</li>' for line in lines)+'</ul>')
        parts.append('<p>'+e(COMPARISON_NOTE)+'</p>')
        parts.append('<p>'+e(OTHER_ANSWERS_NOTE)+'</p>')
    parts.append('<h2>Nhận định và bằng chứng</h2>')
    for claim in report.get('claims',[]):
        if claim['kind']=='reviewed_factor_text':continue
        parts.append('<article><p>'+e(claim['statement'])+'</p><small>'+e(', '.join(claim['citation_ids']))+'</small></article>')
    for source in report.get('evidence',[]):
        parts.append('<article><strong>'+e(source['title'])+'</strong><p>'+e(source.get('heading',''))+'</p><p>'+e(source['text'])+'</p>')
        try:
            validate_source_url(source['url'])
            url=source['url']
            parts.append('<a href="'+e(url)+'" rel="noopener noreferrer">'+e(url)+'</a>')
        except ValueError:
            parts.append('<p>URL nguồn không đạt kiểm tra.</p>')
        parts.append('</article>')
    parts.append('<h2>Dấu vết xử lý</h2>')
    for item in report.get('trace',[]):
        parts.append('<p>'+e(item['agent'])+': '+e(item['status'])+'</p>')
    for notice in report.get('notices',[]):parts.append('<p>'+e(notice)+'</p>')
    return ''.join(parts)+ '</body></html>'
