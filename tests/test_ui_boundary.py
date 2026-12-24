import httpx
import pytest
import streamlit as st

from src.factors import BY_ID, factor_note
from src.screening import MOH_SOURCE, NOT_A_DIAGNOSIS, SYMPTOMS, ScreeningAnswers
from src.ui.client import LocalAPIClient, APIResponseError, SessionExpired, validate_api_url
from src.ui.export import report_html


PROFILE={'_AGE80':52,'BMI':29.4,'SEXVAR':1,'GENHLTH':3,'BPHIGH6':1,'TOLDHI3':1,
         'CHCKDNY2':2,'CHECKUP1':1,'EXERANY2':2,'CVDINFR4':2,'DIFFWALK':2,'MENTHLTH':0,
         'ALC_DAYS':4,'BLIND':2,'EMPLOY1':1,'CHCCOPD3':2,'HAVARTH':2,'_SMOKER3':3,'CVDCRHD4':2}


def report():
    return {'assessment_id':'example','status':'partial','prediction':{'model_id':'test','model_version':'1',
        'model_score':.6,'threshold':.5,'flagged':True,'calibrated_score':.2,
        'score_type':'calibrated_survey_label_score','target':'self_reported_diabetes_diagnosis'},
        'claims':[{'statement':'<script>alert(1)</script>','citation_ids':['source:0'],'kind':'verbatim_source_excerpt'}],
        'evidence':[{'chunk_id':'source:0','title':'Source','heading':'Testing',
        'text':'<img src=x onerror=alert(1)>','url':'https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis'}],
        'trace':[],'graph_paths':[],'notices':[]}


def recommendation(**changes):
    return {'level':'test_soon','headline':'Bạn nên đi xét nghiệm sớm','criteria_met':True,
            'reasons':[{'code':'age_45','text':'Bạn từ 45 tuổi trở lên.','source':'moh'}],
            'notes':['Đây là gợi ý.'],**changes}


def test_export_html_escapes_untrusted_content_and_keeps_numeric_result():
    html=report_html(report())
    assert '<script>' not in html and '<img src=x' not in html
    assert '&lt;script&gt;' in html
    assert '0.600000' in html and '20.00%' in html
    assert '@media print' in html
    assert 'href="https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis"' in html


def test_export_does_not_turn_a_bad_source_url_into_a_link():
    data=report();data['evidence'][0]['url']='javascript:alert(1)'
    assert 'href="javascript:' not in report_html(data)


@pytest.mark.parametrize('url',['https://example.com','http://localhost:9000',
    'http://user:pass@localhost:8000','http://localhost:8000/proxy','file:///secret'])
def test_ui_only_talks_to_its_local_api(url):
    with pytest.raises(ValueError):validate_api_url(url)


def test_explicit_development_port_only_applies_to_loopback():
    assert validate_api_url('http://127.0.0.1:18000', local_port=18000) == 'http://127.0.0.1:18000'
    with pytest.raises(ValueError):
        validate_api_url('http://api:18000', local_port=18000)


def test_ui_client_checks_prediction_contract_and_does_not_retry():
    calls=[]
    def handle(request):
        calls.append(request)
        data=report();data['prediction']['flagged']=False
        return httpx.Response(200,json=data)
    client=LocalAPIClient('http://127.0.0.1:8000',transport=httpx.MockTransport(handle))
    with pytest.raises(APIResponseError):client.assess(PROFILE)
    assert len(calls)==1
    client.close()


def test_upstream_error_never_discloses_server_body_or_profile():
    client=LocalAPIClient('http://127.0.0.1:8000',transport=httpx.MockTransport(
        lambda request:httpx.Response(503,text='PRIVATE_PROVIDER_DETAIL')))
    with pytest.raises(APIResponseError) as caught:client.assess(PROFILE)
    assert 'PRIVATE_PROVIDER_DETAIL' not in str(caught.value)
    assert '_AGE80' not in str(caught.value)
    client.close()


def test_export_puts_the_escaped_conclusion_before_the_score():
    data=report();data['recommendation']=recommendation(headline='<b>Kết luận</b>',
        reasons=[{'code':'age_45','text':'<script>reason</script>','source':'moh'}],notes=['<img src=y>'])
    html=report_html(data)
    assert '<b>' not in html and '<script>' not in html and '<img' not in html
    assert '&lt;b&gt;' in html and '&lt;script&gt;reason' in html and '&lt;img src=y&gt;' in html
    assert html.index('&lt;b&gt;')<html.index('0.600000')
    assert 'href="'+MOH_SOURCE['url']+'"' in html


def test_export_of_an_old_report_has_no_conclusion():
    html=report_html(report())
    assert '<h2>Kết luận</h2>' not in html and MOH_SOURCE['url'] not in html
    assert '0.600000' in html


@pytest.fixture
def demo(monkeypatch):
    """Open the app on a fake API that records calls and returns ``result``, or each item of a list in turn."""
    from streamlit.testing.v1 import AppTest
    calls=[]
    questions=[]
    summaries=[]
    def start(result,summary=None,replies=None):
        class API:
            def health(self):return {'status':'degraded','components':{'model':'ready','knowledge':'ready','neo4j':'ready','gemini':'unavailable'}}
            def model(self):return {'manifest':{'model_id':'test','status':'provisional','features':list(PROFILE)}}
            def assess(self,profile,question=None,answers=None):
                calls.append((profile,answers))
                reply=result.pop(0) if isinstance(result,list) else result
                if isinstance(reply,Exception):raise reply
                return reply
            def question(self,question,assessment_id=None,conversation_id=None):
                questions.append(assessment_id)
                if replies is None:return {'status':'refused','answer':'x'}
                return replies(question,assessment_id,conversation_id)
            def summary(self,assessment_id):
                summaries.append(assessment_id)
                if isinstance(summary,Exception):raise summary
                return summary
            def knowledge_graph(self, query='', predicate=None):
                raise APIResponseError('API phiên bản cũ chưa có graph v2.')
        monkeypatch.setattr('src.ui.client.LocalAPIClient',lambda *args,**kwargs:API())
        st.cache_resource.clear();st.cache_data.clear()
        app=AppTest.from_file('app/ui.py',default_timeout=20).run()
        assert not app.exception
        return app
    start.calls,start.questions,start.summaries=calls,questions,summaries
    yield start
    st.cache_resource.clear();st.cache_data.clear()


def press(app,label):
    next(b for b in app.button if b.label==label).click().run()
    assert not app.exception
    return app


def position(app,match):
    """Place of the first element in page order for which ``match`` is true."""
    return next(i for i,node in enumerate(app.main) if match(node))


SAMPLE_ANSWERS=ScreeningAnswers(diagnosed=False,relative_diabetes=False,gestational_diabetes=False,glucose_test='never')


def test_streamlit_form_submits_only_the_nineteen_fields(demo):
    app=press(press(demo(report()),'Điền hồ sơ mẫu'),'Đánh giá')
    (profile,answers),=demo.calls
    assert set(profile)==set(PROFILE)
    assert all(name not in profile for name in ['INCOME3','EDUCA','MARITAL'])
    assert answers==SAMPLE_ANSWERS
    assert [metric.value for metric in app.metric][:3]==['0.6000','0.5000','Có']
    assert not any('### ' in box.value for box in [*app.warning,*app.info,*app.success])


def test_height_and_weight_replace_bmi_and_stay_in_the_form(demo):
    app=press(demo(report()),'Điền hồ sơ mẫu')
    app.number_input(key='extra_height').set_value(170.)
    app.number_input(key='extra_weight').set_value(70.)
    press(app,'Đánh giá')
    profile,_=demo.calls[0]
    assert profile['BMI']==24.22 and set(profile)==set(PROFILE)
    assert any('24.22' in caption.value for caption in app.caption)
    press(app,'Điền hồ sơ mẫu')
    assert app.number_input(key='extra_height').value is None and app.number_input(key='extra_weight').value is None


def test_form_names_the_missing_half_of_height_and_weight(demo):
    app=demo(report())
    app.number_input(key='extra_height').set_value(170.)
    press(app,'Đánh giá')
    assert any('thiếu cân nặng' in warning.value for warning in app.warning)
    assert demo.calls[0][0]['BMI'] is None


def test_extra_answers_are_passed_beside_the_profile_and_cleared_by_the_sample(demo):
    app=press(demo(report()),'Điền hồ sơ mẫu')
    app.selectbox(key='extra_relative_diabetes').set_value(True)
    app.selectbox(key='extra_diagnosed').set_value(False)
    app.selectbox(key='extra_glucose_test').set_value('normal_over_3y')
    press(app,'Đánh giá')
    profile,answers=demo.calls[0]
    assert set(profile)==set(PROFILE)
    assert answers==ScreeningAnswers(diagnosed=False,relative_diabetes=True,gestational_diabetes=False,
                                     glucose_test='normal_over_3y')
    press(press(app,'Điền hồ sơ mẫu'),'Đánh giá')
    assert demo.calls[1][1]==SAMPLE_ANSWERS


def test_a_sample_without_extra_answers_clears_the_earlier_ones(demo):
    app=press(demo(report()),'Điền hồ sơ mẫu')
    app.selectbox[0].set_value(next(i for i,title in enumerate(app.selectbox[0].options) if 'cần bổ sung' in title)).run()
    press(press(app,'Điền hồ sơ mẫu'),'Đánh giá')
    assert demo.calls[0][1]==ScreeningAnswers() and demo.calls[0][0]['SEXVAR'] is None


def test_conclusion_is_shown_before_the_score_as_plain_text(demo):
    data=report();data['recommendation']=recommendation(notes=['<b>đậm</b> [x](http://example.com)'])
    app=press(demo(data),'Đánh giá')
    assert position(app,lambda n:n.type=='warning' and 'Bạn nên đi xét nghiệm sớm' in n.value)<position(
        app,lambda n:n.type=='metric')
    assert any(e.label.startswith('Chi tiết kỹ thuật') and len(e.metric)==3 for e in app.expander)
    shown=next(m.value for m in app.markdown if 'đậm' in m.value)
    assert '\\<b\\>' in shown and '\\[x\\]' in shown


def test_needs_input_shows_a_known_conclusion_then_what_is_missing(demo):
    data={'assessment_id':'example','status':'needs_input','prediction':None,'recommendation':recommendation(level='test_routine')}
    app=press(demo(data),'Đánh giá')
    assert position(app,lambda n:n.type=='info' and 'Bạn nên đi xét nghiệm sớm' in n.value)<position(
        app,lambda n:n.type=='info' and 'Cần tuổi, BMI' in n.value)


def test_a_failed_submission_removes_the_previous_report(demo):
    data=report();data['recommendation']=recommendation(level='test_routine')
    results=[data,APIResponseError('API lỗi.')]
    app=press(demo(results),'Đánh giá')
    assert 'report' in app.session_state
    app=press(app,'Đánh giá')
    assert 'report' not in app.session_state and any('API lỗi.' in error.value for error in app.error)


@pytest.mark.parametrize('status, sent',[('not_applicable',None),('needs_input',None),('partial','example')])
def test_not_applicable_has_no_score_and_only_scored_reports_reach_the_questions(demo,status,sent):
    data=report();data.update(status=status,recommendation=recommendation(level='already_diagnosed'))
    app=press(demo(data),'Đánh giá')
    assert any('Bạn nên đi xét nghiệm sớm' in info.value for info in app.info)
    assert (not app.get('download_button'))==(sent is None)
    if status=='not_applicable':
        assert not any(e.label.startswith('Chi tiết kỹ thuật') for e in app.expander)
        assert any('Không áp dụng' in caption.value for caption in app.caption)
    app.chat_input[0].set_value('Đái tháo đường là gì?').run()
    assert not app.exception
    assert demo.questions==[sent]


@pytest.mark.parametrize('drop, accepted', [(0, True), (7, True), (1, False)])
def test_model_inputs_must_match_a_known_form(drop, accepted):
    features=list(PROFILE)[:len(PROFILE)-drop]
    transport=httpx.MockTransport(lambda request:httpx.Response(200,json={'manifest':{'features':features}}))
    client=LocalAPIClient('http://127.0.0.1:8000',transport=transport)
    if accepted:
        assert client.model()['manifest']['features']==features
    else:
        with pytest.raises(APIResponseError):client.model()
    client.close()


KCB={'title':'CÁC YẾU TỐ NGUY CƠ','url':'https://daithaoduong.kcb.vn/cac-yeu-to-nguy-co','chunk_id':'kcb:1','pdf_page':None,'quotes':['q']}
SUMMARY={'status':'complete','claims':[{'statement':'Thừa cân và ít vận động <b>cùng</b> làm tăng nguy cơ.',
                                        'citation_ids':['kcb:1','kcb:2'],'supports':[],'kind':'llm_grounded_claim'}],
         'citations':[{**KCB,'chunk_id':'kcb:1'},{**KCB,'chunk_id':'kcb:2'}]}


def with_factors(*ids,**changes):
    """A scored report listing these factors, all naming the same source."""
    data=report()
    notes=[factor_note(key,PROFILE,'raises').model_dump(mode='json') for key in ids]
    data['factors']=[{**note,'sources':[KCB],**changes} for note in notes]
    data['model_explanation']={'method':'factor_reference_comparison',
        'items':[{'factor':key,'score_without':.41,'effect':'raises'} for key in ids]}
    data['claims']=[{'statement':'CÂU ĐÃ DUYỆT','citation_ids':['source:0'],'kind':'reviewed_factor_text'}]
    return data


def texts(app):
    return '\n'.join(str(node.value) for kind in ('markdown','caption','info','text','subheader') for node in app.get(kind))


def test_factors_are_grouped_after_the_conclusion_and_before_the_score(demo):
    data=with_factors('hypertension','bmi','age');data['recommendation']=recommendation()
    app=press(demo(data),'Đánh giá')
    # A factor's name is the label of its expander.
    places=[position(app,lambda n,text=text:text in str(getattr(n,'value','') if n.type in {'markdown','warning'}
                                                         else getattr(n,'label',''))) for text in
            ('Bạn nên đi xét nghiệm sớm','Bạn có thể thay đổi','BMI từ 23 trở lên','kiểm soát cùng bác sĩ',
             'Tăng huyết áp','Không thay đổi được')]
    assert places==sorted(places) and places[-1]<position(app,lambda n:n.type=='metric')
    assert 'Bệnh có liên quan' not in texts(app)
    assert sum(b.label=='Hỏi thêm' for b in app.button)==3
    assert 'CÂU ĐÃ DUYỆT' not in texts(app) and 'đoạn trích nguyên văn' not in texts(app)


def factor_rows(app):
    return [e for e in app.expander if e.label.startswith('**')]


def test_a_factor_row_shows_the_short_advice_and_only_the_first_is_open(demo):
    app=press(demo(with_factors('bmi','inactivity','age')),'Đánh giá')
    rows=factor_rows(app)
    assert [row.label for row in rows]==[f'**{BY_ID[key].title}** · {BY_ID[key].short}' for key in ('bmi','inactivity','age')]
    assert [row.proto.expanded for row in rows]==[True,False,False]


def test_advice_with_a_caution_is_open_and_has_no_short_form(demo):
    """The caution must be seen together with the advice it limits."""
    data=with_factors('bmi','inactivity');data['factors'][1]['caution']='Hãy hỏi bác sĩ trước.'
    row=factor_rows(press(demo(data),'Đánh giá'))[1]
    assert row.label==f'**{BY_ID["inactivity"].title}**' and row.proto.expanded
    assert any('Hãy hỏi bác sĩ trước' in item.value for item in row.markdown)


def test_the_summary_repeats_the_cautions_because_it_comes_first(demo):
    data=with_factors('bmi','inactivity');data['factors'][1]['caution']='Hãy hỏi bác sĩ trước.'
    app=press(demo(data,SUMMARY),'Đánh giá')
    assert texts(app).count('Hãy hỏi bác sĩ trước')==1
    press(app,'Viết tóm tắt cho tôi')
    assert texts(app).count('Hãy hỏi bác sĩ trước')==2
    assert position(app,lambda n:n.type=='markdown' and 'Hãy hỏi bác sĩ trước' in n.value)<position(
        app,lambda n:n.type=='markdown' and 'Bạn có thể thay đổi' in n.value)


def test_the_effect_on_the_score_is_said_once_and_exceptions_say_so(demo):
    data=with_factors('bmi','age','hypertension')
    app=press(demo(data),'Đánh giá')
    assert texts(app).count('làm tăng điểm của bạn')==1 and 'cả 3 yếu tố' in texts(app)
    data['factors'][2]['model_effect']='not_used'
    app=press(demo(data),'Đánh giá')
    assert '2 trong 3 yếu tố' in texts(app) and texts(app).count('Mô hình không dùng câu trả lời này')==1


def test_every_factor_has_a_short_form():
    assert all(factor.short and len(factor.short)<=60 for factor in BY_ID.values())


def test_the_box_holds_the_reasons_and_warning_signs_stand_alone(demo):
    data=report();data['recommendation']=recommendation(notes=[NOT_A_DIAGNOSIS,SYMPTOMS,'Lưu ý khác.'])
    app=press(demo(data),'Đánh giá')
    box=next(item.value for item in app.warning if 'Bạn nên đi xét nghiệm sớm' in item.value)
    assert 'Bạn từ 45 tuổi trở lên' in box and 'không phải chẩn đoán' in box and MOH_SOURCE['url'] in box
    assert 'khát nhiều' not in box and 'Lưu ý khác' not in box
    shown=[item.value for item in app.markdown]
    assert sum('khát nhiều' in text for text in shown)==1 and sum('Lưu ý khác' in text for text in shown)==1


def test_api_text_of_a_factor_is_escaped_and_a_bad_url_is_no_link(demo):
    data=with_factors('smoking',text='<b>x</b> [y](http://example.com)',caution='*z*')
    data['factors'][0]['sources']=[{**KCB,'url':'javascript:alert(1)'}]
    app=press(demo(data),'Đánh giá')
    assert '\\<b\\>x' in texts(app) and '\\[y\\]' in texts(app) and '\\*z\\*' in texts(app)
    assert any('URL nguồn' in error.value for error in app.error)
    html=report_html(data)
    assert '<b>' not in html and '&lt;b&gt;x' in html and 'href="javascript:' not in html


def test_every_stored_source_of_a_factor_becomes_a_link(demo):
    data=with_factors(*BY_ID)
    for item in data['factors']:item['sources']=factor_note(item['id'],PROFILE,'raises').model_dump(mode='json')['sources']
    app=press(demo(data),'Đánh giá')
    assert not app.error and '[Quyết định 5481/QĐ' in texts(app)
    assert 'không đạt kiểm tra' not in report_html(data) and MOH_SOURCE['url'] in report_html(data)


def test_passages_of_one_page_are_one_link(demo):
    data=with_factors('cholesterol')
    data['factors'][0]['sources']=[KCB,{**KCB,'chunk_id':'kcb:2'},{**KCB,'url':'https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes'}]
    app=press(demo(data),'Đánh giá')
    assert texts(app).count('('+KCB['url']+')')==1 and report_html(data).count('href="'+KCB['url'])==1


def test_no_factor_is_not_presented_as_no_disease(demo):
    app=press(demo(with_factors()),'Đánh giá')
    assert 'không loại trừ bệnh' in texts(app)
    assert 'không loại trừ bệnh' in report_html(with_factors())
    assert not any(b.label=='Viết tóm tắt cho tôi' for b in app.button)


def test_old_report_without_factors_still_opens(demo):
    data=report();data['model_explanation']={'method':'one_field_missing_sensitivity',
        'items':[{'feature':'BMI','score_if_missing':.4,'delta_if_missing':-.2}]}
    app=press(demo(data),'Đánh giá')
    assert 'Yếu tố đáng lưu ý' not in texts(app) and 'So sánh trong mô hình' not in report_html(data)


def test_ask_more_fills_the_question_and_opens_its_tab_without_sending(demo):
    app=press(demo(with_factors('smoking','bmi')),'Đánh giá')
    app.button(key='ask_smoking').click().run()
    assert not app.exception
    assert app.chat_input[0].proto.value==BY_ID['smoking'].question
    assert app.session_state['main_tabs']=='Hỏi đáp có nguồn'
    assert demo.questions==[] and 'report' in app.session_state


def test_summary_is_written_only_on_request_and_goes_into_the_export(demo):
    app=press(demo(with_factors('smoking','bmi'),SUMMARY),'Đánh giá')
    assert demo.summaries==[] and 'dịch vụ AI bên ngoài' in texts(app)
    press(app,'Viết tóm tắt cho tôi')
    assert demo.summaries==['example']
    assert '\\<b\\>cùng\\</b\\> làm tăng nguy cơ. \\[1\\]' in texts(app) and '\\[2\\]' not in texts(app)
    assert not any(b.label=='Viết tóm tắt cho tôi' for b in app.button)
    html=report_html(app.session_state['report'])
    assert '&lt;b&gt;cùng' in html and html.index('Yếu tố đáng lưu ý')<html.index('<h2>Tóm tắt')<html.index('0.600000')
    press(app,'Đánh giá')
    assert 'làm tăng nguy cơ. \\[1\\]' not in texts(app)


@pytest.mark.parametrize('reply',[APIResponseError('lỗi'),{'status':'unavailable','claims':[],'citations':[]}])
def test_failed_summary_keeps_the_factor_list_and_can_be_tried_again(demo,reply):
    app=press(press(demo(with_factors('smoking','bmi'),reply),'Đánh giá'),'Viết tóm tắt cho tôi')
    assert 'Chưa tạo được tóm tắt' in texts(app) and any('Đang hút thuốc' in e.label for e in app.expander)
    assert any(b.label=='Viết tóm tắt cho tôi' for b in app.button)
    assert '<h2>Tóm tắt' not in report_html(app.session_state['report'])


def test_comparison_names_its_reference_and_warns_about_other_answers(demo):
    data=with_factors('bmi','age','smoking')
    app=press(demo(data),'Đánh giá')
    for shown in (texts(app),report_html(data)):
        assert 'có BMI 22 có điểm 0.41' in shown and '35 tuổi có điểm 0.41' in shown
        assert 'không có yếu tố “Đang hút thuốc”' in shown
        assert 'không dự báo' in shown and 'số ngày uống rượu bia' in shown and 'Đừng thay đổi thói quen' in shown
    assert 'CÂU ĐÃ DUYỆT' not in report_html(data)


def answered(app,*statements,**changes):
    """Show a saved answer whose claims cite, in turn, the second and the first source."""
    other={**KCB,'chunk_id':'niddk:1','title':'What Is Diabetes?',
           'url':'https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes'}
    app.session_state['chat']=[{'question':'Câu hỏi','answer':{'status':'complete','answer_status':'complete','service_status':'ready',
        'answer':'Xem các nhận định và nguồn bên dưới.','corpus_version':'v2','evidence':[],
        'citations':[{**KCB,'chunk_id':'kcb:1'},{**KCB,'chunk_id':'kcb:2'},other],
        'claims':[{'statement':text,'citation_ids':['niddk:1'] if i==0 else ['kcb:1','kcb:2'],
                   'kind':'llm_grounded_claim'} for i,text in enumerate(statements)],**changes}}]
    app.run();assert not app.exception
    return [item.value for item in app.markdown]


def test_claims_read_as_one_answer_with_numbered_sources(demo):
    app=demo(report())
    shown=answered(app,'Ý *một*.','Ý hai.')
    assert 'Ý \\*một\\*. \\[1\\] Ý hai. \\[2\\]' in shown
    links=next(text for text in shown if text.startswith('Nguồn: '))
    assert links.index('1. [What Is Diabetes?]')<links.index('2. [') and '3. ' not in links
    # Chunk IDs, the lead-in and "everything is fine" labels are of no use to the reader.
    visible=[item.value for item in [*app.text,*app.caption]]+shown
    assert not any(word in text for text in visible for word in ('kcb:1','Xem các nhận định','Đầy đủ','Dịch vụ'))


def test_a_long_answer_opens_with_a_sentence_and_lists_the_rest(demo):
    shown=answered(demo(report()),'Ý một.','Ý hai.','Ý ba.','Ý bốn.')
    assert any(text.startswith('Ý một. \\[1\\]\n\n- Ý hai.') and text.count('\n- ')==3 for text in shown)


def test_raw_excerpts_keep_their_warning(demo):
    app=demo(report())
    shown=answered(app,'Đoạn trích.',status='partial',answer_status='partial',service_status='degraded',answer='Chưa tạo được câu trả lời.',
                   claims=[{'statement':'Đoạn trích.','citation_ids':['kcb:1'],'kind':'verbatim_source_excerpt'}])
    assert 'Chưa tạo được câu trả lời.' in [item.value for item in app.text] and '- Đoạn trích. \\[1\\]' in shown
    assert {'Câu trả lời · Một phần','Dịch vụ · Suy giảm'}<={item.value for item in app.caption}


class Assistant:
    """Answers with its call number, and forgets the contexts listed in ``expired``."""
    def __init__(self,expired=(),fail=()):self.calls,self.expired,self.fail=[],set(expired),set(fail)
    def __call__(self,question,assessment_id,conversation_id):
        self.calls.append((question,assessment_id,conversation_id))
        if len(self.calls) in self.fail:raise APIResponseError('Mất kết nối.')
        if self.expired&{assessment_id,conversation_id}:raise SessionExpired('hết hạn')
        if 'cấm' in question:return {'status':'refused','answer_status':'refused','answer':'Từ chối.','claims':[]}
        return {'status':'complete','answer':f'Trả lời {len(self.calls)}.','claims':[],
                'conversation_id':conversation_id or f'c{len(self.calls)}'}


def say(app,text):
    app.chat_input[0].set_value(text).run();assert not app.exception
    return [item.value for message in app.chat_message for item in [*message.markdown,*message.text]]


def test_messages_stay_in_order_and_share_one_conversation(demo):
    assistant=Assistant();app=demo(report(),replies=assistant)
    assert len(app.chat_message)==0
    say(app,'Câu một?')
    assert say(app,'Câu hai?')==['Câu một?','Trả lời 1.','Câu hai?','Trả lời 2.']
    assert assistant.calls==[('Câu một?',None,None),('Câu hai?',None,'c1')]


def test_a_refused_message_does_not_lose_the_conversation(demo):
    assistant=Assistant();app=demo(report(),replies=assistant)
    for text in ('Câu một?','Điều cấm','Câu hai?'):say(app,text)
    assert [call[2] for call in assistant.calls]==[None,'c1','c1']


def test_new_conversation_clears_the_messages_and_the_context(demo):
    assistant=Assistant();app=demo(report(),replies=assistant)
    say(app,'Câu một?');press(app,'Cuộc trò chuyện mới')
    assert len(app.chat_message)==0
    say(app,'Câu hai?')
    assert assistant.calls[-1]==('Câu hai?',None,None)


def test_an_example_question_is_sent_with_one_click(demo):
    assistant=Assistant();app=demo(report(),replies=assistant)
    press(app,'Bệnh tiểu đường là gì?')
    assert [call[0] for call in assistant.calls]==['Bệnh tiểu đường là gì?'] and len(app.chat_message)==2
    assert not any(button.label=='Bệnh tiểu đường là gì?' for button in app.button)


def test_a_forgotten_conversation_restarts_with_a_note_instead_of_an_error(demo):
    assistant=Assistant();app=demo(report(),replies=assistant)
    say(app,'Câu một?');assistant.expired={'c1'}
    shown=say(app,'Câu hai?')
    assert shown[-1]=='Trả lời 3.' and not app.error
    assert any('không còn nhớ' in item.value for item in app.caption)
    say(app,'Câu ba?')
    assert assistant.calls[-1]==('Câu ba?',None,'c3')


def test_an_expired_report_is_dropped_without_losing_the_conversation(demo):
    assistant=Assistant();app=press(demo(report(),replies=assistant),'Đánh giá')
    say(app,'Câu một?');assistant.expired={'example'}
    say(app,'Câu hai?');say(app,'Câu ba?')
    assert assistant.calls==[('Câu một?','example',None),('Câu hai?','example','c1'),('Câu hai?',None,'c1'),('Câu ba?',None,'c1')]
    assert not any('không còn nhớ' in item.value for item in app.caption)


def test_a_failed_message_is_kept_and_can_be_sent_again(demo):
    assistant=Assistant(fail={2});app=demo(report(),replies=assistant)
    say(app,'Câu một?');say(app,'Câu hai?')
    assert [item.value for item in app.error]==['Mất kết nối.']
    press(app,'Gửi lại')
    assert not app.error and assistant.calls[-1]==('Câu hai?',None,'c1') and len(app.chat_message)==4


def test_client_reports_a_forgotten_session(monkeypatch):
    client=LocalAPIClient('http://localhost:8000',transport=httpx.MockTransport(lambda request:httpx.Response(404,json={})))
    with pytest.raises(SessionExpired):client.question('x',conversation_id='old')


def test_waiting_messages_are_answered_in_order(demo):
    """A message sent while another is being answered must not lose either of them."""
    assistant=Assistant();app=demo(report(),replies=assistant)
    app.session_state['chat']=[{'question':'Câu một?'},{'question':'Câu hai?'}];app.run()
    assert not app.exception
    assert assistant.calls==[('Câu một?',None,None),('Câu hai?',None,'c1')]
    assert [item.value for message in app.chat_message for item in [*message.markdown,*message.text]]==[
        'Câu một?','Trả lời 1.','Câu hai?','Trả lời 2.']
