"""Vietnamese local Streamlit demo; health input stays out of logs and exports."""
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from src.data.profile import FEATURE_SCHEMA, HEIGHT_CM, MINIMUM_KNOWN, SCREENING19, WEIGHT_KG, bmi_from, validate_profile
from src.retrieval.ingestion import validate_source_url
from src.factors import BY_ID, EFFECTS, can_summarize
from src.screening import MOH_SOURCE, NOT_A_DIAGNOSIS, SYMPTOMS, ScreeningAnswers
from src.ui.client import LocalAPIClient, APIResponseError, SessionExpired
from src.ui.export import (COMPARISON_NOTE, NO_FACTORS, OTHER_ANSWERS_NOTE, SUMMARY_NOTE, cited_parts,
                           comparison_lines, distinct_sources, factor_groups, report_html, source_address)
from src.ui.graph import evidence_graph_figure, relation_label

st.set_page_config(page_title='Sàng lọc đái tháo đường · BRFSS',page_icon='🩺',layout='wide')
load_dotenv(ROOT/'.env',override=False)

ANSWER_LABELS = {"complete": "Đầy đủ", "partial": "Một phần", "needs_input": "Thiếu thông tin",
                 "needs_clarification": "Cần làm rõ", "insufficient_evidence": "Thiếu bằng chứng", "refused": "Từ chối",
                 "not_applicable": "Không áp dụng"}
SERVICE_LABELS = {"ready": "Sẵn sàng", "degraded": "Suy giảm", "unavailable": "Không khả dụng",
                  "unchecked": "Chưa kiểm tra", "disabled": "Đang tắt"}
COMPONENT_LABELS = {"model": "Mô hình", "knowledge": "Kho tri thức", "gemini": "LLM (Groq/Claude)", "neo4j": "Neo4j",
                    "reranker": "Xếp hạng lại"}
# Tone and icon of each conclusion; levels not listed here use the neutral info box.
CONCLUSION_STYLES = {"test_soon": (st.warning, ":material/priority_high:"),
                     "follow_up_result": (st.warning, ":material/priority_high:"),
                     "consider_testing": (st.warning, ":material/help:"),
                     "test_routine": (st.info, ":material/event:"),
                     "no_immediate_need": (st.success, ":material/check:")}
QUESTION_TAB = "Hỏi đáp có nguồn"
EXAMPLE_QUESTIONS = ["Bệnh tiểu đường là gì?", "Trước khi xét nghiệm đường huyết có phải nhịn ăn không?",
                     "Làm sao để phòng đái tháo đường típ 2?"]
TABS = ["Đánh giá sức khỏe", QUESTION_TAB, "Khám phá tri thức", "Kết quả thực nghiệm"]
YES_NO = {True: "Có", False: "Không"}
# Answers for the conclusion rules only; they are not model inputs.
EXTRA_QUESTIONS = {
    "diagnosed": ("Đã từng được bác sĩ chẩn đoán đái tháo đường (không tính thai kỳ)", YES_NO),
    "relative_diabetes": ("Bố mẹ, anh chị em ruột hoặc con có mắc đái tháo đường", YES_NO),
    "gestational_diabetes": ("Từng bị đái tháo đường thai kỳ (chỉ dành cho nữ)", YES_NO),
    "glucose_test": ("Lần xét nghiệm đường huyết gần nhất", {
        "never": "Chưa từng", "normal_within_1y": "Bình thường, trong 1 năm qua",
        "normal_1_to_3y": "Bình thường, từ 1 đến 3 năm trước", "normal_over_3y": "Bình thường, hơn 3 năm trước",
        "above_normal": "Cao hơn bình thường hoặc tiền đái tháo đường",
        "result_unknown": "Đã làm nhưng không rõ kết quả"}),
}


def plain(text):
    """Escape Markdown so API text shows exactly as written."""
    return re.sub(r'([\\`*_\[\]<>#$~|!&])', r'\\\1', ' '.join(str(text).split()))


def dropped_claims_note(report):
    count = report.get("verification", {}).get("dropped_claims", 0)
    if count:
        st.caption(f"Đã bỏ {count} nhận định không đạt kiểm chứng.")


@st.cache_resource
def api_client(url):
    return LocalAPIClient(url, local_port=int(os.environ.get("APP_LOCAL_API_PORT", "8000")))


@st.cache_data(ttl=15, show_spinner=False)
def service_health(url):
    """Kept for a few seconds, so that switching tabs does not wait for the service check."""
    return api_client(url).health()


def source_button(label, source):
    url = source["url"]
    validate_source_url(url)
    page = source.get("pdf_page")
    if type(page) is int and page > 0:
        label += f" · PDF, trang {page}"
        url += f"#page={page}"
    st.link_button(label, url)


def evidence_view(report):
    for position,item in enumerate(report.get('evidence',[]),1):
        with st.expander(f'{position}. {item["title"]} · {item.get("heading", "")}'):
            st.caption(item['chunk_id'])
            st.text(item['text'])
            try:
                source_button('Mở nguồn gốc', item)
            except ValueError:st.error('URL nguồn không đạt kiểm tra.')


def graph_v2_view(graph, key):
    relations = graph.get("relations", [])
    if not relations:
        st.info("Chưa có quan hệ phù hợp để hiển thị.")
        return
    labels = {concept["id"]: concept.get("name_vi", concept["id"]) for concept in graph["concepts"]}
    by_id = {edge["id"]: edge for edge in relations}
    st.caption("Bấm chấm xanh trên cạnh để xem bằng chứng, hoặc chọn quan hệ trong danh sách.")
    chart = st.plotly_chart(evidence_graph_figure(labels, relations), key=key + "_chart", on_select="rerun",
                            selection_mode="points", config={"displaylogo": False})
    selection = chart.selection.points
    selected_id = selection[-1].get("customdata") if selection else None
    previous_chart_id = st.session_state.get(key + "_selected_on_chart")
    if selected_id in by_id and selected_id != previous_chart_id:
        st.session_state[key] = selected_id
    st.session_state[key + "_selected_on_chart"] = selected_id
    edge_id = st.selectbox(
        "Xem bằng chứng của quan hệ", list(by_id),
        format_func=lambda item: relation_label(by_id[item], labels), key=key,
    )
    edge = by_id[edge_id]
    if edge.get("polarity") == "negated":
        st.caption("Nguồn phủ định quan hệ này.")
    if edge.get("conflict_ids"):
        st.warning("Kho có bằng chứng trái chiều trong cùng phạm vi áp dụng.")
    st.caption("Đã duyệt chuyên môn" if edge["review_status"] == "human_reviewed"
               else "Đã kiểm tra đối chiếu nguồn. Đang chờ duyệt chuyên môn.")
    if edge.get("condition"):
        st.write(edge["condition"])
    if edge.get("population"):
        st.caption("Nhóm áp dụng · " + edge["population"])
    for position, source in enumerate(edge["evidence"], 1):
        st.text(source["quote"])
        try:
            validate_source_url(source["url"])
            st.link_button(f"Mở nguồn {position}", source["url"])
        except ValueError:
            st.error("URL nguồn không đạt kiểm tra.")


def graph_view(paths):
    edges={}
    for path in paths:
        for relation in path['relations']:edges[relation['id']]=relation
    if not edges:
        st.info('Không có đường đồ thị trong các đoạn trả về.')
        return
    quote=lambda value:json.dumps(str(value),ensure_ascii=False)
    concepts=json.loads((ROOT/'knowledge/graph/curation.json').read_text(encoding='utf-8'))['concepts']
    labels={item['id']:(item.get('aliases') or [item.get('name_en',item['id'])])[0] for item in concepts}
    predicates={'IS_A':'Là một dạng','HAS_RISK_FACTOR':'Có yếu tố nguy cơ','HAS_SYMPTOM':'Có thể có triệu chứng',
                'ASSESSED_BY':'Đánh giá bằng','CAN_COMPLICATE':'Có thể gây biến chứng',
                'PREVENTED_BY':'Biện pháp phòng ngừa','MANAGED_BY':'Biện pháp kiểm soát',
                'MEASURED_BY':'Đo bằng','PRODUCED_BY':'Được tạo bởi','INVOLVES':'Liên quan'}
    dot=['digraph G { rankdir=LR; node [shape=box,style=rounded];']
    for node in {r[key] for r in edges.values() for key in ['head','tail']}:
        dot.append(f'{quote(node)} [label={quote(labels.get(node,node.replace("_"," ")))}];')
    for relation in edges.values():
        dot.append(f'{quote(relation["head"])} -> {quote(relation["tail"])} [label={quote(predicates[relation["predicate"]])}];')
    st.graphviz_chart('\n'.join(dot+['}']))
    st.caption('Mỗi quan hệ đi kèm đoạn nguồn; đồ thị không giải thích quan hệ nhân quả của điểm ML.')


def conclusion_view(recommendation):
    """The headline with its reasons in one box, the warning signs on a line of their own, then the smaller notes."""
    box, icon = CONCLUSION_STYLES.get(recommendation["level"], (st.info, ":material/info:"))
    reasons, notes = recommendation["reasons"], recommendation["notes"]
    parts = ["### " + plain(recommendation["headline"]), "\n".join("- " + plain(reason["text"]) for reason in reasons)]
    footer = [plain(note) for note in notes if note == NOT_A_DIAGNOSIS]
    if any(reason["source"] == "moh" for reason in reasons):
        footer.append(f'Nguồn: [{plain(MOH_SOURCE["title"])}]({MOH_SOURCE["url"]})')
    if footer:
        parts.append(f':small[{" ".join(footer)}]')
    box("\n\n".join(part for part in parts if part), icon=icon)
    if SYMPTOMS in notes:
        st.markdown(f":red[:material/emergency:] **{plain(SYMPTOMS)}**")
    others = [note for note in notes if note not in {NOT_A_DIAGNOSIS, SYMPTOMS}]
    if others:
        st.markdown("\n".join(f"- :small[{plain(note)}]" for note in others))


def ask_about(question):
    """Fill the question box and open its tab. The person still decides whether to send it."""
    st.session_state["question_text"] = question
    st.session_state["main_tabs"] = QUESTION_TAB


def short_title(title):
    title = title.capitalize() if title.isupper() else title
    return title if len(title) <= 60 else title[:59].rstrip() + "…"


def source_links(sources, numbered=False):
    links = []
    for number, source in enumerate(sources, 1):
        try:
            address = source_address(source).replace("(", "%28").replace(")", "%29")
        except ValueError:
            st.error("URL nguồn không đạt kiểm tra.")
            continue
        links.append((f"{number}. " if numbered else "") + f'[{plain(short_title(source["title"]))}]({address})')
    if links:
        st.markdown("Nguồn: " + " · ".join(links))


def cited_sentence(text, numbers):
    return plain(text) + "".join(f" \\[{number}\\]" for number in numbers)


def answer_view(answer):
    """One reply: a paragraph, or an opening sentence and a list when it has many points."""
    parts, sources = cited_parts(answer)
    sentences = [cited_sentence(*part) for part in parts]
    if any(claim.get("kind") == "verbatim_source_excerpt" for claim in answer["claims"]):
        st.text(answer["answer"])
        st.markdown("\n".join(f"- {sentence}" for sentence in sentences))
    elif len(sentences) < 4:
        st.markdown(" ".join(sentences))
    else:
        st.markdown(sentences[0] + "\n\n" + "\n".join(f"- {sentence}" for sentence in sentences[1:]))
    source_links(sources, numbered=True)


def ask(client, turns):
    """Answer the last message. Context the API has forgotten is dropped, not shown as an error."""
    *earlier, turn = turns
    report = st.session_state.get("report", {})
    assessment = report.get("assessment_id") if report.get("status") not in {"needs_input", "not_applicable"} else None
    if any(assessment == old.get("expired_assessment") for old in earlier):
        assessment = None
    # A refused message has no conversation of its own; the earlier one goes on.
    conversation = earlier[-1].get("conversation_id") if earlier else None
    turn["conversation_id"] = conversation
    # Nothing below may touch st: a message sent meanwhile stops this run there, and the reply would be lost.
    try:
        for kept in dict.fromkeys([(assessment, conversation), (None, conversation), (assessment, None), (None, None)]):
            try:
                answer = client.question(turn["question"], *kept)
                break
            except SessionExpired:
                if kept == (None, None):
                    raise
    except APIResponseError as error:
        turn["error"] = str(error)
        return
    turn.update(answer=answer, conversation_id=answer.get("conversation_id") or kept[1],
                forgotten=bool(conversation and not kept[1]))
    if assessment and not kept[0]:
        turn["expired_assessment"] = assessment


def send(question):
    st.session_state["chat"].append({"question": question})


def retry_question():
    st.session_state["chat"][-1].pop("error", None)


def new_conversation():
    st.session_state["chat"] = []


def reply_view(answer, position):
    status = answer.get("answer_status", answer["status"])
    if status != "complete":
        st.caption("Câu trả lời · " + ANSWER_LABELS.get(status, status))
    service_status = answer.get("service_status")
    if service_status in SERVICE_LABELS and service_status != "ready":
        st.caption("Dịch vụ · " + SERVICE_LABELS[service_status])
    if answer.get("interpreted_question"):
        st.caption("Hiểu câu hỏi là: " + plain(answer["interpreted_question"]))
    if answer.get("claims"):
        answer_view(answer)
    else:
        st.text(answer["answer"])
    if "context_prediction" in answer:
        context = answer["context_prediction"]
        st.write(f'Điểm thô {context["model_score"]:.4f}, ngưỡng {context["threshold"]:.4f}.')
    dropped_claims_note(answer)
    if answer.get("missing_aspects"):
        st.caption("Các phần còn thiếu căn cứ")
        st.markdown("\n".join("- " + plain(aspect) for aspect in answer["missing_aspects"]))
    relations = answer.get("evidence_graph", {}).get("relations")
    if not answer.get("evidence") and not relations:
        return
    # Drawn only when opened, so that a long chat stays fast.
    details = st.expander("Chi tiết truy xuất", key=f"reply_details_{position}", on_change="rerun")
    if details.open:
        with details:
            if "citations" in answer:
                backends = sorted({item["backend"] for item in answer["evidence"]})
                st.caption(f'{answer["corpus_version"]} · {answer.get("retrieval_strategy") or "—"} · '
                           + (", ".join(backends) or "—"))
            evidence_view(answer)
            if relations:
                st.markdown("**Đồ thị bằng chứng**")
                graph_v2_view(answer["evidence_graph"], f"answer_graph_edge_{position}")


@st.fragment
def chat_view(client):
    """The chat redraws on its own, so a message does not wait for the rest of the page."""
    turns = st.session_state.setdefault("chat", [])
    st.caption("Câu trả lời chỉ dựa trên kho tài liệu y khoa. Bạn có thể hỏi nối tiếp, trợ lý nhớ hai lượt gần nhất.")
    top, area = st.empty(), st.empty()
    typed = st.chat_input("Nhập câu hỏi, hoặc hỏi tiếp: Còn cách phòng thì sao?",
                          key="question_text", max_chars=2000, disabled=client is None)
    if typed and typed.strip():
        send(typed.strip())
    if not turns:
        with top.container():
            st.write("Bạn có thể bắt đầu bằng một câu hỏi mẫu:")
            for number, example in enumerate(EXAMPLE_QUESTIONS):
                st.button(example, key=f"example_question_{number}", on_click=send, args=(example,),
                          disabled=client is None)
        return
    top.button("Cuộc trò chuyện mới", icon=":material/add_comment:", on_click=new_conversation)
    # From the second message on, a fixed height keeps the message box in place and scrolls to the newest message.
    with area.container(height=480 if len(turns) > 1 else "content"):
        for position, turn in enumerate(turns):
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(plain(turn["question"]))
            with st.chat_message("assistant", avatar=":material/medical_information:"):
                if "answer" not in turn and "error" not in turn:
                    if client is None:
                        turn["error"] = "API local chưa sẵn sàng."
                    else:
                        with st.spinner("Đang tìm tài liệu và kiểm chứng câu trả lời…"):
                            ask(client, turns[:position + 1])
                if turn.get("forgotten"):
                    st.caption("Trợ lý không còn nhớ các lượt trước, nên trả lời câu này như một câu hỏi mới.")
                if "answer" in turn:
                    reply_view(turn["answer"], position)
                else:
                    st.error(turn["error"])
                    if position == len(turns) - 1:
                        st.button("Gửi lại", icon=":material/refresh:", on_click=retry_question, disabled=client is None)


def effect_line(factors):
    """What the model did with the factors, said once. Factors it did not count say so when opened."""
    raising = sum(item["model_effect"] == "raises" for item in factors)
    if not raising:
        return ""
    if raising == len(factors):
        return EFFECTS["raises"] if raising == 1 else f"Mô hình: cả {raising} yếu tố đều làm tăng điểm của bạn."
    return f"Mô hình: {raising} trong {len(factors)} yếu tố làm tăng điểm của bạn. Yếu tố khác có ghi chú riêng khi mở ra."


def factors_view(report, client):
    factors = report["factors"]
    title, action = st.columns([3, 1], vertical_alignment="center")
    title.subheader("Yếu tố đáng lưu ý của bạn" + (f" ({len(factors)})" if factors else ""))
    if not factors:
        st.write(NO_FACTORS)
        return
    if effect_line(factors):
        st.caption(effect_line(factors))
    if can_summarize([item["id"] for item in factors]):
        summary_view(report, client, action)
    first = True
    for heading, group in factor_groups(report):
        st.markdown(f"**{heading}**")
        for item in group:
            # Advice that does not suit everyone is never shown without its caution.
            short = "" if item.get("caution") else BY_ID[item["id"]].short
            with st.expander(f'**{plain(item["title"])}**' + (f" · {short}" if short else ""),
                             expanded=first or bool(item.get("caution")), key="factor_" + item["id"]):
                st.markdown(plain(item["text"]))
                if item.get("caution"):
                    st.markdown(f':material/health_and_safety: {plain(item["caution"])}')
                if item["model_effect"] != "raises":
                    st.caption(EFFECTS[item["model_effect"]])
                source_links(distinct_sources(item["sources"]))
                st.button("Hỏi thêm", key="ask_" + item["id"], icon=":material/chat:", type="tertiary",
                          on_click=ask_about, args=(item["question"],))
            first = False


def summary_view(report, client, action):
    """The AI summary, or the button for it in ``action`` with what pressing it sends out."""
    summary = report.get("summary") or {}
    if summary.get("claims"):
        action.empty()
        sentences, sources = cited_parts(summary)
        with st.container(border=True):
            st.markdown("**Tóm tắt**")
            st.markdown(" ".join(cited_sentence(*part) for part in sentences))
            # The summary comes before the factors, so it carries their cautions too.
            for text in dict.fromkeys(item["caution"] for item in report["factors"] if item.get("caution")):
                st.markdown(f":material/health_and_safety: {plain(text)}")
            st.caption(SUMMARY_NOTE)
            source_links(sources, numbered=True)
        return
    st.caption("Khi bạn bấm “Viết tóm tắt cho tôi”, tên các yếu tố này được gửi tới một dịch vụ AI bên ngoài. "
               "Tuổi, BMI và điểm của bạn không được gửi.")
    if action.button("Viết tóm tắt cho tôi", key="write_summary", icon=":material/edit_note:", disabled=client is None):
        try:
            with st.spinner("Đang viết và đối chiếu với nguồn…"):
                summary = client.summary(report["assessment_id"])
        except APIResponseError:
            summary = {"status": "unavailable", "claims": []}
        st.session_state["report"] = {**report, "summary": summary}
        st.rerun()
    if summary:
        st.info("Chưa tạo được tóm tắt. Danh sách yếu tố bên dưới vẫn đầy đủ.")


def score_view(report):
    prediction = report["prediction"]
    first, second, third = st.columns(3)
    first.metric("Điểm mô hình thô (0–1)", f'{prediction["model_score"]:.4f}')
    second.metric("Ngưỡng trên điểm thô", f'{prediction["threshold"]:.4f}')
    third.metric("Gắn cờ theo mô hình", "Có" if prediction["flagged"] else "Không")
    st.write("Điểm được so với ngưỡng cố định, chọn trên tập validation. Gắn cờ không phải kết luận chẩn đoán.")
    if prediction.get("calibrated_score") is not None:
        st.write(f'Điểm hiệu chỉnh theo nhãn khảo sát: {prediction["calibrated_score"]:.2%}. '
                 "Mô hình dùng cho nghiên cứu và chờ xác nhận ngoài mẫu ở người dùng Việt Nam.")
    lines = comparison_lines(report)
    if lines:
        st.markdown("**Điểm khác đi thế nào khi không có từng yếu tố?**\n\n" + "\n".join("- " + plain(line) for line in lines))
        st.caption(COMPARISON_NOTE)
        st.caption(OTHER_ANSWERS_NOTE)


def report_view(report, client=None):
    st.subheader('Báo cáo đánh giá')
    if report['status']!='complete':st.caption('Trạng thái · '+ANSWER_LABELS.get(report['status'], report['status']))
    recommendation=report.get('recommendation')
    if recommendation:conclusion_view(recommendation)
    if report['status']=='not_applicable':return
    if report['status']=='needs_input':
        st.info(f'Cần tuổi, BMI và ít nhất {MINIMUM_KNOWN}/{len(SCREENING19)} thông tin hợp lệ để tính điểm.')
        return
    if report.get('prediction') and 'factors' in report:factors_view(report,client)
    st.download_button('Tải báo cáo HTML',report_html(report),icon=':material/download:',
                       file_name='bao_cao_brfss.html',mime='text/html')
    st.caption('Để lưu PDF: mở báo cáo HTML, dùng Print / In và chọn Save as PDF.')
    with st.expander('Chi tiết kỹ thuật: điểm mô hình, nguồn, đồ thị và agent'):
        st.caption('Mã báo cáo '+report['assessment_id'])
        score,knowledge,graph,trace=st.tabs(['Điểm của mô hình','Giải thích và nguồn','Knowledge Graph','Dấu vết agent'])
        with score:
            if report.get('prediction'):score_view(report)
        with knowledge:
            claims=[claim for claim in report.get('claims',[]) if claim['kind']!='reviewed_factor_text']
            if report['status']=='partial' and any(claim['kind']=='verbatim_source_excerpt' for claim in claims):
                st.info('Báo cáo chưa đầy đủ. Hệ thống hiển thị đoạn trích nguyên văn vì chưa có phần tổng hợp đã kiểm chứng.')
            for claim in claims:
                st.text(claim['statement'])
                kind='Trích nguyên văn' if claim['kind']=='verbatim_source_excerpt' else 'Nhận định đã kiểm chứng'
                st.caption(kind+' · '+', '.join(claim['citation_ids']))
            dropped_claims_note(report)
            if report.get('factors') and report.get('evidence'):st.caption('Các đoạn tài liệu làm căn cứ cho danh sách yếu tố.')
            evidence_view(report)
        with graph:
            if "evidence_graph" in report:
                graph_v2_view(report["evidence_graph"], "assessment_graph_edge")
            else:
                graph_view(report.get("graph_paths", []))
        with trace:
            st.dataframe(pd.DataFrame(report.get('trace',[])),hide_index=True,width='stretch')
            st.json(report.get('verification',{}))
            st.json(report.get('llm_usage',{}))
        st.download_button('Tải báo cáo JSON',json.dumps(report,ensure_ascii=False,indent=2),
                           file_name='bao_cao_brfss.json',mime='application/json')


def rag_v2_evaluation_view():
    directory = ROOT / "reports" / "rag_v2"
    st.subheader("RAG v2 · Độ đầy đủ bằng chứng")
    for filename, label in [
        ("suite_v1_frozen.json", "Frozen v1 · Nhóm nhiều bước chiếu từ KG"),
        ("independent_v1_frozen.json", "Frozen bổ sung · Câu hai bằng chứng soạn theo tài liệu"),
        ("confirmation_v1_frozen_content_ranking.json", "Frozen xác nhận · 16 câu soạn từ đoạn nguồn"),
        ("confirmation_v1_frozen_rerank40.json", "Frozen xác nhận · đối chứng BGE INT8 với 40 ứng viên"),
        ("confirmation_v2_frozen_reviewed4.json", "Frozen xác nhận mới · câu nhiều bước cần từ hai đoạn nguồn"),
    ]:
        path = directory / filename
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["status"] != "complete":
            continue
        rows = []
        for mode, values in report["strategies"].items():
            summary = values["groups"]
            all_cases = summary["all_answerable"]
            multi = summary["multihop"]
            rows.append({
                "Cấu hình": mode,
                "Đủ trong ứng viên": f'{all_cases["candidate_complete"]}/{all_cases["answerable"]}',
                "Đủ trong context": f'{all_cases["context_complete"]}/{all_cases["answerable"]}',
                "Context nhiều bước": f'{multi["context_complete"]}/{multi["answerable"]}',
                "p95 truy xuất (ms)": round(all_cases["retrieval_p95_seconds"] * 1000),
            })
        st.caption(label)
        st.dataframe(rows, hide_index=True, width="stretch")
    for filename, label in (
        ("live_flash_lite_independent20.json", "Gemini · trước bản sửa câu trích"),
        ("live_flash_lite_reviewed2_frozen20.json", "Gemini · lượt hồi quy trên staging"),
        ("confirmation_v1_live_reviewed3.json", "Gemini · tập xác nhận mới"),
        ("suite_v1_live_reviewed4.json", "Gemini · frozen v1 trên staging 93 cạnh"),
    ):
        live_path = directory / filename
        if not live_path.is_file():
            continue
        report = json.loads(live_path.read_text(encoding="utf-8"))
        if report["status"] == "complete":
            live = report["strategies"]["hybrid_kg"]["groups"]["all_answerable"]
            st.caption(f'{label} · {live["live_complete"]}/{live["live_cases"]} hoàn tất '
                       f'· p95 {live["live_p95_seconds"]:.2f} giây.')
        elif "requested_cases" in report:
            processed = len(report["strategies"].get("hybrid_kg", {}).get("cases", []))
            status = "đang đo" if report["status"] == "running" else "tạm dừng do lỗi dịch vụ"
            st.caption(f'{label} · {status} · {processed}/{report["requested_cases"]} ca đã đo.')
    rerank_rows = []
    for filename, cohort in (
        ("independent_v1_dev_non_graph_int8_40.json", "independent_v1"),
        ("independent_v1_dev_int8_40.json", "independent_v1"),
        ("independent_v1_dev_int8_80.json", "independent_v1"),
        ("confirmation_v2_dev_vector_bge40.json", "confirmation_v2"),
    ):
        path = directory / filename
        if not path.is_file():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["status"] != "complete":
            continue
        for mode, strategy in report["strategies"].items():
            result = strategy["groups"]["multihop"]
            rerank_rows.append({"Tập dev": cohort, "Cấu hình": f'{mode} · INT8 {report["rerank_limit"]}',
                                "Context nhiều bước": f'{result["context_complete"]}/{result["answerable"]}',
                                "p50 truy xuất (giây)": round(result["retrieval_p50_seconds"], 2),
                                "p95 truy xuất (giây)": round(result["retrieval_p95_seconds"], 2)})
    if rerank_rows:
        st.caption("Đối chứng BGE trên dev · các cấu hình đo ở lượt riêng")
        st.dataframe(rerank_rows, hide_index=True, width="stretch")


def current_model_view():
    path=ROOT/'reports/dataset_v3/test_results.csv'
    if not path.exists():return
    names={'mlp':'MLP','ft':'FT-Transformer','catboost':'CatBoost'}
    table=pd.read_csv(path)
    st.subheader('MLP 19 biến đang dùng · tập test')
    st.dataframe(pd.DataFrame({'Model':table.model.map(names),'Số biến':table.n,'Recall':table.recall,
                               'Precision':table.precision,'AP':table.ap,'AUC':table.auc,
                               'Recall 18–44':table.young_recall}),hide_index=True,width='stretch',
                 column_config={name:st.column_config.NumberColumn(format='percent')
                                for name in ['Recall','Precision','Recall 18–44']})
    st.caption('182.350 hồ sơ BRFSS 2021, 2023, 2025. Ngưỡng chọn trên validation với recall ít nhất 85%. '
               'Các bảng bên dưới thuộc những vòng thử trước, trên cách chia dữ liệu khác.')


def research_evaluations():
    rag_v2_evaluation_view()
    study_path=ROOT/'reports/clinical12_nested_v1/evaluation.json'
    if study_path.exists():
        study=json.loads(study_path.read_text(encoding='utf-8'))
        selected=study['selected_artifacts']['selected']['candidate']['id']
        deep=study['selected_artifacts']['deep_learning']['candidate']['id']
        st.subheader('So sánh ML/DL · nested CV theo bang')
        st.caption(f'Model chốt từ inner CV toàn train: {selected}. MLP bàn giao: {deep}.')
        rows=[]
        for family,metrics in study['outer'].items():
            overall=metrics['all_records']
            rows.append({'Quy trình':family,'Số hồ sơ':overall['rows'],
                         'Recall':overall['recall'],'Precision':overall['precision'],
                         'AP':overall['ap'],'Brier':overall['brier'],
                         'Recall 18–44':metrics['age18_44']['recall'],
                         'Precision 18–44':metrics['age18_44']['precision']})
        formats={name:st.column_config.NumberColumn(format='percent') for name in
                 ['Recall','Precision','Recall 18–44','Precision 18–44']}
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch',column_config=formats)
        st.caption('Mỗi bang ngoài bị giữ lại ở cả ba năm. Bảng chỉ chấm các hồ sơ 2025.')
        comparison=[]
        for split,benchmark in study['reused_benchmarks'].items():
            for role,metrics in benchmark['models'].items():
                overall=metrics['all_records']
                comparison.append({'Tập':split,'Vai trò model':role,'Số hồ sơ':overall['rows'],
                                   'Recall':overall['recall'],'Precision':overall['precision'],
                                   'Brier':overall['brier'],'Độ phủ form':metrics['demo_coverage']})
        st.dataframe(pd.DataFrame(comparison),hide_index=True,width='stretch',
                     column_config={name:st.column_config.NumberColumn(format='percent')
                                    for name in ['Recall','Precision','Độ phủ form']})
        st.caption('Validation và test đã dùng ở các vòng trước. Bảng mô tả model sau khi khóa.')
    retrieval_path=ROOT/'reports/retrieval_v1/neo4j_frozen.json'
    if retrieval_path.exists():
        retrieval=json.loads(retrieval_path.read_text(encoding='utf-8'))
        st.subheader('Truy xuất bằng Neo4j · tập frozen')
        rows=[]
        for mode,metrics in retrieval['modes'].items():
            rows.append({'Cách truy xuất':mode,'Số câu có đáp án':metrics['answerable_questions'],
                         'Recall@5':metrics['reference_recall_at_5'],'MRR':metrics['mrr'],
                         'p95 (ms)':1000*metrics['p95_seconds']})
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch',
                     column_config={'Recall@5':st.column_config.NumberColumn(format='percent')})
        st.caption('Mỗi câu có một đoạn tham chiếu do AI gán. Phần đánh giá bởi người đang chờ thực hiện.')
    ablation_path=ROOT/'reports/clinical12_hgb_ablation/evaluation.json'
    if ablation_path.exists():
        ablation=json.loads(ablation_path.read_text(encoding='utf-8'))
        st.subheader('Đối chứng cùng HGB · validation')
        rows=[{'Model':name,'Số biến':len(item['features']),
               'Recall':item['validation']['all_records']['recall'],
               'Precision':item['validation']['all_records']['precision'],
               'Brier':item['validation']['all_records']['brier']}
              for name,item in ablation['models'].items()]
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    agent_path=ROOT/'reports/agent_evaluation/offline_no_gemini_frozen.json'
    if agent_path.exists():
        audit=json.loads(agent_path.read_text(encoding='utf-8'))
        st.subheader('Đánh giá agent · Gemini chưa bật')
        citations=audit['citation_ids']
        numeric=audit['numeric_invariants']
        st.write(f'Mã trích dẫn hợp lệ {citations["valid"]}/{citations["checked"]}. '
                 f'Hồ sơ qua kiểm tra số ML {numeric["correct"]}/{numeric["checked"]}.')
        st.caption(f'p95 {1000*audit["p95_seconds"]:.0f} ms trên các lượt đánh giá offline. '
                   'Tỷ lệ hoàn thành có Gemini và độ trung thành do người chấm đang chờ đo.')


def main():
    st.title('Hỗ trợ sàng lọc đái tháo đường')
    st.write('BRFSS ba năm · Mô hình dự đoán · Tri thức có nguồn · Năm agent phối hợp')
    st.caption('Nhãn là chẩn đoán tự khai; lớp âm tính có cả tiền đái tháo đường. '
               'Đây là demo nghiên cứu, điểm số không xác nhận tình trạng bệnh cá nhân.')
    try:
        api_url=os.environ.get('APP_API_URL','http://127.0.0.1:8000')
        client=api_client(api_url)
        health=service_health(api_url)
        statuses = ' · '.join(f'{COMPONENT_LABELS.get(name, name)} {SERVICE_LABELS.get(state, state).lower()}'
                             for name, state in health['components'].items())
        st.caption(statuses)
        if health['components'].get('model')=='ready':
            model=client.model()
            st.caption('Mô hình: '+model['manifest']['model_id']+' · '+model['manifest'].get('status',''))
    except (APIResponseError,ValueError):
        st.error('API local chưa sẵn sàng. Khởi động dịch vụ rồi tải lại trang.')
        client=None
    assessment,qa,explorer,experiments=st.tabs(TABS,key='main_tabs',on_change='rerun')
    with assessment:
        examples=json.loads((ROOT/'examples/demo_profiles.json').read_text(encoding='utf-8'))['profiles']
        selected=st.selectbox('Hồ sơ mô phỏng để thử demo',range(len(examples)),format_func=lambda i:examples[i]['title'])
        if st.button('Điền hồ sơ mẫu'):
            for name in SCREENING19:st.session_state['form_'+name]=examples[selected]['profile'].get(name)
            for name in ['height','weight']:st.session_state['extra_'+name]=None
            for name in EXTRA_QUESTIONS:st.session_state['extra_'+name]=examples[selected].get('answers',{}).get(name)
        st.caption('Hồ sơ mẫu hoàn toàn mô phỏng, không có nhãn bệnh thật. Có thể sửa trước khi đánh giá.')
        with st.form('health_profile'):
            st.caption('Nhập cả chiều cao và cân nặng để ứng dụng tự tính BMI. Nếu đã biết BMI, bạn có thể để trống hai ô này.')
            first,second,_=st.columns(3)
            height=first.number_input('Chiều cao (cm)',min_value=float(HEIGHT_CM[0]),max_value=float(HEIGHT_CM[1]),
                                      value=None,step=1.,format='%.1f',key='extra_height')
            weight=second.number_input('Cân nặng (kg)',min_value=float(WEIGHT_KG[0]),max_value=float(WEIGHT_KG[1]),
                                       value=None,step=.5,format='%.1f',key='extra_weight')
            columns=st.columns(3)
            profile={}
            for i,name in enumerate(SCREENING19):
                spec=FEATURE_SCHEMA[name]
                with columns[i%3]:
                    if spec['kind']=='category':
                        profile[name]=st.selectbox(spec['label'],[None,*spec['choices']],
                            format_func=lambda value,choices=spec['choices']:'Chưa rõ' if value is None else choices[value],
                            key='form_'+name,help=spec.get('help'),placeholder='Chưa rõ')
                    elif spec['kind']=='integer':
                        profile[name]=st.number_input(spec['label'],min_value=int(spec['min']),max_value=int(spec['max']),
                            value=None,step=1,key='form_'+name,help=spec.get('help'))
                    else:
                        # BMI is the only decimal input.
                        profile[name]=st.number_input('BMI (chỉ cần khi để trống chiều cao, cân nặng)',min_value=float(spec['min']),max_value=float(spec['max']),
                            value=None,step=.1,format='%.2f',key='form_'+name,help=spec.get('help'))
            st.markdown('**Câu hỏi bổ sung**')
            st.caption('Các câu trả lời này dùng cho kết luận và danh sách yếu tố đáng lưu ý. Mô hình không dùng chúng để tính điểm.')
            columns=st.columns(2)
            extra={}
            for i,(name,(label,choices)) in enumerate(EXTRA_QUESTIONS.items()):
                extra[name]=columns[i%2].selectbox(label,[None,*choices],key='extra_'+name,placeholder='Chưa rõ',
                    format_func=lambda value,choices=choices:'Chưa rõ' if value is None else choices[value])
            submitted=st.form_submit_button('Đánh giá',disabled=client is None)
        if submitted:
            for key in ['report','calculated_bmi']:st.session_state.pop(key,None)
            try:
                calculated=None
                if height is not None and weight is not None:
                    calculated=profile['BMI']=bmi_from(height,weight)
                    if calculated>FEATURE_SCHEMA['BMI']['max']:
                        raise ValueError('Chiều cao hoặc cân nặng chưa hợp lý. Hãy kiểm tra lại hai số này.')
                elif profile['BMI'] is None and (height is not None or weight is not None):
                    missing='cân nặng' if weight is None else 'chiều cao'
                    st.warning(f'Chưa tính được BMI vì thiếu {missing}. Hãy nhập thêm {missing} hoặc nhập BMI, rồi đánh giá lại.')
                with st.spinner('Các agent đang xử lý hồ sơ và bằng chứng…'):
                    st.session_state['report']=client.assess(validate_profile(profile).values,answers=ScreeningAnswers(**extra))
                st.session_state['calculated_bmi']=calculated
            except (APIResponseError,ValueError) as error:st.error(str(error))
        if 'report' in st.session_state:
            if st.session_state.get('calculated_bmi') is not None:
                st.caption(f'BMI tính từ chiều cao và cân nặng: {st.session_state["calculated_bmi"]:.2f} kg/m².')
            report_view(st.session_state['report'],client)
    with qa:
        chat_view(client)
    with explorer:
        if client is not None:
            try:
                query = st.text_input("Tìm thực thể trong kho", max_chars=200)
                graph = client.knowledge_graph(query)
                predicates = sorted({edge["predicate"] for edge in graph["relations"]})
                predicate = st.selectbox("Loại quan hệ", [None, *predicates],
                                         format_func=lambda item: item or "Tất cả")
                if predicate:
                    graph = client.knowledge_graph(query, predicate)
                st.caption("Phiên bản corpus " + graph["corpus_version"])
                graph_v2_view(graph, "catalog_graph_edge")
            except APIResponseError:
                st.info("Kho đồ thị chưa sẵn sàng.")
    with experiments:
        current_model_view()
        path=ROOT/'reports/clinical12_bootstrap/validation.json'
        if path.exists():
            metrics=json.loads(path.read_text(encoding='utf-8'))
            st.subheader('HGB12 khởi đầu · development validation')
            overall=metrics['all_records']
            first,second,third=st.columns(3)
            first.metric('Recall',f'{overall["recall"]:.2%}')
            second.metric('Precision',f'{overall["precision"]:.2%}')
            third.metric('Average precision',f'{overall["ap"]:.4f}')
            groups=[]
            for name,key in [('Toàn bộ validation','all_records'),('Đủ điều kiện biểu mẫu','demo_supported_records'),('18–44 tuổi','age18_44')]:
                group=metrics[key]
                groups.append({'Nhóm':name,'Số dòng':group['rows'],'Recall':group['recall'],
                               'Precision':group['precision'],'Brier':group['brier'],
                               'Brier xác suất hằng':group['constant_brier']})
            st.dataframe(pd.DataFrame(groups),hide_index=True,width='stretch')
            st.caption(f'Coverage biểu mẫu: {metrics["demo_coverage"]:.2%}. Mục tiêu nghiên cứu recall≥80%, precision≥40%.')
            with st.expander('Xem số liệu chi tiết'):st.json(metrics)
            st.info('Đây là mốc phát triển HGB12 trước khi thực hiện nested CV.')
        else:st.info('Chưa có báo cáo thực nghiệm được đóng gói.')
        research_evaluations()


if __name__=='__main__':main()
