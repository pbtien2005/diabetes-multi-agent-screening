"""Execute a notebook that reproduces the measured RAG v2 evidence tables."""

from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]


def main():
    book = nb.v4.new_notebook(cells=[
        nb.v4.new_markdown_cell(
            "# RAG v2 · Đánh giá có nguồn\n\n"
            "Notebook đọc các báo cáo truy xuất và Gemini đã lưu. Bộ 240 ca có nhóm nhiều bước "
            "được chiếu từ graph. Bộ bổ sung ghép hai bằng chứng từ tài liệu. Cả hai đang chờ duyệt độc lập."
        ),
        nb.v4.new_code_cell('''import json
from pathlib import Path
from collections import Counter

root = Path.cwd()
if not (root / "evaluations/rag_v2/v1").exists():
    root = root.parent
suite = root / "evaluations/rag_v2/v1"
manifest = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
questions = json.loads((suite / "questions.json").read_text(encoding="utf-8"))
assert len(questions) == 240
print("Corpus", manifest["corpus_version"])
print("Chia tập", dict(Counter(row["split"] for row in questions)))
print("Nhóm ca", dict(Counter(row["kind"] for row in questions)))'''),
        nb.v4.new_code_cell('''reports = root / "reports/rag_v2"
before = json.loads((reports / "suite_v1_dev.json").read_text(encoding="utf-8"))
after = json.loads((reports / "suite_v1_dev_bridge_rank.json").read_text(encoding="utf-8"))
for label, report in [("Trước ưu tiên đường đi", before), ("Sau ưu tiên đường đi", after)]:
    result = report["strategies"]["hybrid_kg"]["groups"]
    print(label, "· context", result["all_answerable"]["context_complete"],
          "/", result["all_answerable"]["answerable"],
          "· nhiều bước", result["multihop"]["context_complete"], "/", result["multihop"]["answerable"])'''),
        nb.v4.new_code_cell('''frozen = json.loads((reports / "suite_v1_frozen.json").read_text(encoding="utf-8"))
assert frozen["suite_hash"] == manifest["questions_sha256"] and frozen["status"] == "complete"
print(f'{"Chế độ":<18} {"Ứng viên":>12} {"Context":>12} {"Nhiều bước":>12} {"p95 truy xuất":>16}')
for mode, data in frozen["strategies"].items():
    all_cases = data["groups"]["all_answerable"]
    multi = data["groups"]["multihop"]
    candidate = f'{all_cases["candidate_complete"]}/{all_cases["answerable"]}'
    context = f'{all_cases["context_complete"]}/{all_cases["answerable"]}'
    path = f'{multi["context_complete"]}/{multi["answerable"]}'
    print(f'{mode:<18} {candidate:>12} {context:>12} {path:>12} {all_cases["retrieval_p95_seconds"]:>14.3f}s')'''),
        nb.v4.new_code_cell('''ind_manifest = json.loads((root / "evaluations/rag_v2/independent_v1/manifest.json").read_text(encoding="utf-8"))
ind_frozen = json.loads((reports / "independent_v1_frozen.json").read_text(encoding="utf-8"))
live = json.loads((reports / "live_flash_lite_independent20.json").read_text(encoding="utf-8"))
for report in (ind_frozen, live):
    assert report["status"] == "complete" and report["suite_hash"] == ind_manifest["questions_sha256"]
for mode, entry in ind_frozen["strategies"].items():
    result = entry["groups"]["multihop"]
    print(mode, "· context", result["context_complete"], "/", result["answerable"])
result = live["strategies"]["hybrid_kg"]["groups"]["multihop"]
print(live["gemini"], result["live_status_counts"],
      f'p50 {result["live_p50_seconds"]:.2f}s · p95 {result["live_p95_seconds"]:.2f}s')
for cap in (40, 80):
    bench = json.loads((reports / f"independent_v1_dev_int8_{cap}.json").read_text(encoding="utf-8"))
    assert bench["status"] == "complete" and bench["suite_hash"] == ind_manifest["questions_sha256"]
    result = bench["strategies"]["hybrid_kg"]["groups"]["multihop"]
    print(f'INT8 {cap} · context {result["context_complete"]}/{result["answerable"]}'
          f' · p50 truy xuất {result["retrieval_p50_seconds"]:.2f}s')'''),
        nb.v4.new_code_cell('''staging = json.loads((reports / "live_flash_lite_reviewed2_frozen20.json").read_text(encoding="utf-8"))
assert staging["status"] == "complete" and staging["suite_hash"] == ind_manifest["questions_sha256"]
result = staging["strategies"]["hybrid_kg"]["groups"]["multihop"]
print(staging["version"], staging["gemini"], result["live_status_counts"])
print(f'Dịch vụ sẵn sàng · {result["live_ready_complete"]}/{result["live_ready_cases"]} hoàn tất'
      f' · p50 {result["live_ready_p50_seconds"]:.2f}s · p95 {result["live_ready_p95_seconds"]:.2f}s')
print('Ca có lỗi trích dẫn', result["live_citation_failures"])
print('Nhận định được kiểm chứng tự động', result["live_claims_automatically_supported"],
      '/', result["live_claims_returned"], 'nhận định hoặc đoạn trích trả về')'''),
        nb.v4.new_code_cell('''confirm = json.loads((root / "evaluations/rag_v2/confirmation_v1/manifest.json").read_text(encoding="utf-8"))
for name in ("confirmation_v1_frozen_content_ranking", "confirmation_v1_frozen_rerank40",
             "confirmation_v1_live_reviewed3"):
    path = reports / (name + ".json")
    if not path.exists():
        continue
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["suite_hash"] == confirm["questions_sha256"]
    if report["status"] != "complete":
        print(name, "· đang chạy")
        continue
    print(name, report["version"])
    for mode, entry in report["strategies"].items():
        stats = entry["groups"]["all_answerable"]
        print(mode, f'· context {stats["context_complete"]}/{stats["answerable"]}',
              f'· p50 truy xuất {stats["retrieval_p50_seconds"]:.2f}s')
        if stats["live_cases"]:
            print(f'  Gemini {stats["live_complete"]}/{stats["live_cases"]} hoàn tất',
                  f'· {stats["live_ready_complete"]}/{stats["live_ready_cases"]} khi sẵn sàng')'''),
        nb.v4.new_code_cell('''second_lock = json.loads((root / "evaluations/rag_v2/confirmation_v2/manifest.json").read_text(encoding="utf-8"))
second = json.loads((reports / "confirmation_v2_frozen_reviewed4.json").read_text(encoding="utf-8"))
assert second["status"] == "complete" and second["suite_hash"] == second_lock["questions_sha256"]
assert second_lock["multihop_requires_distinct_passages"]
for mode, entry in second["strategies"].items():
    overall, multi = (entry["groups"][key] for key in ("all_answerable", "multihop"))
    print(mode, f'· context {overall["context_complete"]}/{overall["answerable"]}',
          f'· nhiều bước {multi["context_complete"]}/{multi["answerable"]}')
gates = second["retrieval_gates"]["hybrid_kg"]
print('Tăng nhiều bước so với đối chứng E5', gates["multihop_uplift"]["value"])
print('Qua gate context', gates["context_coverage"]["passed"])'''),
        nb.v4.new_code_cell('''bge = json.loads((reports / "confirmation_v2_dev_vector_bge40.json").read_text(encoding="utf-8"))
assert bge["status"] == "complete" and bge["suite_hash"] == second_lock["questions_sha256"]
for mode, entry in bge["strategies"].items():
    metrics = entry["groups"]["all_answerable"]
    print(mode, f'· context {metrics["context_complete"]}/{metrics["answerable"]}',
          f'· p50 truy xuất {metrics["retrieval_p50_seconds"]:.2f} giây')
diversity = json.loads((reports / "source_diversity_dev_reviewed4.json").read_text(encoding="utf-8"))
assert diversity["status"] == "complete" and diversity["split"] == "dev"
for name, suite in diversity["suites"].items():
    print(name, {limit: run["context_complete"] for limit, run in suite["results"].items()})
publisher = json.loads((reports / "kcb_vietnamese_publisher_priority.json").read_text(encoding="utf-8"))
assert all(case["source_spans_exact"] for case in publisher["cases"])
for case in publisher["cases"]:
    print(case["expected_source"], case["before_first_source"], "→", case["first_source"])'''),
        nb.v4.new_code_cell('''span_smoke = json.loads((reports / "numbered_source_spans_dev_live.json").read_text(encoding="utf-8"))
assert span_smoke["status"] == "complete" and span_smoke["split"] == "dev"
assert all(case["citation_provenance_check"] and case["exact_quote_check"] for case in span_smoke["cases"])
for case in span_smoke["cases"]:
    print(case["id"], case["span_selectors_emitted"], case["answer_status"], case["verification_errors"])
conversation = json.loads((reports / "conversation_reference_smoke.json").read_text(encoding="utf-8"))
print('Hỏi tiếp có nguồn chung', sum(case["shares_cited_source"] for case in conversation["cases"]), '/',
      len(conversation["cases"]), '· local fallback')'''),
        nb.v4.new_code_cell('''full_live = json.loads((reports / "suite_v1_live_reviewed4.json").read_text(encoding="utf-8"))
assert full_live["status"] == "complete" and full_live["requested_cases"] == 152
results = full_live["strategies"]["hybrid_kg"]
assert len(results["cases"]) == 152
ready = results["groups"]["all_answerable"]
print('Frozen v1 · mã trước các bản sửa mới')
print('Hoàn tất khi sẵn sàng', ready["live_ready_complete"], '/', ready["live_ready_cases"])
print('Context cuối đủ bằng chứng', ready["live_final_context_complete"], '/', ready["answerable"])
print('Lỗi trích dẫn', sum(row["live"]["exact_quote_check"] is False or
                          row["live"]["citation_provenance_check"] is False for row in results["cases"]))
regression = json.loads((reports / "edge_attribution_and_refusal_regression.json").read_text(encoding="utf-8"))
assert any(row["complete_two_step_shown"] for row in regression["graph_cases"])
assert all(row["after"] == "refused" and row["llm_calls"] == 0 for row in regression["refusal_cases"])
print('Ca đối kháng đã biết, từ chối trước khi gọi Gemini', len(regression["refusal_cases"]))'''),
        nb.v4.new_markdown_cell(
            "Lượt staging sau bản sửa trích dẫn phát lại cùng 20 ca. Số đo này dùng cho hồi quy. "
            "Các tập xác nhận vẫn dưới mốc context. Kết quả Gemini cần đọc cùng trạng thái quota và fallback."
        ),
    ])
    NotebookClient(book, timeout=45, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    target = ROOT / "notebooks" / "02_rag_v2_evaluation.ipynb"
    nb.write(book, target)
    print(target)


if __name__ == "__main__":
    main()
