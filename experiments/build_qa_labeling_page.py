"""Render the content Q&A suite as one self-contained offline labeling page."""

import json

from experiments.build_qa_content_suite import OUTPUT, RELEASE
from experiments.rag_v2 import ROOT
from src.retrieval.corpus_v2 import digest, read_json

CONTEXT = 220


def source_view(doc, span):
    text, start, end = doc["text"], span["start"], span["end"]
    left, right = max(0, start - CONTEXT), min(len(text), end + CONTEXT)
    # Trim to whole words so the excerpt stays readable.
    while left and left < start and not text[left - 1].isspace():
        left += 1
    while right < len(text) and right > end and not text[right].isspace():
        right -= 1
    return {"before": ("… " if left else "") + text[left:start], "quote": text[start:end],
            "after": text[end:right] + (" …" if right < len(text) else ""),
            "title": doc["title"], "url": doc["url"], "language": doc["language"]}


def main():
    questions = OUTPUT / "questions.json"
    documents = {d["source_id"]: d for d in read_json(
        ROOT / "knowledge" / "rag_v2" / "releases" / RELEASE / "documents.json")}
    # Optional second opinion: shown as a hint, never as a human label.
    review_path, reviews = OUTPUT / "ai_review.json", {}
    if review_path.exists():
        review = read_json(review_path)
        if review["questions_sha256"] == digest(questions.read_bytes()):
            reviews = review["reviews"]
        else:
            print("ai_review.json belongs to another question version; hints omitted")
    label_path = OUTPUT / "human_labels.json"
    previous = read_json(label_path) if label_path.exists() else {"labels": {}, "reviewer": ""}
    cases = []
    for row in read_json(questions):
        ideas = [{"idea": g["idea"], "sources": [source_view(documents[s["source_id"]], s) for s in g["any_of"]]}
                 for g in row["required_evidence"]]
        old = previous["labels"].get(row["id"])
        request = [*old["bad"].values(), old["question"], old["note"]] if old else []
        cases.append({**{k: row[k] for k in ("id", "kind", "split", "topic", "question", "turns", "must_not")},
                      "actions": row["acceptable_actions"], "ideas": ideas, "ai": reviews.get(row["id"]),
                      "status": row["review_status"], "optional": [g["idea"] for g in row["optional"]],
                      "request": [text for text in request if text]})
    data = json.dumps({"sha": digest(questions.read_bytes()), "reviewer": previous["reviewer"], "cases": cases}, ensure_ascii=False)
    template = (ROOT / "experiments" / "qa_labeling_template.html").read_text(encoding="utf-8")
    page = OUTPUT / "labeling.html"
    page.write_text(template.replace("__DATA__", data.replace("<", "\\u003c")), encoding="utf-8", newline="\n")
    print(page.relative_to(ROOT), page.stat().st_size)


if __name__ == "__main__":
    main()
