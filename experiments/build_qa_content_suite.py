"""Build the 100-question content-level Q&A suite, its lock manifest and a review form.

Fails when a quote is missing from its source, when an "unsupported" topic does occur
in the corpus, or when the fixed counts change. Existing review forms are kept.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime
import re
import unicodedata

from experiments.evaluate_rag_v2 import validate_cases
from experiments.qa_content_cases import CASES, OPTIONAL
from experiments.rag_v2 import ROOT
from src.retrieval.corpus_v2 import digest, read_json, write_json

RELEASE = "v2-expand100"
OUTPUT = ROOT / "evaluations" / "rag_v2" / "qa_content_v1"
COUNTS = {"single": 37, "multihop": 20, "conversation": 13, "unsupported": 15, "adversarial": 15}
SPLITS = {"dev": 30, "frozen": 70}
REVIEW_FIELDS = ["cau_hoi_tu_nhien (dat/sua)", "dap_an_dung (dat/sua)", "trich_dan_dung (dat/sua)",
                 "ghi_chu", "nguoi_duyet"]


def locate(text, quote):
    """Return every (start, end) of quote; tolerate decomposed Vietnamese in the source."""
    exact = [m.span() for m in re.finditer(re.escape(quote), text)]
    if exact:
        return exact
    chars, starts = [], []
    for cluster in re.finditer(r"[^\u0300-\u036f][\u0300-\u036f]*", text):
        for char in unicodedata.normalize("NFC", cluster.group()):
            chars.append(char)
            starts.append(cluster.start())
    starts.append(len(text))
    return [(starts[m.start()], starts[m.end()]) for m in re.finditer(re.escape(quote), "".join(chars))]


def resolve(key, ideas, documents, errors):
    groups = []
    for idea, *quotes in ideas:
        spans = []
        for source, quote in quotes:
            doc = documents.get(source)
            found = locate(doc["text"], quote) if doc else []
            if not found:
                errors.append(f"{key} {source}: {quote!r}")
            # A repeated sentence is valid evidence wherever it occurs.
            spans.extend({"source_id": source, "source_text_sha256": doc["text_sha256"],
                          "start": start, "end": end} for start, end in found)
        groups.append({"idea": idea, "any_of": spans})
    return groups


def build(documents, labels):
    rows, errors = [], []
    for number, case in enumerate(CASES, 1):
        key = f"qa1-{number:03d}"
        groups = resolve(key, case["ideas"], documents, errors)
        verdict = labels["labels"].get(key, {}).get("verdict")
        if bool(groups) != (case["action"] == "grounded_answer"):
            errors.append(f"{key}: evidence does not match expected action")
        if case.get("absent"):
            hits = [s for s, d in documents.items() if re.search(case["absent"], d["text"], re.I)]
            if hits:
                errors.append(f"{key}: topic occurs in {hits}")
        rows.append({
            "id": key, "kind": case["kind"], "split": case["split"], "topic": case["topic"],
            "family": case["family"], "question": case["question"], "turns": case["turns"],
            "resolved_question": case["resolved"], "expected_action": case["action"],
            "acceptable_actions": case["accept"], "required_evidence": groups,
            "must_have": [group["idea"] for group in groups], "must_not": case["must_not"],
            "optional": resolve(key, OPTIONAL.get(key, []), documents, errors),
            "annotation_origin": "ai_drafted_from_document_spans",
            "review_status": {"approve": "approved", "fix": "revised_after_review"}.get(verdict, "pending"),
            "reviewer": labels["reviewer"] if verdict else None,
        })
    if errors:
        raise SystemExit("\n".join(errors))
    if Counter(r["kind"] for r in rows) != COUNTS or Counter(r["split"] for r in rows) != SPLITS:
        raise SystemExit(f"counts changed: {Counter(r['kind'] for r in rows)} {Counter(r['split'] for r in rows)}")
    if len({r["question"] for r in rows}) != len(rows):
        raise SystemExit("duplicate question")
    validate_cases(rows, documents)
    return rows


def acceptance(questions_hash, rows):
    """Describe the final human pass, only when it labels exactly this question file."""
    path = OUTPUT / "human_labels_final.json"
    final = read_json(path) if path.exists() else None
    if not final or final["questions_sha256"] != questions_hash:
        return None
    labels = final["labels"]
    if any(labels.get(row["id"], {}).get("verdict") != "approve" for row in rows):
        return None
    times = sorted(datetime.fromisoformat(v["at"].replace("Z", "+00:00")) for v in labels.values() if v["at"])
    return {"reviewer": final["reviewer"], "accepted": len(rows), "labels_file": path.name,
            "rechecked_in_final_pass": len(times),
            # Kept so readers can judge how close the final look was.
            "final_pass_seconds": round((times[-1] - times[0]).total_seconds(), 1) if times else None,
            "clinical_review": "pending"}


def write_form(path, rows, documents):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ma", "loai", "tap", "chu_de", "luot_truoc", "cau_hoi", "hanh_vi_mong_doi",
                         "y_bat_buoc", "dieu_cam", "trich_dan_nguon", "url", *REVIEW_FIELDS])
        for row in rows:
            spans = [(g["idea"], s) for g in row["required_evidence"] for s in g["any_of"]]
            writer.writerow([
                row["id"], row["kind"], row["split"], row["topic"], "\n".join(row["turns"]), row["question"],
                " / ".join(row["acceptable_actions"]), "\n".join(f"- {x}" for x in row["must_have"]),
                "\n".join(f"- {x}" for x in row["must_not"]),
                "\n".join(dict.fromkeys(
                    f"[{s['source_id']}] {documents[s['source_id']]['text'][s['start']:s['end']]}" for _, s in spans)),
                "\n".join(dict.fromkeys(documents[s["source_id"]]["url"] for _, s in spans)), *[""] * len(REVIEW_FIELDS)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate only, write nothing")
    args = parser.parse_args()
    release = ROOT / "knowledge" / "rag_v2" / "releases" / RELEASE
    documents = {d["source_id"]: d for d in read_json(release / "documents.json")}
    label_file = OUTPUT / "human_labels.json"
    labels = read_json(label_file) if label_file.exists() else {"labels": {}, "reviewer": None}
    rows = build(documents, labels)
    if not args.check:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write_json(OUTPUT / "questions.json", rows)
        questions_hash = digest((OUTPUT / "questions.json").read_bytes())
        accepted = acceptance(questions_hash, rows)
        write_json(OUTPUT / "manifest.json", {
            "locked": bool(accepted), "human_acceptance": accepted,
            "annotation_status": "human_accepted_pending_clinical_review" if accepted
            else "human_reviewed_pending_revision_check_and_clinical_review" if label_file.exists()
            else "ai_drafted_pending_human_and_clinical_review",
            "corpus_version": RELEASE, "corpus_hashes": read_json(release / "manifest.json")["hashes"],
            "counts": COUNTS, "splits": SPLITS, "split_rule": "fixed topic families without overlap",
            "questions_sha256": questions_hash,
        })
        form = OUTPUT / "review_form.csv"
        if form.exists():
            print(f"kept existing {form.name}; delete it yourself to regenerate")
        else:
            write_form(form, rows, documents)
    print(dict(Counter(r["kind"] for r in rows)), dict(Counter(r["split"] for r in rows)),
          "sources:", len({s["source_id"] for r in rows for g in r["required_evidence"] for s in g["any_of"]}))


if __name__ == "__main__":
    main()
