"""Re-lock a RAG v2 benchmark suite to a cleaned release without changing its questions.

The questions and their source spans stay byte-identical. Only the corpus lock changes, so the
result is a regression check on a data change and not a fresh frozen benchmark.
"""

import argparse
import json
from pathlib import Path

from src.retrieval.corpus_v2 import digest, load_release, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "knowledge" / "rag_v2"


def spans(node):
    if isinstance(node, dict):
        if {"source_id", "start", "end", "source_text_sha256"} <= node.keys():
            yield node
        for value in node.values():
            yield from spans(value)
    elif isinstance(node, list):
        for value in node:
            yield from spans(value)


def check_spans(questions, documents, chunks):
    by_source = {doc["source_id"]: doc for doc in documents}
    problems = []
    total = 0
    for question in questions:
        for span in spans(question):
            total += 1
            document = by_source.get(span["source_id"])
            if document is None or document["text_sha256"] != span["source_text_sha256"]:
                problems.append((question["id"], span["source_id"], "document missing or text changed"))
            elif not any(chunk["source_id"] == span["source_id"] and chunk["start"] < span["end"]
                         and span["start"] < chunk["end"] for chunk in chunks):
                problems.append((question["id"], span["source_id"], "span has no retrievable chunk"))
    return total, problems


def relock(suite, release, output, root=V2):
    suite, output = Path(suite), Path(output)
    if output.exists():
        raise FileExistsError(output)
    lock = read_json(suite / "manifest.json")
    question_bytes = (suite / "questions.json").read_bytes()
    if digest(question_bytes) != lock["questions_sha256"]:
        raise ValueError("source suite question hash mismatch")
    manifest, documents, chunks, _, _ = load_release(root, release)
    questions = json.loads(question_bytes)
    total, problems = check_spans(questions, documents, chunks)
    if problems:
        raise ValueError(f"{len(problems)} of {total} source spans no longer resolve: {problems[:5]}")
    output.mkdir(parents=True)
    (output / "questions.json").write_bytes(question_bytes)
    write_json(output / "manifest.json", {
        **lock, "corpus_version": release, "corpus_hashes": manifest["hashes"],
        "annotation_status": "relocked_regression_not_a_fresh_frozen_set",
        "relocked_from": {"suite": suite.name, "corpus_version": lock["corpus_version"],
                          "corpus_hashes": lock["corpus_hashes"], "annotation_status": lock["annotation_status"]},
    })
    return {"suite": output.name, "release": release, "questions": len(questions), "source_spans": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(relock(args.suite, args.release, args.output)))


if __name__ == "__main__":
    main()
