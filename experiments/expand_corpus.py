"""Grow the RAG v2 corpus from the declarative source registry.

fetch:  download every registry URL once into immutable snapshots (skips ones already saved).
append: extract, quality-gate and append the snapshots (plus the reviewed KCB pages) onto a base release.
The new release is verified but never activated here: activation changes frozen evaluations.
"""
from datetime import datetime, timezone
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.fetch_knowledge import fetch  # noqa: E402
from experiments.rag_v2 import KCB_SOURCES, V2, append_documents  # noqa: E402
from src.retrieval.corpus_v2 import (  # noqa: E402
    digest, load_release, mark_boilerplate, read_json, structured_document, write_json,
)
from src.retrieval.ingestion import SOURCE_REGISTRY  # noqa: E402

SNAPSHOTS = V2 / "expansion-sources"
KCB_SNAPSHOTS = V2 / "kcb-vi-sources"
MIN_PASSAGE_CHARS = 300


def registry_sources():
    return read_json(SOURCE_REGISTRY)["sources"]


def fetch_all(refresh=False):
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    failures = []
    for source in registry_sources():
        html_path = SNAPSHOTS / f"{source['source_id']}.html"
        if html_path.exists() and not refresh:
            continue
        try:
            final_url, raw, _ = fetch(source["url"])
            if final_url != source["url"]:
                raise ValueError(f"redirected to {final_url}; update the registry URL")
        except Exception as error:  # noqa: BLE001 - report every failing source, keep the rest
            failures.append((source["source_id"], str(error)))
            continue
        html_path.write_bytes(raw)
        write_json(SNAPSHOTS / f"{source['source_id']}.json", {
            **source, "retrieved_at": datetime.now(timezone.utc).isoformat(), "snapshot_sha256": digest(raw),
        })
    for source_id, error in failures:
        print(f"FAILED {source_id}: {error}")
    return failures


def passage_chars(document):
    return sum(len(block["text"]) for block in document["blocks"] if not block.get("boilerplate"))


def load_additions(existing):
    """Structured documents for every snapshot that passes the quality gates, in registry order."""
    seen_text = {doc["text_sha256"] for doc in existing}
    candidates = [(KCB_SNAPSHOTS, source_id) for source_id, _, _ in KCB_SOURCES]
    candidates += [(SNAPSHOTS, source["source_id"]) for source in registry_sources()]
    additions, rejected = [], []
    for folder, source_id in candidates:
        html_path = folder / f"{source_id}.html"
        if not html_path.exists():
            rejected.append((source_id, "no snapshot"))
            continue
        raw = html_path.read_bytes()
        source = read_json(folder / f"{source_id}.json")
        if digest(raw) != source["snapshot_sha256"]:
            raise ValueError(f"snapshot hash mismatch: {source_id}")
        try:
            document = mark_boilerplate(structured_document(raw, source))
        except ValueError as error:
            rejected.append((source_id, str(error)))
            continue
        if passage_chars(document) < MIN_PASSAGE_CHARS:
            rejected.append((source_id, f"only {passage_chars(document)} characters of content"))
        elif document["text_sha256"] in seen_text:
            rejected.append((source_id, "duplicate text of another source"))
        else:
            seen_text.add(document["text_sha256"])
            additions.append(document)
    return additions, rejected


def append(base, target, limit=None):
    manifest, documents, *_ = load_release(V2, base)
    additions, rejected = load_additions(documents)
    for source_id, reason in rejected:
        print(f"SKIPPED {source_id}: {reason}")
    if limit is not None:
        additions = additions[:max(0, limit - len(documents))]
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    return append_documents(base, target, manifest, additions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--refresh", action="store_true", help="Download again even if a snapshot exists")
    append_parser = commands.add_parser("append")
    append_parser.add_argument("base")
    append_parser.add_argument("target")
    append_parser.add_argument("--limit", type=int, help="Stop once the release holds this many documents")
    args = parser.parse_args()
    if args.command == "fetch":
        raise SystemExit(1 if fetch_all(args.refresh) else 0)
    manifest = append(args.base, args.target, args.limit)
    print({key: manifest[key] for key in ("version", "sources", "chunks", "relations")})


if __name__ == "__main__":
    main()
