"""Structured snapshots, provenance-linked assertions and immutable RAG releases."""

import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
from bs4 import BeautifulSoup

from src.retrieval.embedding import DIMENSION
from src.retrieval.graph import PREDICATES, compact
from src.retrieval.ingestion import KCB_DIABETES_HOST, validate_source_url


ARTIFACTS = {"documents.json", "chunks.json", "graph.json", "vectors.npy"}
SERVING_STATES = {"source_checked", "human_reviewed"}
# Section headings and leftover lines of Vietnamese pages whose HTML does not mark them, read by hand.
OUTLINES = Path(__file__).resolve().parents[2] / "knowledge" / "rag_v2" / "outlines.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())


def structured_document(snapshot, source):
    validate_source_url(source["url"])
    snapshot_hash = digest(snapshot)
    if source.get("snapshot_sha256", snapshot_hash) != snapshot_hash:
        raise ValueError("source snapshot hash mismatch")
    soup = BeautifulSoup(snapshot.decode("utf-8-sig"), "html.parser")
    for tag in soup.select("script,style,nav,footer,aside,noscript,[role=navigation]"):
        tag.decompose()
    kcb = urlsplit(source["url"]).hostname == KCB_DIABETES_HOST
    selector = ".box_container > .content" if kcb else "main, article, .sf-detail-body-wrapper, #main-content"
    article = soup.select_one(selector)
    if article is None:
        raise ValueError("snapshot has no article container")
    title_tag = article.find("h1") or (soup.title if kcb else soup.find("h1"))
    title = compact(title_tag.get_text(" ", strip=True)) if title_tag else source.get("title", source["source_id"])
    headings = {1: title}
    blocks = []
    cursor = 0
    break_marker = "\ufff0"
    if kcb:
        for tag in article.find_all("br"):
            tag.replace_with(break_marker)
    for tag in article.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table", "figcaption"]):
        if tag.find_parent(["li", "table", "p"]):
            continue
        text = compact(tag.get_text(" ", strip=True))
        if kcb and text.casefold().rstrip(" :") == "xem chi tiết tại":
            break
        if not text:
            continue
        if tag.name.startswith("h"):
            level = int(tag.name[1:])
            headings = {depth: name for depth, name in headings.items() if depth < level}
            headings[level] = text
            continue
        extra = {}
        if tag.name == "table":
            rows = [[compact(cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"], recursive=False)]
                    for row in tag.find_all("tr")]
            rows = [row for row in rows if row]
            caption = tag.find("caption")
            caption = compact(caption.get_text(" ", strip=True)) if caption else ""
            header = tag.find("tr")
            header = " | ".join(rows[0]) if rows and header and header.find("th") else ""
            extra = {"rows": rows, "caption": caption, "header": header}
            text = "\n".join(filter(None, [caption, *(" | ".join(row) for row in rows)])) or text
        pieces = text.split(break_marker) if kcb and tag.name == "p" else [text]
        for piece in filter(None, (part.strip() for part in pieces)):
            kind = "li" if kcb and piece.startswith(("– ", "- ", "• ")) else tag.name
            blocks.append({"kind": kind, "headings": list(headings.values()), "text": piece,
                           "start": cursor, "end": cursor + len(piece), **extra})
            cursor += len(piece) + 1
    if not blocks:
        raise ValueError("snapshot contains no article blocks")
    text = "\n".join(block["text"] for block in blocks)
    return {**source, "title": title, "snapshot_sha256": snapshot_hash, "text_sha256": digest(text.encode()),
            "text": text, "blocks": blocks}


LIST_ITEM = re.compile(r"\s*(?:[-–•+*]|(\d+|[a-zđ])[.)])\s")
SENTENCE_GAP = re.compile(r"(?<=[.!?…])[\"”’)\]]*\s+")
ABBREVIATION = re.compile(r"(?:^|[\s(.])(?:BS|ThS|TS|PGS|GS|DS|CKI|CKII|CK1|CK2|TP|Tp|Dr|Mr|Mrs|Ms|vs|al|No|Fig|e\.g|i\.e)\.$")
LONGEST_LEAD_IN = 80


def split_sentences(text):
    """Sentence spans. Abbreviations and list numbers such as "BS." or "1." do not end a sentence."""
    start = 0
    for gap in SENTENCE_GAP.finditer(text):
        before, following = text[start:gap.start()], text[gap.end():gap.end() + 1]
        if (ABBREVIATION.search(before) or re.fullmatch(r"\s*(\d+|[a-zđ])\.", before)
                or not (following.isupper() or following.isdigit() or following in tuple("\"“‘([-–•+"))):
            continue
        yield start, gap.start() + len(gap.group().rstrip())
        start = gap.end()
    if start < len(text):
        yield start, len(text)


def split_span(text, tokenize, maximum=340):
    words = list(re.finditer(r"\S+", text))
    start = 0
    while start < len(words):
        first = words[start].start()
        low, high = start + 1, len(words)
        last = start
        while low <= high:
            middle = (low + high) // 2
            if len(tokenize(text[first:words[middle - 1].end()])) <= maximum:
                last = middle
                low = middle + 1
            else:
                high = middle - 1
        if last == start:
            raise ValueError("document contains a word larger than the chunk token limit")
        yield first, words[last - 1].end()
        start = last


LANGUAGE_LABELS = {"english", "español", "espanol"}
TOC_MARKERS = {"in this section:", "on this page:"}
BOILERPLATE_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(on this page|in this section):?$",
    r"this content is provided as a service of the national institute",
    r"(the )?niddk would like to thank",
    r"this content is also available in",
    r"(the )?niddk conducts and supports clinical trials",
    r"the niddk and other components of the national institutes of health \(nih\) support and conduct research",
    r"clinical trials.{0,6}and other types of clinical studies",
    r"clinical trials are part of clinical research and at the heart",
    r"clinical trials that are currently open and are recruiting",
    r"find out if clinical (studies|trials) are right for you",
    r"watch a video of niddk director",
    r"you can (view a filtered list of|find) clinical studies .*clinicaltrials\.gov",
    # Bệnh viện Nội tiết Trung ương article footer and share bar.
    r"🏥 cơ sở ",
    r"📞 số máy tổng đài",
    r"website: https://benhviennoitiet\.vn/?$",
    r"chia sẻ:?$",
    # Cục Quản lý Khám, chữa bệnh programme footer.
    r"bài viết nằm trong chương trình đào tạo, cập nhật kiến thức",
))
REFERENCE_LIST = re.compile(r"tài liệu tham khảo\s*:?$", re.IGNORECASE)
# Whole sections that hold citations, link lists or comment forms rather than health content.
BOILERPLATE_SECTIONS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"references$",
    r"catalog of genes and diseases from omim$",
    r"scientific articles on pubmed$",
    r"genetic testing information$",
    r"patient support and advocacy resources$",
    r"clinical trials$",
    r"learn more about the genes associated with ",
    r"để lại một bình luận",
))


def mark_boilerplate(document):
    """Flag page chrome and promotional blocks. Text, offsets and hashes stay unchanged."""
    blocks = [{key: value for key, value in block.items() if key != "boilerplate"} for block in document["blocks"]]
    flagged = set()
    if blocks and blocks[0]["text"] == "Home":
        labels = []
        for index, block in enumerate(blocks):
            if block["kind"] != "li" or len(block["text"]) > 80:
                break
            if block["text"].casefold() in LANGUAGE_LABELS:
                labels.append(index)
        if labels:
            flagged.update(range(labels[-1] + 1))
    heading_names = {name.casefold() for block in blocks for name in block["headings"]}
    for index, block in enumerate(blocks):
        text = block["text"]
        if any(pattern.match(block["headings"][-1]) for pattern in BOILERPLATE_SECTIONS):
            flagged.add(index)
        if REFERENCE_LIST.match(text):
            for follower in range(index, len(blocks)):
                if blocks[follower]["headings"] != block["headings"]:
                    break
                flagged.add(follower)
        if any(pattern.match(text) for pattern in BOILERPLATE_PATTERNS):
            flagged.add(index)
            if text.casefold() in TOC_MARKERS:
                for follower in range(index + 1, len(blocks)):
                    if blocks[follower]["kind"] != "li" or blocks[follower]["text"].casefold() not in heading_names:
                        break
                    flagged.add(follower)
            elif text.casefold().startswith("this content is also available in"):
                for follower in range(index + 1, len(blocks)):
                    if blocks[follower]["kind"] != "li" or len(blocks[follower]["text"]) > 30:
                        break
                    flagged.add(follower)
    for index in flagged:
        blocks[index]["boilerplate"] = True
    return {**document, "blocks": blocks}


def apply_outlines(documents, outlines):
    """Mark reviewed section headings and leftover lines. Text, offsets and hashes stay unchanged."""
    marked = []
    for document in documents:
        outline = outlines.get(document["source_id"])
        if outline is None:
            marked.append(document)
            continue
        blocks = [{key: value for key, value in block.items() if key not in {"outline", "heading_line"}}
                  for block in document["blocks"]]
        entries = {entry["block"]: entry for entry in outline["headings"]}
        noise = {entry["block"]: entry for entry in outline["noise"]}
        if outline["text_sha256"] != document["text_sha256"] or any(
                not 0 <= index < len(blocks) or not blocks[index]["text"].startswith(entry["text"])
                for group in (entries, noise) for index, entry in group.items()):
            raise ValueError(f"outline does not match the document: {document['source_id']}")
        path, section = [], None
        for index, block in enumerate(blocks):
            if block["headings"] != section:
                path, section = [], block["headings"]
            entry = entries.get(index)
            if entry:
                path = path[:max(entry["level"] - 1, 0)]
                if entry["level"]:
                    path = [*path, block["text"]]
                    block["heading_line"] = True
            if path:
                block["outline"] = path
            if index in noise:
                block["boilerplate"] = True
        marked.append({**document, "blocks": blocks})
    return marked


def section_path(block):
    return [*block["headings"], *block.get("outline", ())]


def section_units(blocks, tokenize, maximum):
    """The smallest pieces of a section a passage may hold, each with what cutting before it would break."""
    units = []
    lead_in, marker, previous = None, None, None
    for block in blocks:
        text = block["text"]
        numbered = LIST_ITEM.match(text)
        item = block["kind"] == "li" or bool(numbered)
        value = numbered and numbered[1]
        following = value and marker and (
            int(value) == int(marker) + 1 if value.isdigit() and marker.isdigit()
            else not value.isdigit() and not marker.isdigit() and ord(value) == ord(marker) + 1)
        introduced = previous is not None and not following and not previous.get("heading_line") and (
            previous["text"].rstrip().endswith(":")
            or item and previous["kind"] == "p" and not re.search(r"[.!?…:;”\")\]]$", previous["text"].rstrip()))
        continues = False
        if item:
            if introduced:
                lead_in = previous["text"]
            elif following or previous is not None and (previous["kind"] == "li" or LIST_ITEM.match(previous["text"])):
                continues = lead_in is not None
            else:
                lead_in = None
            marker = value or marker
        broken = (previous is not None and not item and previous["kind"] == block["kind"] == "p"
                  and not previous.get("heading_line") and re.search(r"[\w,%]$", previous["text"].rstrip())
                  and (text[:1].islower() or text[:1].isdigit()))
        attached = bool(introduced or broken or previous is not None and previous.get("heading_line"))
        spans = [(0, len(text))]
        header = block.get("header", "")
        if len(tokenize(text)) > maximum:
            if block["kind"] == "table":
                spans = [match.span() for match in re.finditer(r"[^\n]+", text)]
            else:
                spans = list(split_sentences(text))
            spans = [(first + start, first + end) for first, last in spans
                     for start, end in split_span(text[first:last], tokenize, maximum)]
        for index, (first, last) in enumerate(spans):
            units.append({
                "start": block["start"] + first, "end": block["start"] + last,
                "attached": attached if not index else bool(header) and header in text[spans[index - 1][0]:spans[index - 1][1]],
                "divides_list": continues and not index,
                "repeat": header if index else lead_in if continues else "",
            })
        if not item and not (block["kind"] == "p" and lead_in is not None):
            lead_in = marker = None
        previous = block
    return units


def pack_units(units, text, tokenize, maximum, room):
    """Fewest passages within the limits, avoiding cuts that part a lead-in, a broken line or a list; then even sizes."""
    count = lru_cache(maxsize=None)(lambda first, last: len(tokenize(text[units[first]["start"]:units[last]["end"]])))
    repeats = []
    for index, unit in enumerate(units):
        size = len(tokenize(unit["repeat"])) if unit["repeat"] else 0
        table = "|" in unit["repeat"]
        repeats.append(size if size and (table or size <= LONGEST_LEAD_IN) and count(index, index) + size <= room else 0)
    best = [((0, 0, 0, 0), None)] + [None] * len(units)
    for last in range(len(units)):
        for first in range(last, -1, -1):
            size = count(first, last)
            if size > min(maximum, room - repeats[first]) and first != last:
                break
            unit = units[first]
            cost = (int(bool(first) and unit["attached"]), 1, int(bool(first) and unit["divides_list"]), size * size)
            total = tuple(map(sum, zip(best[first][0], cost)))
            if best[last + 1] is None or total < best[last + 1][0]:
                best[last + 1] = (total, first)
    passages = []
    stop = len(units)
    while stop:
        first = best[stop][1]
        passages.append((units[first]["start"], units[stop - 1]["end"], units[first]["repeat"] if first and repeats[first] else ""))
        stop = first
    return passages[::-1]


def chunk_document(document, tokenize, maximum=340, capacity=460):
    """One passage per section; a longer section is cut between its paragraphs, list items, rows or sentences."""
    groups = []
    skipped = False
    for block in document["blocks"]:
        if block.get("boilerplate"):
            skipped = True
            continue
        last = groups[-1][-1] if groups else None
        if (last and not skipped and last["kind"] != "table" and block["kind"] != "table"
                and last.get("pdf_page") == block.get("pdf_page")
                and (section_path(last) == section_path(block)
                     or all(item.get("heading_line") for item in groups[-1])
                     and section_path(block)[:len(section_path(last))] == section_path(last))):
            groups[-1].append(block)
        else:
            groups.append([block])
        skipped = False
    source_id = document["source_id"]
    title = compact(document["title"].replace("\ufff0", " "))
    for group in groups:
        parent_start, parent_end = group[0]["start"], group[-1]["end"]
        heading = compact(" › ".join(section_path(group[-1])).replace("\ufff0", " "))
        room = capacity - len(tokenize(title + "\n" + heading + "\n"))
        limit = min(maximum, room - len(tokenize(group[0].get("header", ""))))
        if limit < 32 <= maximum:
            raise ValueError("table header or heading leaves insufficient passage capacity")
        if len(tokenize(document["text"][parent_start:parent_end])) <= limit:
            passages = [(parent_start, parent_end, "")]
        else:
            passages = pack_units(section_units(group, tokenize, limit), document["text"], tokenize, limit, room)
        for start, end, repeat in passages:
            text = document["text"][start:end]
            yield {
                "chunk_id": f"{source_id}:{start}:{digest(text.encode())[:16]}",
                "source_id": source_id, "title": title, "heading": heading,
                "publisher": document["publisher"], "url": document["url"], "text": text,
                "start": start, "end": end, "parent_start": parent_start, "parent_end": parent_end,
                "source_text_sha256": document["text_sha256"], "snapshot_sha256": document["snapshot_sha256"],
                "context_prefix": repeat,
                **({"pdf_page": group[0]["pdf_page"]} if "pdf_page" in group[0] else {}),
            }


def evidence_graph(documents, curation):
    by_source = {doc["source_id"]: doc for doc in documents}
    concept_ids = {concept["id"] for concept in curation["concepts"]}
    if len(concept_ids) != len(curation["concepts"]):
        raise ValueError("duplicate graph concept ID")
    assertions = defaultdict(list)
    rejected = []
    for head, predicate, tail, source_id, heading, quote in curation["rules"]:
        if head not in concept_ids or tail not in concept_ids or predicate not in PREDICATES:
            raise ValueError("invalid curated graph assertion")
        document = by_source[source_id]
        matches = []
        for block in document["blocks"]:
            if heading not in block["headings"]:
                continue
            match = re.search(re.escape(compact(quote)), block["text"], re.IGNORECASE)
            if match:
                start = block["start"] + match.start()
                matches.append({
                    "source_id": source_id, "url": document["url"], "heading": heading,
                    "start": start, "end": start + len(match[0]), "quote": match[0],
                    "context_start": block["start"], "context_end": block["end"],
                    "source_text_sha256": document["text_sha256"], "snapshot_sha256": document["snapshot_sha256"],
                })
        if not matches:
            rejected.append({"head": head, "predicate": predicate, "tail": tail, "source_id": source_id,
                             "review_status": "rejected", "reason": "missing_exact_source_span"})
            continue
        if predicate == "ASSESSED_BY":
            predicate = "ESTIMATES_RISK" if tail == "waist" else "SUPPORTS_DIAGNOSTIC_ASSESSMENT"
        elif predicate == "PREVENTED_BY":
            predicate = "RISK_REDUCED_BY"
        assertions[head, predicate, tail].extend(matches)
    relations = [
        {"id": "rel_" + digest("|".join(key).encode())[:20], "head": key[0], "predicate": key[1], "tail": key[2],
         "direction": "outgoing", "condition": None, "population": None, "modality": "source_dependent",
         "review_status": "source_checked", "verification_method": "curated_exact_source_span",
         "evidence": evidence}
        for key, evidence in assertions.items()
    ]
    return {"schema_version": 2, "concepts": curation["concepts"], "relations": relations,
            "rejected": rejected, "clinical_human_review": "not_performed"}


def release_path(root, version):
    if not isinstance(version, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", version):
        raise ValueError("invalid corpus version")
    return Path(root) / "releases" / version


def passage_text(chunk):
    return "\n".join(filter(None, [chunk["title"], chunk["heading"], chunk["context_prefix"], chunk["text"]]))


def build_release(root, version, documents, curation, encoder, tokenize, embedding_manifest=None):
    if release_path(root, version).exists():
        raise FileExistsError(version)
    chunks = [chunk for document in documents for chunk in chunk_document(document, tokenize)]
    if not chunks:
        raise ValueError("empty corpus")
    graph = evidence_graph(documents, curation)
    # Map exact graph spans to retrievable chunks. Keep only the actual supporting passages.
    by_source = defaultdict(list)
    for chunk in chunks:
        by_source[chunk["source_id"]].append(chunk)
    for relation in graph["relations"]:
        for evidence in relation["evidence"]:
            evidence["chunk_ids"] = [c["chunk_id"] for c in by_source[evidence["source_id"]]
                                     if c["start"] < evidence["end"] and c["end"] > evidence["start"]]
    vectors = encoder.passages([passage_text(chunk) for chunk in chunks])
    return save_release(root, version, documents, chunks, graph, vectors, embedding_manifest)


def append_sources(root, base, target, additions, encoder, tokenize):
    manifest, documents, chunks, graph, vectors = load_release(root, base)
    if release_path(root, target).exists():
        raise FileExistsError(target)
    combined = documents + additions
    if not additions or any(len({doc[key] for doc in combined}) != len(combined) for key in ("source_id", "url")):
        raise ValueError("source additions must have unique identifiers and URLs")
    new_chunks = [chunk for document in additions for chunk in chunk_document(document, tokenize)]
    if {chunk["source_id"] for chunk in new_chunks} != {doc["source_id"] for doc in additions}:
        raise ValueError("each added document needs retrievable passages")
    appended = encoder.passages([passage_text(chunk) for chunk in new_chunks])
    return save_release(root, target, combined, chunks + new_chunks, graph,
                        np.concatenate((vectors, appended)), manifest["embedding"])


def rechunk_release(root, base, target, encoder, tokenize, outlines=None, embedding_manifest=None):
    """Rebuild passages by section, without page chrome, while keeping document text, spans and graph intact.

    Passing `embedding_manifest` moves the release to that model, so every passage is encoded again.
    """
    manifest, documents, chunks, graph, vectors = load_release(root, base)
    if release_path(root, target).exists():
        raise FileExistsError(target)
    originals = documents
    documents = apply_outlines([mark_boilerplate(document) for document in documents], outlines or {})
    if any(old["text"] != new["text"] or old["text_sha256"] != new["text_sha256"]
           for old, new in zip(originals, documents)):
        raise ValueError("boilerplate marking must not change document text")
    new_chunks = [chunk for document in documents for chunk in chunk_document(document, tokenize)]
    if {chunk["source_id"] for chunk in new_chunks} != {document["source_id"] for document in documents}:
        raise ValueError("each document needs retrievable passages")
    embedding_manifest = embedding_manifest or manifest["embedding"]
    previous = {}
    if embedding_manifest == manifest["embedding"]:
        previous = {chunk["chunk_id"]: (index, passage_text(chunk)) for index, chunk in enumerate(chunks)}
    kept = {}
    missing = []
    for index, chunk in enumerate(new_chunks):
        old = previous.get(chunk["chunk_id"])
        if old and old[1] == passage_text(chunk):
            kept[index] = vectors[old[0]]
        else:
            missing.append(index)
    if missing:
        kept.update(zip(missing, encoder.passages([passage_text(new_chunks[index]) for index in missing])))
    new_vectors = np.stack([kept[index] for index in range(len(new_chunks))])
    graph = json.loads(json.dumps(graph))
    by_source = defaultdict(list)
    for chunk in new_chunks:
        by_source[chunk["source_id"]].append(chunk)
    for relation in graph["relations"]:
        for evidence in relation["evidence"]:
            evidence["chunk_ids"] = [chunk["chunk_id"] for chunk in by_source[evidence["source_id"]]
                                     if chunk["start"] < evidence["end"] and chunk["end"] > evidence["start"]]
            if not evidence["chunk_ids"]:
                raise ValueError("graph evidence fell outside every retrievable passage")
    return save_release(root, target, documents, new_chunks, graph, new_vectors, embedding_manifest)


def save_release(root, version, documents, chunks, graph, vectors, embedding_manifest):
    destination = release_path(root, version)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".staging-", dir=destination.parent) as staging:
        directory = Path(staging) / version
        directory.mkdir()
        write_json(directory / "documents.json", documents)
        write_json(directory / "chunks.json", chunks)
        write_json(directory / "graph.json", graph)
        np.save(directory / "vectors.npy", vectors, allow_pickle=False)
        manifest = {
            "schema_version": 2, "version": version, "sources": len(documents), "chunks": len(chunks),
            "relations": len(graph["relations"]), "embedding": embedding_manifest,
            "hashes": {name: digest((directory / name).read_bytes()) for name in ARTIFACTS},
        }
        write_json(directory / "manifest.json", manifest)
        verify_release(directory, version)
        directory.rename(destination)
    return manifest


def verify_release(directory, version):
    manifest = read_json(directory / "manifest.json")
    if (manifest["schema_version"] != 2 or manifest["version"] != version
            or set(manifest["hashes"]) != ARTIFACTS):
        raise ValueError("invalid corpus manifest")
    for name, expected in manifest["hashes"].items():
        if digest((directory / name).read_bytes()) != expected:
            raise ValueError(f"corpus artifact hash mismatch: {name}")
    documents = read_json(directory / "documents.json")
    chunks = read_json(directory / "chunks.json")
    graph = read_json(directory / "graph.json")
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    dimension = (manifest["embedding"] or {}).get("dimension", DIMENSION)
    if (vectors.shape != (len(chunks), dimension) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=.01)):
        raise ValueError("invalid corpus vectors")
    by_source = {doc["source_id"]: doc for doc in documents}
    by_chunk = {chunk["chunk_id"]: chunk for chunk in chunks}
    if (len(by_source) != len(documents) or len(by_chunk) != len(chunks)
            or (len(documents), len(chunks), len(graph["relations"]))
            != (manifest["sources"], manifest["chunks"], manifest["relations"])):
        raise ValueError("corpus identifiers or counts mismatch")
    for doc in documents:
        validate_source_url(doc["url"])
        if digest(doc["text"].encode()) != doc["text_sha256"]:
            raise ValueError("document text hash mismatch")
    for chunk in chunks:
        doc = by_source[chunk["source_id"]]
        if (doc["text"][chunk["start"]:chunk["end"]] != chunk["text"]
                or chunk["url"] != doc["url"] or chunk["source_text_sha256"] != doc["text_sha256"]):
            raise ValueError("chunk source span mismatch")
        if doc.get("source_format") == "pdf":
            page = chunk.get("pdf_page")
            blocks = [block for block in doc["blocks"]
                      if block["start"] < chunk["end"] and chunk["start"] < block["end"]]
            if (type(page) is not int or not 1 <= page <= doc["pdf_pages"] or not blocks
                    or any(block["pdf_page"] != page for block in blocks)):
                raise ValueError("chunk PDF page mismatch")
    for relation in graph["relations"]:
        if (relation["review_status"] not in SERVING_STATES or not relation["evidence"]
                or relation.get("polarity", "affirmed") not in {"affirmed", "negated"}):
            raise ValueError("unverified or empty graph relation")
        for evidence in relation["evidence"]:
            doc = by_source[evidence["source_id"]]
            if (doc["text"][evidence["start"]:evidence["end"]] != evidence["quote"]
                    or evidence["url"] != doc["url"] or evidence["source_text_sha256"] != doc["text_sha256"]
                    or evidence["snapshot_sha256"] != doc["snapshot_sha256"] or not evidence["chunk_ids"]
                    or any(by_chunk[key]["source_id"] != doc["source_id"] for key in evidence["chunk_ids"])):
                raise ValueError("graph source span mismatch")
    return manifest, documents, chunks, graph, vectors


def activate(root, version=None, *, rollback=False):
    root = Path(root)
    pointer = root / "active.json"
    current = read_json(pointer) if pointer.exists() else {}
    if rollback:
        version = current.get("previous")
        if not version:
            raise ValueError("no previous corpus version")
    directory = release_path(root, version)
    verify_release(directory, version)
    if current.get("version") == version:
        return
    temporary = root / f".active-{uuid4().hex}.json"
    try:
        write_json(temporary, {"version": version, "previous": current.get("version"),
                               "manifest_sha256": digest((directory / "manifest.json").read_bytes())})
        temporary.replace(pointer)
    finally:
        temporary.unlink(missing_ok=True)


def load_release(root, version=None):
    if version is not None:
        return verify_release(release_path(root, version), version)
    active = read_json(Path(root) / "active.json")
    directory = release_path(root, active["version"])
    if digest((directory / "manifest.json").read_bytes()) != active["manifest_sha256"]:
        raise ValueError("active corpus manifest hash mismatch")
    return verify_release(directory, active["version"])
