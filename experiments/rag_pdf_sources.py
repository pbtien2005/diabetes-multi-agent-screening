"""Prepare the curated PDF sources used by the local diabetes RAG corpus."""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from src.retrieval.corpus_v2 import digest, read_json, write_json
from src.retrieval.graph import compact
from src.retrieval.ingestion import WHO_HEARTS_D_PDF, validate_source_url


PDF_SOURCES = (
    {
        "source_id": "who_hearts_d_pdf",
        "url": WHO_HEARTS_D_PDF,
        "publication_url": "https://www.who.int/publications/i/item/who-ucn-ncd-20.1",
        "title": "HEARTS-D: Diagnosis and management of type 2 diabetes",
        "publisher": "WHO",
        "published_at": "2020-04-22",
        "snapshot_sha256": "71b216b19a227e73e0e624274974571a3530e30a0db37a3d10b6d179eefac008",
        "topics": ["risk", "symptoms", "diagnosis"],
        "rights": {"license": "CC BY-NC-SA 3.0 IGO", "license_url": "https://creativecommons.org/licenses/by-nc-sa/3.0/igo/"},
    },
    {
        "source_id": "cdc_prevention_pdf",
        "url": "https://www.cdc.gov/diabetes/pdfs/prevent/On-your-way-to-preventing-type-2-diabetes.pdf",
        "title": "On Your Way to Preventing Type 2 Diabetes",
        "publisher": "CDC",
        "snapshot_sha256": "833666d85f6ed2cb4c5b22b6c9bebf11b0cbc14effd6d669b57ac45c64b61636",
        "topics": ["risk", "prediabetes", "prevention"],
        "rights": {"policy_url": "https://www.cdc.gov/other/agencymaterials.html"},
    },
)

# (PDF page, section label, inclusive start, exclusive end). Page numbers are
# one-based file positions. Markers select prose in the pinned PDFs without
# ingesting adjacent tables, worksheets or clinical treatment protocols.
EXCERPTS = {
    "who_hearts_d_pdf": (
        (9, "Risk factors for type 2 diabetes", "Risk factors for type 2 diabetes", "The most common type"),
        (12, "Clinical manifestations", "However, symptoms in T2DM", "Type 1 diabetes is more likely"),
        (13, "Diagnostic criteria for diabetes", "Diagnosis of diabetes is based", "Table 3 Diagnostic criteria for diabetes"),
        (13, "Confirming diagnosis in people without symptoms", "In asymptomatic people", "• If plasma glucose"),
    ),
    "cdc_prevention_pdf": (
        (2, "Follow-up after a high risk test result", "If your result shows", "Y ou can find"),
        (6, "A1C test for prediabetes and diabetes", "What is HbA1C?", "Here’s an example"),
        (7, "Nutrition plan for healthier eating", "Your plan only needs two key ingredients", "Eat well."),
        (12, "Physical activity goals", "There are lots of ways to get moving", "Goals Number of days"),
    ),
}

MAX_PDF_BYTES = 12 * 1024 * 1024


def structured_pdf(snapshot, source):
    from pypdf import PdfReader

    validate_source_url(source["url"])
    if not snapshot.startswith(b"%PDF-") or len(snapshot) > MAX_PDF_BYTES:
        raise ValueError("invalid PDF snapshot")
    if digest(snapshot) != source["snapshot_sha256"]:
        raise ValueError("PDF snapshot hash mismatch")
    reader = PdfReader(BytesIO(snapshot))
    if reader.is_encrypted:
        raise ValueError("encrypted PDF snapshot")
    blocks = []
    cursor = 0
    for page, heading, first, last in EXCERPTS[source["source_id"]]:
        raw = compact(reader.pages[page - 1].extract_text())
        start = raw.find(first)
        end = raw.find(last, start + len(first))
        if start < 0 or end < 0:
            raise ValueError(f"PDF excerpt markers not found on page {page}")
        body = raw[start:end].strip()
        blocks.append({"kind": "p", "headings": [heading], "text": body, "start": cursor,
                       "end": cursor + len(body), "pdf_page": page})
        cursor += len(body) + 1
    text = "\n".join(block["text"] for block in blocks)
    return {**source, "source_format": "pdf", "language": "en", "pdf_pages": len(reader.pages),
            "text_sha256": digest(text.encode()), "text": text, "blocks": blocks}


def fetch_pdf_sources(destination):
    import requests

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        load_pdf_sources(destination)
        return
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / destination.name
        staging.mkdir()
        for source in PDF_SOURCES:
            url = source["url"]
            validate_source_url(url)
            headers = {"Accept": "application/pdf", "User-Agent": "curl/8.16.0"}
            with requests.get(url, headers=headers, timeout=25, allow_redirects=False, stream=True) as response:
                response.raise_for_status()
                if response.status_code != 200:
                    raise ValueError("unexpected PDF download response")
                snapshot = bytearray()
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    snapshot.extend(chunk)
                    if len(snapshot) > MAX_PDF_BYTES:
                        raise ValueError("PDF download exceeds the preparation size limit")
            structured_pdf(snapshot, source)
            (staging / f'{source["source_id"]}.pdf').write_bytes(snapshot)
        write_json(staging / "capture.json", {"retrieved_at": datetime.now(timezone.utc).isoformat()})
        staging.rename(destination)


def load_pdf_sources(directory):
    capture = read_json(directory / "capture.json")
    return [structured_pdf((directory / f'{source["source_id"]}.pdf').read_bytes(),
                           {**source, "retrieved_at": capture["retrieved_at"]})
            for source in PDF_SOURCES]
