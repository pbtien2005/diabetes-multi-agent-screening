"""Download a fixed allowlisted corpus; no user-supplied URLs or runtime web search."""
from datetime import datetime,timezone
import argparse
import json
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import UnicodeDammit

from src.retrieval.ingestion import extract_document,validate_source_url
from src.prediction.registry import file_hash

ROOT=Path(__file__).resolve().parents[1]
SOURCES=ROOT/"knowledge/sources"


def fetch(url):
    for _ in range(4):
        validate_source_url(url)
        response=requests.get(url,timeout=25,allow_redirects=False,
                              headers={"User-Agent":"DiabetesResearchDemo/0.1 (academic corpus preparation)"})
        if response.status_code in [301,302,303,307,308]:
            url=urljoin(url,response.headers["Location"])
            continue
        response.raise_for_status()
        if "html" not in response.headers.get("content-type","").lower():
            raise ValueError("source is not an HTML article")
        try:
            text=response.content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text=UnicodeDammit(response.content,is_html=True).unicode_markup
            if text is None: raise ValueError("source encoding could not be decoded")
        return url,response.content,text
    raise ValueError("too many source redirects")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--offline",action="store_true",help="Re-extract immutable cached snapshots without network")
    parser.add_argument("--reference-inventory", type=Path,
                        help="Fetch only indexed reference sources and require their canonical text hashes")
    args=parser.parse_args()
    (SOURCES/"snapshots").mkdir(exist_ok=True)
    (SOURCES/"documents").mkdir(exist_ok=True)
    manifest=json.loads((SOURCES/"manifest.json").read_text(encoding="utf-8"))
    sources = manifest["sources"]
    expected = {}
    if args.reference_inventory:
        inventory = json.loads(args.reference_inventory.read_text(encoding="utf-8"))
        expected = {row["source_id"]: row["source_text_sha256"]
                    for row in inventory["sources"] if row["indexed"]}
        sources = [row for row in sources if row["source_id"] in expected]
        if not expected or len(sources) != len(expected):
            raise ValueError("reference inventory does not match the declared sources")
    audit=[]
    for source in sources:
        source_id=source["source_id"]
        raw_path=SOURCES/"snapshots"/f"{source_id}.html"
        document_path=SOURCES/"documents"/f"{source_id}.json"
        if raw_path.exists() and document_path.exists():
            old=json.loads(document_path.read_text(encoding="utf-8"))
            if old["requested_url"]!=source["url"] or old["snapshot_sha256"]!=file_hash(raw_path):
                raise RuntimeError("cached source changed; create a new corpus version")
            if old.get("extraction_version")!="html_utf8_v2":
                old.update(extract_document(raw_path.read_bytes(),source_id,old["url"]))
                old["extraction_version"]="html_utf8_v2"
                document_path.write_text(json.dumps(old,ensure_ascii=False,indent=2),encoding="utf-8")
            if expected and old["text_sha256"] != expected[source_id]:
                raise ValueError(f"cached source text differs from the reference: {source_id}")
            audit.append({"source_id":source_id,"status":"cached","title":old["title"]})
            continue
        if args.offline:
            audit.append({"source_id":source_id,"status":"missing_snapshot"})
            continue
        try:
            url,raw,html=fetch(source["url"])
            document=extract_document(html,source_id,url)
            if expected and document["text_sha256"] != expected[source_id]:
                raise ValueError("downloaded source text differs from the reference")
            raw_path.write_bytes(raw)
            document.update({"publisher":source["publisher"],"requested_url":source["url"],
                             "retrieved_at":datetime.now(timezone.utc).isoformat(),
                             "snapshot_sha256":file_hash(raw_path),
                             "extraction_version":"html_utf8_v2",
                             "redistribution_status":"review_required"})
            document_path.write_text(json.dumps(document,ensure_ascii=False,indent=2),encoding="utf-8")
            audit.append({"source_id":source_id,"status":"downloaded","title":document["title"],
                          "sections":len(document["sections"]),"url":url})
            print("FETCHED",source_id,len(document["sections"]),flush=True)
        except (requests.RequestException,ValueError,KeyError) as exc:
            audit.append({"source_id":source_id,"status":"failed","error_type":type(exc).__name__})
            print("FAILED",source_id,type(exc).__name__,flush=True)
    output=ROOT/"reports/knowledge_ingestion"
    output.mkdir(parents=True, exist_ok=True)
    (output/"fetch_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print("FETCH_SUMMARY",json.dumps({status:sum(x["status"]==status for x in audit) for status in ["cached","downloaded","failed","missing_snapshot"]}),flush=True)
    if expected and any(row["status"] not in {"cached", "downloaded"} for row in audit):
        parser.exit(1, "Reference corpus incomplete. See reports/knowledge_ingestion/fetch_audit.json.\n")


if __name__=="__main__":main()
