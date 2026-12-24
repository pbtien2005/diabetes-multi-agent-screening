"""Deterministic extraction and provenance for a curated medical corpus."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

# Declarative source registry: each entry adds exactly one URL to the allowlist, never a prefix.
SOURCE_REGISTRY = Path(__file__).resolve().parents[2] / "knowledge" / "source_registry.json"

ALLOWED_PREFIXES={
    "www.cdc.gov":"/diabetes/",
    "www.niddk.nih.gov":"/health-information/diabetes/",
    "www.who.int":"/news-room/fact-sheets/detail/diabetes",
}
WHO_VI_DIABETES = "/vietnam/vi/health-topics/diabetes/diabetes"
KCB_DIABETES_HOST = "daithaoduong.kcb.vn"
KCB_VI_PATHS = {"/cac-trieu-chung", "/cac-yeu-to-nguy-co", "/bien-chung"}
WHO_HEARTS_D_PDF = "https://iris.who.int/server/api/core/bitstreams/2a0b4f68-7155-4ad1-b543-945791e31830/content"


@lru_cache(maxsize=1)
def registered_source_urls():
    """Exact URLs declared in the source registry; a missing registry adds nothing."""
    if not SOURCE_REGISTRY.is_file():
        return frozenset()
    registry = json.loads(SOURCE_REGISTRY.read_text(encoding="utf-8"))
    return frozenset(source["url"] for source in registry["sources"])


def validate_source_url(url):
    parts=urlsplit(url)
    decoded=unquote(url)
    path = unquote(parts.path)
    allowed_kcb = (parts.hostname == KCB_DIABETES_HOST and path in KCB_VI_PATHS
                   and not parts.query and not parts.fragment)
    allowed_pdf = url == WHO_HEARTS_D_PDF
    allowed_registry = (url in registered_source_urls() and not parts.query and not parts.fragment)
    allowed_path = (allowed_kcb or allowed_pdf or allowed_registry
                    or path.startswith(ALLOWED_PREFIXES.get(parts.hostname, "/\0"))
                    or (parts.hostname == "www.who.int" and path == WHO_VI_DIABETES))
    if (parts.scheme!="https" or (parts.hostname not in ALLOWED_PREFIXES
                                  and not (allowed_kcb or allowed_pdf or allowed_registry))
        or parts.username is not None or parts.password is not None
        or parts.port not in (None,443) or "\\" in decoded
        or any(ord(c)<32 for c in decoded)
        or ".." in unquote(parts.path).split("/")
        or not allowed_path):
        raise ValueError("source URL is outside the curated HTTPS allowlist")
    return True


def extract_document(html,source_id,url):
    validate_source_url(url)
    soup=BeautifulSoup(html,"html.parser")
    for unwanted in soup.select('script,style,nav,footer,aside,[role="navigation"],noscript'):
        unwanted.decompose()
    container=soup.select_one("main, article, .sf-detail-body-wrapper, #main-content")
    if container is None:
        raise ValueError("source has no article container")
    heading=container.find("h1") or soup.find("h1")
    title=heading.get_text(" ",strip=True) if heading else (soup.title.get_text(" ",strip=True) if soup.title else source_id)
    published=None
    time=soup.find("time",attrs={"datetime":True})
    if time:
        published=time["datetime"]
    else:
        date=soup.find("meta",attrs={"property":"article:published_time"}) or soup.find("meta",attrs={"property":"cdc:first_published"})
        if date: published=date.get("content")
    sections=[]; current=title; blocks=[]
    def flush():
        text="\n".join(blocks).strip()
        if text: sections.append({"heading":current,"text":text})
    for tag in container.find_all(["h2","h3","h4","p","li","table"]):
        if tag.find_parent(["li","table"]) is not None:
            continue
        text=re.sub(r"\s+"," ",tag.get_text(" ",strip=True)).strip()
        if not text: continue
        if tag.name.startswith("h"):
            flush(); blocks=[]; current=text
        elif text not in blocks:
            blocks.append(text)
    flush()
    if sum(len(s["text"]) for s in sections)<20:
        raise ValueError("source has no substantial article text")
    canonical="\n\n".join(s["heading"]+"\n"+s["text"] for s in sections)
    return {"source_id":source_id,"url":url,"title":title,"published":published,
            "text_sha256":hashlib.sha256(canonical.encode()).hexdigest(),"sections":sections}


def chunk_sections(source_id,sections,max_tokens=300,overlap=50,tokenize=None,decode=None):
    if not 0<=overlap<max_tokens:
        raise ValueError("overlap must be smaller than the chunk size")
    if tokenize is None or decode is None:
        raise ValueError("an explicit tokenizer and decoder are required")
    chunks=[]
    for section_index,section in enumerate(sections):
        tokens=tokenize(section["text"])
        start=0
        while start<len(tokens):
            end=min(start+max_tokens,len(tokens))
            text=decode(tokens[start:end]).strip()
            digest=hashlib.sha256(text.encode()).hexdigest()[:10]
            chunks.append({"chunk_id":f"{source_id}:{section_index:03}:{start:05}:{digest}",
                           "source_id":source_id,"heading":section["heading"],"text":text,
                           "token_start":start,"token_end":end,"section_index":section_index})
            if end==len(tokens): break
            start=end-overlap
    return chunks
