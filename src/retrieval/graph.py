"""Build a medically curated graph only from assertions with matching evidence."""
import hashlib
import re

PREDICATES={"IS_A","HAS_RISK_FACTOR","HAS_SYMPTOM","ASSESSED_BY","CAN_COMPLICATE",
            "PREVENTED_BY","MANAGED_BY","MEASURED_BY","PRODUCED_BY","INVOLVES"}


def compact(text):
    return re.sub(r"\s+"," ",text).strip()


def build_graph(concepts,assertions,chunks):
    ids={c["id"] for c in concepts}
    if len(ids)!=len(concepts):raise ValueError("duplicate medical concept ids")
    relations=[];seen=set()
    for assertion in assertions:
        if assertion["head"] not in ids or assertion["tail"] not in ids:
            raise ValueError("assertion references an unknown concept")
        if assertion["predicate"] not in PREDICATES:
            raise ValueError("unsupported medical predicate")
        quote=compact(assertion["quote"])
        if not quote:raise ValueError("a medical relation requires a source quote")
        matches=[c for c in chunks if c["source_id"]==assertion["source_id"]
                 and c["heading"]==assertion["heading"] and quote in compact(c["text"])]
        if not matches:raise ValueError("medical assertion has no matching evidence chunk")
        canonical="|".join(str(assertion[k]) for k in ["head","predicate","tail","source_id","heading","quote"])
        relation_id="rel_"+hashlib.sha256(canonical.encode()).hexdigest()[:20]
        if relation_id in seen:continue
        seen.add(relation_id)
        relations.append({**assertion,"id":relation_id,"quote":quote,
                          "chunk_id":matches[0]["chunk_id"],"review_status":"source_match_verified"})
    return {"schema_version":1,"concepts":concepts,"relations":relations,
            "clinical_human_review":"not_performed",
            "scope":"Educational source-linked relationships, not patient diagnoses or causal model explanations."}
