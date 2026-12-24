"""Neo4j 5.26 retrieval with closed Cypher templates and artifact verification."""
import re
from urllib.parse import urlsplit

from neo4j import GraphDatabase, Query
import numpy as np

from src.retrieval.search import DOMAIN_TERMS, FUSION_WEIGHTS, embedding_query, expanded_query, normalized, reciprocal_rank_fusion, tokens

CORPUS_ID = "diabetes-screening-v1"
VECTOR_QUERY = """CALL db.index.vector.queryNodes('diabetes_chunk_vectors', $limit, $embedding)
YIELD node, score WHERE node.corpus_id=$corpus_id
RETURN node.chunk_id AS chunk_id, node.embedding AS embedding ORDER BY score DESC, chunk_id"""
LEXICAL_QUERY = """CALL db.index.fulltext.queryNodes('diabetes_chunk_text', $query, {limit:$limit})
YIELD node, score WHERE node.corpus_id=$corpus_id
RETURN node.chunk_id AS chunk_id ORDER BY score DESC, chunk_id"""
GRAPH_QUERY = """MATCH p=(root:DiabetesConcept)-[:MEDICAL_RELATION*1..2]-(other:DiabetesConcept)
WHERE root.corpus_id=$corpus_id AND root.id IN $roots
AND all(r IN relationships(p) WHERE r.corpus_id=$corpus_id)
AND (length(p)=1 OR size($roots)=1 OR other.id IN $roots)
RETURN root.id AS root, [r IN relationships(p) | properties(r)] AS relations
ORDER BY length(p), root.id LIMIT $limit"""
CHUNKS_QUERY = """MATCH (c:DiabetesChunk) WHERE c.corpus_id=$corpus_id AND c.chunk_id IN $ids
RETURN properties(c) AS chunk"""
BUILD_QUERY = """MATCH (b:DiabetesKnowledgeBuild {id:$build_id})
RETURN properties(b)['manifest_sha256'] AS manifest_sha256, properties(b)['status'] AS status"""


def validate_neo4j_uri(uri):
    parsed = urlsplit(uri)
    if (parsed.scheme not in {"bolt", "neo4j"} or parsed.hostname not in {"localhost", "127.0.0.1", "neo4j"}
            or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment
            or parsed.port not in {None, 7687}):
        raise ValueError("database URI is outside the local demo boundary")
    return uri


def make_driver(uri, user, password):
    validate_neo4j_uri(uri)
    if not password or user != "neo4j":
        raise ValueError("local database credentials are not configured")
    return GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5,
                                max_transaction_retry_time=0, telemetry_disabled=True)


class Neo4jKnowledgeIndex:
    backend = "neo4j"

    def __init__(self, driver, local, manifest_hash):
        self.driver = driver
        self.local = local
        self.embedder = local.embedder
        self.by_id = local.by_id
        self.concepts = local.concepts
        self.relations = local.relations
        self.manifest_hash = manifest_hash
        records = self.read(BUILD_QUERY, {"build_id": CORPUS_ID})
        if (len(records) != 1 or records[0]["manifest_sha256"] != manifest_hash
                or records[0]["status"] != "ready"):
            raise ValueError("Neo4j knowledge build does not match local artifacts")

    def read(self, text, parameters):
        params = {"corpus_id": CORPUS_ID, **parameters}
        return self.driver.execute_query(Query(text, timeout=5), parameters_=params,
                                         database_="neo4j", routing_="r").records

    def ping(self):
        rows = self.read(BUILD_QUERY, {"build_id": CORPUS_ID})
        return (len(rows) == 1 and rows[0]["status"] == "ready"
                and rows[0]["manifest_sha256"] == self.manifest_hash)

    def lexical_ranking(self, query, limit=20):
        # Only alphanumeric tokens enter the Lucene query, never user syntax.
        terms = list(dict.fromkeys(tokens(expanded_query(query))))[:40]
        if not terms:
            return []
        records = self.read(LEXICAL_QUERY, {"query": " OR ".join(terms), "limit": limit})
        return [row["chunk_id"] for row in records]

    def vector_ranking(self, query, limit=20):
        vector = self.embedder.query(embedding_query(query))
        records = self.read(VECTOR_QUERY, {"embedding": vector.tolist(), "limit": limit})
        # Apply the same raw cosine cutoff as local retrieval. Neo4j's index
        # score need not use the same scale as a numpy dot product.
        return [row["chunk_id"] for row in records
                if np.asarray(row["embedding"]).shape == (384,)
                and float(np.dot(np.asarray(row["embedding"]), vector)) >= .7]

    def graph_ranking(self, query, limit=20):
        roots = []
        for concept in self.concepts:
            names = [concept.get("name_en", ""), *concept.get("aliases", [])]
            if any(name and re.search(r"(?<!\w)"+re.escape(normalized(name))+r"(?!\w)", normalized(query))
                   for name in names):
                roots.append(concept["id"])
        specific = [root for root in roots if root not in {"diabetes", "type2_diabetes", "prediabetes"}]
        roots = specific or roots
        if not roots:
            return [], []
        records = self.read(GRAPH_QUERY, {"roots": roots, "limit": limit})
        expected = {r["id"]: r for r in self.relations}
        ranking, paths = [], []
        for row in records:
            if row["root"] not in roots or not 1 <= len(row["relations"]) <= 2:
                raise ValueError("invalid graph path")
            relations = []
            for relation in row["relations"]:
                original = expected.get(relation["id"])
                if original is None or any(relation.get(key) != value for key, value in original.items()):
                    raise ValueError("graph provenance differs from the verified artifact")
                relations.append(dict(original))
                ranking.append(original["chunk_id"])
            paths.append({"root": row["root"], "relations": relations})
        return list(dict.fromkeys(ranking))[:limit], paths[:limit]

    def search(self, query, k=8, mode="hybrid_kg"):
        if not isinstance(k, int) or not 1 <= k <= 20:
            raise ValueError("invalid retrieval limit")
        if mode not in {"lexical", "vector", "graph", "hybrid", "hybrid_kg"}:
            raise ValueError("invalid retrieval mode")
        if not query.strip() or not DOMAIN_TERMS.intersection(tokens(expanded_query(query))):
            return []
        rankings, paths = {}, []
        if mode in {"lexical", "hybrid", "hybrid_kg"}:
            rankings["lexical"]=self.lexical_ranking(query)
        if mode in {"vector", "hybrid", "hybrid_kg"}:
            rankings["vector"]=self.vector_ranking(query)
        if mode in {"graph", "hybrid_kg"}:
            graph, paths = self.graph_ranking(query)
            if graph:
                rankings["graph"]=graph
        ids = reciprocal_rank_fusion(list(rankings.values()),weights=[FUSION_WEIGHTS[name] for name in rankings])[:k]
        if not ids:
            return []
        records = self.read(CHUNKS_QUERY, {"ids": ids})
        chunks = {row["chunk"]["chunk_id"]: dict(row["chunk"]) for row in records}
        if set(chunks) != set(ids):
            raise ValueError("database evidence is missing")
        result = []
        for i, key in enumerate(ids):
            original = self.by_id.get(key)
            if original is None or any(chunks[key].get(field) != original[field] for field in
                                       ["chunk_id", "source_id", "title", "heading", "text", "url"]):
                raise ValueError("database evidence differs from the verified snapshot")
            result.append({**original, "backend": self.backend, "retrieval_rank": i+1,
                           "graph_paths": [p for p in paths if any(r["chunk_id"] == key for r in p["relations"])]})
        return result


SCHEMA = [
    "CREATE CONSTRAINT diabetes_chunk_uid IF NOT EXISTS FOR (n:DiabetesChunk) REQUIRE n.uid IS UNIQUE",
    "CREATE CONSTRAINT diabetes_concept_uid IF NOT EXISTS FOR (n:DiabetesConcept) REQUIRE n.uid IS UNIQUE",
    "CREATE CONSTRAINT diabetes_source_uid IF NOT EXISTS FOR (n:DiabetesSource) REQUIRE n.uid IS UNIQUE",
    "CREATE CONSTRAINT diabetes_build_id IF NOT EXISTS FOR (n:DiabetesKnowledgeBuild) REQUIRE n.id IS UNIQUE",
    """CREATE VECTOR INDEX diabetes_chunk_vectors IF NOT EXISTS FOR (c:DiabetesChunk) ON c.embedding
    OPTIONS {indexConfig:{`vector.dimensions`:384, `vector.similarity_function`:'cosine'}}""",
    """CREATE FULLTEXT INDEX diabetes_chunk_text IF NOT EXISTS FOR (c:DiabetesChunk)
    ON EACH [c.title,c.heading,c.text]""",
]
PUBLISH = """CALL () {
UNWIND $sources AS row MERGE (s:DiabetesSource {uid:row.uid}) SET s+=row RETURN count(*) AS sources
} CALL () {
UNWIND $chunks AS row MERGE (c:DiabetesChunk {uid:row.uid}) SET c+=row
WITH c,row MATCH (s:DiabetesSource {uid:row.source_uid}) MERGE (s)-[:CONTAINS]->(c)
RETURN count(*) AS chunks
} CALL () {
UNWIND $concepts AS row MERGE (c:DiabetesConcept {uid:row.uid}) SET c+=row RETURN count(*) AS concepts
} CALL () {
UNWIND $relations AS row
MATCH (h:DiabetesConcept {uid:row.head_uid}), (t:DiabetesConcept {uid:row.tail_uid}),
(c:DiabetesChunk {uid:row.chunk_uid})
MERGE (h)-[r:MEDICAL_RELATION {uid:row.uid}]->(t) SET r+=row
MERGE (h)-[:MENTIONED_IN]->(c) MERGE (t)-[:MENTIONED_IN]->(c)
RETURN count(*) AS relations
}
MERGE (b:DiabetesKnowledgeBuild {id:$corpus_id})
SET b.manifest_sha256=$manifest_sha256,b.status='loaded'
RETURN sources,chunks,concepts,relations"""


def publish_index(driver, local, manifest_hash, documents):
    """Publish one verified build atomically; no database-wide deletion."""
    existing = driver.execute_query(Query(BUILD_QUERY, timeout=5),
        parameters_={"build_id": CORPUS_ID}, database_="neo4j", routing_="r").records
    if existing and existing[0]["manifest_sha256"] != manifest_hash:
        raise ValueError("database contains a different build; use a separate demo volume")
    for statement in SCHEMA:
        driver.execute_query(Query(statement, timeout=60), database_="neo4j", routing_="w")
    prefix = CORPUS_ID+":"
    sources = [{"uid": prefix+d["source_id"], "corpus_id": CORPUS_ID,
                **{k: d[k] for k in ["source_id", "title", "url", "publisher", "text_sha256", "retrieved_at"] if d.get(k) is not None}}
               for d in documents]
    chunks = [{**{k: c[k] for k in ["chunk_id", "source_id", "title", "heading", "text", "url"]},
               "uid": prefix+c["chunk_id"], "source_uid": prefix+c["source_id"],
               "corpus_id": CORPUS_ID, "embedding": local.vectors[i].tolist()}
              for i, c in enumerate(local.chunks)]
    concepts = [{"uid": prefix+c["id"], "corpus_id": CORPUS_ID,
                 **{k: c[k] for k in ["id", "type", "name_en", "aliases"] if k in c}}
                for c in local.concepts]
    relations = [{**r, "uid": prefix+r["id"], "corpus_id": CORPUS_ID,
                  "head_uid": prefix+r["head"], "tail_uid": prefix+r["tail"],
                  "chunk_uid": prefix+r["chunk_id"]} for r in local.relations]
    if set(c["source_id"] for c in chunks)-set(s["source_id"] for s in sources):
        raise ValueError("source metadata is missing")
    params = {"corpus_id": CORPUS_ID, "manifest_sha256": manifest_hash,
              "sources": sources, "chunks": chunks, "concepts": concepts, "relations": relations}
    counts = driver.execute_query(Query(PUBLISH, timeout=60), parameters_=params,
                                   database_="neo4j", routing_="w").records[0]
    expected = {name: len(params[name]) for name in ["sources", "chunks", "concepts", "relations"]}
    if dict(counts) != expected:
        raise ValueError("database import counts differ from verified artifacts")
    driver.execute_query(Query("CALL db.awaitIndexes(60)", timeout=65), database_="neo4j", routing_="w")
    driver.execute_query(Query("MATCH (b:DiabetesKnowledgeBuild {id:$corpus_id}) SET b.status='ready'", timeout=5),
                         parameters_={"corpus_id": CORPUS_ID}, database_="neo4j", routing_="w")
    return expected
