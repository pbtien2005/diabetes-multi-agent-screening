"""Version-isolated Neo4j graph traversal backed by the verified release."""

import json
from pathlib import Path
import re

from neo4j import Query


BUILD = """
MATCH (build:RagV2Build {id: $build_id})
RETURN build.hash AS hash
"""

PATHS = """
MATCH (build:RagV2Build {id: $build_id, hash: $hash})
MATCH (root:RagV2Concept {build_id: build.id})
WHERE root.concept_id IN $roots
MATCH path = (root)-[:RAG_V2_RELATION*1..2]-(target:RagV2Concept)
WHERE all(edge IN relationships(path) WHERE edge.build_id = build.id AND coalesce(edge.polarity, 'affirmed') = 'affirmed')
  AND (length(path) = 1 OR target.concept_id IN $roots OR $open_bridge)
RETURN [edge IN relationships(path) | edge.relation_id] AS ids
"""

PUBLISH_SCRIPT = Path(__file__).with_name("cypher") / "rag_v2_publish.cypher"


def publication_parameters(build_id, graph_hash, graph):
    concepts = [{"id": node["id"], "name": node.get("name_vi", node["id"]), "kind": node.get("kind", "")}
                for node in graph["concepts"]]
    relations = [{**{key: edge[key] for key in ("id", "head", "tail", "predicate")},
                  "polarity": edge.get("polarity", "affirmed")}
                 for edge in graph["relations"]]
    return {"build_id": build_id, "hash": graph_hash, "concepts": concepts, "relations": relations}


def cypher_literal(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[\n  " + ",\n  ".join(cypher_literal(item) for item in value) + "\n]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {cypher_literal(item)}" for key, item in value.items()) + "}"
    raise TypeError("unsupported Cypher publication value")


def export_cypher(manifest, graph):
    graph_hash = manifest["hashes"]["graph.json"]
    version = manifest["version"]
    parameters = publication_parameters(f"{version}:{graph_hash}", graph_hash, graph)
    # One substitution pass keeps dollar signs in source strings literal.
    script = re.sub(r"\$([a-z_]+)", lambda match: cypher_literal(parameters[match[1]]),
                    PUBLISH_SCRIPT.read_text(encoding="utf-8"))
    return f"// RAG v2 graph for {version}\n// Graph SHA-256: {graph_hash}\n\n" + script


class Neo4jRagGraph:
    def __init__(self, driver, manifest):
        self.driver = driver
        self.hash = manifest["hashes"]["graph.json"]
        self.build_id = manifest["version"] + ":" + self.hash

    def ping(self):
        records = self.driver.execute_query(
            Query(BUILD, timeout=3), build_id=self.build_id, database_="neo4j", routing_="r",
        ).records
        return len(records) == 1 and records[0]["hash"] == self.hash

    def path_ids(self, roots, open_bridge=False):
        records = self.driver.execute_query(
            Query(PATHS, timeout=3), build_id=self.build_id, hash=self.hash, roots=roots, open_bridge=open_bridge,
            database_="neo4j", routing_="r",
        ).records
        return {tuple(sorted(record["ids"])) for record in records}

    def publish(self, graph):
        script = PUBLISH_SCRIPT.read_text(encoding="utf-8").strip().removesuffix(";")
        *constraints, publish = script.split(";\n")
        for constraint in constraints:
            self.driver.execute_query(constraint.strip(), database_="neo4j", routing_="w")
        records = self.driver.execute_query(
            Query(publish.strip(), timeout=30), parameters_=publication_parameters(self.build_id, self.hash, graph),
            database_="neo4j", routing_="w",
        ).records
        if len(records) != 1 or records[0]["relations"] != len(graph["relations"]) or not self.ping():
            raise ValueError("Neo4j graph publication did not match the release")
