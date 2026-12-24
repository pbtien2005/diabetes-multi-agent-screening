CREATE CONSTRAINT rag_v2_build IF NOT EXISTS
FOR (n:RagV2Build) REQUIRE n.id IS UNIQUE;

CREATE CONSTRAINT rag_v2_concept IF NOT EXISTS
FOR (n:RagV2Concept) REQUIRE (n.build_id, n.concept_id) IS UNIQUE;

UNWIND $concepts AS concept
MERGE (node:RagV2Concept {build_id: $build_id, concept_id: concept.id})
SET node.name = concept.name, node.kind = concept.kind
WITH count(*) AS count
UNWIND $relations AS row
MATCH (head:RagV2Concept {build_id: $build_id, concept_id: row.head})
MATCH (tail:RagV2Concept {build_id: $build_id, concept_id: row.tail})
MERGE (head)-[edge:RAG_V2_RELATION {build_id: $build_id, relation_id: row.id}]->(tail)
SET edge.predicate = row.predicate, edge.polarity = row.polarity
WITH count(*) AS count
MERGE (build:RagV2Build {id: $build_id})
SET build.hash = $hash
RETURN build.id AS build_id, count AS relations;
