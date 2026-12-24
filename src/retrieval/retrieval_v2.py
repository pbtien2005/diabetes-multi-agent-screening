"""Exact retrieval and source-linked graph traversal for a RAG v2 release."""

from collections import Counter, defaultdict
from functools import cached_property
from itertools import zip_longest
import re

import numpy as np

from src.retrieval.corpus_v2 import SERVING_STATES, load_release
from src.retrieval.embedding import LocalEmbedding
from src.retrieval.search import (
    DOMAIN_TERMS, LocalKnowledgeIndex, embedding_query, expanded_query, normalized,
    reciprocal_rank_fusion, tokens,
)


INTENTS = (
    (r"nguy co|risk|yeu to", {"HAS_RISK_FACTOR", "ESTIMATES_RISK"}),
    (r"xet nghiem|chan doan|diagnos|test", {"SUPPORTS_DIAGNOSTIC_ASSESSMENT", "MEASURED_BY"}),
    (r"bien chung|complication", {"CAN_COMPLICATE"}),
    (r"trieu chung|symptom", {"HAS_SYMPTOM"}),
    (r"phong ngua|giam nguy co|prevent", {"RISK_REDUCED_BY"}),
    (r"kiem soat|dieu tri|manage", {"MANAGED_BY", "RISK_REDUCED_BY"}),
    (r"tac dung phu|tac hai|side effect", {"HAS_SIDE_EFFECT"}),
    (r"\b(?:kieng|tranh|avoid|limit)\b|han che|khong nen|chong chi dinh", {"AVOIDED_IN"}),
    (r"\b(?:nen an|an gi|che do an|thuc don|eat|diet)\b", {"INVOLVES", "AVOIDED_IN"}),
)
MODES = {"lexical", "vector", "graph", "hybrid", "hybrid_kg", "vector_rerank", "hybrid_rerank", "vector_rerank_kg"}
FACET_BOUNDARY = re.compile(r"\s+(?:rồi|đồng thời|sau đó)\s+|,\s+và\s+|[.;?!](?=\s|$)\s*", re.IGNORECASE)
FACET_CONJUNCTION = re.compile(r"\s+và\s+", re.IGNORECASE)
SHORT_TYPE = re.compile(r"\b(?:type|tip|tuyp|typ)\s*([12])\b")
HEALTH_CUE = re.compile(r"\b(?:mac|benh|nguy co|chan doan|duong huyet|xet nghiem)\b")
NUTRITION_TERMS = {"carb", "carbs", "carbohydrate", "carbohydrates"}
REFERENCE_HEADING = re.compile(r"(?:^|›)\s*(?:references|bibliography|acknowledg\w*|tai lieu tham khao)(?:\s*›|$)")
REFERENCE_QUERY = re.compile(r"\b(?:reference\w*|bibliography|citation\w*|tai lieu tham khao|thu muc|trich dan)\b")
RETRIEVAL_PHRASES = (
    (r"\bphuong phap dia\b", "diabetes plate method"),
    (r"\bkhau phan\b", "portion sizes"),
    (r"\btinh bot\b", "starchy"),
    (r"\bxet nghiem mau\b", "blood tests"),
    (r"\b(?:chan doan|xac dinh benh)\b", "diagnose"),
    (r"\b(?:sau thai ky|sau khi sinh)\b", "after pregnancy childbirth"),
    (r"\bgiam nguy co\b", "reduce risk prevention"),
)


# Twenty passages: right ones often rank 13-20. The token cap keeps long tables from crowding them out.
BILINGUAL_CONTEXT = 20
BILINGUAL_TOKENS = 8000
GRAPH_PLACES = 2


def take_turns(rankings):
    return list(dict.fromkeys(key for row in zip_longest(*rankings) for key in row if key is not None))


class RagIndex(LocalKnowledgeIndex):
    backend = "local"
    source_diversity_limit = 3

    def __init__(self, manifest, documents, chunks, graph, vectors, embedder, tokenize, reranker=None, rerank_limit=40):
        super().__init__(chunks, vectors, embedder, concepts=graph["concepts"])
        if rerank_limit not in {40, 80}:
            raise ValueError("rerank_limit must be 40 or 80")
        self.version = manifest["version"]
        self.manifest = manifest
        self.graph_backend = None
        self.documents = {doc["source_id"]: doc for doc in documents}
        self.publishers = {normalized(chunk["publisher"]) for chunk in self.chunks}
        self.tokenize = tokenize
        self.reranker = reranker
        self.reranker_requested = reranker is not None
        self.rerank_limit = rerank_limit
        self.bilingual = {"vi", "en"} <= {row.get("language") for row in self.documents.values()}
        self.relations = [{**r, "polarity": r.get("polarity", "affirmed")}
                          for r in graph["relations"] if r["review_status"] in SERVING_STATES]
        self.relation_by_id = {edge["id"]: edge for edge in self.relations}
        by_scope = defaultdict(lambda: defaultdict(list))
        for edge in self.relations:
            scope = tuple(edge[key] for key in ("head", "predicate", "tail")) + tuple(
                " ".join(normalized(edge.get(key) or "").split()) for key in ("condition", "population"))
            by_scope[scope][edge["polarity"]].append(edge)
        for polarity in by_scope.values():
            for own, opposite in (("affirmed", "negated"), ("negated", "affirmed")):
                for edge in polarity[own]:
                    edge["conflict_ids"] = [r["id"] for r in polarity[opposite]]
        self.concept_by_id = {concept["id"]: concept for concept in self.concepts}
        self.aliases = {}
        for concept in self.concepts:
            names = [concept.get("name_vi", ""), concept.get("name_en", ""), *concept.get("aliases", [])]
            english_words = concept.get("name_en", "").split()
            if concept.get("kind") == "Test" and len(english_words) >= 3:
                names.append("".join(word[0] for word in english_words))
            if concept.get("kind") == "Device" and concept.get("name_en") == "continuous glucose monitor":
                names.append("CGM")
            self.aliases[concept["id"]] = {normalized(name) for name in names if name}
        self.adjacent = defaultdict(list)
        for relation in self.relations:
            if relation["polarity"] == "negated":
                continue
            self.adjacent[relation["head"]].append(relation)
            self.adjacent[relation["tail"]].append(relation)

    @classmethod
    def from_release(cls, root, embedder=None, reranker=None, rerank_limit=40, *, version=None):
        manifest, documents, chunks, graph, vectors = load_release(root, version)
        if embedder is None:
            embedder = LocalEmbedding(manifest=manifest["embedding"])
        return cls(manifest, documents, chunks, graph, vectors, embedder,
                   lambda text: embedder.tokenize(text),
                   reranker, rerank_limit)

    def linked_entities(self, query):
        return self.resolve_entities(query)[0]

    def resolve_entities(self, query):
        text = normalized(query)
        matches = defaultdict(set)
        for key, aliases in self.aliases.items():
            for alias in aliases:
                for match in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text):
                    matches[match.span()].add(key)
        for match in SHORT_TYPE.finditer(text):
            key = f"type{match[1]}_diabetes"
            if key in self.aliases and HEALTH_CUE.search(text[max(0, match.start() - 45):match.start()]):
                matches[match.span()].add(key)
        occupied = set()
        entities = []
        ambiguous = set()
        for (start, end), keys in sorted(matches.items(), key=lambda match: (match[0][0] - match[0][1], match[0][0])):
            span = set(range(start, end))
            if not span & occupied:
                occupied.update(span)
                if len(keys) > 1:
                    ambiguous.update(keys)
                    continue
                key = next(iter(keys))
                if key not in entities:
                    entities.append(key)
        return entities[:4], sorted(ambiguous)[:4]

    @cached_property
    def concept_vectors(self):
        encoder = getattr(self.embedder, "passages", None)
        if encoder is None or not self.concept_by_id:
            return None
        return encoder([
            " ".join(filter(None, [concept.get("name_vi"), concept.get("name_en")]))
            for concept in self.concept_by_id.values()
        ])

    def semantic_entities(self, query):
        if self.concept_vectors is None:
            return []
        scores = self.concept_vectors @ self.embedder.query(embedding_query(query))
        best = np.argsort(-scores, kind="stable")[:2]
        lowest, lead = getattr(self.embedder, "concept_cutoffs", (.84, .025))
        if scores[best[0]] < lowest or (len(best) > 1 and scores[best[0]] - scores[best[1]] < lead):
            return []
        return [list(self.concept_by_id)[best[0]]]

    @staticmethod
    def relation_intents(query):
        text = normalized(query)
        return set().union(*(predicates for pattern, predicates in INTENTS if re.search(pattern, text)))

    def explore(self, query="", predicate=None):
        roots = set(self.linked_entities(query))
        if query.strip() and not roots:
            text = normalized(query.strip())
            roots = {key for key, aliases in self.aliases.items() if any(text in name for name in aliases)}
            if not roots:
                return {"concepts": [], "relations": []}
        relations = [r for r in self.relations if (not predicate or r["predicate"] == predicate)
                     and (not roots or roots.intersection((r["head"], r["tail"])))]
        ids = {key for r in relations for key in (r["head"], r["tail"])} | roots
        return {"concepts": [c for c in self.concepts if c["id"] in ids], "relations": relations}

    def graph_paths(self, roots, predicates, bridge_intents=None, limit=20):
        paths = {}
        target = set(roots)
        for root in roots:
            for first in self.adjacent[root]:
                other = first["tail"] if root == first["head"] else first["head"]
                if (len(roots) == 1 or other in target) and (not predicates or first["predicate"] in predicates):
                    paths[(first["id"],)] = {"root": root, "relations": [first]}
                if len(roots) < 2 and bridge_intents is None:
                    continue
                for second in self.adjacent[other]:
                    end = second["tail"] if other == second["head"] else second["head"]
                    if end == root:
                        continue
                    if bridge_intents is not None:
                        left, right = bridge_intents
                        if first["predicate"] not in left or second["predicate"] not in right:
                            continue
                    elif end not in target or (predicates and not predicates.intersection(
                        [first["predicate"], second["predicate"]]
                    )):
                        continue
                    pair = tuple(sorted([first["id"], second["id"]]))
                    paths.setdefault(pair, {"root": root, "relations": [first, second]})
        def priority(path):
            entities = {node for edge in path["relations"] for node in (edge["head"], edge["tail"])}
            steps = len(path["relations"])
            matching_steps = sum(edge["predicate"] in predicates for edge in path["relations"])
            return (-len(entities & target), -matching_steps, -steps if bridge_intents else steps,
                    tuple(edge["id"] for edge in path["relations"]))

        return sorted(paths.values(), key=priority)[:limit]

    def _graph_chunks(self, path):
        return [key for relation in self.path_edges(path) for evidence in relation["evidence"]
                for key in evidence["chunk_ids"] if key in self.by_id]

    def path_edges(self, path):
        edges = {edge["id"]: edge for edge in path["relations"]}
        for relation in path["relations"]:
            for key in relation.get("conflict_ids", ()):
                edges.setdefault(key, self.relation_by_id[key])
        return list(edges.values())

    def facet_graph_path(self, facet, ranking):
        predicates = self.relation_intents(facet)
        if not predicates:
            return None
        positions = {key: rank for rank, key in enumerate(ranking[:12])}
        best_path = None
        best_position = len(positions)
        for root in self.linked_entities(facet):
            for path in self.graph_paths([root], predicates):
                position = min((positions[key] for key in self._graph_chunks(path) if key in positions),
                               default=len(positions))
                if position < best_position:
                    best_path, best_position = path, position
        return best_path

    def path_backend(self, paths, roots, bridge_intents):
        if not paths or self.graph_backend is None:
            return "local", False
        try:
            allowed = (self.graph_backend.path_ids(roots, open_bridge=True) if bridge_intents
                       else self.graph_backend.path_ids(roots))
            if all(tuple(sorted(edge["id"] for edge in path["relations"])) in allowed for path in paths):
                return "neo4j", False
        except Exception:
            # Local paths were loaded from the same release and verified by hash.
            pass
        return "local", True

    def passage_continuation(self, ranking):
        if not ranking:
            return None
        first = self.by_id[ranking[0]]
        source = self.documents.get(first["source_id"])
        if not source or "parent_end" not in first or first["text"].rstrip().endswith((".", "?", "!", "…")):
            return None
        for key in ranking[1:]:
            candidate = self.by_id[key]
            if (candidate["source_id"] == first["source_id"]
                    and candidate.get("parent_start") == first["parent_start"]
                    and candidate["start"] == first["end"] + 1
                    and source["text"][first["end"]] == " "):
                return key
        return None

    def publisher_anchors(self, ranking, publishers):
        anchors = {}
        if publishers:
            for key in ranking:
                publisher = normalized(self.by_id[key]["publisher"])
                if publisher in publishers:
                    anchors.setdefault(publisher, key)
        return list(anchors.values())

    def _package(self, ranking, paths, k, graph_first, backend, *, strategy=None, graph_fallback=False,
                 facet_paths=(), candidate_ids=None, publishers=(), max_tokens=4000, keep=()):
        context = []
        used = set()
        token_count = 0
        sizes = {}

        def passage_tokens(key):
            if key not in sizes:
                chunk = self.by_id[key]
                sizes[key] = len(self.tokenize("\n".join(filter(None, (
                    chunk["title"], chunk["heading"], chunk.get("context_prefix"), chunk["text"],
                )))))
            return sizes[key]

        def fits(keys):
            return (len(keys) <= k
                    and len({self.by_id[key]["text"] for key in keys}) == len(keys)
                    and sum(passage_tokens(key) for key in keys) <= max_tokens)

        reserved = []
        for key in self.publisher_anchors(ranking, publishers):
            if fits([*reserved, key]):
                reserved.append(key)
        continuation = self.passage_continuation(ranking) if strategy != "graph" else None
        if continuation is not None:
            ranking = list(dict.fromkeys([ranking[0], continuation, *ranking[1:]]))
        priority_paths = [*facet_paths, *paths[:1]] if graph_first else facet_paths
        if priority_paths:
            ranks = {key: rank for rank, key in enumerate(ranking)}
            allowed = set(ranking if candidate_ids is None else candidate_ids)
            for path in priority_paths:
                supporting_ids = []
                for edge in self.path_edges(path):
                    best = min((span for span in edge["evidence"] if set(span["chunk_ids"]) <= allowed),
                               key=lambda span: (len(span["chunk_ids"]), sum(
                                   ranks.get(key, len(ranking)) for key in span["chunk_ids"])), default=None)
                    if best is None:
                        break
                    supporting_ids.extend(best["chunk_ids"])
                else:
                    proposed = list(dict.fromkeys(reserved + supporting_ids))
                    if fits(proposed):
                        reserved = proposed
        ranking = list(dict.fromkeys(reserved + ranking))
        sources = Counter()
        primary, deferred = [], []
        for key in ranking:
            source = self.by_id[key]["source_id"]
            if sources[source] >= self.source_diversity_limit and key not in reserved and key not in keep:
                deferred.append(key)
            else:
                primary.append(key)
                sources[source] += 1
        ranking = primary + deferred
        for key in ranking:
            chunk = self.by_id[key]
            body = chunk["text"]
            if body in used:
                continue
            size = passage_tokens(key)
            if token_count + size > max_tokens:
                continue
            context.append({**chunk, "backend": backend, "graph_paths": [],
                            "corpus_version": self.version, "retrieval_strategy": strategy,
                            "graph_fallback": graph_fallback})
            token_count += size
            used.add(body)
            if len(context) == k:
                break
        ids = {item["chunk_id"] for item in context}
        complete = [path for path in paths if all(any(
            set(evidence["chunk_ids"]) <= ids for evidence in relation["evidence"]
        ) for relation in self.path_edges(path))]
        opposing_paths = {}
        for path in complete:
            for edge in self.path_edges(path):
                if edge.get("polarity") == "negated":
                    opposing_paths.setdefault(edge["id"], {"root": edge["head"], "relations": [edge]})
        complete.extend(opposing_paths.values())
        for position, hit in enumerate(context, 1):
            hit["retrieval_rank"] = position
            hit["graph_paths"] = [path for path in complete if hit["chunk_id"] in self._graph_chunks(path)]
        return context

    def search(self, query, k=8, mode="hybrid_kg"):
        hits, _ = self.search_with_trace(query, k, mode)
        return hits

    def language_ranking(self, query, language):
        def keep(ranking, limit):
            return [key for key in ranking
                    if self.documents[self.by_id[key]["source_id"]].get("language") == language][:limit]

        size = len(self.chunks)
        return reciprocal_rank_fusion([keep(self.dense_ranking(query, size), 80),
                                       keep(self.sparse_ranking(query, size), 40)], weights=[3., 1.])

    def linked_passages(self, text, ranking):
        """Source passages of relations that match the topic and intent of a question, in ranking order."""
        roots = self.linked_entities(text)
        intents = self.relation_intents(text)
        if not roots:
            return {}
        position = {key: rank for rank, key in enumerate(ranking)}
        found = defaultdict(list)
        for path in self.graph_paths(roots, intents, limit=None):
            if intents and not any(edge["predicate"] in intents for edge in path["relations"]):
                continue
            for key in dict.fromkeys(self._graph_chunks(path)):
                if key in position:
                    found[key].append(path)
        return {key: found[key][:1] for key in sorted(found, key=position.__getitem__)}

    def search_bilingual(self, question, rewrites=(), k=BILINGUAL_CONTEXT):
        """Search Vietnamese and English documents separately and take turns between them.

        One shared ranking favours the language of the question, so passages that exist only
        in the other language never reach the context.
        """
        shared = self.search(question)
        if not rewrites and not shared:
            return []
        pairs = [(item.vi, item.en) for item in rewrites] or [(question, question)]
        ranking = take_turns([take_turns([self.language_ranking(pair[i], language) for pair in pairs])
                              for i, language in enumerate(("vi", "en"))])
        # The graph fills the last places with passages the ranking left out, most relevant first.
        linked = self.linked_passages(" ".join([question, *(text for pair in pairs for text in pair)]), ranking)
        publishers = self.named_publishers(question, self.publishers)
        first = [hit["chunk_id"] for hit in self._package(
            ranking, [], max(1, k - GRAPH_PLACES), graph_first=False, backend=self.backend, strategy="bilingual",
            max_tokens=BILINGUAL_TOKENS, publishers=publishers)]
        added = [key for key in linked if key not in first][:GRAPH_PLACES]
        ranking = list(dict.fromkeys(first + added + ranking))
        paths = {tuple(edge["id"] for edge in path["relations"]): path for path in
                 [*(path for key in [*first, *added] for path in linked.get(key, ())), *(path for hit in shared for path in hit["graph_paths"])]}
        return self._package(ranking, list(paths.values()), k, graph_first=False,
                             backend=shared[0]["backend"] if shared else self.backend, strategy="bilingual",
                             graph_fallback=any(hit["graph_fallback"] for hit in shared), max_tokens=BILINGUAL_TOKENS,
                             publishers=publishers, keep=added)

    def repack_bilingual(self, original, additional):
        known = {item["chunk_id"] for item in original}
        new = [item for item in additional if item["chunk_id"] not in known][:4]
        keep = max(len(original) - len(new), len(original) * 2 // 3)
        return [*original[:keep], *new[:max(len(original), BILINGUAL_CONTEXT) - keep]]

    def repack(self, query, original, additional):
        by_id = {item["chunk_id"]: item for item in [*additional, *original]}
        if len(by_id) <= len(original):
            return original
        if any(item.get("retrieval_strategy") == "bilingual" for item in original):
            return self.repack_bilingual(original, additional)
        def rank_candidates(question):
            ranking = [key for key in self.dense_ranking(question, len(self.chunks)) if key in by_id]
            publishers = self.named_publishers(question, self.publishers)
            if publishers:
                ranking.sort(key=lambda key: normalized(self.by_id[key]["publisher"]) not in publishers)
            return ranking

        ranking = rank_candidates(query)
        facets = self.question_facets(query, self.linked_entities(query))
        preferred = [ranked[0] for facet in facets if (ranked := rank_candidates(facet))]
        ranking = list(dict.fromkeys(ranking[:1] + preferred + ranking))
        paths = {}
        for item in [*original, *additional]:
            for path in item["graph_paths"]:
                signature = tuple(sorted(edge["id"] for edge in path["relations"]))
                paths.setdefault(signature, path)
        original_path = any(item["graph_paths"] for item in original)
        publishers = self.named_publishers(query, self.publishers)
        packed = self._package(ranking, list(paths.values()), 8, graph_first=original_path, backend="local",
                               publishers=publishers)
        for item in packed:
            prior = by_id[item["chunk_id"]]
            item.update({key: prior[key] for key in ("backend", "retrieval_strategy", "graph_fallback") if key in prior})
        return packed

    def question_facets(self, query, roots):
        parts = []
        for part in FACET_BOUNDARY.split(query):
            count = len(tokens(part))
            if count >= 4 or (count >= 2 and self.linked_entities(part)):
                parts.append(part.strip(" ,"))
        if len(parts) < 2:
            # Prefer a true sentence or clause boundary over a conjunction inside a noun phrase.
            for boundary in reversed(list(FACET_CONJUNCTION.finditer(query))):
                split = [query[:boundary.start()].strip(" ,;?.!"), query[boundary.end():].strip(" ,;?.!")]
                if all(len(tokens(part)) >= 4 for part in split):
                    parts = split
                    break
            else:
                return []
        topic = self.concept_by_id[roots[0]].get("name_vi", "") if roots else ""
        return [f"{topic} {part}" if topic and not self.linked_entities(part) else part for part in parts[:3]]

    def retrieval_query(self, query):
        text = normalized(query)
        entity_names = [self.concept_by_id[key].get("name_en", "") for key in self.linked_entities(query)]
        phrases = [value for pattern, value in RETRIEVAL_PHRASES if re.search(pattern, text)]
        additions = dict.fromkeys(value for value in [*entity_names, *phrases] if value and normalized(value) not in text)
        for publisher in self.named_publishers(query, self.publishers):
            query = re.sub(r"(?<!\w)" + re.escape(publisher) + r"(?!\w)", " ", query, flags=re.IGNORECASE)
        return " ".join([query, *additions])

    def prefer_content(self, query, ranking):
        if REFERENCE_QUERY.search(normalized(query)):
            return ranking
        return sorted(ranking, key=lambda key: bool(REFERENCE_HEADING.search(normalized(self.by_id[key]["heading"]))))

    def dense_ranking(self, query, limit):
        scores = self.vectors @ self.embedder.query(embedding_query(self.retrieval_query(query)))
        order = [self.chunks[i]["chunk_id"] for i in np.argsort(-scores, kind="stable")]
        return self.prefer_content(query, order)[:limit]

    def sparse_ranking(self, query, limit):
        ranking = self.lexical_ranking(self.retrieval_query(query), limit=len(self.chunks))
        return self.prefer_content(query, ranking)[:limit]

    def search_with_trace(self, query, k=8, mode="hybrid_kg"):
        if mode not in MODES or not 1 <= k <= 8:
            raise ValueError("unsupported RAG strategy or context size")
        graph_rerank = mode == "vector_rerank_kg"
        if graph_rerank and self.reranker is None:
            raise ValueError("vector_rerank_kg requires a local reranker")
        roots, ambiguous = self.resolve_entities(query)
        if not roots:
            clean = normalized(query)
            type_match = SHORT_TYPE.search(clean)
            if type_match and HEALTH_CUE.search(clean):
                query = f"{query} đái tháo đường type {type_match[1]}"
                roots = self.linked_entities(query)
        # Everyday words such as rice or driving never make a question about diabetes on their own.
        medical = [key for key in roots if not self.concept_by_id[key].get("everyday")]
        if not medical and not (DOMAIN_TERMS | NUTRITION_TERMS).intersection(tokens(expanded_query(self.retrieval_query(query)))):
            return [], []
        if not roots and not ambiguous and mode in {"graph", "hybrid_kg"}:
            roots = self.semantic_entities(query)
        intents = self.relation_intents(query)
        facets = self.question_facets(query, roots)
        bridge_intents = None
        if len(roots) == 1:
            steps = [self.relation_intents(part) for part in FACET_BOUNDARY.split(query) if part.strip()]
            if len(steps) == 2 and all(steps) and steps[0].isdisjoint(steps[1]):
                bridge_intents = steps
        paths = self.graph_paths(roots, intents, bridge_intents) if mode == "graph" or (
            (mode == "hybrid_kg" or graph_rerank) and (intents or len(roots) > 1)
        ) else []
        if graph_rerank:
            # An unrelated one-step relationship must not change the vector baseline.
            paths = [path for path in paths if len(path["relations"]) == 2]
        if mode == "graph":
            backend, graph_fallback = self.path_backend(paths, roots, bridge_intents)
            graph_ranking = list(dict.fromkeys(key for path in paths for key in self._graph_chunks(path)))[:20]
            return self._package(graph_ranking, paths, k, graph_first=True, backend=backend,
                                 strategy=mode, graph_fallback=graph_fallback), graph_ranking
        use_vector = mode != "lexical"
        use_lexical = mode not in {"vector", "vector_rerank", "vector_rerank_kg"}
        vector = self.dense_ranking(query, 80) if use_vector else []
        lexical = self.sparse_ranking(query, 40) if use_lexical else []
        facet_rankings = []
        facet_vector = []
        facet_lexical = []
        named_by_facet = [self.named_publishers(facet, self.publishers) for facet in facets]
        for facet, named in zip(facets, named_by_facet, strict=True):
            dense = self.dense_ranking(facet, 12) if use_vector else []
            sparse = self.sparse_ranking(facet, 6) if use_lexical else []
            facet_vector.extend(dense)
            facet_lexical.extend(sparse)
            fused = reciprocal_rank_fusion([dense, sparse], weights=[3., 1.])
            if named:
                fused.sort(key=lambda key: normalized(self.by_id[key]["publisher"]) not in named)
            facet_rankings.append(fused)
        facet_paths = []
        if mode == "hybrid_kg":
            facet_paths = [path for facet, ranked in zip(facets, facet_rankings, strict=True)
                           if (path := self.facet_graph_path(facet, ranked)) is not None]
        all_paths = list({tuple(edge["id"] for edge in path["relations"]): path
                          for path in [*paths, *facet_paths]}.values())
        backend, graph_fallback = self.path_backend(all_paths, roots, bridge_intents)
        graph_ranking = list(dict.fromkeys(key for path in [*facet_paths, *paths]
                                           for key in self._graph_chunks(path)))[:20]
        vector = list(dict.fromkeys(vector[:40] + facet_vector + vector[40:]))[:80]
        lexical = list(dict.fromkeys(lexical[:20] + facet_lexical + lexical[20:]))[:40]
        ranking = reciprocal_rank_fusion([vector, lexical, [] if graph_rerank else graph_ranking], weights=[3., 1., .5])
        # Preserve the highest semantic match when selecting candidates for the cross-encoder.
        ranking = list(dict.fromkeys(vector[:1] + ranking))
        candidate_ids = list(dict.fromkeys(ranking + graph_ranking)) if graph_rerank else list(ranking)
        mentioned = self.named_publishers(query, self.publishers)
        named = set.intersection(*named_by_facet) if named_by_facet else mentioned
        if self.reranker is not None and mode in {"vector_rerank", "hybrid_rerank", "hybrid_kg", "vector_rerank_kg"}:
            source_anchors = self.publisher_anchors(ranking, mentioned)
            candidates = list(dict.fromkeys(ranking[:1] + source_anchors + ranking))[:self.rerank_limit]
            if graph_rerank:
                additions = [key for key in graph_ranking if key not in candidates][:4]
                candidates = (candidates[:self.rerank_limit - len(additions)] + additions)[:self.rerank_limit]
            scores = self.reranker.predict(
                [(query, self.by_id[key]["heading"] + "\n" + self.by_id[key]["text"]) for key in candidates],
                batch_size=8, show_progress_bar=False,
            )
            if len(scores) != len(candidates) or not np.isfinite(scores).all():
                raise ValueError("invalid reranker output")
            ranking = sorted(candidates, key=dict(zip(candidates, scores, strict=True)).__getitem__, reverse=True)
        allowed_candidates = set(candidate_ids)
        preferred = [ids[0] for ids in facet_rankings if ids and ids[0] in allowed_candidates]
        if preferred:
            ranking = list(dict.fromkeys(ranking[:1] + preferred + ranking))
        if named:
            ranking.sort(key=lambda key: normalized(self.by_id[key]["publisher"]) not in named)
        graph_first = not graph_rerank and (len(roots) > 1 or bool(
            bridge_intents and paths and len(paths[0]["relations"]) == 2))
        return self._package(ranking, all_paths, k, graph_first=graph_first, backend=backend,
                             strategy=mode, graph_fallback=graph_fallback,
                             facet_paths=facet_paths if len(facet_paths) == len(facets) else (),
                             candidate_ids=candidate_ids, publishers=mentioned), candidate_ids

    @staticmethod
    def named_publishers(query, publishers):
        text = normalized(query)
        return {publisher for publisher in publishers
                if (re.search(r"\bWHO\b", query) if publisher == "who"
                    else re.search(r"(?<!\w)" + re.escape(publisher) + r"(?!\w)", text))}
