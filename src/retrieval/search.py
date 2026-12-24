"""Reproducible local retrieval and an explicit degraded fallback for Neo4j.

The local index makes notebooks reproducible without a running database. The
Neo4j backend is integrated separately; backend identity is never concealed.
"""
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np

from src.prediction.registry import file_hash
from src.retrieval.embedding import DIMENSION,LocalEmbedding
from src.retrieval.ingestion import validate_source_url

ALIASES={
    "đái tháo đường":"diabetes", "tiểu đường":"diabetes", "tiền tiểu đường":"prediabetes",
    "tiền đái tháo đường":"prediabetes", "đường huyết":"blood glucose",
    "lúc đói":"fasting", "xét nghiệm":"test", "bệnh thận":"kidney disease",
    "thận":"kidney", "huyết áp":"blood pressure", "tăng huyết áp":"high blood pressure",
    "mỡ máu":"cholesterol", "tim mạch":"heart cardiovascular", "đau tim":"heart attack",
    "vận động":"physical activity", "tập thể dục":"physical activity", "béo phì":"obesity",
    "thừa cân":"overweight", "dinh dưỡng":"nutrition", "ăn uống":"diet food",
    "triệu chứng":"symptoms", "khát nước":"thirst", "đi tiểu":"urination",
    "hạ đường huyết":"hypoglycemia", "tổn thương thần kinh":"neuropathy",
    "mắt":"eye vision", "bàn chân":"foot", "răng":"dental", "giấc ngủ":"sleep",
    "tinh thần":"mental health", "a1c":"a1c", "hba1c":"a1c",
    "phòng ngừa":"prevention", "sàng lọc":"screening", "biến chứng":"complications",
    "cgm":"continuous glucose monitoring", "ogtt":"oral glucose tolerance test",
    "fpg":"fasting plasma glucose",
    "đái tháo đường thai kỳ":"gestational diabetes", "tiểu đường thai kỳ":"gestational diabetes",
    "đái tháo đường type2":"type 2 diabetes", "đái tháo đường type1":"type 1 diabetes",
    "đái tháo đường típ 2":"type 2 diabetes", "đái tháo đường típ 1":"type 1 diabetes",
    "bệnh thần kinh":"neuropathy", "thần kinh ngoại biên":"peripheral neuropathy",
    "thần kinh tự chủ":"autonomic neuropathy", "bảo vệ mắt":"protect eyes",
    "võng mạc":"retinopathy", "nguyên nhân":"cause", "gây":"cause",
    "giảm khả năng":"prevention lower chances", "kháng insulin":"insulin resistance",
    "vòng eo":"waist circumference", "viêm nướu":"gingivitis gum",
    "viêm nha chu":"periodontitis gum", "miệng":"mouth dental", "mắt":"eye vision",
    "thiết bị theo dõi đường huyết liên tục":"continuous glucose monitoring",
}
DOMAIN_TERMS={"diabetes","prediabetes","insulin","glucose","a1c","kidney","cholesterol",
              "blood","heart","physical","bmi","nutrition","neuropathy","hypoglycemia",
              "vision","foot","dental","sleep","mental","screening","obesity","overweight",
              "retinopathy"}
STOP_WORDS=set("a an the is are to of and or for in on with what how can do does i you la gi cua va co khong nhu nao theo ve toi".split())
FUSION_WEIGHTS={"lexical":1., "vector":3., "graph":.5}


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKD",text.casefold().replace("đ","d")) if not unicodedata.combining(c))


_NORMALIZED_ALIASES = {normalized(alias): english for alias, english in ALIASES.items()}
_ALIAS_PATTERN = re.compile(r"(?<!\w)(?:"+"|".join(
    re.escape(alias) for alias in sorted(_NORMALIZED_ALIASES,key=len,reverse=True))+r")(?!\w)")


def expanded_query(text):
    result=normalized(text)
    return result+" "+english_aliases(result)


def english_aliases(text):
    additions=[_NORMALIZED_ALIASES[match.group()] for match in _ALIAS_PATTERN.finditer(normalized(text))]
    return " ".join(dict.fromkeys(additions))


def embedding_query(text):
    aliases=english_aliases(text)
    return f"{text} {aliases}" if aliases else text


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+",normalized(text)) if t not in STOP_WORDS]


def reciprocal_rank_fusion(rankings,k=60,weights=None):
    if k<=0:raise ValueError("RRF k must be positive")
    weights=[1.]*len(rankings) if weights is None else weights
    if len(weights)!=len(rankings) or any(not math.isfinite(w) or w<=0 for w in weights):
        raise ValueError("RRF needs one positive finite weight per ranking")
    scores=defaultdict(float)
    for ranking,weight in zip(rankings,weights):
        seen=set();rank=0
        for key in ranking:
            if key in seen:continue
            seen.add(key);rank+=1
            scores[key]+=weight/(k+rank)
    return sorted(scores,key=lambda key:(-scores[key],key))


class LocalKnowledgeIndex:
    backend="local"

    def __init__(self,chunks,vectors,embedder,relations=None,concepts=None):
        self.chunks=[dict(chunk) for chunk in chunks]
        self.vectors=np.asarray(vectors,dtype=np.float32)
        dimension=getattr(embedder,"dimension",DIMENSION)
        if not chunks or self.vectors.shape!=(len(chunks),dimension) or not np.isfinite(self.vectors).all():
            raise ValueError("invalid index vectors")
        if not np.allclose(np.linalg.norm(self.vectors,axis=1),1.,atol=.01):
            raise ValueError("index vectors are not normalized")
        self.by_id={chunk["chunk_id"]:chunk for chunk in self.chunks}
        if len(self.by_id)!=len(chunks):raise ValueError("duplicate chunk ids")
        for chunk in chunks:validate_source_url(chunk["url"])
        self.embedder=embedder
        self.relations=relations or []
        self.concepts=concepts or []
        if any(r["chunk_id"] not in self.by_id for r in self.relations):
            raise ValueError("graph relationship references a missing evidence chunk")
        self.counts=[Counter(tokens(c["title"]+" "+c["heading"]+" "+c["text"])) for c in chunks]
        self.lengths=np.array([sum(c.values()) for c in self.counts])
        self.average_length=max(float(self.lengths.mean()),1.)
        self.df=Counter(term for doc in self.counts for term in doc)

    def lexical_ranking(self,query,limit=20):
        scores=np.zeros(len(self.chunks))
        for term in set(tokens(expanded_query(query))):
            df=self.df.get(term,0)
            if not df:continue
            idf=math.log(1+(len(self.chunks)-df+.5)/(df+.5))
            for i,counts in enumerate(self.counts):
                f=counts.get(term,0)
                if f:
                    denominator=f+1.5*(.25+.75*self.lengths[i]/self.average_length)
                    scores[i]+=idf*f*2.5/denominator
        order=sorted(range(len(scores)),key=lambda i:(-scores[i],self.chunks[i]["chunk_id"]))
        return [self.chunks[i]["chunk_id"] for i in order if scores[i]>0][:limit]

    def vector_ranking(self,query,limit=20):
        scores=self.vectors@self.embedder.query(embedding_query(query))
        order=np.argsort(-scores,kind="stable")
        return [self.chunks[i]["chunk_id"] for i in order[:limit] if scores[i]>=.7]

    def graph_ranking(self,query,limit=20):
        text=normalized(query)
        roots=[]
        for concept in self.concepts:
            names=[concept.get("name_en",""),*concept.get("aliases",[])]
            if any(name and re.search(r"(?<!\w)"+re.escape(normalized(name))+r"(?!\w)",text) for name in names):
                roots.append(concept["id"])
        specific=[root for root in roots if root not in {"diabetes","type2_diabetes","prediabetes"}]
        roots=specific or roots
        ranking=[];paths=[];frontier=[(root,root,[]) for root in roots]
        for depth in range(2):
            upcoming=[]
            for root,node,path in frontier:
                for relation in self.relations:
                    if node not in (relation["head"],relation["tail"]):continue
                    if relation["id"] in {r["id"] for r in path}:continue
                    other=relation["tail"] if relation["head"]==node else relation["head"]
                    if depth==1 and len(roots)>1 and other not in roots:
                        continue
                    new_path=path+[relation]
                    ranking.append(relation["chunk_id"])
                    paths.append({"root":root,
                                  "relations":[dict(r) for r in new_path]})
                    upcoming.append((root,other,new_path))
                    if len(paths)>=limit:return list(dict.fromkeys(ranking)),paths
            frontier=upcoming
        return list(dict.fromkeys(ranking))[:limit],paths[:limit]

    def search(self,query,k=8,mode="hybrid_kg"):
        if not isinstance(k,int) or not 1<=k<=20:raise ValueError("invalid retrieval limit")
        if mode not in {"lexical","vector","graph","hybrid","hybrid_kg"}:raise ValueError("invalid retrieval mode")
        if not query.strip() or not DOMAIN_TERMS.intersection(tokens(expanded_query(query))):return []
        rankings={};paths=[]
        if mode in {"lexical","hybrid","hybrid_kg"}:rankings["lexical"]=self.lexical_ranking(query)
        if mode in {"vector","hybrid","hybrid_kg"}:rankings["vector"]=self.vector_ranking(query)
        if mode in {"graph","hybrid_kg"}:
            graph,paths=self.graph_ranking(query)
            if graph:rankings["graph"]=graph
        ids=reciprocal_rank_fusion(list(rankings.values()),weights=[FUSION_WEIGHTS[name] for name in rankings])[:k]
        return [{**self.by_id[key],"retrieval_rank":i+1,"backend":self.backend,
                 "graph_paths":[p for p in paths if any(r["chunk_id"]==key for r in p["relations"])]}
                for i,key in enumerate(ids)]

    @classmethod
    def from_directory(cls,directory,embedder=None):
        directory=Path(directory)
        manifest=json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        for name,expected in manifest["artifact_hashes"].items():
            path=(directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or file_hash(path)!=expected:
                raise ValueError("knowledge index artifact mismatch")
        chunks=[json.loads(line) for line in (directory/"chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        vectors=np.load(directory/"vectors.npy",allow_pickle=False)
        graph=json.loads((directory/"graph.json").read_text(encoding="utf-8"))
        embedder=embedder or LocalEmbedding(directory/"embedding_model")
        return cls(chunks,vectors,embedder,graph["relations"],graph["concepts"])
