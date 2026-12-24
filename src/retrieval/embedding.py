"""CPU embedding from a locally exported model; never download at runtime."""
from pathlib import Path
from threading import Lock

import numpy as np

from src.prediction.registry import file_hash

MODEL_ID="intfloat/multilingual-e5-small"
DIMENSION=384
BGE_M3="BAAI/bge-m3"
INDEX=Path(__file__).resolve().parents[2]/"knowledge/index"
# concept_cutoffs: lowest score, and lowest lead over the runner-up, for linking a question to a
# graph concept by meaning. Every model has its own score scale, so these are calibrated per model.
MODELS={
    MODEL_ID:{"revision":"614241f622f53c4eeff9890bdc4f31cfecc418b3","dimension":DIMENSION,
              "query":"query: ","passage":"passage: ","concept_cutoffs":(.84,.025),
              "directory":"embedding_model","manifest":"embedding_manifest.json"},
    BGE_M3:{"revision":"5617a9f61b028005a4858fdac845db406aefb181","dimension":1024,
            "query":"","passage":"","concept_cutoffs":(.65,.04),
            "directory":"embedding_model_bge_m3","manifest":"embedding_manifest_bge_m3.json"},
}


def model_spec(model_id):
    if model_id not in MODELS:
        raise ValueError(f"unsupported embedding model: {model_id}")
    return MODELS[model_id]


class LocalEmbedding:
    def __init__(self,model_path=None,encoder=None,*,manifest=None):
        spec=model_spec((manifest or {}).get("model_id",MODEL_ID))
        self.dimension=spec["dimension"]
        self.concept_cutoffs=spec["concept_cutoffs"]
        self.query_prefix,self.passage_prefix=spec["query"],spec["passage"]
        if encoder is None:
            path=Path(model_path) if model_path else INDEX/spec["directory"]
            if not (path/"config.json").exists():
                raise RuntimeError("local embedding model is not prepared")
            if manifest is not None:
                verify_embedding_artifact(path, manifest)
            from sentence_transformers import SentenceTransformer
            encoder=SentenceTransformer(str(path),device="cpu",local_files_only=True,trust_remote_code=False)
        self.encoder=encoder
        # The tokenizer raises "Already borrowed" when two requests use it at the same time.
        self.lock=Lock()

    @property
    def tokenizer(self):
        return self.encoder.tokenizer

    def tokenize(self,text):
        with self.lock:
            return self.tokenizer.encode(text,add_special_tokens=False,verbose=False)

    def _encode(self,texts):
        if not texts:return np.empty((0,self.dimension),dtype=np.float32)
        with self.lock:
            encoded=self.encoder.encode(texts,normalize_embeddings=True,show_progress_bar=False,
                                        batch_size=32,convert_to_numpy=True)
        vectors=np.asarray(encoded,dtype=np.float32)
        if vectors.shape!=(len(texts),self.dimension) or not np.isfinite(vectors).all():
            raise ValueError("embedding output has an invalid dimension or nonfinite values")
        if not np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=.01):
            raise ValueError("embedding vectors must be normalized")
        return vectors

    def passages(self,texts):
        return self._encode([self.passage_prefix+text for text in texts])

    def query(self,text):
        return self._encode([self.query_prefix+text])[0]


def verify_embedding_artifact(path, manifest):
    if (manifest["dimension"] != model_spec(manifest["model_id"])["dimension"]
            or not {"config.json", "model.safetensors", "tokenizer.json"} <= manifest["files"].keys()):
        raise ValueError("embedding manifest does not match the release model")
    directory = Path(path).resolve()
    for name, expected in manifest["files"].items():
        artifact = (directory / name).resolve()
        if not artifact.is_relative_to(directory) or file_hash(artifact) != expected:
            raise ValueError("embedding artifact hash mismatch")
