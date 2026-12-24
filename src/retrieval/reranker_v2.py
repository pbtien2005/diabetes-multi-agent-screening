"""Load the pinned multilingual cross-encoder from a verified local artifact."""

from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from src.prediction.registry import file_hash
from src.retrieval.corpus_v2 import read_json, write_json


MODEL_ID = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
FILES = {
    "config.json", "model.safetensors", "sentencepiece.bpe.model",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
}


def prepare(directory):
    from huggingface_hub import snapshot_download

    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / "model"
        snapshot_download(
            repo_id=MODEL_ID, revision=REVISION, local_dir=staging,
            allow_patterns=sorted(FILES), token=False,
        )
        write_json(staging / "manifest.json", {
            "model_id": MODEL_ID, "revision": REVISION,
            "hashes": {name: file_hash(staging / name) for name in FILES},
            "runtime": {name: version(name) for name in ("torch", "sentence-transformers", "transformers")},
        })
        staging.rename(directory)


def load(directory, *, int8=False):
    from sentence_transformers import CrossEncoder

    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    if (manifest["model_id"], manifest["revision"], set(manifest["hashes"])) != (MODEL_ID, REVISION, FILES):
        raise ValueError("reranker manifest does not match the pinned model")
    for name, expected in manifest["hashes"].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"reranker artifact hash mismatch: {name}")
    reranker = CrossEncoder(str(directory), device="cpu", max_length=512, local_files_only=True,
                            trust_remote_code=False, model_kwargs={"use_safetensors": True})
    if int8:
        import torch

        if torch.backends.quantized.engine == "none":
            raise RuntimeError("Torch build does not provide an INT8 CPU engine")
        torch.ao.quantization.quantize_dynamic(
            reranker.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True,
        )
    return reranker
