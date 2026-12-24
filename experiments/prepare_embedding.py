"""Export an embedding checkpoint into a portable local artifact for Docker/notebooks."""
import os
os.environ.setdefault("OMP_NUM_THREADS","4")

import argparse
import json
from pathlib import Path

from src.prediction.registry import file_hash
from src.retrieval.embedding import INDEX,MODEL_ID,MODELS,LocalEmbedding


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--model",choices=MODELS,default=MODEL_ID)
    args=parser.parse_args()
    spec=MODELS[args.model]
    if args.offline:
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
    destination=INDEX/spec["directory"]
    manifest_path=INDEX/spec["manifest"]
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        for relative,digest in manifest["files"].items():
            path=(destination/relative).resolve()
            assert path.is_relative_to(destination.resolve()) and file_hash(path)==digest
        print("EMBEDDING_ARTIFACT_VERIFIED",manifest["model_id"],flush=True)
        return
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(args.model,revision=spec["revision"],cache_folder=str(INDEX/"cache"),trust_remote_code=False,
                              local_files_only=args.offline,device="cpu",
                              model_kwargs={"use_safetensors":args.model==MODEL_ID})  # bge-m3 is only published as .bin
    model.save_pretrained(str(destination),safe_serialization=True)
    files={str(path.relative_to(destination)).replace("\\","/"):file_hash(path)
           for path in sorted(destination.rglob("*")) if path.is_file()}
    manifest={"model_id":args.model,"revision":spec["revision"],"dimension":spec["dimension"],"normalized":True,
              "prefixes":{"query":spec["query"],"passage":spec["passage"]},"files":files}
    vectors=LocalEmbedding(destination,manifest=manifest).passages(["Diabetes risk factors and blood glucose tests."])
    assert vectors.shape==(1,spec["dimension"])
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print("EMBEDDING_ARTIFACT_READY",args.model,spec["dimension"],len(files),flush=True)


if __name__=="__main__":main()
