"""Package the verified research demo with public-source rebuild instructions."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = """
.dockerignore .env.example .gitignore .streamlit/config.toml
README.md Dockerfile compose.yaml pytest.ini
requirements-app.txt requirements-comparison.txt requirements-dev.txt requirements-ml.txt
notebooks/01_full_system.ipynb notebooks/assets/system_architecture.png
data/processed/brfss_multiyear/train.csv data/processed/brfss_multiyear/validation.csv
data/processed/brfss_multiyear/test.csv
knowledge/PROVENANCE.md knowledge/graph/curation.json
knowledge/sources/manifest.json knowledge/sources/inventory.json
knowledge/source_distribution_review.md knowledge/source_distribution_review.json
models/clinical12/registry.json models/clinical12/nested_v1/registry.json
models/clinical12/nested_v1/source_signature.json models/clinical12/nested_v1/study_manifest.json
reports/implementation_checkpoint.json reports/experimental_report.md
reports/brfss_2025_binary.json reports/brfss_feature_audit/common_schema.json
reports/brfss_study_data_rebuild.json
reports/clinical12_bootstrap/validation.json reports/clinical12_bootstrap/verification.json
reports/clinical12_bootstrap/validation_predictions.csv reports/clinical12_hgb_ablation/evaluation.json
reports/clinical12_nested_v1/status.json reports/clinical12_nested_v1/final_selection.json
reports/clinical12_nested_v1/evaluation.json reports/clinical12_nested_v1/outer_folds.json
reports/clinical12_nested_v1/outer_predictions.csv
reports/clinical12_nested_v1/interim_outer_evaluation.json
reports/clinical12_nested_v1/previous_demo_registry.json reports/clinical12_nested_v1/release_verification.json
reports/retrieval_v1/neo4j_dev.json reports/retrieval_v1/neo4j_frozen.json
reports/knowledge_ingestion/rebuild_verification.json reports/knowledge_ingestion/neo4j_verification.json
reports/foundation_coverage.json reports/foundation_tests.xml reports/docker_verification.json
reports/e2e/verification.json reports/e2e/03_graph.png
reports/e2e/database_fault.json reports/e2e/database_cold_start.json
""".split()
TREES = (
    "app", "src", "experiments", "tests", "docs", "examples", "evaluations",
    "models/clinical12/hgb_v1", "models/clinical12/nested_v1/selected",
    "models/clinical12/nested_v1/deep_learning",
)
REFERENCE_FILES = {
    "knowledge/reference/inventory.json": "knowledge/sources/inventory.json",
    "knowledge/reference/index_manifest.json": "knowledge/index/manifest.json",
    "knowledge/reference/embedding_manifest.json": "knowledge/index/embedding_manifest.json",
}
AGENT_REPORT = "reports/agent_evaluation/offline_no_gemini_frozen.json"
EXCLUDED_AGENT_FIELDS = {"questions", "profiles", "human_review_queue"}


def digest(handle):
    return hashlib.file_digest(handle, "sha256").hexdigest()


def members():
    result = {name: ROOT / name for name in FILES}
    for directory in TREES:
        for path in (ROOT / directory).rglob("*"):
            relative = path.relative_to(ROOT)
            if path.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                result[relative.as_posix()] = path
    result.update({name: ROOT / path for name, path in REFERENCE_FILES.items()})
    for path in result.values():
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"missing or external release input: {path.relative_to(ROOT)}")
    return result


def verify(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("SUBMISSION_MANIFEST.json"))
        entries = manifest["sha256"]
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != {"SUBMISSION_MANIFEST.json", *entries}:
            raise ValueError("unexpected archive members")
        for name, expected in entries.items():
            with archive.open(name) as handle:
                if digest(handle) != expected:
                    raise ValueError(f"archive entry changed: {name}")
    return manifest


def package(output):
    files = members()
    report = json.loads((ROOT / AGENT_REPORT).read_text(encoding="utf-8"))
    summary = json.dumps({k: v for k, v in report.items() if k not in EXCLUDED_AGENT_FIELDS},
                         ensure_ascii=False, indent=2).encode("utf-8")
    checkpoint_name = "reports/implementation_checkpoint.json"
    checkpoint = json.loads(files.pop(checkpoint_name).read_text(encoding="utf-8"))
    with files[checkpoint["notebook"]].open("rb") as handle:
        if digest(handle) != checkpoint["notebook_sha256"]:
            raise ValueError("notebook differs from the verified checkpoint")
    if report["model_id"] != checkpoint["active_demo_model_id"]:
        raise ValueError("offline evaluation does not match the release model")
    # The archive's own hash is stored outside it in the release verification report.
    checkpoint.pop("submission_package", None)
    packaged_checkpoint = json.dumps(checkpoint, ensure_ascii=False, indent=2).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    hashes = {}
    with ZipFile(temp, "x", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for name, path in sorted(files.items()):
            with path.open("rb") as handle:
                hashes[name] = digest(handle)
            archive.write(path, arcname=name)
        for name, content in ((AGENT_REPORT, summary), (checkpoint_name, packaged_checkpoint)):
            archive.writestr(name, content)
            hashes[name] = hashlib.sha256(content).hexdigest()
        manifest = {
            "model_id": report["model_id"],
            "gemini_live_evaluated": False,
            "source_distribution": "reference metadata and curation anchors; fetch corpus locally",
            "sha256": hashes,
        }
        archive.writestr("SUBMISSION_MANIFEST.json", json.dumps(manifest, indent=2))
    verify(temp)
    temp.replace(output)
    print(f"Verified {len(hashes)} files: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/diabetes_screening_submission.zip")
    parser.add_argument("--verify", action="store_true", help="Verify an existing archive without rebuilding it")
    args = parser.parse_args()
    if args.verify:
        manifest = verify(args.output)
        print(f"Verified {len(manifest['sha256'])} files: {args.output}")
    else:
        package(args.output)


if __name__ == "__main__":
    main()
