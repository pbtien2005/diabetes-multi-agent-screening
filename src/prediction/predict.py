"""JSON entry point: python -m src.prediction.predict --input profile.json"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import json
from pathlib import Path

from src.agents.prediction_agent import PredictionAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    profile = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(profile, dict):
        raise ValueError("Input must be one JSON object containing the 11 features")
    output = PredictionAgent(args.model_dir).run(profile)
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
