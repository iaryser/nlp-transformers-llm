
import argparse
import os
import subprocess
import sys
from pathlib import Path

import secrets
import yaml


ROOT = Path(__file__).resolve().parent
TRAIN_CONFIG = ROOT / "config/final_models.yaml"
EVAL_CONFIG = ROOT / "config/evaluation.yaml"


def run_command(command):
    print(f"\nRunning: {' '.join(command)}", flush=True)

    subprocess.run(
        [sys.executable, *command],
        cwd=ROOT,
        check=True
    )


def preprocess(input_formats, force=False):
    print("\n=== PREPROCESSING ===")

    for input_format in sorted(set(input_formats)):
        path = ROOT / "data/processed" / input_format

        if force or not path.exists():
            run_command([
                "src/preprocessing.py",
                "--input_format", input_format
            ])


def train_models(configs):
    print("\n=== TRAINING ===")

    run_ids = {}

    for config in configs:
        run_id = secrets.token_hex(4)
        model_name = f"{config['model_type']}-bert"

        command = [
            "src/train.py",
            "--run_id", run_id
        ]

        for key, value in config.items():
            command.extend([f"--{key}", str(value)])

        run_command(command)

        run_ids[model_name] = run_id

    return run_ids


def evaluate(config):
    print("\n=== EVALUATION ===")

    original_config = EVAL_CONFIG.read_text(encoding="utf-8")

    try:
        with open(EVAL_CONFIG, "w", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)

        run_command(["src/evaluate.py"])

    finally:
        EVAL_CONFIG.write_text(
            original_config,
            encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["full", "evaluate"],
        default="full"
    )

    args = parser.parse_args()

    entity = os.environ["WANDB_ENTITY"]
    project = os.environ["WANDB_PROJECT"]

    with open(EVAL_CONFIG) as file:
        eval_config = yaml.safe_load(file)

    eval_config["wandb"]["entity"] = entity
    eval_config["wandb"]["project"] = project

    if args.mode == "full":
        with open(TRAIN_CONFIG) as file:
            train_configs = yaml.safe_load(file)

        preprocess(
            [config["input_format"] for config in train_configs],
            force=True
        )

        run_ids = train_models(train_configs)

        for model in eval_config["bert"]:
            model["run_id"] = run_ids[model["name"]]
            model["artifact_version"] = "v0"

            print(f"{model['name']}: {model['run_id']}")

    else:
        preprocess([
            model["input_format"]
            for model in eval_config["bert"]
        ])

    evaluate(eval_config)

    print("\n=== PIPELINE COMPLETED ===")


if __name__ == "__main__":
    main()
