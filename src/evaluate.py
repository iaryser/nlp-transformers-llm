import argparse
import csv
import os
from pathlib import Path

import torch
import wandb
from datasets import load_dataset
from torch import nn

from data_loading import load_data, collate_fn
from models.bert import TransformerClassifier
from preprocessing import tokenize_dataset

DATASET_NAME = "amarfurt/art-nlp-hs26"
CLASS_NAMES = ["Hypothesis 1", "Hypothesis 2"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_ids", nargs="+", required=True)
    return parser.parse_args()


def build_model(config):
    if config["model_type"] not in ("random", "pretrained"):
        raise ValueError(f"Unknown model: {config['model_type']}")

    # Both model types have the same BERT architecture. There is no need
    # to download pretrained weights: the complete checkpoint replaces them.
    return TransformerClassifier(
        pretrained=False,
        classifier_hidden_dim=config["classifier_hidden_dim"],
        classifier_dropout=config["classifier_dropout"],
    )


@torch.inference_mode()
def evaluate_model(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    for batch in loader:
        logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["token_type_ids"].to(device),
        )
        labels = batch["labels"].to(device)

        total_loss += criterion(logits, labels).item()
        all_labels.append(labels.cpu())
        all_probabilities.append(logits.softmax(dim=1).cpu())

    if not all_labels:
        raise ValueError("The dataset is empty.")

    labels = torch.cat(all_labels)
    probabilities = torch.cat(all_probabilities)
    predictions = probabilities.argmax(dim=1)

    return {
        "accuracy": (predictions == labels).float().mean().item(),
        "loss": total_loss / len(labels),
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
    }


def verify_test_alignment(raw_test, processed_test, input_format):
    # Preprocessing preserves row order but removes original text.
    # Verify that the freshly loaded raw examples match the saved inputs.
    expected = tokenize_dataset(raw_test, input_format=input_format)
    if len(expected) != len(processed_test):
        raise ValueError("Raw and processed test sets have different lengths.")

    for i, example in enumerate(expected):
        actual = processed_test[i]
        if any(actual[key] != value for key, value in example.items()):
            raise ValueError(f"Raw/processed test mismatch at index {i}.")


def build_prediction_rows(raw_test, result):
    rows = []
    for i, (label, prediction, probabilities) in enumerate(zip(
        result["labels"].tolist(),
        result["predictions"].tolist(),
        result["probabilities"].tolist(),
    )):
        example = raw_test[i]
        if label != example["label"] - 1:
            raise ValueError(f"Label mismatch at test index {i}.")

        rows.append({
            "example_id": i,
            "observation_1": example["observation_1"],
            "observation_2": example["observation_2"],
            "hypothesis_1": example["hypothesis_1"],
            "hypothesis_2": example["hypothesis_2"],
            # Restore the original ART labels (1 and 2).
            "true_label": label + 1,
            "predicted_label": prediction + 1,
            "correct": label == prediction,
            "probability_h1": probabilities[0],
            "probability_h2": probabilities[1],
            "confidence": probabilities[prediction],
        })
    return rows


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(path, result):
    # Rows = ground truth, columns = predicted hypothesis.
    counts = torch.bincount(
        2 * result["labels"] + result["predictions"], minlength=4
    ).reshape(2, 2).tolist()
    rows = [
        {"actual": name, "Hypothesis 1": row[0], "Hypothesis 2": row[1]}
        for name, row in zip(CLASS_NAMES, counts)
    ]
    write_csv(path, rows, ["actual", *CLASS_NAMES])


def main(args):
    entity = "nlp-hs26-timo-ryser"
    project = "nlp-art-project-2"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    api = wandb.Api()
    raw_test = load_dataset(DATASET_NAME, split="test")
    verified_formats = set()

    with wandb.init(
        entity=entity,
        project=project,
        job_type="evaluation",
        name="final-model-evaluation",
        config={"evaluated_run_ids": args.run_ids},
    ) as evaluation_run:
        for run_id in args.run_ids:
            training_run = api.run(f"{entity}/{project}/{run_id}")
            config = dict(training_run.config)
            # Older full-input training runs did not log input_format.
            input_format = config.get("input_format", "fully_connected")
            prefix = f"{config['model_type']}/{input_format}/{run_id}"
            print(f"\nEvaluating {training_run.name}")

            model = build_model(config)
            artifact_name = f"{entity}/{project}/model-{run_id}:v0"
            artifact = evaluation_run.use_artifact(artifact_name)
            checkpoint_path = Path(artifact.download()) / f"{run_id}.pt"
            state_dict = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )
            model.load_state_dict(state_dict)
            del state_dict
            model.to(device)

            metrics = {}
            for split in ("Train", "Validation", "Test"):
                loader = load_data(
                    split,
                    input_format=input_format,
                    batch_size=config["batch_size"],
                    collate_fn=collate_fn,
                )
                if split == "Test" and input_format not in verified_formats:
                    verify_test_alignment(raw_test, loader.dataset, input_format)
                    verified_formats.add(input_format)

                result = evaluate_model(model, loader, device)
                metrics[f"{prefix}/{split.lower()}_accuracy"] = result["accuracy"]
                metrics[f"{prefix}/{split.lower()}_loss"] = result["loss"]
                print(f"{split}: accuracy={result['accuracy']:.2%}, "
                      f"loss={result['loss']:.4f}")

            # The last evaluated split is Test. Its loader is not shuffled.
            test_result = result
            rows = build_prediction_rows(raw_test, test_result)
            errors = [row for row in rows if not row["correct"]]
            errors.sort(key=lambda row: row["confidence"], reverse=True)
            fields = list(rows[0])

            output_dir = Path("evaluation_results") / run_id
            output_dir.mkdir(parents=True, exist_ok=True)
            write_csv(output_dir / "predictions.csv", rows, fields)
            write_csv(output_dir / "errors.csv", errors, fields)
            save_confusion_matrix(output_dir / "confusion_matrix.csv", test_result)

            metrics[f"{prefix}/confusion_matrix"] = wandb.plot.confusion_matrix(
                y_true=test_result["labels"].tolist(),
                preds=test_result["predictions"].tolist(),
                class_names=CLASS_NAMES,
            )
            metrics[f"{prefix}/misclassified_examples"] = wandb.Table(
                columns=fields,
                data=[[row[field] for field in fields] for row in errors],
            )
            evaluation_run.log(metrics)
            print(f"Saved {len(errors)} errors to {output_dir / 'errors.csv'}")

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main(parse_args())
