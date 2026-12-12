
from datasets import load_dataset
from pathlib import Path
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoTokenizer
from tqdm.auto import tqdm
from sklearn.metrics import ConfusionMatrixDisplay
from data_loading import load_data, collate_fn
from models.bert import TransformerClassifier
from torch import nn

import torch
import matplotlib.pyplot as plt
import wandb
import logging
import yaml
import json


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)


def evaluate_bert(model_config, config, datasets):

    entity = config["wandb"]["entity"]
    project = config["wandb"]["project"]
    model_name = model_config["name"]

    # Retrieve original training configuration
    training_run = wandb.Api().run(
        f"{entity}/{project}/{model_config['run_id']}"
    )
    training_config = training_run.config

    with wandb.init(
        entity=entity,
        project=project,
        name=model_name,
        group=config["wandb"]["group"],
        job_type="evaluation",
        config={
            **model_config,
            "model_type": training_config["model_type"],
            "classifier_hidden_dim": training_config["classifier_hidden_dim"],
            "classifier_dropout": training_config["classifier_dropout"]
        }
    ) as evaluation_run:

        # Retrieve weights from checkpoint
        artifact_name = (
            f"{entity}/{project}/model-{model_config['run_id']}"
            f":{model_config['artifact_version']}"
        )

        artifact = evaluation_run.use_artifact(artifact_name)
        checkpoint_path = Path(artifact.download()) / f"{model_config['run_id']}.pt"

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        # The checkpoint replaces the initialized weights
        model = TransformerClassifier(
            pretrained=False,
            classifier_hidden_dim=training_config["classifier_hidden_dim"],
            classifier_dropout=training_config["classifier_dropout"]
        )

        model.load_state_dict(state_dict)
        del state_dict

        model.to(device)
        model.eval()

        # Evaluate all dataset splits within the same W&B run
        for eval_type, data in datasets.items():
            
            if model_config["input_format"] == "hypothesis_only" and eval_type == "test":
                continue
                
            loader = load_data(
                type=eval_type.capitalize(),
                input_format=model_config["input_format"],
                batch_size=128,
                collate_fn=collate_fn,
                shuffle=False
            )

            criterion = nn.CrossEntropyLoss(reduction="sum")

            total_loss = 0.0
            all_probabilities = []
            all_labels = []

            with torch.inference_mode():
                for batch in tqdm(
                    loader,
                    desc=f"Evaluating {model_name} on {eval_type}"
                ):

                    logits = model(
                        batch["input_ids"].to(device),
                        batch["attention_mask"].to(device),
                        batch["token_type_ids"].to(device)
                    )

                    labels = batch["labels"].to(device)

                    total_loss += criterion(logits, labels).item()

                    all_labels.append(labels.cpu())
                    all_probabilities.append(logits.softmax(dim=1).cpu())

            labels = torch.cat(all_labels)
            probabilities = torch.cat(all_probabilities) #[dataset_size, 2]
            predictions = probabilities.argmax(dim=1)

            # Check alignment with the original dataset
            assert labels.tolist() == [
                label - 1 for label in data["label"]
            ], "Raw and processed labels do not align"

            accuracy = (predictions == labels).float().mean().item()
            loss = total_loss / len(labels)


            #Retrieving stuff we need for Confusion Matrix
            errors = []
            correct_predictions = []
            y_pred = []
            y_true = []

            for i, sample in enumerate(data):

                prediction = predictions[i].item() + 1 #item gives us scalar
                label = sample["label"]

                y_pred.append(prediction)
                y_true.append(label)

                if prediction != label:
                    errors.append({
                        **sample,
                        "prediction": prediction,
                        "confidence": probabilities[i].max().item()
                    })
                else:
                    correct_predictions.append({
                        **sample,
                        "prediction": prediction,
                        "confidence": probabilities[i].max().item()
                    })

            results = {
                "accuracy": accuracy,
                "loss": loss,
                "errors": errors,
                "correct_predictions": correct_predictions
            }

            log_results(
                evaluation_run,
                model_name,
                eval_type,
                results,
                y_true,
                y_pred
            )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate_apertus(config, datasets):

    apertus_config = config["apertus"]
    model_name = f"apertus-{apertus_config['prompt_type']}"

    with wandb.init(
        entity=config["wandb"]["entity"],
        project=config["wandb"]["project"],
        name=model_name,
        group=config["wandb"]["group"],
        job_type="evaluation",
        config={
            **apertus_config,
            "model_type": "llm"
        }
    ) as evaluation_run:

        with open(apertus_config["prompt_path"], "r", encoding="utf-8") as f:
            prompt_template = f.read()

        quantization_config = BitsAndBytesConfig(load_in_8bit=True)

        model = AutoModelForCausalLM.from_pretrained(
            apertus_config["model_name"],
            dtype="auto",
            quantization_config=quantization_config,
            device_map="auto"
        )

        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(apertus_config["model_name"])

        allowed_tokens = []

        for answer in ["1", "2"]:
            ids = tokenizer.encode(answer, add_special_tokens=False)
            assert len(ids) == 1
            allowed_tokens.append(ids[0])

        # Evaluate all dataset splits within the same W&B run
        for eval_type, data in datasets.items():

            correct = 0
            total = len(data)

            y_true = []
            y_pred = []
            errors = []
            correct_predictions = []

            for sample in tqdm(
                data,
                desc=f"Evaluating Apertus on {eval_type}"
            ):

                prompt = prompt_template.format(**sample)

                messages = [{"role": "user", "content": prompt}]

                inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt"
                ).to(device)

                output = model.generate(
                    **inputs,
                    max_new_tokens=apertus_config["max_new_tokens"],
                    do_sample=apertus_config["do_sample"],
                    prefix_allowed_tokens_fn=(lambda batch_id, ids: allowed_tokens),
                    return_dict_in_generate=True,
                    output_scores=True
                )
                
                logits = output.scores[0][0, allowed_tokens]
                probabilities = logits.float().softmax(dim=-1)
                
                confidence = probabilities.max().item()
                prediction = probabilities.argmax().item() + 1
                label = int(sample["label"])

                y_pred.append(prediction)
                y_true.append(label)

                if prediction == label:
                    correct += 1
                    correct_predictions.append({
                        **sample,
                        "prediction": prediction,
                        "confidence": confidence
                    })
                else:
                    errors.append({
                        **sample,
                        "prediction": prediction,
                        "confidence": confidence
                    })

            accuracy = correct / total

            results = {
                "accuracy": accuracy,
                "errors": errors,
                "correct_predictions": correct_predictions
            }

            log_results(
                evaluation_run,
                model_name,
                eval_type,
                results,
                y_true,
                y_pred
            )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()


def log_results(run, model_name, eval_type, results, y_true, y_pred):

    accuracy = results["accuracy"]

    output_dir = Path("evaluation_results") / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        f"eval/{eval_type}_accuracy": accuracy
    }

    if "loss" in results:
        metrics[f"eval/{eval_type}_loss"] = results["loss"]

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[1, 2],
        display_labels=["Hypothesis 1", "Hypothesis 2"],
        cmap="Blues"
    )

    plt.title(f"{model_name} - {eval_type} - Accuracy: {accuracy:.2%}")
    plt.tight_layout()

    matrix_path = output_dir / f"confusion_matrix_{eval_type}.png"

    plt.savefig(matrix_path, dpi=300)
    plt.close()

    metrics[f"eval/{eval_type}_confusion_matrix"] = wandb.Image(
        str(matrix_path)
    )

    run.log(metrics)

    save_results(
        f"{eval_type}_results",
        model_name,
        results
    )

    print(f"{model_name} | {eval_type} | Accuracy: {accuracy:.2%}")


def save_results(file_name, model, results):

    output_dir = Path("evaluation_results") / model
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / f"{file_name}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)


def main():

    with open("config/evaluation.yaml", "r") as f:
        config = yaml.safe_load(f)

    datasets = {
        split: load_dataset(config["dataset"]["name"], split=split)
        for split in config["dataset"]["splits"]
    }

    for bert_config in config["bert"]:
        evaluate_bert(bert_config, config, datasets)

    evaluate_apertus(config, datasets)


if __name__ == "__main__":
    main()
