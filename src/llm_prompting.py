from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datasets import load_dataset
from tqdm.auto import tqdm
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt
import argparse
import json
import wandb
import logging
import torch


logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

model_name = "swiss-ai/Apertus-8B-Instruct-2509"
device = "cuda"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_type", type=str, choices=["train", "validation", "test"], default="validation")
    parser.add_argument(
        "--prompt_type", type=str, 
        choices=["zero_shot", "zero_shot_swapped", "one_shot", "one_shot_reversed", "few_shot", 
                 "few_shot_reversed", "few_shot_balanced", "contrastive", "temporal", "zero_shot_ensemble"],
        default="zero_shot"
    )
    
    return parser.parse_args()

@torch.inference_mode()
def get_probabilities(model, tokenizer, prompt, allowed_tokens):
    messages = [{"role": "user", "content": prompt}]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(device)

    logits = model(**inputs).logits[0, -1, :]

    return logits[allowed_tokens].float().softmax(dim=-1)

def main(args):
    wandb.init(
        entity="nlp-hs26-timo-ryser",
        project="nlp-art-project-2",
        name=f"apertus-{args.prompt_type}-{args.data_type}",
        config={
            **vars(args),
            "model_name": model_name,
            "inference_method": "direct_logit_scoring",
            "order_ensembling": args.prompt_type == "zero_shot_ensemble",
            "quantization": "int8"
        }
    )
    
    prompt_type = args.prompt_type

    if prompt_type == "zero_shot_ensemble":
        prompt_type = "zero_shot"

    path = Path(f"src/prompts/{prompt_type}.txt")
    
    prompt_template = open(path).read()
    data = load_dataset("amarfurt/art-nlp-hs26", split=args.data_type)
    
    quantization_config = BitsAndBytesConfig(load_in_8bit=True) #so we can runit on GPUHub :(

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype="auto",
        quantization_config=quantization_config,
        device_map="auto"
    )

    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    allowed_tokens = []
    for answer in ["1", "2"]:
        ids = tokenizer.encode(answer, add_special_tokens=False)
        assert len(ids) == 1
        allowed_tokens.append(ids[0])
    
    #Stuff we want to track during the loop
    correct = 0
    total = len(data)
    y_true = []
    y_pred = []
    errors = []

    for i, sample in enumerate(tqdm(data), start=1):
        prompt = prompt_template.format(**sample)

        probs = get_probabilities(
            model, tokenizer, prompt, allowed_tokens
        )

        if args.prompt_type == "zero_shot_ensemble":
            swapped_sample = {
                **sample,
                "hypothesis_1": sample["hypothesis_2"],
                "hypothesis_2": sample["hypothesis_1"]
            }

            swapped_prompt = prompt_template.format(**swapped_sample)

            swapped_probs = get_probabilities(
                model, tokenizer, swapped_prompt, allowed_tokens
            )

            probs = (probs + swapped_probs.flip(0)) / 2

        prediction = probs.argmax().item() + 1

        if args.prompt_type == "zero_shot_swapped":
            prediction = 3 - prediction

        label = int(sample["label"])

        y_pred.append(prediction)
        y_true.append(label)

        if prediction == label:
            correct += 1
        else:
            errors.append({**sample, "prediction": prediction})
            
        if i % 100 == 0:
            wandb.log({
                "running_accuracy": correct / i,
                "processed_samples": i
            })
    
    accuracy = correct / total
    
    print(f"Accuracy over {args.data_type} is: {accuracy}")
    
    wandb.log({
        f"{args.data_type}_accuracy": accuracy,
        "correct_predictions": correct,
        "incorrect_predictions": len(errors)
    })
    
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=[1, 2],
        display_labels=["Hypothesis 1", "Hypothesis 2"],
        cmap="Blues"
    )

    plt.title(f"Apertus 8B - {args.prompt_type} - Accuracy: {accuracy:.2%}")
    plt.tight_layout()
    plt.savefig(
        f"confusion_matrix_{args.prompt_type}_{args.data_type}.png",
        dpi=300
    )
    plt.close()
    
    wandb.log({
        "confusion_matrix": wandb.Image(
            f"confusion_matrix_{args.prompt_type}_{args.data_type}.png"
        )
    })
    
    with open(f"errors_{args.prompt_type}_{args.data_type}.json", "w") as f:
        json.dump(errors, f, indent=4)
        
    wandb.finish()

if __name__ == "__main__":
    args = parse_args()
    main(args)