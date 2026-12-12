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


logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

model_name = "swiss-ai/Apertus-8B-Instruct-2509"
device = "cuda"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_type", type=str, choices=["train", "validation", "test"], default="validation")
    parser.add_argument(
        "--prompt_type", type=str, 
        choices=["zero_shot", "zero_shot_swapped", "one_shot", "one_shot_reversed", "few_shot", 
                 "few_shot_reversed", "few_shot_balanced", "contrastive", "temporal"],
        default="zero_shot"
    )
    
    return parser.parse_args()

def main(args):
    wandb.init(
        entity="nlp-hs26-timo-ryser",
        project="nlp-art-project-2",
        name=f"apertus-{args.prompt_type}-{args.data_type}",
        config={
            **vars(args),
            "model_name": model_name,
            "do_sample": False,
            "max_new_tokens": 1,
            "constrained_decoding": True
        }
    )
    
    path = Path(f"src/prompts/{args.prompt_type}.txt")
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

        messages = [
            {"role": "user", "content": prompt}
        ]

        inputs = tokenizer.apply_chat_template( #input_ids, attention_mask
            messages,
            add_generation_prompt=True, #assistant (apertus) responds
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(device)

        output = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            prefix_allowed_tokens_fn=lambda batch_id, ids: allowed_tokens #model can only return tokens for 1 or 2
        )

        prediction = int(tokenizer.decode(output[0, -1:])) #[batch_side, input_length + generated_length]
        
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