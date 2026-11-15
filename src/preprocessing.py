from transformers import AutoTokenizer
from datasets import load_dataset, Dataset, DatasetDict

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")

def tokenize_dataset(dataset: dict[str, list[str]]):
    
    processed_dataset = []
    
    for i in range(len(dataset)):

        o1 = dataset[i]["observation_1"]
        o2 = dataset[i]["observation_2"]
        h1 = dataset[i]["hypothesis_1"]
        h2 = dataset[i]["hypothesis_2"]
        
        candidate_1 = tokenizer(
                text=o1 + " " + o2,
                text_pair=h1
            )
        
        candidate_2 = tokenizer(
            text=o1 + " " + o2,
            text_pair=h2
        )
        
        processed = {
            "label": dataset[i]["label"] - 1,
            "input_ids": [
                candidate_1["input_ids"],
                candidate_2["input_ids"]
            ],
            "attention_mask": [
                candidate_1["attention_mask"],
                candidate_2["attention_mask"]
            ],
            "token_type_ids": [
                candidate_1["token_type_ids"],
                candidate_2["token_type_ids"]
            ]
        }
        
        processed_dataset.append(processed)
    
    return processed_dataset


def main():
    train = load_dataset("amarfurt/art-nlp-hs26", split="train")
    valid = load_dataset("amarfurt/art-nlp-hs26", split="validation")
    test = load_dataset("amarfurt/art-nlp-hs26", split="test")
    
    train_tokens = tokenize_dataset(train)
    valid_tokens = tokenize_dataset(valid)
    test_tokens = tokenize_dataset(test)
        
    tokenized_datasets = DatasetDict({
    "train": Dataset.from_list(train_tokens),
    "validation": Dataset.from_list(valid_tokens),
    "test": Dataset.from_list(test_tokens)
    })

    tokenized_datasets.save_to_disk("data/processed")

if __name__ == "__main__":
    main()