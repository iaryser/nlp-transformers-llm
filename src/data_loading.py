from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

import torch

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
collator = DataCollatorWithPadding(tokenizer=tokenizer)

def collate_fn(batch) -> dict[str, torch.Tensor]:
    batch_size = len(batch)

    # Flatten: [batch_size, 2, seq_len] -> [batch_size * 2, individual_seq_len]
    candidates = [
        {
            key: example[key][i]
            for key in ["input_ids", "attention_mask", "token_type_ids"]
        }
        for example in batch
        for i in range(2)
    ]

    # Automatically pad all fields
    padded = collator(candidates) #Dictionary holding the three keys and eahc key holds all the padded canidates [batch_size * 2, seq_len]

    # Restore candidate dimension
    result = {
        key: value.reshape(batch_size, 2, -1) #Group candidates inside the keys together again [batch_sie, 2_candidates, seq_len]
        for key, value in padded.items()
    }

    result["labels"] = torch.tensor(
        [example["label"] for example in batch],
        dtype=torch.long
    )

    return result
    
    
def load_data(type: str, input_format: str, batch_size: int, collate_fn, shuffle=None) \
    -> DataLoader:
    datasets = load_from_disk(f"data/processed/{input_format}")
    
    datasets = {
    "Train": datasets["train"],
    "Validation": datasets["validation"],
    "Test": datasets["test"]
    }

    return DataLoader(
        datasets[type],
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=(type == "Train") if shuffle == None else shuffle
    )
