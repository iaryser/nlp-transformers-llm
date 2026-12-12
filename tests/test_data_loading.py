import pytest
import torch


@pytest.mark.parametrize("batch_size", [1, 2])
def test_collation_pads_and_preserves_candidate_order(
    preprocessing, data_loading, tokenizer, samples, batch_size
):
    examples = preprocessing.tokenize_dataset(samples[:batch_size], "fully_connected")
    batch = data_loading.collate_fn(examples)
    max_length = max(len(ids) for example in examples for ids in example["input_ids"])

    assert set(batch) == {"input_ids", "attention_mask", "token_type_ids", "labels"}
    for key in ("input_ids", "attention_mask", "token_type_ids"):
        assert batch[key].shape == (batch_size, 2, max_length)
        assert batch[key].dtype == torch.long

    assert batch["labels"].shape == (batch_size,)
    assert batch["labels"].dtype == torch.long
    assert batch["labels"].tolist() == [example["label"] for example in examples]
    assert (batch["attention_mask"] == 0).any()

    for row, example in enumerate(examples):
        for candidate in range(2):
            length = len(example["input_ids"][candidate])
            for key in ("input_ids", "attention_mask", "token_type_ids"):
                assert batch[key][row, candidate, :length].tolist() == example[key][candidate]
                padding_value = tokenizer.pad_token_id if key == "input_ids" else 0
                assert (batch[key][row, candidate, length:] == padding_value).all()
