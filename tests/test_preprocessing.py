import pytest


@pytest.mark.parametrize("input_format", ["fully_connected", "hypothesis_only"])
def test_input_format_and_label_mapping(preprocessing, tokenizer, samples, input_format):
    processed = preprocessing.tokenize_dataset(samples, input_format)

    assert len(processed) == len(samples)
    assert [example["label"] for example in processed] == [0, 1]

    context = "it rained . sam was wet .".split()
    hypotheses = ["sam walked home .".split(), "sam stayed safely inside .".split()]
    example = processed[0]
    for key in ("input_ids", "attention_mask", "token_type_ids"):
        assert len(example[key]) == 2

    for candidate, hypothesis in enumerate(hypotheses):
        if input_format == "fully_connected":
            expected_tokens = ["[CLS]", *context, "[SEP]", *hypothesis, "[SEP]"]
            expected_types = [0] * (len(context) + 2) + [1] * (len(hypothesis) + 1)
        else:
            expected_tokens = ["[CLS]", *hypothesis, "[SEP]"]
            expected_types = [0] * len(expected_tokens)

        assert tokenizer.convert_ids_to_tokens(example["input_ids"][candidate]) == expected_tokens
        assert example["token_type_ids"][candidate] == expected_types
        assert example["attention_mask"][candidate] == [1] * len(expected_tokens)


def test_invalid_input_format_is_rejected(preprocessing, samples):
    with pytest.raises(ValueError, match="Invalid Input format"):
        preprocessing.tokenize_dataset(samples, "unknown")
