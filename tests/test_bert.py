import pytest
import torch
from torch.nn import functional as F


@pytest.mark.parametrize("batch_size", [1, 2])
def test_classifier_returns_one_score_per_candidate(tiny_model, batch, batch_size):
    inputs = {
        key: batch[key][:batch_size]
        for key in ("input_ids", "attention_mask", "token_type_ids")
    }
    with torch.inference_mode():
        logits = tiny_model(**inputs)
        loss = F.cross_entropy(logits, batch["labels"][:batch_size])

    assert logits.shape == (batch_size, 2)
    assert torch.isfinite(logits).all()
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_masked_right_padding_does_not_change_predictions(tiny_model, batch, tokenizer):
    inputs = {key: batch[key] for key in ("input_ids", "attention_mask", "token_type_ids")}
    padded_inputs = {
        key: F.pad(value, (0, 7), value=tokenizer.pad_token_id if key == "input_ids" else 0)
        for key, value in inputs.items()
    }

    # Keep nonzero dropout in the model configuration, but disable it with eval().
    tiny_model.eval()
    with torch.inference_mode():
        logits = tiny_model(**inputs)
        padded_logits = tiny_model(**padded_inputs)

    torch.testing.assert_close(padded_logits, logits, rtol=1e-5, atol=1e-6)
    assert torch.equal(padded_logits.argmax(dim=1), logits.argmax(dim=1))
