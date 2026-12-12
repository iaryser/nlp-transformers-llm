import pytest
import torch

from evaluate_order_consistency import evaluate_order_consistency


def test_consistency_rate_maps_reversed_choices_and_limits_samples():
    class PositionBiasedModel(torch.nn.Module):
        def forward(self, input_ids, attention_mask, token_type_ids):
            # Strong evidence survives reversal; weak evidence follows position 2.
            return input_ids[:, :, 0].float() + torch.tensor([0.0, 2.0])

    input_ids = torch.tensor([[[5], [0]], [[0], [5]], [[1], [0]], [[1], [0]]])
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "token_type_ids": torch.zeros_like(input_ids),
    }
    loader = [{key: value[start:start + 2] for key, value in batch.items()} for start in (0, 2)]

    # The first two choices are consistent, the third is inconsistent, and the
    # fourth must be excluded by the sample limit, including within a batch.
    report = evaluate_order_consistency(PositionBiasedModel(), loader, max_samples=3)

    assert report["sample_count"] == 3
    assert report["consistent_count"] == 2
    assert report["consistency_rate"] == pytest.approx(2 / 3)
    assert report["tied_samples"] == 0
