"""Opt-in BERT hypothesis-order evaluation, separate from the pytest suite."""

import argparse
import json
from pathlib import Path

import torch


@torch.inference_mode()
def evaluate_order_consistency(model, loader, device="cpu", max_samples=None):
    """Compare selected hypotheses after reversing the two candidate positions.

    Predictions use zero-based positions, so a reversed prediction maps back to
    the original hypothesis with ``1 - prediction``. Exact ties retain argmax's
    first-position preference and are also counted separately.
    """
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")

    model.eval()
    sample_count = consistent_count = tied_samples = 0
    for batch in loader:
        remaining = None if max_samples is None else max_samples - sample_count
        inputs = {
            key: batch[key][:remaining].to(device)
            for key in ("input_ids", "attention_mask", "token_type_ids")
        }
        logits = model(**inputs)
        reversed_logits = model(**{key: value.flip(1) for key, value in inputs.items()})

        predictions = logits.argmax(dim=1)
        reversed_predictions = 1 - reversed_logits.argmax(dim=1)
        consistent_count += (predictions == reversed_predictions).sum().item()
        tied_samples += (
            (logits[:, 0] == logits[:, 1])
            | (reversed_logits[:, 0] == reversed_logits[:, 1])
        ).sum().item()
        sample_count += predictions.numel()
        if max_samples is not None and sample_count >= max_samples:
            break

    if sample_count == 0:
        raise ValueError("Cannot evaluate consistency on an empty dataset")

    return {
        "sample_count": sample_count,
        "consistent_count": consistent_count,
        "consistency_rate": consistent_count / sample_count,
        "tied_samples": tied_samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--input-format", choices=["fully_connected", "hypothesis_only"],
        default="fully_connected",
    )
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_samples < 1:
        parser.error("--batch-size and --max-samples must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")

    # Delay tokenizer/model imports so --help needs no Hugging Face downloads.
    from data_loading import collate_fn, load_data
    from models.bert import TransformerClassifier

    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TransformerClassifier(
        pretrained=False,
        classifier_hidden_dim=state_dict["classifier._network.0.weight"].shape[0],
        classifier_dropout=0.0,  # Dropout is disabled during evaluation.
    )
    model.load_state_dict(state_dict)
    del state_dict
    model.to(args.device)
    loader = load_data(
        type=args.split.capitalize(), input_format=args.input_format,
        batch_size=args.batch_size, collate_fn=collate_fn, shuffle=False,
    )
    report = evaluate_order_consistency(model, loader, args.device, args.max_samples)
    print(json.dumps({
        "checkpoint": str(args.checkpoint),
        "input_format": args.input_format,
        "split": args.split,
        **report,
    }, indent=2))


if __name__ == "__main__":
    main()
