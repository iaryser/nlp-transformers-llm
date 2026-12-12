"""Small, offline fixtures; the production training code stays unchanged."""

import pytest
import torch
from transformers import AutoTokenizer, BertConfig, BertTokenizer, DataCollatorWithPadding


@pytest.fixture
def tokenizer(monkeypatch):
    vocabulary = (
        "[PAD] [UNK] [CLS] [SEP] [MASK] . it rained sam was wet walked home "
        "stayed safely inside the dog barked hungry fed ran"
    ).split()
    tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(vocabulary)})
    # Both preprocessing and data_loading construct a tokenizer at import time.
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    return tokenizer


@pytest.fixture
def preprocessing(tokenizer, monkeypatch):
    import preprocessing

    # Also replace the tokenizer when the module is cached from an earlier test.
    monkeypatch.setattr(preprocessing, "tokenizer", tokenizer)
    return preprocessing


@pytest.fixture
def data_loading(tokenizer, monkeypatch):
    import data_loading

    monkeypatch.setattr(data_loading, "tokenizer", tokenizer)
    monkeypatch.setattr(data_loading, "collator", DataCollatorWithPadding(tokenizer))
    return data_loading


@pytest.fixture
def samples():
    return [
        {
            "observation_1": "It rained.",
            "observation_2": "Sam was wet.",
            "hypothesis_1": "Sam walked home.",
            "hypothesis_2": "Sam stayed safely inside.",
            "label": 1,
        },
        {
            "observation_1": "The dog barked.",
            "observation_2": "The dog was hungry.",
            "hypothesis_1": "Sam fed the dog.",
            "hypothesis_2": "Sam ran.",
            "label": 2,
        },
    ]


@pytest.fixture
def batch(preprocessing, data_loading, samples):
    return data_loading.collate_fn(
        preprocessing.tokenize_dataset(samples, "fully_connected")
    )


@pytest.fixture
def tiny_model(tokenizer, monkeypatch):
    from models.bert import TransformerClassifier

    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        pad_token_id=tokenizer.pad_token_id,
    )
    monkeypatch.setattr(BertConfig, "from_pretrained", lambda *a, **kw: config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = TransformerClassifier(
            pretrained=False, classifier_hidden_dim=8, classifier_dropout=0.2
        )
    return model.cpu().eval()
