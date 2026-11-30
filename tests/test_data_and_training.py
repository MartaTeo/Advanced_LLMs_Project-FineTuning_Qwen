import pytest
import torch
from transformers import AutoModelForCausalLM

from scifact_lora.data import load_split
from scifact_lora.modeling import MODEL_NAME, load_tokenizer
from scifact_lora.prompts import build_target
from scifact_lora.train import IGNORE, collate, encode_example, target_loss, training_subset


def test_train_and_val_share_no_claim_or_abstract():
    train, val = load_split("train"), load_split("val")
    assert len(train) == 735 and len(val) == 184
    assert not {p["claim_id"] for p in train} & {p["claim_id"] for p in val}
    assert not {p["doc_id"] for p in train} & {p["doc_id"] for p in val}


def test_training_subsets_are_nested():
    pairs = load_split("train")
    small, large = training_subset(pairs, 250, 42), training_subset(pairs, 500, 42)
    assert large[:250] == small


def test_loss_only_on_target_and_eos():
    tokenizer = load_tokenizer()
    pair = load_split("train")[0]
    example = encode_example(tokenizer, pair, "evidence")
    target = [t for t in example["labels"] if t != IGNORE]
    assert tokenizer.decode(target[:-1]) == build_target(pair, "evidence")
    assert target[-1] == tokenizer.eos_token_id
    assert example["input_ids"][-len(target):] == target


def test_target_loss_matches_library_loss():
    """target_loss computes logits only at target positions; the loss must not change."""
    tokenizer = load_tokenizer()
    pairs = load_split("train")[:3]
    batch = collate([encode_example(tokenizer, p, "evidence") for p in pairs], tokenizer.pad_token_id)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).eval()
    with torch.no_grad():
        assert target_loss(model, batch).item() == pytest.approx(model(**batch).loss.item(), rel=1e-4)
