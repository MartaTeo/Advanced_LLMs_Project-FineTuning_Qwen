import pytest
import torch
from transformers import AutoModelForCausalLM

from scifact_lora.data import load_split
from scifact_lora.modeling import MODEL_NAME, load_tokenizer
from scifact_lora.prompts import build_target
from scifact_lora.train import accumulation_divisor, IGNORE, collate, encode_example, target_loss, training_subset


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


@pytest.mark.parametrize("count, window", [(7, 3), (6, 3), (2, 16)])
def test_accumulation_matches_mean_loss_updates(count, window):
    """Uneven final windows must give the same updates as their mean loss."""
    accumulated = torch.tensor(0.5, requires_grad=True)
    reference = accumulated.detach().clone().requires_grad_()
    optimiser = torch.optim.SGD([accumulated], lr=0.01)
    reference_optimiser = torch.optim.SGD([reference], lr=0.01)
    inputs = torch.arange(1, count + 1, dtype=torch.float32)
    for index, value in enumerate(inputs):
        loss = (accumulated * value - 1).square()
        (loss / accumulation_divisor(index, count, window)).backward()
        if (index + 1) % window == 0 or index + 1 == count:
            optimiser.step()
            optimiser.zero_grad()
    for start in range(0, count, window):
        loss = (reference * inputs[start:start + window] - 1).square().mean()
        loss.backward()
        reference_optimiser.step()
        reference_optimiser.zero_grad()
    assert accumulated.item() == pytest.approx(reference.item(), rel=1e-6)
