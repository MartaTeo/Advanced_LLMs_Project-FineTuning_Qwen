import pytest
import torch
from transformers import AutoModelForCausalLM

from scifact_lora.data import load_split
from scifact_lora.modeling import MODEL_NAME, MODEL_REVISION, encode, generate, load_tokenizer
from scifact_lora.prompts import build_prompt, build_target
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
    assert tokenizer.eos_token == "<|im_end|>"  # the end of an assistant turn, where generation stops
    assert example["input_ids"][-len(target):] == target


def test_generate_is_plain_greedy_decoding():
    """The checkpoint's generation_config (repetition penalty, sampling) must not leak into generate()."""
    tokenizer = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=torch.float32).eval()
    prompt = build_prompt(tokenizer, load_split("val")[0], "evidence")
    ids = encode(tokenizer, prompt)
    with torch.no_grad():
        for _ in range(24):
            next_id = model(input_ids=torch.tensor([ids])).logits[0, -1].argmax().item()
            ids.append(next_id)
            if next_id == tokenizer.eos_token_id:
                break
    expected = tokenizer.decode(ids[len(encode(tokenizer, prompt)):], skip_special_tokens=True)
    assert generate(model, tokenizer, [prompt], max_new_tokens=24) == [expected]


def test_target_loss_matches_library_loss():
    """target_loss computes logits only at target positions; the loss must not change."""
    tokenizer = load_tokenizer()
    pairs = load_split("train")[:3]
    batch = collate([encode_example(tokenizer, p, "evidence") for p in pairs], tokenizer.pad_token_id)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=torch.float32).eval()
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


def test_recorded_sample_stays_fixed_when_training_seed_changes(tmp_path, monkeypatch):
    """The saved provenance must describe the actual fixed sample, before any model loads."""
    import hashlib
    import json
    import sys
    import scifact_lora.train as training

    original_root = training.REPO_ROOT
    split_folder = tmp_path / "data" / "splits"
    split_folder.mkdir(parents=True)
    split_bytes = (original_root / "data/splits/train.csv").read_bytes()
    (split_folder / "train.csv").write_bytes(split_bytes)
    monkeypatch.setattr(training, "REPO_ROOT", tmp_path)

    def stop_before_model_load(*args, **kwargs):
        raise RuntimeError("Stopped before model loading")

    monkeypatch.setattr(training.AutoModelForCausalLM, "from_pretrained", stop_before_model_load)
    saved_samples = []
    for training_seed in [42, 43]:
        name = f"provenance_seed_{training_seed}"
        monkeypatch.setattr(sys, "argv", [
            "train", "--format", "verdict", "--n_train", "2",
            "--sample_seed", "42", "--seed", str(training_seed),
            "--device", "cpu", "--name", name,
        ])
        with pytest.raises(RuntimeError, match="Stopped before model loading"):
            training.main()
        sample = json.loads((tmp_path / "outputs/runs" / name / "train_sample.json").read_text())
        saved_samples.append(sample)

    assert saved_samples[0] == saved_samples[1]
    expected_pairs = training.training_subset(load_split("train"), 2, 42)
    expected_ids = [{"claim_id": pair["claim_id"], "doc_id": pair["doc_id"]} for pair in expected_pairs]
    assert saved_samples[0]["pairs"] == expected_ids
    assert saved_samples[0]["sample_seed"] == 42
    assert saved_samples[0]["train_split_sha256"] == hashlib.sha256(split_bytes).hexdigest()
    expected_hash = hashlib.sha256(json.dumps(expected_ids, sort_keys=True).encode("utf-8")).hexdigest()
    assert saved_samples[0]["ordered_pairs_sha256"] == expected_hash
