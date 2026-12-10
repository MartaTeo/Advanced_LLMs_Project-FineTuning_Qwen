"""Model loading, batched generation, verdict scoring and run bookkeeping."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for the few ops MPS lacks

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scifact_lora.data import REPO_ROOT

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
# Pinned: the chat template lives in the tokenizer files, so it is part of the prompt.
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
# Model sizes, each pinned to a revision. "0.5b" is the default and the main experiment.
MODELS = {
    "0.5b": (MODEL_NAME, MODEL_REVISION),
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def get_device() -> torch.device:
    """CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS


def load_tokenizer(name: str = MODEL_NAME, revision: str = MODEL_REVISION):
    """Its eos token is <|im_end|>, the end of an assistant turn, so targets end with it."""
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(name: str = MODEL_NAME, precision: str = "fp32", device: torch.device | None = None,
               adapter: str | None = None, revision: str = MODEL_REVISION):
    """The untuned model, optionally with a trained LoRA adapter on top, ready for inference."""
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=DTYPES[precision])
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to(device or get_device())
    model.eval()
    return model


def encode(tokenizer, text: str) -> list[int]:
    """Token ids without special tokens (Qwen2.5 adds none by default; this keeps it explicit)."""
    return tokenizer(text, add_special_tokens=False).input_ids


def _left_pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, seq in enumerate(seqs):
        ids[row, width - len(seq):] = torch.tensor(seq)
        mask[row, width - len(seq):] = 1
    return ids, mask


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int = 8) -> list[str]:
    """Greedy completions, in the order of `prompts`. Prompts are batched by length to limit padding."""
    model.eval()
    device = next(model.parameters()).device
    encoded = [encode(tokenizer, p) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(encoded[i]))
    outputs: list[str | None] = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        ids, mask = _left_pad([encoded[i] for i in idx], tokenizer.pad_token_id)
        # The Instruct checkpoint's generation_config sets sampling and repetition_penalty 1.1;
        # the penalty would apply even to greedy decoding, so every setting is given here.
        generated = model.generate(
            input_ids=ids.to(device), attention_mask=mask.to(device),
            max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        for i, row in zip(idx, generated[:, ids.shape[1]:]):
            outputs[i] = tokenizer.decode(row, skip_special_tokens=True)
    return outputs


@torch.no_grad()
def score_candidates(model, tokenizer, prompts: list[str], candidates: dict[str, str]) -> list[dict[str, float]]:
    """Log-probability of each complete candidate answer after each prompt."""
    model.eval()
    device = next(model.parameters()).device
    names = list(candidates)
    cand_ids = [encode(tokenizer, candidates[n]) for n in names]
    keep = max(len(c) for c in cand_ids) + 1
    scores = []
    for prompt in prompts:
        p_ids = encode(tokenizer, prompt)
        ids, mask = _left_pad([p_ids + c for c in cand_ids], tokenizer.pad_token_id)
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), logits_to_keep=keep).logits
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        row_scores = {}
        for row, (name, c) in enumerate(zip(names, cand_ids)):
            # logits[:, j] predicts the token after position (width - keep + j)
            positions = range(keep - len(c) - 1, keep - 1)
            row_scores[name] = float(sum(logprobs[row, pos, tok] for pos, tok in zip(positions, c)))
        scores.append(row_scores)
    return scores


class PeakMemory:
    """Largest device memory seen, sampled after each optimiser step.

    tensors  memory held by tensors (CUDA: allocator peak; MPS: sampled)
    total    memory reserved by the backend, including its cache (CUDA: reserved; MPS: Metal driver)
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.tensors = 0
        self.total = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def sample(self) -> None:
        if self.device.type == "mps":
            self.tensors = max(self.tensors, torch.mps.current_allocated_memory())
            self.total = max(self.total, torch.mps.driver_allocated_memory())
        elif self.device.type == "cuda":
            self.tensors = max(self.tensors, torch.cuda.max_memory_allocated())
            self.total = max(self.total, torch.cuda.max_memory_reserved())

    def report(self) -> dict:
        return {"tensors_gb": round(self.tensors / 1024**3, 2), "total_gb": round(self.total / 1024**3, 2)}


def environment_info(device: torch.device, name: str = MODEL_NAME, revision: str = MODEL_REVISION) -> dict:
    """What produced a result: code version, hardware and package versions."""
    import peft
    import transformers

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    return {
        "model": name,
        "model_revision": revision,
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "device": device.type,
        "machine": f"{platform.system()} {platform.machine()}, {platform.processor() or 'unknown cpu'}",
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else ("Apple MPS" if device.type == "mps" else None),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
    }
