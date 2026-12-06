"""LoRA fine-tuning of Qwen2.5-0.5B-Instruct for one output format.

    uv run python -m scifact_lora.train --format evidence --n_train 500
    uv run python -m scifact_lora.train --format verdict --smoke     # quick pipeline check, any machine

Loss is on the target tokens only. After each epoch the model generates on the
validation set; the adapter with the best validation macro-F1 is kept.

Writes:
    outputs/adapters/<name>/      best adapter (not committed)
    outputs/runs/<name>/          run_info.json, train_log.jsonl, val_predictions.jsonl, val_metrics.json
--smoke writes everything under outputs/smoke/ instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from scifact_lora.data import REPO_ROOT, load_jsonl, load_split
from scifact_lora.evaluate import summarise
from scifact_lora.modeling import (
    DTYPES, MODEL_NAME, MODEL_REVISION, PeakMemory, encode, environment_info, get_device, load_tokenizer, set_seed,
)
from scifact_lora.predict import run_inference, write_jsonl
from scifact_lora.prompts import FORMATS, build_prompt, build_target

IGNORE = -100


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", required=True, choices=FORMATS)
    parser.add_argument("--n_train", type=int, default=None, help="first N of the seeded shuffle (nested subsets); default all")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    # On MPS, larger micro-batches give no speed-up and cost memory (micro-batch 2 needs about 19 GB
    # on the longest examples, 1 needs about 11 GB), so the default is 1 with 16 accumulation steps.
    parser.add_argument("--batch_size", type=int, default=1, help="micro-batch size")
    parser.add_argument("--grad_accum", type=int, default=16, help="effective batch = batch_size * grad_accum")
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--precision", default="fp32", choices=list(DTYPES))
    parser.add_argument("--gradient_checkpointing", action="store_true", help="less memory, about 35%% slower")
    parser.add_argument("--seed", type=int, default=42, help="model initialisation, dropout and training order")
    parser.add_argument("--sample_seed", type=int, default=None, help="training sample shuffle; defaults to --seed for compatibility")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--val_limit", type=int, default=None, help="only the first N validation pairs")
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--name", default=None, help="default: <format>_n<n_train>_s<seed>")
    parser.add_argument("--out_root", default="outputs")
    parser.add_argument("--smoke", action="store_true", help="20 pairs, 1 epoch, 10 validation pairs")
    args = parser.parse_args(argv)
    if args.smoke:
        args.n_train, args.epochs, args.val_limit = 20, 1, 10
        args.batch_size, args.grad_accum = 1, 2
        args.out_root = "outputs/smoke"
    return args


def training_subset(pairs: list[dict], n: int | None, seed: int) -> list[dict]:
    """The first n pairs of a seeded shuffle, so smaller subsets are contained in larger ones."""
    order = list(range(len(pairs)))
    random.Random(seed).shuffle(order)
    return [pairs[i] for i in order[: n or len(pairs)]]


def encode_example(tokenizer, pair: dict, fmt: str) -> dict:
    prompt_ids = encode(tokenizer, build_prompt(tokenizer, pair, fmt))
    target_ids = encode(tokenizer, build_target(pair, fmt)) + [tokenizer.eos_token_id]  # <|im_end|>
    return {"input_ids": prompt_ids + target_ids, "labels": [IGNORE] * len(prompt_ids) + target_ids}


def collate(examples: list[dict], pad_id: int) -> dict[str, torch.Tensor]:
    width = max(len(e["input_ids"]) for e in examples)
    ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(examples), width), dtype=torch.long)
    for row, e in enumerate(examples):
        n = len(e["input_ids"])
        ids[row, :n] = torch.tensor(e["input_ids"])
        labels[row, :n] = torch.tensor(e["labels"])
        mask[row, :n] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def target_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean cross-entropy over the target tokens.

    Computes logits only at the positions that predict a target token. Full-vocabulary
    logits for every prompt token (about 152k values per token, up to 2,048 tokens per
    example) would otherwise take most of the memory.
    """
    labels = batch["labels"]
    # the logits at position i predict token i + 1
    positions = torch.nonzero((labels[:, 1:] != IGNORE).any(dim=0)).squeeze(1)
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], logits_to_keep=positions).logits
    targets = labels[:, positions + 1]
    return torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=IGNORE
    )


def accumulation_divisor(batch_index: int, total_batches: int, grad_accum: int) -> int:
    """Average over the actual micro-batches in this optimiser step.

    The final window can contain fewer than grad_accum micro-batches.
    Dividing that window by grad_accum would shrink its gradient.
    """
    window_start = (batch_index // grad_accum) * grad_accum
    return min(grad_accum, total_batches - window_start)


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def main() -> None:
    args = parse_args()
    train(args)


def train(args: argparse.Namespace, *, topic_data: Path | None = None, progress=None) -> dict:
    """Run the original trainer with optional topic split files and progress bars."""
    def report(*values):
        if progress is None:
            print(*values)

    name = args.name or f"{args.format}_n{args.n_train or 'all'}_s{args.seed}"
    out = REPO_ROOT / args.out_root
    if args.smoke:
        run_dir, adapter_dir = out / name, out / name / "adapter"
    else:
        run_dir, adapter_dir = out / "runs" / name, out / "adapters" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = get_device() if args.device == "auto" else torch.device(args.device)
    tokenizer = load_tokenizer()

    sample_seed = args.seed if args.sample_seed is None else args.sample_seed
    train_path = REPO_ROOT / "data/splits/train.csv"
    if topic_data is None:
        train_pool = load_split("train")
        val_pairs = load_split("val")
    else:
        train_path = topic_data / "topic_train.jsonl"
        train_pool = load_jsonl(train_path)
        val_pairs = load_jsonl(topic_data / "topic_val.jsonl")
    val_pairs = val_pairs[: args.val_limit]
    train_pairs = training_subset(train_pool, args.n_train, sample_seed)
    sample_ids = [{"claim_id": pair["claim_id"], "doc_id": pair["doc_id"]} for pair in train_pairs]
    sample_hash = hashlib.sha256(json.dumps(sample_ids, sort_keys=True).encode("utf-8")).hexdigest()
    sample_record = {
        "sample_seed": sample_seed,
        "pairs": sample_ids,
        "ordered_pairs_sha256": sample_hash,
        "train_split_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    }
    if topic_data is not None:
        sample_record["val_split_sha256"] = hashlib.sha256(
            (topic_data / "topic_val.jsonl").read_bytes()
        ).hexdigest()
    (run_dir / "train_sample.json").write_text(json.dumps(sample_record, indent=2) + "\n")
    to_encode = progress(train_pairs, desc="Encode training pairs", unit="pair", leave=False) if progress else train_pairs
    examples = [encode_example(tokenizer, p, args.format) for p in to_encode]
    too_long = sum(len(e["input_ids"]) > args.max_length for e in examples)
    if too_long:
        raise SystemExit(f"{too_long} training examples exceed max_length={args.max_length}")

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=DTYPES[args.precision])
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=args.target_modules.split(","), task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.to(device)
    trainable, total = model.get_nb_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    micro_batches_per_epoch = math.ceil(len(examples) / args.batch_size)
    steps_per_epoch = math.ceil(micro_batches_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = cosine_with_warmup(optimizer, round(args.warmup_ratio * total_steps), total_steps)

    report(f"{name}: {len(examples)} training pairs, {len(val_pairs)} validation pairs, device {device.type}, "
          f"{trainable:,} trainable parameters ({trainable / total:.2%}), {total_steps} optimiser steps")

    memory = PeakMemory(device)
    log_path = run_dir / "train_log.jsonl"
    log = open(log_path, "w")
    best = {"macro_f1": -1.0, "epoch": None}
    epoch_times, step = [], 0
    run_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        running = []
        pbar = progress(batches, desc=f"Train · epoch {epoch}/{args.epochs}", unit="batch",
                        leave=False) if progress else None
        for b, batch_idx in enumerate(pbar if pbar is not None else batches):
            batch = {k: v.to(device) for k, v in collate([examples[i] for i in batch_idx], tokenizer.pad_token_id).items()}
            loss = target_loss(model, batch)
            divisor = accumulation_divisor(b, len(batches), args.grad_accum)
            (loss / divisor).backward()
            memory.sample()
            running.append(loss.item())
            if (b + 1) % args.grad_accum == 0 or b + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                entry = {"step": step, "epoch": epoch, "loss": sum(running) / len(running), "lr": scheduler.get_last_lr()[0]}
                log.write(json.dumps(entry) + "\n")
                log.flush()
                running = []
                if pbar is not None:
                    pbar.set_postfix(loss=f"{entry['loss']:.4f}", lr=f"{entry['lr']:.2e}", refresh=False)
                elif step % 10 == 0 or step == total_steps:
                    report(f"  step {step}/{total_steps}  loss {entry['loss']:.4f}  lr {entry['lr']:.2e}")
        train_seconds = time.time() - epoch_start

        eval_start = time.time()
        def validation_bar(batches):
            return progress(batches, desc=f"Validate · epoch {epoch}/{args.epochs}", unit="batch", leave=False)

        records = run_inference(model, tokenizer, val_pairs, args.format, "generate",
                                args.eval_batch_size, progress=validation_bar if progress else None)
        metrics = summarise(records, args.format)
        eval_seconds = time.time() - eval_start
        memory.sample()
        v = metrics["verdict"]
        entry = {"epoch": epoch, "val_macro_f1": v["macro_f1"], "val_accuracy": v["accuracy"], "val_valid_rate": v["valid_rate"],
                 "train_seconds": round(train_seconds, 1), "eval_seconds": round(eval_seconds, 1)}
        if "evidence" in metrics:
            entry["val_evidence_f1"] = metrics["evidence"]["sentence_f1"]
        log.write(json.dumps(entry) + "\n")
        log.flush()
        epoch_times.append(entry)
        report(f"epoch {epoch}: val macro-F1 {v['macro_f1']:.3f}, accuracy {v['accuracy']:.3f}, valid {v['valid_rate']:.0%} "
              f"(train {train_seconds:.0f}s, eval {eval_seconds:.0f}s)")

        if v["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": v["macro_f1"], "epoch": epoch}
            model.save_pretrained(adapter_dir)
            write_jsonl(run_dir / "val_predictions.jsonl", records)
            (run_dir / "val_metrics.json").write_text(json.dumps({"epoch": epoch, "metrics": metrics}, indent=2) + "\n")
    log.close()

    run_info = {
        "name": name,
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "config": vars(args),
        "n_train_pairs": len(examples),
        "training_sample_seed": sample_seed,
        "training_sample_sha256": sample_hash,
        "training_sample_file": "train_sample.json",
        "n_val_pairs": len(val_pairs),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "optimiser_steps": total_steps,
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["macro_f1"],
        "epochs": epoch_times,
        "total_seconds": round(time.time() - run_start, 1),
        "peak_memory": memory.report(),
        "adapter_dir": str(adapter_dir.relative_to(REPO_ROOT)),
        "environment": environment_info(device),
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    mem = memory.report()
    report(f"best epoch {best['epoch']} (val macro-F1 {best['macro_f1']:.3f}); {run_info['total_seconds']:.0f}s total, "
          f"peak memory {mem['tensors_gb']} GB in tensors, {mem['total_gb']} GB reserved")
    report("wrote", run_dir.relative_to(REPO_ROOT), "and", adapter_dir.relative_to(REPO_ROOT))
    return run_info


if __name__ == "__main__":
    main()
