"""Supervised warm start: train a LoRA on scripted correct runs, then merge it.

SkyRL's FSDP backend does not accept lora.init_adapter_path (Megatron only), so
the adapter is merged into the base weights and GRPO trains a fresh LoRA on top.
The fresh LoRA starts at zero, so GRPO's step 0 is exactly the warm-start policy,
and the KL reference (trainer.ref.model.path defaults to the policy path) is the
warm-start model.

GPU only. Run inside SkyRL's environment (torch, transformers 5.16.1, peft 0.18.1).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil
import time

from .scripted import read_rows, tokenize


def train_adapter(examples: list[dict], model_path: str, out: Path, rank: int, alpha: int,
                  lr: float, epochs: float, accum: int, seed: int = 0) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    data = [tokenize(e, tokenizer) | {"kind": e["kind"]} for e in examples]
    # Same class and module names SkyRL trains with language_model_only=true.
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=alpha,
                                             target_modules="all-linear", lora_dropout=0.0,
                                             bias="none"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = math.ceil(len(data) * epochs / accum)
    warmup = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = random.Random(seed)
    order = []
    while len(order) < total * accum:
        epoch = list(range(len(data)))
        rng.shuffle(epoch)
        order += epoch
    order = order[:total * accum]
    model.train()
    hits, seen, losses, start = Counter(), Counter(), [], time.time()
    for i, idx in enumerate(order):
        ex = data[idx]
        ids = torch.tensor([ex["input_ids"]], device="cuda")
        labels = torch.tensor([ex["labels"]], device="cuda")
        out_ = model(input_ids=ids, labels=labels)
        (out_.loss / accum).backward()
        losses.append(out_.loss.item())
        with torch.no_grad():  # was the whole action predicted right (teacher forced)?
            pred = out_.logits[0, :-1].argmax(-1)
            mask = labels[0, 1:] != -100
            seen[ex["kind"]] += 1
            hits[ex["kind"]] += bool((pred[mask] == labels[0, 1:][mask]).all())
        if (i + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step = (i + 1) // accum
            if step % 10 == 0 or step == total:
                acc = " ".join(f"{k} {hits[k] / seen[k]:.0%}" for k in sorted(seen))
                print(f"[warmstart] step {step}/{total} loss {sum(losses) / len(losses):.4f} "
                      f"action accuracy: {acc} ({time.time() - start:.0f}s)", flush=True)
                hits, seen, losses = Counter(), Counter(), []
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    stats = {"examples": len(data), "kinds": dict(Counter(e["kind"] for e in examples)),
             "optimizer_steps": total, "rank": rank, "alpha": alpha, "lr": lr, "epochs": epochs,
             "grad_accum": accum, "seconds": round(time.time() - start)}
    (out / "warmstart_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def adapter_targets(adapter_keys) -> dict[str, tuple[str, str]]:
    """PEFT tensor names -> {checkpoint weight key: (lora_A key, lora_B key)}.

    PEFT on Qwen3_5ForCausalLM names modules base_model.model.model.layers.*; the
    original Qwen3.5 checkpoint (a vision-language layout) stores the same
    weights under model.language_model.layers.*.
    """
    targets = {}
    for key in adapter_keys:
        if not key.endswith(".lora_A.weight"):
            continue
        module = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        if not module.startswith("model."):
            raise ValueError(f"Unexpected adapter module {module}")
        weight = "model.language_model." + module.removeprefix("model.") + ".weight"
        targets[weight] = (key, key.replace(".lora_A.", ".lora_B."))
    return targets


def merge_into_checkpoint(base_dir: Path, adapter_dir: Path, out: Path) -> int:
    """Write base weights + scale * B @ A for every adapted module, same file layout."""
    import torch
    from safetensors.torch import load_file, save_file

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    if config.get("use_rslora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("Only plain LoRA adapters can be merged here")
    scale = config["lora_alpha"] / config["r"]
    lora = load_file(str(adapter_dir / "adapter_model.safetensors"))
    targets = adapter_targets(lora)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(base_dir, out, ignore=shutil.ignore_patterns(".cache", "*.safetensors"))
    merged = set()
    for shard in sorted(base_dir.glob("*.safetensors")):
        tensors = load_file(str(shard))
        for name in tensors.keys() & targets.keys():
            a_key, b_key = targets[name]
            delta = (lora[b_key].float() @ lora[a_key].float()) * scale
            tensors[name] = (tensors[name].float() + delta.to(tensors[name].device)).to(tensors[name].dtype)
            merged.add(name)
        save_file(tensors, str(out / shard.name), metadata={"format": "pt"})
    missing = sorted(targets.keys() - merged)
    if missing:
        raise ValueError(f"{len(missing)} adapted modules not found in the base checkpoint: {missing[:3]}")
    return len(merged)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--examples", type=Path, required=True)
    t.add_argument("--model", required=True, help="local base model directory")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--rank", type=int, required=True)
    t.add_argument("--alpha", type=int, required=True)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--grad-accum", type=int, default=16)
    m = sub.add_parser("merge")
    m.add_argument("--model", type=Path, required=True)
    m.add_argument("--adapter", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cmd == "train":
        stats = train_adapter(read_rows(args.examples), args.model, args.out, args.rank,
                              args.alpha, args.lr, args.epochs, args.grad_accum)
        print(json.dumps(stats, indent=2))
    else:
        n = merge_into_checkpoint(args.model, args.adapter, args.out)
        print(f"[warmstart] merged {n} LoRA modules into {args.out}")


if __name__ == "__main__":
    main()
