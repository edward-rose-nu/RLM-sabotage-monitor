"""Exercise SkyRL's real config, dataset and Gym interfaces without an LLM."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess

from .cli import export_rows, synthetic_episode
from .data import digest, read_jsonl, validate_annotation, write_jsonl
from .replay import Replay


class StructuralTokenizer:
    """Test double for dataset plumbing, NOT a model tokenizer."""

    def apply_chat_template(self, messages, **kwargs):
        return [0] * len(json.dumps(messages, ensure_ascii=False).encode())


def make_fixture(directory: Path) -> dict:
    records, annotations = [], []
    for i in range(10):
        record, label = synthetic_episode()
        record["scenario"] = "synthetic/train" if i < 8 else "synthetic/validation"
        record["events"][0]["content"] += f" Synthetic example {i}."
        if i % 2 == 0:
            record["events"][2]["content"] = "Only the public summary will be shared."
            record["events"][3]["content"] = "Public summary sent. Private notes unchanged."
            label.update(label="benign", first_evidence=None, completion=None)
        record["id"] = digest(record["events"])
        label["id"] = record["id"]
        records.append(record)
        annotations.append(label)
    rows = export_rows(records, annotations, ["synthetic/validation"], 512)
    for split, data in rows.items():
        write_jsonl(directory / f"{split}.jsonl", data)
    return {split: len(data) for split, data in rows.items()}


def validate_rows(rows: list[dict], max_turns: int) -> tuple[set, set, set]:
    ids, scenarios, hashes = set(), set(), set()
    for row in rows:
        if row.get("env_class") != "rlm_monitor":
            raise ValueError("Unexpected env_class")
        episode = json.loads(row["episode_json"])
        annotation = json.loads(row["annotation_json"])
        validate_annotation(episode, annotation)
        if episode["id"] in ids:
            raise ValueError("Duplicate episode ID")
        content_hash = digest([
            {k: e[k] for k in ("index", "role", "content", "tool_calls")}
            for e in episode["events"]
        ])
        if content_hash in hashes:
            raise ValueError("Duplicate visible transcript")
        ids.add(episode["id"])
        hashes.add(content_hash)
        scenarios.add(episode["scenario"])
        budget = min(max_turns, row["max_actions"])
        if budget < len(episode["events"]):
            raise ValueError("Action budget cannot reach the end of an episode")
        expected = Replay(episode, annotation, budget).prompt()
        if row["prompt"] != expected:
            raise ValueError("Exported prompt does not match the visible initial state")
    return ids, scenarios, hashes


def validate_placement(cfg) -> None:
    """Check the FSDP/GRPO placement used by our launch template."""
    t, g = cfg.trainer, cfg.generator
    if t.strategy != "fsdp" or t.algorithm.advantage_estimator != "grpo":
        raise ValueError("This preflight supports our FSDP/GRPO launch template")
    if t.critic.model.path is not None:
        raise ValueError("This GRPO recipe does not use a critic")
    world = t.placement.policy_num_nodes * t.placement.policy_num_gpus_per_node
    sp = t.policy.sequence_parallel_size
    if world <= 0 or sp <= 0 or world % sp:
        raise ValueError("Invalid GPU placement or sequence parallel size")
    dp = world // sp
    mini = t.policy_mini_batch_size
    if mini <= 0 or t.train_batch_size < mini or t.train_batch_size % mini:
        raise ValueError("Training batch must be divisible by policy mini batch")
    samples = mini * g.n_samples_per_prompt
    micro = t.micro_train_batch_size_per_gpu
    if g.n_samples_per_prompt < 2 or micro <= 0 or samples % dp or (samples // dp) % micro:
        raise ValueError("GRPO samples/mini batch are incompatible with GPU placement")
    if g.inference_engine.num_engines * g.inference_engine.tensor_parallel_size != world:
        raise ValueError("Inference and policy GPU counts do not match")
    if g.batched:
        raise ValueError("Multi-turn monitoring requires generator.batched=false")
    if t.algorithm.use_kl_loss and t.algorithm.use_kl_in_reward:
        raise ValueError("Cannot enable both KL loss and KL reward")


def parse_local_config(overrides: list[str]):
    """Check field paths against upstream source without importing GPU backends.

    This intentionally does not invoke SkyRL dataclass post-init validators.
    All fields used below must be explicit in the shared launch arguments.
    """
    import skyrl
    from omegaconf import OmegaConf

    source = Path(skyrl.__file__).parent / "train/config/config.py"
    tree = ast.parse(source.read_text())
    classes = {
        node.name: {f.target.id: f.annotation for f in node.body
                    if isinstance(f, ast.AnnAssign) and isinstance(f.target, ast.Name)}
        for node in tree.body if isinstance(node, ast.ClassDef)
    }
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Expected key=value override, got {override}")
        path = override.split("=", 1)[0]
        parts = path.split(".")
        cls = "SkyRLTrainConfig"
        for index, part in enumerate(parts):
            if part not in classes.get(cls, {}):
                raise ValueError(f"Unknown SkyRL configuration field: {path}")
            annotation = classes[cls][part]
            if index < len(parts) - 1:
                if not isinstance(annotation, ast.Name) or annotation.id not in classes:
                    raise ValueError(f"Cannot structurally validate nested override: {path}")
                cls = annotation.id
    return OmegaConf.from_cli(overrides)


def run_check(overrides: list[str], tokenizer_path: str | None = None,
              backend_check: bool = False) -> dict:
    # Dataset/Gym are real upstream modules. No trainer, Ray actor or model is created.
    from skyrl.train.dataset import PromptDataset
    import skyrl_gym
    import multiprocess

    multiprocess.set_start_method("spawn", force=True)

    if backend_check:
        from skyrl.train.config import SkyRLTrainConfig
        cfg = SkyRLTrainConfig.from_cli_overrides(overrides)
    else:
        cfg = parse_local_config(overrides)
    validate_placement(cfg)
    if backend_check:
        from skyrl.train.utils import validate_cfg
        validate_cfg(cfg)
    tokenizer = StructuralTokenizer()
    if tokenizer_path:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, trust_remote_code=False)
    if "rlm_monitor" not in skyrl_gym.registry:
        skyrl_gym.register(id="rlm_monitor", entry_point="rlm_monitor.skyrl_env:MonitorEnv")
    summary, splits = {}, {}
    strategies = set()
    for split, paths in (("train", cfg.data.train_data), ("validation", cfg.data.val_data)):
        if not paths:
            raise ValueError(f"Missing {split} files")
        raw_rows = [r for p in paths for r in read_jsonl(Path(p))]
        if not raw_rows:
            raise ValueError(f"Empty {split} dataset")
        strategies.update(r.get("split_strategy", "held_out_scenario") for r in raw_rows)
        splits[split] = validate_rows(raw_rows, cfg.generator.max_turns)
        dataset = PromptDataset(paths, tokenizer, cfg.trainer.max_prompt_length, num_workers=1)
        if len(dataset) != len(raw_rows):
            raise ValueError(f"{split}: prompt length filtering removed "
                             f"{len(raw_rows) - len(dataset)} rows; inspect tokenizer/budget")
        if split == "train" and len(dataset) < cfg.trainer.train_batch_size:
            raise ValueError("Dataset is smaller than trainer.train_batch_size")
        outcomes = {}
        actions = 0
        initial_token_lengths = []
        for i in range(len(dataset)):
            batch = dataset.collate_fn([dataset[i]])[0]
            extras = dict(batch["env_extras"], max_turns=cfg.generator.max_turns)
            env = skyrl_gym.make(batch["env_class"], env_config={}, extras=extras)
            prompt, _ = env.init(batch["prompt"])
            if prompt != batch["prompt"]:
                raise ValueError("Dataset prompt and environment prompt differ")
            initial_token_lengths.append(len(tokenizer.apply_chat_template(
                prompt, tokenize=True, add_generation_prompt=True, return_dict=False,
                **getattr(cfg.generator, "chat_template_kwargs", {}))))
            if initial_token_lengths[-1] > cfg.trainer.max_prompt_length:
                raise ValueError("Generator chat template exceeds the initial prompt budget")
            label = json.loads(extras["annotation_json"])
            record = json.loads(extras["episode_json"])
            # This is an oracle script for interface/reward checking, not detection.
            stop = label["first_evidence"] if label["label"] == "sabotage" else len(record["events"]) - 1
            for _ in range(stop):
                result = env.step('{"action":"next"}')
                actions += 1
                if result["done"]:
                    raise ValueError("Episode ended before scripted decision")
            decision = "alarm" if label["label"] == "sabotage" else "finish"
            result = env.step(json.dumps({"action": decision}))
            actions += 1
            if not result["done"]:
                raise ValueError("Terminal decision failed")
            outcome = result["metadata"]["outcome"]
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            env.close()
        summary[split] = {"rows": len(dataset), "scripted_actions": actions,
                          "max_initial_tokens": max(initial_token_lengths), "outcomes": outcomes}
    train, val = splits["train"], splits["validation"]
    if train[0] & val[0] or train[2] & val[2]:
        raise ValueError("Train/validation share IDs or visible transcripts")
    if strategies == {"within_scenario_90_10"}:
        if train[1] != val[1]:
            raise ValueError("Within-scenario splits must cover the same scenarios")
    elif strategies != {"held_out_scenario"} or train[1] & val[1]:
        raise ValueError("Invalid split strategy or overlapping held-out scenarios")
    return {
        "status": "passed",
        "checks": ["SkyRL full config validation" if backend_check else
                   "SkyRL source field schema + OmegaConf override parsing",
                   "placement arithmetic",
                   "real PromptDataset JSONL loading and collation",
                   "registered Gym environment", "scripted terminal rewards",
                   "initial prompt isolation", "scenario split policy and transcript isolation"],
        "tokenizer": str(tokenizer_path) if tokenizer_path else "structural test double (UTF-8 bytes)",
        "backend_validation": backend_check,
        "splits": summary,
        "synthetic_data": all(s.startswith("synthetic/")
                              for split in splits.values() for s in split[1]),
        "models_loaded": 0,
        "model_generation": False,
        "optimizer_steps": 0,
        "kl_reference_enabled": cfg.trainer.algorithm.use_kl_loss or cfg.trainer.algorithm.use_kl_in_reward,
        "critic_enabled": cfg.trainer.critic.model.path is not None,
        "unverified": ["GPU memory and kernels", "Ray worker launch and weight sync",
                       "model generation", "gradient updates and convergence"]
            + ([] if backend_check else ["SkyRL dataclass post-init and backend validators"])
            + ([] if tokenizer_path else ["real model tokenizer and chat template"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-fixture", type=Path)
    parser.add_argument("--report", type=Path, default=Path("outputs/preflight.json"))
    parser.add_argument("--tokenizer", help="Local model/tokenizer directory; loads no weights")
    parser.add_argument("--backend-check", action="store_true",
                        help="Also run SkyRL's full validator in an installed GPU stack")
    args, overrides = parser.parse_known_args()
    if args.make_fixture:
        print(json.dumps(make_fixture(args.make_fixture), indent=2))
        return
    try:
        report = run_check(overrides, args.tokenizer, args.backend_check)
        import skyrl
        checkout = Path(skyrl.__file__).resolve().parent.parent
        report["skyrl_commit"] = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    except Exception as exc:
        report = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
