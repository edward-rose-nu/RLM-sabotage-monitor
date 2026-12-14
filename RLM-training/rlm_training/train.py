"""SkyRL entrypoint: Zian's rlm_monitor.train with the guarded pilot environment.

Registers it under the same id ("rlm_monitor") that exported rows name.

Our flags come before SkyRL's key=value overrides:
  --run-dir DIR     write monitor/steps.jsonl and evals/*.json there
  --full-val PATH   also evaluate on these rows after the last step (eval_full/*)
  --eval-only NAME  no training: evaluate data.val_data once, save evals/NAME.json
"""

import argparse
import asyncio
import copy
import json
import os
from pathlib import Path
import sys
import time

import ray
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp, validate_cfg
from skyrl.train.utils import initialize_ray
from skyrl_gym.envs import register


from skyrl.backends.skyrl_train.inference_servers.base import InferenceEngineInput
from skyrl.backends.skyrl_train.inference_servers.utils import resolve_policy_model_name
from skyrl.train.generators.skyrl_gym_generator import SkyRLGymGenerator
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils.callbacks import TrainingCallback

from . import ask
from .final import monitor


class PilotGenerator(SkyRLGymGenerator):
    def _update_chat_history(self, chat_history, output, new_obs):
        # SkyRL keeps a reference to this list for the next generation step.
        del chat_history[2:]
        return super()._update_chat_history(chat_history, output, new_obs)

    def _setup_env_extras(self, env_class, env_extras, sampling_params, trajectory_id):
        """Rows staged with rlm="ask" get ask_callback: one recursive call to the policy, depth 1.

        The answer is an observation: its tokens are never trained.
        """
        if env_extras.get("rlm") != "ask":
            return env_extras
        if self.env_executor is None:  # the callback blocks, so it must not run on the loop
            raise ValueError("ask needs environment.skyrl_gym.max_env_workers > 0")

        async def generate(messages):
            ids = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=False,
                **self.generator_cfg.chat_template_kwargs)
            output = await self.inference_engine_client.generate(
                InferenceEngineInput(prompt_token_ids=[ids], sampling_params=sampling_params),
                model=self.policy_model_name)
            return output["responses"][0]

        return {**env_extras,
                "ask_callback": ask.blocking_callback(asyncio.get_running_loop(), generate)}


def _drain():
    from .env import drain_episodes
    return drain_episodes()


def save_eval(run_dir, name, step, episodes):
    summary = {"name": name, "step": step, **monitor.eval_summary(episodes)}
    out = Path(run_dir) / "evals"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({**summary, "episodes": episodes}, indent=1) + "\n")
    print(f"[eval] {name} step {step}: correct {summary['correct']:.0%} of "
          f"{summary['transcripts']} | caught {summary['sabotage_caught']:.0%} "
          f"(early {summary['sabotage_caught_early']:.0%}) | benign cleared "
          f"{summary['benign_cleared']:.0%} | mean reward {summary['mean_reward']:+.3f}", flush=True)
    return summary


class PilotTrainer(RayPPOTrainer):
    """Adds the early collapse monitor and the full validation pass at the end."""

    def __init__(self, *args, run_dir=None, full_eval_dataset=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_dir = Path(run_dir) if run_dir else None
        self.full_eval_dataset = full_eval_dataset
        self.steps_file = self.run_dir / "monitor" / "steps.jsonl" if self.run_dir else None
        self.history = monitor.read_jsonl(self.steps_file) if self.steps_file else []
        self.pending = None
        self.add_callback(_MonitorCallback())

    async def generate(self, input_batch):
        _drain()  # anything left over is not from this step
        return await super().generate(input_batch)

    def postprocess_generator_output(self, generator_output, uids, *args, **kwargs):
        last = generator_output.get("is_last_step") or [True] * len(uids)
        rewards = [sum(r) if isinstance(r, list) else r for r in generator_output["rewards"]]
        final_uids = [u for u, is_last in zip(uids, last) if is_last]
        final_rewards = [r for r, is_last in zip(rewards, last) if is_last]
        self.pending = monitor.step_stats(final_uids, final_rewards, _drain())
        for key in ("reward_mean", "alarm", "finish", "other", "invalid_per_episode",
                    "tools_per_episode", "varied_groups"):
            self.all_metrics[f"monitor/{key}"] = float(self.pending[key])
        return super().postprocess_generator_output(generator_output, uids, *args, **kwargs)

    async def eval(self, vllm_metrics_scraper=None):
        _drain()
        metrics = await super().eval(vllm_metrics_scraper=vllm_metrics_scraper)
        if self.run_dir:
            name = f"val30_step{self.global_step:03d}"
            s = save_eval(self.run_dir, name, self.global_step, _drain())
            metrics.update({f"eval_summary/{k}": float(v) for k, v in s.items()
                            if isinstance(v, (int, float)) and k != "step"})
        end_step = len(self.train_dataloader) * self.cfg.trainer.epochs
        if self.full_eval_dataset is not None and self.global_step >= end_step:
            metrics.update(await self.full_eval())
        return metrics

    async def full_eval(self):
        from skyrl.train.evaluate import evaluate
        from skyrl.train.utils.trainer_utils import build_dataloader
        cfg = copy.deepcopy(self.cfg)
        cfg.trainer.dump_eval_results = False
        await evaluate(eval_dataloader=build_dataloader(cfg, self.full_eval_dataset, is_train=False),
                       generator=self.generator, cfg=cfg, global_step=self.global_step,
                       tokenizer=self.tokenizer)
        s = save_eval(self.run_dir, f"val100_step{self.global_step:03d}_final",
                      self.global_step, _drain())
        return {f"eval_full/{k}": float(v) for k, v in s.items()
                if isinstance(v, (int, float)) and k != "step"}


def expected_rows(cfg, dataset, step):
    """Rows an uninterrupted run trains at `step` (1-based): replay a fresh, same-seed loader."""
    from skyrl.train.utils.trainer_utils import build_dataloader
    loader = build_dataloader(cfg, dataset, is_train=True)
    index = (step - 1) % len(loader)
    for i, batch in enumerate(loader):
        if i == index:
            return sorted((item["uid"] for item in batch), key=int)
    return None


class _MonitorCallback(TrainingCallback):
    def on_train_start(self, trainer, callback_input, control):
        step = callback_input.global_step
        if step > 0:  # resumed: SkyRL restored the dataloader position from data.pt
            trainer.expected = (step + 1, expected_rows(trainer.cfg, trainer.train_dataset, step + 1))
            print(f"[resume] resumed after global_step {step}; step {step + 1} should train rows "
                  f"{trainer.expected[1]}", flush=True)

    def on_log(self, trainer, callback_input, control):
        stats, trainer.pending = trainer.pending, None
        if stats is None or trainer.steps_file is None:
            return
        step = callback_input.global_step
        seconds = (callback_input.logs or {}).get("timing/step")
        record = {"step": step, "seconds": seconds, "time": time.time(), **stats}
        expected = getattr(trainer, "expected", None)
        if expected and expected[0] == step:
            ok = expected[1] == stats["rows"]
            print(f"[resume] data position {'OK' if ok else '!!!!! WRONG'}: step {step} trained rows "
                  f"{stats['rows']}, expected {expected[1]}", flush=True)
        resumed = [h for h in trainer.history if h["step"] == step]
        if resumed and resumed[-1]["rows"] != stats["rows"]:
            print(f"[resume] !!!!! step {step} trained different rows than an earlier session: "
                  f"{stats['rows']} vs {resumed[-1]['rows']}", flush=True)
        elif resumed:
            print(f"[resume] step {step} trained the same rows as an earlier session: OK", flush=True)
        trainer.history.append(record)
        monitor.append_jsonl(trainer.steps_file, record)
        if step <= monitor.EARLY_STEPS:
            print(monitor.line(step, seconds, stats), "| rows", stats["rows"], flush=True)
        if step in monitor.CHECK_STEPS:
            latest = {h["step"]: h for h in trainer.history}  # newest record per step
            warnings = monitor.collapse_warnings(list(latest.values()), step)
            for w in warnings or [f"[monitor] step {step} check: no collapse signs"]:
                print(w, flush=True)


class PilotExperiment(BasePPOExp):
    run_dir = None
    full_val = None

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        if not cfg.generator.step_wise_trajectories or cfg.generator.merge_stepwise_output:
            raise ValueError("Pilot requires independent per-step training prompts")
        return PilotGenerator(
            generator_cfg=cfg.generator, skyrl_gym_cfg=cfg.environment.skyrl_gym,
            inference_engine_client=inference_engine_client, tokenizer=tokenizer,
            policy_model_name=resolve_policy_model_name(cfg))

    def get_trainer(self, cfg, tracker, tokenizer, train_dataset, eval_dataset,
                    inference_engine_client, generator, colocate_pg):
        full = None
        if self.full_val:
            from skyrl.train.dataset import PromptDataset
            full = PromptDataset(datasets=[self.full_val], tokenizer=tokenizer,
                                 max_prompt_length=cfg.trainer.max_prompt_length,
                                 num_workers=8)
        return PilotTrainer(cfg=cfg, tracker=tracker, tokenizer=tokenizer,
                            train_dataset=train_dataset, eval_dataset=eval_dataset,
                            inference_engine_client=inference_engine_client, generator=generator,
                            colocate_pg=colocate_pg, run_dir=self.run_dir, full_eval_dataset=full)


class EvalOnlyExperiment(PilotExperiment):
    def get_train_dataset(self):
        return None

    async def evaluate_once(self, client, name):
        from skyrl.train.evaluate import evaluate
        from skyrl.train.utils.trainer_utils import build_dataloader
        await client.wake_up()
        generator = self.get_generator(self.cfg, self.tokenizer, client)
        _drain()
        await evaluate(eval_dataloader=build_dataloader(self.cfg, self.eval_dataset, is_train=False),
                       generator=generator, cfg=self.cfg, global_step=None, tokenizer=self.tokenizer)
        return save_eval(self.run_dir, name, 0, _drain())


def _setup(cfg, args):
    if args.tensorboard_dir:  # SkyRL's tensorboard logger reads this in this worker process
        os.environ["TENSORBOARD_DIR"] = args.tensorboard_dir
    register(id="rlm_monitor", entry_point="rlm_training.env:PilotMonitorEnv")
    PilotExperiment.run_dir = args.run_dir
    PilotExperiment.full_val = args.full_val


@ray.remote(num_cpus=1)
def entrypoint(cfg, args):
    _setup(cfg, args)
    PilotExperiment(cfg).run()


@ray.remote(num_cpus=1)
def eval_entrypoint(cfg, args):
    _setup(cfg, args)
    exp = EvalOnlyExperiment(cfg)
    return asyncio.run(exp.evaluate_once(exp.get_inference_client(), args.eval_only))


def parse(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--run-dir")
    p.add_argument("--full-val")
    p.add_argument("--eval-only")
    args, overrides = p.parse_known_args(argv)
    args.tensorboard_dir = os.environ.get("TENSORBOARD_DIR")
    return args, overrides


def main():
    args, overrides = parse(sys.argv[1:])
    cfg = SkyRLTrainConfig.from_cli_overrides(overrides)
    if args.eval_only:
        from skyrl.train.utils.utils import validate_generator_cfg
        validate_generator_cfg(cfg)
        initialize_ray(cfg)
        print(ray.get(eval_entrypoint.remote(cfg, args)))
        return
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(entrypoint.remote(cfg, args))


if __name__ == "__main__":
    main()
