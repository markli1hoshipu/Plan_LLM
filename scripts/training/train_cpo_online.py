"""Online, single-cost CPO for Blocksworld. Run directly or via torchrun."""

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from plan_llm.training.cpo import (
    ConstrainedAdamW,
    candidate_stats,
    evaluate_step,
    policy_logp,
    reduce_sum,
)
from plan_llm.training.planning import (
    load_training_problems,
    parse_action_sequence,
    replay_references,
    score_plan,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default="./checkpoints/sft")
    parser.add_argument("--model_subfolder", default=None)
    parser.add_argument("--train_data_path", default="./data/train/reorder_data.jsonl")
    parser.add_argument("--eval_data_path", default="./data/eval")
    parser.add_argument("--output_dir", default="./checkpoints/cpo")
    parser.add_argument("--preflight", action="store_true", help="Check data only, without a model")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1, help="Problems per rank per round")
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        help=(
            "Rounds per rank. Omit for 4 global trajectories when batch_size and "
            "num_samples_per_problem are 1. Otherwise defaults to one round."
        ),
    )
    parser.add_argument("--num_samples_per_problem", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=0, help="0 runs all epochs")
    parser.add_argument("--max_new_tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--beta", type=float, default=0.1, help="KL penalty in step acceptance only (no gradient term)"
    )
    parser.add_argument("--constraint_threshold", type=float, default=0.25)
    parser.add_argument("--lambda_constraint", type=float, default=0.5)
    parser.add_argument(
        "--max_kl", type=float, default=0.01, help="Trajectory KL budget per update"
    )
    parser.add_argument("--backtracks", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            allow_zero = name in {"seed", "max_steps", "save_steps", "beta", "constraint_threshold"}
            if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
                parser.error(f"Invalid --{name}: {value}")
    if args.top_p > 1:
        parser.error("--top_p must be in (0, 1]")
    return args


def problems_per_batch(args, world):
    if args.gradient_accumulation_steps is not None:
        return args.batch_size * args.gradient_accumulation_steps * world
    if args.batch_size != 1 or args.num_samples_per_problem != 1:
        return args.batch_size * world
    return 4


def distributed():
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    device = torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" and dist.is_nccl_available() else "gloo",
            timeout=timedelta(hours=2),
        )
        return device, dist.get_rank(), dist.get_world_size()
    return device, 0, 1


def format_prompt(problem, tokenizer, system, template):
    user = template.format(**problem).replace("'", "").replace('"', "")
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )


STATUSES = (
    "success",
    "incomplete",
    "illegal",
    "inconsistent",
    "parse_failure",
    "empty_unsolved",
    "truncated",
)


class Trainer:
    def __init__(self, args, device, rank, world):
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.args, self.device, self.rank, self.world = args, device, rank, world
        torch.manual_seed(args.seed)
        kwargs = {"subfolder": args.model_subfolder} if args.model_subfolder else {}
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_path, **kwargs)
        # Keep FP32 master weights and Adam moments even for 1e-6 updates.
        self.model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.float32, **kwargs
        ).to(device)
        if self.model.config.model_type not in {"qwen3", "llama"}:
            raise ValueError("Chunked scoring currently supports Qwen3 and Llama causal LMs")
        self.limit = self.model.config.max_position_embeddings
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if eos is None:
            raise ValueError("The model or tokenizer must define EOS")
        self.eos = [eos] if isinstance(eos, int) else eos
        self.generation = GenerationConfig(
            do_sample=True,
            temperature=args.temperature,
            top_k=0,
            top_p=args.top_p,
            eos_token_id=self.eos,
            pad_token_id=self.eos[0],
            use_cache=True,
        )
        self.model.requires_grad_(True)
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        # Checkpointed gradient evaluation needs train mode; keep the policy deterministic.
        for layer in self.model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = 0.0
            if isinstance(getattr(layer, "attention_dropout", None), float):
                layer.attention_dropout = 0.0
        self.solver = ConstrainedAdamW(self.model, args.learning_rate, world, rank)
        self.optimizer = self.solver.optimizer
        self.params = self.solver.params
        if world > 1:
            for param in self.params:
                dist.broadcast(param.data, 0)
        prompts = ROOT / "configs/prompts"
        self.system, self.template = [
            (prompts / name).read_text(encoding="utf8").strip()
            for name in ("eval_system_prompt.md", "eval_user_prompt_template.md")
        ]
        torch.manual_seed(args.seed + rank)

    def precision(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    @torch.no_grad()
    def sample(self, problem):
        prompt = format_prompt(problem, self.tokenizer, self.system, self.template).to(self.device)
        start = prompt.shape[1]
        budget = min(self.args.max_new_tokens, self.limit - start)
        if budget <= 0:
            raise ValueError(f"Prompt length {start} exceeds context limit {self.limit}")
        self.model.eval()
        with self.precision():
            ids = self.model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                generation_config=self.generation,
                use_model_defaults=False,
                max_new_tokens=budget,
            )
        suffix = ids[0, start:]
        response = self.tokenizer.decode(suffix, skip_special_tokens=True)
        truncated = suffix[-1].item() not in self.eos
        outcome = score_plan(
            problem, parse_action_sequence(response), self.args.lambda_constraint, truncated
        )
        return ids, start, outcome

    def hidden(self, ids, start):
        # Only materialize response logits, in chunks, through the shared LM head.
        states = self.model.model(input_ids=ids, use_cache=False).last_hidden_state
        return states[0, start - 1 : -1]

    def accumulate(self, local, weights, count):
        self.model.zero_grad(set_to_none=True)
        previous = {}
        for i, (ids, start) in local.items():
            with self.precision():
                h = self.hidden(ids, start)
                previous[i] = h.detach().clone()
                if weights[i].item() == 0:
                    continue
                logp = policy_logp(
                    h, self.model.lm_head, ids[0, start:], self.args.temperature, self.args.top_p
                )
                loss = logp * (weights[i] / count)
            loss.backward()
        return previous

    def update(self, batch):
        args = self.args
        stats = torch.zeros((len(batch), 5), dtype=torch.double, device=self.device)
        local = {}
        for i in range(self.rank, len(batch), self.world):
            ids, start, out = self.sample(batch[i])
            local[i] = ids, start
            stats[i, 0], stats[i, 1] = out.reward, out.cost
            stats[i, 2] = out.initial_coverage
            stats[i, 3], stats[i, 4] = STATUSES.index(out.status), ids.shape[1] - start
        reduce_sum(stats)
        rewards, costs, baseline, statuses, lengths = stats.T
        old_cost = costs.mean().item()
        slack = args.constraint_threshold - old_cost
        # X_0 is independent of the sampled response. Subtract it only as a
        # score-function baseline. Metrics retain the inclusive Eq. (9) sum.
        centered = rewards - baseline
        self.model.train()
        cost_grad = None
        if 0 < old_cost <= args.constraint_threshold:
            self.accumulate(local, costs, len(batch))
            cost_grad = self.solver.cost_gradient()
        recovery = slack < 0
        previous = self.accumulate(local, costs if recovery else -centered, len(batch))
        old_weight = self.model.lm_head.weight.detach().clone() if local else None

        @torch.no_grad()
        def assess():
            changes = torch.zeros((len(batch), 2), device=self.device, dtype=torch.double)
            with self.precision():
                for i, (ids, start) in local.items():
                    changes[i] = candidate_stats(
                        self.hidden(ids, start),
                        self.model.lm_head,
                        previous[i],
                        old_weight,
                        ids[0, start:],
                        args.temperature,
                        args.top_p,
                    )
            ratios, kls = reduce_sum(changes).T
            return evaluate_step(
                ratios, kls, centered, costs, args.beta, args.constraint_threshold, args.max_kl
            )

        result = self.solver.propose(args.max_grad_norm, cost_grad, slack, args.backtracks, assess)
        return dict(
            result,
            n=len(batch),
            mode="recovery" if recovery else "reward",
            reward=rewards.mean().item(),
            cost=old_cost,
            mean_tokens=lengths.mean().item(),
            **{name: int((statuses == j).sum()) for j, name in enumerate(STATUSES)},
        )

    def save(self, name):
        if self.rank == 0:
            target = Path(self.args.output_dir) / name
            self.model.save_pretrained(target)
            self.tokenizer.save_pretrained(target)
        if self.world > 1:
            dist.barrier()

    def train(self, problems):
        args = self.args
        count = problems_per_batch(args, self.world)
        step = 0
        output = Path(args.output_dir)
        for epoch in range(args.num_epochs):
            order = list(range(len(problems)))
            random.Random(args.seed + epoch).shuffle(order)
            for pos in range(0, len(order), count):
                ids = order[pos : pos + count]
                batch = [problems[i] for i in ids for _ in range(args.num_samples_per_problem)]
                metrics = self.update(batch)
                step += 1
                if self.rank == 0:
                    line = json.dumps(dict(epoch=epoch + 1, step=step, **metrics), allow_nan=False)
                    print(line, flush=True)
                    with (output / "metrics.jsonl").open("a", encoding="utf8") as stream:
                        print(line, file=stream)
                if args.save_steps and step % args.save_steps == 0:
                    self.save(f"checkpoint-{step}")
                if args.max_steps and step >= args.max_steps:
                    break
            if args.max_steps and step >= args.max_steps:
                break
        self.save("final")


def main():
    args = arguments()
    device, rank, world = distributed()
    try:
        problems, manifest = load_training_problems(args.train_data_path, args.eval_data_path)
        output = Path(args.output_dir)
        if (output / "metrics.jsonl").exists() or (output / "final").exists():
            raise FileExistsError(f"Choose a new --output_dir to preserve {output}")
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
            summary = dict(Counter(m["decision"] for m in manifest))
            if args.preflight:
                print(
                    f"Reference plans passed: {replay_references(args.train_data_path, manifest)}"
                )
            global_batch = problems_per_batch(args, world) * args.num_samples_per_problem
            print(f"Split: {summary}, global trajectories per update: {global_batch}", flush=True)
            with (output / "split.jsonl").open("w", encoding="utf8") as stream:
                for row in manifest:
                    print(json.dumps(row), file=stream)
            config = dict(
                vars(args),
                world_size=world,
                global_batch=global_batch,
                split=summary,
                optimizer="AdamW",
                reward_states="X_0..X_T",
                trainable="full",
            )
            (output / "cpo_config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
        if not args.preflight:
            Trainer(args, device, rank, world).train(problems)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
