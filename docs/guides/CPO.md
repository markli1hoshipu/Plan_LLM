# Constrained policy optimization for Blocksworld

Start with an SFT checkpoint and the Reorder training file. For the objective and training settings, see Section 5.4 and Appendix A.3.2 of the [paper](../papers/self-criteach.pdf).

## Setup

Run the commands from the repository root with a compatible PyTorch build. The CPO environment uses Transformers 4.57.3. Multi-GPU training uses one process per BF16-capable GPU on a single Linux node. Each rank holds FP32 weights and gradients. Adam states and rollback copies are sharded across ranks. CUDA training uses BF16 autocast and activation checkpointing.

~~~bash
python -m pip install -r requirements-cpo.txt
hf download Self-CriTeach/pddl-planning-data --repo-type dataset \
  --revision 66bee1e385738c82f35c028cf09d9a874246e50e \
  --include 'train/reorder_data.jsonl' 'eval/*.jsonl' --local-dir data
python scripts/training/train_cpo_online.py --preflight
~~~

The default training file is data/train/reorder_data.jsonl. Supply **all** seven evaluation files in data/eval. The loader compares static facts, initial facts and goal facts as three sets. It preserves object IDs and argument order. It does not detect equivalent problems under object renaming. Each training row has a decision and key in split.jsonl. On the pinned data the loader excludes 413 held-out rows, 22 further duplicates and 48 inconsistent initial states. All 1,517 retained reference plans pass preflight. Only preflight replays reference actions. Training samples fresh answers.

### Supported domain

Use classic Blocksworld data such as Reorder. The six pinned training files and seven evaluation files use the following vocabulary across all rows.

- Actions include `pick-up`, `put-down`, `stack`, `unstack` and `rotate`.
- Predicates include `obj`, `robot`, `table`, `above`, `on-table`, `holding`, `hand_free`, `top` and `aligned`.

For custom `TRAIN_DATA`, loading checks predicate names in all snapshots and action names in any provided reference sequence before filtering. Unsupported names raise an error with the file and line number. The shared validator also lists `align`, `pick-and-rotate`, `place_smaller_obj` and `remove_smaller_obj`. This trainer does not implement those actions or predicates such as `smaller` and `nothing_beside`. Without reference actions the loader can check only the predicates. Preflight requires reference actions.

## Run

~~~bash
export MODEL_PATH=./checkpoints/sft
export NUM_GPUS=4
OUTPUT_DIR=./checkpoints/cpo-pilot bash scripts/training/run_cpo_online.sh --max_steps 10
OUTPUT_DIR=./checkpoints/cpo-run1 bash scripts/training/run_cpo_online.sh
~~~

The pilot and full run start independently from MODEL_PATH. Use distinct output directories. Set MODEL_SUBFOLDER only for a checkpoint stored in a subdirectory. TRAIN_DATA and EVAL_DATA override the input paths. Use the same evaluation files in preflight and training. The runner accepts additional options from the Python entry point.

## Published settings

| Setting | Value |
|---|---|
| Optimizer, learning rate, global gradient norm limit | AdamW, 1e-6, 1.0 |
| Training epochs, effective batch size | 3, 4 trajectories |
| KL penalty beta, cost budget d, consistency weight lambda | 0.1, 0.25, 0.5 |
| Sampling temperature, top-p, maximum new tokens | 0.6, 0.95, 16,384 |

### Global batch size

Let W be the number of workers, B the value of `--batch_size`, S the value of `--num_samples_per_problem` and A the value of `--gradient_accumulation_steps` (launcher variable `GRAD_ACCUM`).

| Configuration | Global trajectories per full update |
|---|---|
| A omitted, B = S = 1 | 4, independent of W |
| A omitted, B or S differs from 1 | W × B × S |
| A explicitly set | W × B × A × S |

For example, four workers with B = 1 and S = 2 produce eight trajectories per update when A is omitted. Workers shuffle identically and assign each sample to one rank. Idle ranks participate in synchronization and optimizer sharding. The last partial batch uses its actual size.

## Rewards and costs

- Eq. (9) sums from 0 through T. Eq. (3) lists T actions. We use T+1 state rewards and T action costs. Eq. (10) gives the fraction of dynamic goal predicates present in each state. Static facts are available to the executor. The initial fraction is a prompt-dependent baseline subtracted only in the gradient and gain estimator. The logged return includes it. The reward contains no terminal bonus, length penalty or progress differences. A legal loop can increase the return.
- Eq. (11) adds one for a failed precondition and lambda for an invalid successor. Following Appendix A.2.4, an illegal action enters the absorbing empty state. We treat that state as invalid. The failed action and each subsequent attempt cost 1 + lambda and yield zero additional reward. An applicable action producing an inconsistent state incurs lambda and also enters failure. The consistency test checks locations, supports, cycles, clear tops and robot occupancy. This is the Blocksworld interpretation of valid in Eq. (11).
- Following Appendix A.2.3, extraction selects the last complete, non-nested `<FINAL>...</FINAL>` block with case-sensitive tags. Unmatched tags outside it are ignored. We additionally require the whole selected body to parse as a list of actions. A malformed body gives `parse_failure` without falling back to an earlier block. An explicit empty sequence has no action costs and succeeds only if the initial state satisfies the goal. As a fallback for missing plans, a parsing failure or generation cut off before EOS counts as one illegal action costing 1 + lambda (1.5 by default). The generation budget is limited by remaining context. Training scores the sampled token IDs, including EOS, without re-encoding text.

## Constrained AdamW updates

We approximate the constraints in Eq. (9) with a projected AdamW step and backtracking. The KL coefficient β = 0.1 enters the acceptance test only. It contributes no gradient to AdamW. The separate KL cap δ defaults to 0.01.

1. Train all model parameters. Accumulate trajectory score gradients, sum across workers and clip the global norm before AdamW. Use the current policy pi_k as the reference for the update. Each worker updates its owned parameters and broadcasts them to the other replicas.
2. For a feasible batch, use AdamW to propose a reward ascent displacement. If its linearized cost exceeds d, project the displacement onto the corresponding cost half-space. An over-budget batch instead proposes a cost-reducing recovery step.
3. Re-evaluate candidates on the same sampled prefixes. The local likelihood ratio uses the old top-p support, retaining the sampled token if numerical differences between cached generation and teacher forcing exclude it. KL(new || old) uses all temperature-scaled vocabulary logits before top-p, summed over generated positions and averaged across trajectories. This avoids infinite KL when nucleus membership changes. It estimates the trust region on observed prefixes only.
4. For a feasible batch, require estimated cost at most d and reward improvement greater than β × KL. For recovery, require cost reduction greater than β × KL. Both modes require KL at most δ (`--max_kl`). Try up to ten scales starting at 1 and halving after each rejection. If all candidates fail, restore the parameters and AdamW moments.

## Metrics

| Output | Success criterion |
|---|---|
| CPO training log | Every action is legal and the final state contains all goal facts. |
| `eval.py` | The predicted action sequence matches the reference exactly. |
| `step3_validate_passk.py` | The executable prefix reaches a state equal to the goal. An illegal suffix can still receive credit. |

The training log treats goals as conjunctions and allows additional facts (`X_goal ⊆ X_T`). Eq. (12) prints the reverse relation. The training diagnostic adds no reward.

## Logs and checkpoints

The run directory contains the split decisions in `split.jsonl` and the configuration in `cpo_config.json`. For reproducibility, record the data revision and SFT checkpoint with these files.

Inspect `metrics.jsonl` for success, parse failures, truncation, observed cost, recovery steps, step acceptance and estimated KL. The logged `gain` subtracts β × KL from estimated reward improvement. The logged `grad_norm` is measured before clipping.

The trainer exports model weights and tokenizer files to `checkpoint-N` every 100 steps and to `final` at completion. Set `--save_steps 0` to keep only the final export. Exports omit optimizer and sampler state.
