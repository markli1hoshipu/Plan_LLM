# Getting started with Plan_LLM

## Check the CPO inputs on CPU

Clone the repository and run these commands from its root in Bash. Use Python 3.12 and a separate environment for CPO. The preflight needs the public data and no model weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpo.txt
hf download Self-CriTeach/pddl-planning-data --repo-type dataset \
    --revision 66bee1e385738c82f35c028cf09d9a874246e50e \
    --include 'train/reorder_data.jsonl' 'eval/*.jsonl' --local-dir data
python scripts/training/train_cpo_online.py --preflight
```

With the pinned files, preflight should retain 1,517 of the 2,000 Reorder examples and replay all 1,517 plans successfully. If the counts differ, check the data revision and the contents of `data/eval` before training.

## Choose a workflow

- For CPO training, install a CUDA-compatible PyTorch build and follow the [retraining guide](CPO.md). Start with a verified SFT checkpoint.
- To run inference with released weights, see [Generate a sample plan](../../README.md#generate-a-sample-plan). The model repository is `Self-CriTeach/SCT`. Specify the backbone with `subfolder`.
- For CoT generation and vLLM evaluation, use the [general installation](../../README.md#installation) and [training examples](../../README.md#training) in a separate environment. For SFT, use `requirements-sft.txt` as in step 3 of the training examples. Download all files listed in [Download Data](../../README.md#download-data) for that workflow.
- See [metric definitions](CPO.md#metrics) for the scoring rules used by each script.
