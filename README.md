# MAD-M2 on Kaggle, with a few training-free extensions

This repo is based on the code of the paper "Multi-Agent Debate with Memory Masking" by Tian et al. (ICLR 2026).
Paper: https://arxiv.org/abs/2603.20215
Original code: https://github.com/tmlr-group/MAD-MM

We first got the authors' code running on Kaggle (2x T4) and checked that our baseline numbers match the paper. Then we tried three changes to make the debate cheaper:

- **Early stopping.** If all 3 agents give the same answer in round 1, we skip round 2 for that question.
- **Hybrid masking.** We look at the gap between the two highest confidence scores. If the gap is at least tau, we use the paper's objective masking. Otherwise we ask the LLM judge, as in subjective masking. All the judge prompts are sent in one batched vLLM call, instead of one call per question as in the original code.
- **Confidence-weighted vote.** Instead of a plain majority, each answer gets the sum of the confidences of the agents that gave it. This runs offline on the saved results, so it needs no extra model calls.

Tau is set at the 25th, 50th and 75th percentiles of the round-1 confidence gaps from the plain MAD run, so no ground-truth labels are used. For Qwen2.5-7B this gave:

| | 25th | 50th | 75th |
|---|---|---|---|
| GSM8K | 0.0088 | 0.0172 | 0.0295 |
| MATH | 0.0043 | 0.0119 | 0.0272 |

The report and slides are in `docs/`.

## Results

Setup: Qwen2.5-7B-Instruct, 3 agents, 2 rounds, 100 questions per dataset, seed 41. Tokens are relative to plain MAD. "Hybrid 50%" means 50% of the questions were sent to the judge.

| Method | GSM8K acc | GSM8K tokens | MATH acc | MATH tokens |
|---|---|---|---|---|
| MAD | 93 | 1.00 | 60 | 1.00 |
| Objective (O) | 89 | 0.74 | 62 | 0.66 |
| Subjective (S) | 92 | 1.23 | 61 | 1.21 |
| Hybrid 25% | 90 | 0.87 | 61 | 0.81 |
| Hybrid 50% | 90 | 0.99 | 64 | 0.95 |
| Hybrid 75% | 91 | 1.12 | 61 | 1.09 |
| MAD + early stop | 89 | 0.77 | 61 | 0.73 |
| Hybrid 50% + early stop | 90 | 0.73 | 62 | 0.66 |

What we found:

- **Hybrid 50% + early stop** used 27% fewer tokens on GSM8K and 34% fewer on MATH than MAD. Accuracy was 90 vs 93 on GSM8K and 62 vs 60 on MATH.
- **Smaller model.** With Qwen2.5-1.5B, the same setup used 0.82x (GSM8K) and 0.88x (MATH) of MAD's tokens.
- **Batching.** The original subjective masking needs 106 model calls per run and took 963 s on GSM8K. With the batched judge, hybrid needs 7 calls: 316 s at 75% judged.
- **Weighted vote.** It took subjective masking on GSM8K from 92 to 94.
- **Reproduction check.** Our S and O token ratios are within 0.02 of the paper's.
- **Significance.** We also ran paired exact McNemar tests. The smallest p-value was 0.13, so none of the accuracy differences is significant at 0.05 with 100 questions. The token savings showed up for both models on both datasets.

All three changes together (hybrid 50% + early stop, then the weighted vote):

| Model | Dataset | Before vote | After vote | Tokens saved |
|---|---|---|---|---|
| Qwen2.5-7B | GSM8K | 90 | 90 | 27% |
| Qwen2.5-7B | MATH | 62 | 62 | 34% |
| Qwen2.5-1.5B | GSM8K | 64 | 67 | 18% |
| Qwen2.5-1.5B | MATH | 35 | 32 | 12% |

The raw outputs are in `results/ext/`. They include every agent's answer, confidence, mask and gate decision for each question. The printed tables are in `results/summary/`.

## Changes to the original code

Everything we added or changed is marked `[EXT]` in the comments. If you don't pass the new flags, MAD, S and O run the same as in the original repo.

To get it running on Kaggle T4s:

- **Python version.** Kaggle's Python 3.13 doesn't work with vLLM 0.6.3, so the notebook builds a Python 3.12 environment with uv.
- **Precision.** The T4 has no bf16, so `src/models.py` now picks fp16 on older GPUs.
- **Memory.** The default 24064-token limits used too much GPU memory, so context and output lengths are now set per model in `configs.yaml`.
- **Missing logprobs.** vLLM sometimes returns `logprobs=None` for very long prompts, which crashed the code. It is now treated as an empty answer.
- **Empty answers.** An empty answer used to get confidence = inf, so objective masking would keep it. It now gets 0.

New parts:

- **`src/reasoning_models.py`:** `_unanimous()` and `_hybrid_prune()`. The debate loop now tracks each question separately, so a question can stop early.
- **`src/args.py`:** the new flags `--early_stop`, `--gate_tau` and `--num_samples`.
- **New scripts:**
  - `pick_tau.py` picks tau from the confidence gaps.
  - `conf_vote.py` runs the weighted vote.
  - `analyze_results.py` prints the accuracy and token tables.
  - `scripts/run_extension.sh` runs all 8 methods for one model and dataset.

## How to run

We ran everything on Kaggle using `kaggle_run.ipynb`:

1. Zip this repo and add it to Kaggle as a dataset.
2. Make a notebook from `kaggle_run.ipynb`. Set the accelerator to GPU T4 x2 and turn internet on.
3. In the settings cell, use one of these:
   - `MODEL = 'qwen2.5-7b-kaggle'` with `EXTRA = '--parallel'`. The model is split over both GPUs.
   - `MODEL = 'qwen2.5-1.5b'` with `EXTRA = ''`.
4. Run all the cells. The setup takes around 10 minutes, and the full 7B run on both datasets took us about 3 hours.

To run locally you need Python 3.12 or lower and vllm 0.6.3. Don't just run `pip install -r requirements.txt` (see the note at the top of that file); use the uv command from cell 2 of the notebook instead.

```bash
# single run: hybrid with tau = 0.0172 and early stopping, 7B on two GPUs
CUDA_VISIBLE_DEVICES=0,1 python multi_agent_debate.py --model_name qwen2.5-7b-kaggle \
    --dataset gsm8k --seed 41 --num_agents 3 --max_round 2 --num_samples 100 --exp_name ext \
    --prune_strategy hybrid --gate_tau 0.0172 --early_stop --parallel --gpu_id 0,1

# all 8 methods for one dataset
SEEDS=41 EXTRA=--parallel bash scripts/run_extension.sh qwen2.5-7b-kaggle gsm8k 0,1

# analysis (no GPU needed, works on the results in this repo)
python analyze_results.py results/ext/qwen2.5-7b-kaggle/gsm8k
python conf_vote.py gsm8k results/ext/qwen2.5-7b-kaggle/gsm8k
python pick_tau.py results/ext/qwen2.5-7b-kaggle/gsm8k/mad_3agents_2rounds_seed41.json
```

## Folder structure

```
multi_agent_debate.py     main script (from the original repo)
src/                      debate loop, masking, model wrapper, evaluation
configs.yaml              model settings
pick_tau.py               picks tau from confidence-gap percentiles
conf_vote.py              offline confidence-weighted vote
analyze_results.py        accuracy / token tables
scripts/run_extension.sh  runs all 8 methods
kaggle_run.ipynb          the notebook we used on Kaggle
processed_data/           benchmark questions (from the original repo)
results/                  our result files and summaries
docs/                     report and slides
```

## Credits

The MAD-M2 method and the original code are by Hongduan Tian, Xiao Feng, Ziyuan Zhao, Xiangyu Zhu, Rolan Yan and Bo Han. Their repo is released under the MIT license. If you use the method, please cite their paper:

```bibtex
@inproceedings{tian2025multi,
    title={Multi-agent debate with memory masking},
    author={Hongduan Tian and Xiao Feng and Ziyuan Zhao and Xiangyu Zhu and Rolan Yan and Bo Han},
    booktitle={International Conference on Learning Representations (ICLR)},
    year={2026}
}
```
