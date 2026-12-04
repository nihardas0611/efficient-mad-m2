"""[EXT] Pick hybrid-masking thresholds (tau) from the data instead of guessing them.

Hybrid masking sends a question to the LLM judge when the gap between its two most confident
round-1 answers is below tau. This script reads the round-1 confidences from a finished results
file and prints the 25th / 50th / 75th percentiles of that gap, so the three tau values send
roughly 25% / 50% / 75% of questions to the judge. Round 1 is plain CoT for every method, so any
results file works. No ground-truth answers are used, so this does not tune on the test labels.

Usage (from repo root):
    python pick_tau.py results/ext/qwen2.5-1.5b/gsm8k/mad_3agents_2rounds_seed41.json [25 50 75]
"""
import sys, json, math
import numpy as np


def confidence_gaps(path):
    gaps = []
    for r in json.load(open(path))["results"]:
        confs = sorted((c for c in r["perplexity_history"][0] if c is not None and math.isfinite(c) and c > 0), reverse=True)
        if len(confs) >= 2:
            gaps.append(confs[0] - confs[1])
    return np.array(gaps)


if __name__ == "__main__":
    path = sys.argv[1]
    pcts = [float(p) for p in sys.argv[2:]] or [25, 50, 75]
    gaps = confidence_gaps(path)
    if len(gaps) == 0:
        sys.exit(f"pick_tau: no usable confidences in {path}")
    taus = sorted({float(f"{np.percentile(gaps, p):.3g}") for p in pcts})
    print(f">>>>>> top-2 confidence gap over {len(gaps)} questions: min {gaps.min():.4g}, "
          f"median {np.median(gaps):.4g}, max {gaps.max():.4g} -> tau {taus}", file=sys.stderr)
    print(" ".join(f"{t:g}" for t in taus))
