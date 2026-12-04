"""[EXT] Confidence-weighted final vote, computed OFFLINE from saved results (no GPU).

Plain MAD vote: each agent in the last round counts +1 (ties -> first agent's answer wins).
Weighted vote: each agent counts its confidence (exp(mean logprob), stored as "perplexity").

Usage (from repo root):
    python conf_vote.py gsm8k results/ext/qwen2.5-7b/gsm8k
"""
import sys, glob, json, re, collections
import numpy as np
from src.utils import dataset_2_process_fn
from src.evaluator import MATHEval, GSM8KEval, MMLUProEval, AIMEEval

EVAL = {"math": MATHEval, "gsm8k": GSM8KEval, "mmlu_pro": MMLUProEval, "aime24": AIMEEval, "aime25": AIMEEval}


def weighted_vote(answers, confs, process_fn):
    score = collections.defaultdict(float)
    for a, c in zip(answers, confs):
        if c is None or not np.isfinite(c):
            c = 0.0
        score[process_fn(a)] += c
    return max(score.items(), key=lambda kv: kv[1])[0]


def main(dataset, folder):
    ev = EVAL[dataset].__new__(EVAL[dataset])  # scorer only; skip loading the dataset
    process_fn = dataset_2_process_fn(dataset)
    rows = collections.defaultdict(lambda: {"plain": [], "weighted": [], "changed": [], "fixed": [], "broke": []})

    for f in sorted(glob.glob(f"{folder}/*.json")):
        if f.endswith("_debate_log.json"):
            continue
        method = re.sub(r"_seed\d+\.json$", "", f.split("/")[-1])
        results = json.load(open(f))["results"]
        plain = weighted = changed = fixed = broke = 0
        for r in results:
            last = r["debate_history"][-1]
            confs = r["perplexity_history"][-1]
            answers = [str(resp["answer"]) for resp in last]
            w_pred = weighted_vote(answers, confs, process_fn)
            p_ok = ev.calculate_score(str(r["pred"]), r["ground_truth"])
            w_ok = ev.calculate_score(str(w_pred), r["ground_truth"])
            plain += p_ok
            weighted += w_ok
            if str(w_pred) != str(r["pred"]):
                changed += 1
                fixed += (w_ok > p_ok)
                broke += (w_ok < p_ok)
        n = len(results)
        for k, v in (("plain", plain), ("weighted", weighted)):
            rows[method][k].append(100 * v / n)
        for k, v in (("changed", changed), ("fixed", fixed), ("broke", broke)):
            rows[method][k].append(v)

    print(f"{'method':45s} {'plain vote':>12s} {'weighted vote':>14s} {'changed':>8s} {'fixed':>6s} {'broke':>6s}")
    for m, v in sorted(rows.items()):
        print(f"{m:45s} {np.mean(v['plain']):6.1f}±{np.std(v['plain']):4.1f} "
              f"{np.mean(v['weighted']):8.1f}±{np.std(v['weighted']):4.1f} "
              f"{sum(v['changed']):8d} {sum(v['fixed']):6d} {sum(v['broke']):6d}")
    print("\nchanged/fixed/broke = questions (summed over seeds) where the weighted vote picked a different "
          "answer / turned wrong->right / turned right->wrong.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
