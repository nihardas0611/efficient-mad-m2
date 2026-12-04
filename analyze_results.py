"""[EXT] Summarise results: accuracy (mean ± std over seeds) and tokens relative to MAD.
Usage: python analyze_results.py results/ext/qwen2.5-7b/gsm8k
"""
import sys, glob, json, re, collections
import numpy as np

rows = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(f"{sys.argv[1]}/*.json"):
    if f.endswith("_debate_log.json"):
        continue
    d = json.load(open(f))
    method = re.sub(r"_seed\d+\.json$", "", f.split("/")[-1])
    rows[method]["acc"].append(100 * d["accuracy"])
    rows[method]["tok"].append(d["token_usage_summary"]["total_tokens"])
    for k in ("frac_judge_calls", "avg_rounds_run", "frac_stopped_early"):
        if k in d:
            rows[method][k].append(d[k])

base = next((np.mean(v["tok"]) for k, v in rows.items() if k.startswith("mad_3agents")), None)
print(f"{'method':45s} {'acc':>12s} {'tokens/MAD':>10s} {'judge%':>7s} {'early%':>7s} seeds")
for m, v in sorted(rows.items(), key=lambda kv: np.mean(kv[1]["tok"])):
    ratio = np.mean(v["tok"]) / base if base else float("nan")
    j = f"{100*np.mean(v['frac_judge_calls']):.0f}" if v["frac_judge_calls"] else "-"
    e = f"{100*np.mean(v['frac_stopped_early']):.0f}" if v["frac_stopped_early"] else "-"
    print(f"{m:45s} {np.mean(v['acc']):5.1f} ± {np.std(v['acc']):4.1f} {ratio:10.2f} {j:>7s} {e:>7s} {len(v['acc'])}")
