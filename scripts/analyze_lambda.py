"""Lambda ablation for the consistency loss (variant C), scored with the OFFICIAL scorer (needs scripts/get_data.sh).

Reads   results/lambda_runs/C_lam<LAMBDA>_seed<SEED>.npz   (lambda 0.1 / 1.0 / 3.0)
        results/runs_v2/A_seed<SEED>.npz                    (lambda = 0, i.e. plain fine-tuning)
For every (lambda, seed) it scores three decodings of the same logits:
        plain          = argmax                                   (variant C / A)
        decode_noneg   = joint pair decoding, pairs never NEG     (variant D / B)
        decode_neg     = joint pair decoding, NEG allowed         (variant D2 / B2)
Writes  results/lambda_results.csv (per run), results/lambda_summary.csv (mean/std over seeds), prints a markdown table.
Run:    python scripts/analyze_lambda.py
"""
import glob, os, re, sys, tempfile
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dico_nli import data, decoding, metrics
from dico_nli.labels import LABELS

root = data.data_root()
dv = data.load(data.split_path(root, "dev"))
ref = data.split_path(root, "dev", "reference")
units = data.build_units(dv)

runs = []  # (lambda, seed, path)
for p in sorted(glob.glob("results/runs_v2/A_seed*.npz")):
    runs.append((0.0, int(re.search(r"A_seed(\d+)", p).group(1)), p))
for p in sorted(glob.glob("results/lambda_runs/C_lam*_seed*.npz")):
    lam, seed = re.search(r"C_lam([\d.]+)_seed(\d+)", p).groups()
    runs.append((float(lam), int(seed), p))
assert runs, "no logits found (run from the repo root)"

rows = []
with tempfile.TemporaryDirectory() as tmp:
    for lam, seed, p in runs:
        lg = np.load(p, allow_pickle=True)["logits"]
        preds = {"plain": lg.argmax(1),
                 "decode_noneg": decoding.decode(lg, units, allow_neg_pair=False),
                 "decode_neg": decoding.decode(lg, units, allow_neg_pair=True)}
        for name, pred in preds.items():
            f = os.path.join(tmp, "pred.csv")
            pd.DataFrame({"instance_id": dv[data.ID], "label": [LABELS[i] for i in pred]}).to_csv(f, index=False)
            rows.append(dict(**{"lambda": lam}, seed=seed, decode=name, **metrics.official_scores(f, ref, root)))

res = pd.DataFrame(rows).sort_values(["lambda", "decode", "seed"])
res.to_csv("results/lambda_results.csv", index=False)
summ = res.groupby(["lambda", "decode"])[["wf1", "soft", "hard"]].agg(["mean", "std"]).round(3)
summ.to_csv("results/lambda_summary.csv")
print(summ.to_string())

print("\n| lambda | decoding | W-F1 | SoftCons | HardCons |\n|---|---|---|---|---|")
for (lam, dec), r in summ.iterrows():
    print(f"| {lam} | {dec} | {r[('wf1','mean')]:.3f} +- {r[('wf1','std')]:.3f} | "
          f"{r[('soft','mean')]:.3f} +- {r[('soft','std')]:.3f} | {r[('hard','mean')]:.3f} +- {r[('hard','std')]:.3f} |")
