"""Rebuild every prediction CSV and the results tables from saved logits (CPU only), scoring with BOTH
our fast implementation and the official scorer. Output: results/dev_results.csv, results/dev_summary.csv,
results/preds/pred_<variant>_seed<seed>.csv"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dico_nli import data, decoding, metrics
from dico_nli.labels import LABELS, L2I

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="results/runs_v2")
ap.add_argument("--out", default="results")
ap.add_argument("--data-root", default=None)
a = ap.parse_args()

root = data.data_root(a.data_root)
dv = data.load(data.split_path(root, "dev"))
ref = data.split_path(root, "dev", "reference")
y = dv[data.LAB].map(L2I).to_numpy()
units = data.build_units(dv)
os.makedirs(f"{a.out}/preds", exist_ok=True)
rows = []
for path in sorted(glob.glob(f"{a.runs}/[AC]_seed*.npz")):
    src, seed = re.search(r"([AC])_seed(\d+)", path).groups()
    lg = np.load(path, allow_pickle=True)["logits"]
    names = ("A", "B", "B2") if src == "A" else ("C", "D", "D2")
    preds = {names[0]: lg.argmax(1),
             names[1]: decoding.decode(lg, units, allow_neg_pair=False),
             names[2]: decoding.decode(lg, units, allow_neg_pair=True)}
    for v, p in preds.items():
        f = f"{a.out}/preds/pred_{v}_seed{seed}.csv"
        pd.DataFrame({"instance_id": dv[data.ID], "label": [LABELS[i] for i in p]}).to_csv(f, index=False)
        ours, off = metrics.score(y, p, units), metrics.official_scores(f, ref, root)
        assert all(abs(ours[k] - off[k]) < 1e-9 for k in ours), (v, seed, ours, off)
        rows.append(dict(variant=v, seed=int(seed), **off))
res = pd.DataFrame(rows).sort_values(["variant", "seed"])
res.to_csv(f"{a.out}/dev_results.csv", index=False)
summ = res.groupby("variant")[["wf1", "soft", "hard"]].agg(["mean", "std"]).round(3)
summ.to_csv(f"{a.out}/dev_summary.csv")
print(summ.to_string())
