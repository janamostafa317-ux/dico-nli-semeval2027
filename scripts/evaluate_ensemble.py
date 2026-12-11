"""Dev score of the 3-seed ENSEMBLE (mean of log-probabilities), i.e. exactly what predict_test.py submits.
Variants: A/B/B2 from runs_v2/A_seed*.npz and C/D/D2 from runs_v2/C_seed*.npz, scored with the official scorer.
Output: results/dev_ensemble.csv.   Run: python scripts/evaluate_ensemble.py"""
import glob, os, sys, tempfile
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dico_nli import data, decoding, metrics
from dico_nli.labels import LABELS

ap_runs = sys.argv[1] if len(sys.argv) > 1 else "results/runs_v2"
root = data.data_root()
dv = data.load(data.split_path(root, "dev"))
ref = data.split_path(root, "dev", "reference")
units = data.build_units(dv)
rows = []
with tempfile.TemporaryDirectory() as tmp:
    for src, names in (("A", ("A", "B", "B2")), ("C", ("C", "D", "D2"))):
        files = sorted(glob.glob(f"{ap_runs}/{src}_seed*.npz"))
        assert files, f"no logits for {src}"
        lp = decoding.average_logits([np.load(f, allow_pickle=True)["logits"] for f in files])
        preds = {names[0]: lp.argmax(1),
                 names[1]: decoding.decode(lp, units, allow_neg_pair=False),
                 names[2]: decoding.decode(lp, units, allow_neg_pair=True)}
        for v, p in preds.items():
            f = os.path.join(tmp, "pred.csv")
            pd.DataFrame({"instance_id": dv[data.ID], "label": [LABELS[i] for i in p]}).to_csv(f, index=False)
            rows.append(dict(variant=f"{v}_ens{len(files)}", **metrics.official_scores(f, ref, root)))
res = pd.DataFrame(rows)
res.to_csv("results/dev_ensemble.csv", index=False)
print(res.round(3).to_string(index=False))
