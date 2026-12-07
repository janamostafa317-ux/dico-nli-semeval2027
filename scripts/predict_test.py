"""Build the CodaBench submission (instance_id,label) from test logits saved by train_variants.py --predict-file.
Averages the log-probabilities of several seeds, then (optionally) jointly decodes reversible pairs.
  python scripts/predict_test.py --test-file <test_track1_participant_unlabeled.csv> --runs results/test_runs \
        --variant C --decode no_neg --out submission.csv
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dico_nli import data, decoding
from dico_nli.labels import LABELS

ap = argparse.ArgumentParser()
ap.add_argument("--test-file", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--variant", choices=["A", "C"], default="C")
ap.add_argument("--decode", choices=["none", "no_neg", "with_neg"], default="no_neg")
ap.add_argument("--out", default="submission.csv")
a = ap.parse_args()

df = data.load(a.test_file)
units = data.build_units(df)
pairs, singles = data.count_units(units)
print(f"{len(df)} rows -> {pairs} reversible pairs + {singles} single rows")
files = sorted(glob.glob(f"{a.runs}/{a.variant}_seed*.npz"))
assert files, "no logits found"
lp = decoding.average_logits([np.load(f)["extra_logits"] for f in files])
pred = lp.argmax(1) if a.decode == "none" else decoding.decode(lp, units, allow_neg_pair=(a.decode == "with_neg"))
sub = pd.DataFrame({"instance_id": df[data.ID], "label": [LABELS[i] for i in pred]})
assert sub.instance_id.is_unique and len(sub) == len(df)
sub.to_csv(a.out, index=False)
print("wrote", a.out, sub.label.value_counts().to_dict())
