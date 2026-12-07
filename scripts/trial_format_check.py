"""End-to-end format check on the official TRIAL files (test-style ids __forward/__reverse):
random logits -> pair-aware joint decoding -> submission CSV -> official scorer. Scores are meaningless
(random); the point is that grouping, decoding, file format and scorer all work on test-style files."""
import os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dico_nli import data, decoding, metrics
from dico_nli.labels import LABELS

root = data.data_root()
t = data.load(data.trial_path(root, "participant_unlabeled"))
units = data.build_units(t)
print("rows", len(t), "pairs/singles", data.count_units(units))
lg = np.random.RandomState(0).randn(len(t), 4)
pred = decoding.decode(lg, units)
with tempfile.TemporaryDirectory() as d:
    f = f"{d}/sub.csv"
    pd.DataFrame({"instance_id": t[data.ID], "label": [LABELS[i] for i in pred]}).to_csv(f, index=False)
    print(metrics.official_scores(f, data.trial_path(root, "hidden_gold"), root))
