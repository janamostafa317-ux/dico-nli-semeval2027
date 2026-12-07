"""Reproduce the reported dev table from saved logits and check the pair-grouping on both ID styles.
Run:  python -m pytest -q tests   (needs numpy, pandas, scikit-learn; no GPU/torch)."""
import numpy as np, pandas as pd, pytest
from dico_nli import data, decoding, metrics
from dico_nli.labels import LABELS

ROOT = data.data_root()
DEV = data.load(data.split_path(ROOT, "dev"))
REF = data.split_path(ROOT, "dev", "reference")
Y = DEV["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
UNITS = data.build_units(DEV)
TABLE = pd.read_csv("results/runs_v2/all_results.csv")

def test_dev_units():
    assert data.count_units(UNITS) == (277, 106)

@pytest.mark.parametrize("variant,seed", [(v, s) for v in "ABCD" for s in (42, 43, 44)])
def test_table_reproduced(variant, seed):
    src = "A" if variant in ("A", "B", "B2") else "C"
    lg = np.load(f"results/runs_v2/{src}_seed{seed}.npz", allow_pickle=True)["logits"]
    if variant in ("A", "C"):
        pred = lg.argmax(1)
    else:
        pred = decoding.decode(lg, UNITS, allow_neg_pair=False)
    got = metrics.score(Y, pred, UNITS)
    row = TABLE[(TABLE.variant == variant) & (TABLE.seed == seed)].iloc[0]
    for k in ("wf1", "soft", "hard"):
        assert got[k] == pytest.approx(row[k], abs=1e-9)

def test_forward_reverse_ids_grouped_by_pair_id():
    t = data.load(data.trial_path(ROOT))
    pairs, singles = data.count_units(data.build_units(t))
    assert pairs > 0, "pair grouping must work for __forward/__reverse ids"
