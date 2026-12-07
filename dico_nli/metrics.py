"""Metrics: a fast re-implementation of the official ones, and a wrapper of the official scorer."""
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from .labels import NEG, INV


def score(y, pred, units):
    """Weighted F1, SoftCons and HardCons on integer label arrays.

    SoftCons: the two directions of a pair are compatible (pred[f] == INV[pred[o]]) and not NEGATIVE_OTHER.
    HardCons: both directions are equal to the gold labels.
    Both are averaged over reversible pairs only. Checked against the official scorer
    (see tests/test_postprocessing.py and `evaluate_variants.py --official`).
    """
    pairs = [(o, f) for o, f in units if f is not None]
    soft = np.mean([(pred[f] == INV[pred[o]]) and (pred[o] != NEG) for o, f in pairs])
    hard = np.mean([(pred[o] == y[o]) and (pred[f] == y[f]) for o, f in pairs])
    return dict(wf1=float(f1_score(y, pred, average="weighted")), soft=float(soft), hard=float(hard))


def official_scores(pred_csv, reference_csv, data_root) -> dict:
    """Run the organizers' scorer (evaluation_functions/ of the official repo)."""
    sys.path.insert(0, str(Path(data_root)))
    from evaluation_functions import score_files  # noqa: E402  (official package)
    with tempfile.TemporaryDirectory() as tmp:
        report = score_files(reference_path=str(reference_csv), prediction_path=str(pred_csv),
                             output_dir=tmp).to_dict()
    return dict(wf1=report["weighted_f1"], soft=report["soft_cons"], hard=report["hard_cons"])
