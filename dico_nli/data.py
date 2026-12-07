"""Data access: file locations, loading, and grouping rows into reversible pairs."""
import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPO_ROOT / "external" / "SemEval-2027-Task-2-DiCo-NLI"

# Column names of the official participant files.
ID, PAIR, S1, S2, LAB = "instance_id", "pair_id", "text1", "text2", "label"

# Which row of a pair is listed first when we build training batches.
# train/dev files use original/flipped, trial/test-style files use forward/reverse.
_ROLE_RANK = {"original": 0, "forward": 0, "flipped": 1, "reverse": 1}


def data_root(arg=None) -> Path:
    """Folder of the cloned official task repository (see scripts/get_data.sh)."""
    root = Path(arg or os.environ.get("DICO_ROOT") or DEFAULT_DATA_ROOT)
    if not (root / "final_data").is_dir():
        raise FileNotFoundError(
            f"Official task repository not found at {root}. Run `bash scripts/get_data.sh` "
            "or pass --data-root / set DICO_ROOT.")
    return root


def split_path(root, split: str, kind: str = "participant_labeled") -> Path:
    """split in {train, dev}; kind in {participant_labeled, reference, submission_template}."""
    return Path(root) / "final_data" / split / f"dico_nli_{split}_track1_{kind}.csv"


def trial_path(root, kind: str = "participant_unlabeled") -> Path:
    """kind in {participant_labeled, participant_unlabeled, hidden_gold, submission_template}."""
    return Path(root) / "trial_data" / f"dico_nli_trial_track1_{kind}.csv"


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in (ID, PAIR, S1, S2) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df


def _role(instance_id: str) -> int:
    return _ROLE_RANK.get(str(instance_id).rsplit("__", 1)[-1], 9)


def build_units(df: pd.DataFrame):
    """Group the rows of a file into reversible pairs and single rows.

    Rows are grouped by `pair_id` (this works for every file type, whatever the
    suffix of `instance_id` is: original/flipped or forward/reverse).
    A group of exactly two rows whose texts are swapped (text1 of one row equals
    text2 of the other) is a *pair* (a, b). Everything else is a *single* (a, None).
    Units keep the order in which their pair_id first appears in the file.
    """
    groups = {}
    for i, pid in enumerate(df[PAIR].tolist()):
        groups.setdefault(pid, []).append(i)
    ids, t1, t2 = df[ID].tolist(), df[S1].tolist(), df[S2].tolist()
    units = []
    for idx in groups.values():
        if len(idx) == 2:
            a, b = sorted(idx, key=lambda k: (_role(ids[k]), k))
            if t1[a] == t2[b] and t2[a] == t1[b]:
                units.append((a, b))
                continue
        units.extend((k, None) for k in idx)
    return units


def count_units(units):
    pairs = sum(1 for _, f in units if f is not None)
    return pairs, len(units) - pairs
