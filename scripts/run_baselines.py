"""
DiCo-NLI (SemEval 2027 Task 2) - English Track (Track 1) - simple baselines.

Run from the repository root:
    python scripts/run_baselines.py

It trains 3 simple baselines on TRAIN, predicts DEV, and writes one
prediction file per baseline in the official format (instance_id,label):
    results/baselines/dev_track1_majority.csv
    results/baselines/dev_track1_tfidf_plain.csv
    results/baselines/dev_track1_tfidf_directional.csv

Then score each file with the official scorer (see the README steps).
"""
import os
import random
import sys

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dico_nli import data as dico_data, metrics as dico_metrics  # noqa: E402

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

TRAIN = "external/SemEval-2027-Task-2-DiCo-NLI/final_data/train/dico_nli_train_track1_participant_labeled.csv"
DEV = "external/SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_participant_labeled.csv"
OUT_DIR = "results/baselines"
os.makedirs(OUT_DIR, exist_ok=True)

train = pd.read_csv(TRAIN)
dev = pd.read_csv(DEV)
y_train, y_dev = train["label"], dev["label"]


ROOT = dico_data.data_root()
REF = dico_data.split_path(ROOT, "dev", "reference")
SCORES = []


def save(name, preds):
    """Write predictions in the exact official format (instance_id,label) and score them with the OFFICIAL scorer."""
    path = os.path.join(OUT_DIR, f"dev_track1_{name}.csv")
    pd.DataFrame({"instance_id": dev["instance_id"], "label": preds}).to_csv(path, index=False)
    off = dico_metrics.official_scores(path, REF, ROOT)
    SCORES.append(dict(baseline=name, **off))
    print(f"{name:<22} W-F1 = {off['wf1']:.4f}  SoftCons = {off['soft']:.4f}  HardCons = {off['hard']:.4f}   -> {path}")


# ---------------------------------------------------------------- 1) Majority
majority_label = y_train.value_counts().idxmax()
save("majority", [majority_label] * len(dev))

# ------------------------------------------- 2) TF-IDF + Logistic Regression
# "Plain": one vectorizer per sentence, features concatenated [text1 | text2].
vec1 = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
vec2 = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
X_tr = hstack([vec1.fit_transform(train["text1"]), vec2.fit_transform(train["text2"])]).tocsr()
X_dv = hstack([vec1.transform(dev["text1"]), vec2.transform(dev["text2"])]).tocsr()
clf = LogisticRegression(max_iter=2000, C=5.0, random_state=SEED)
clf.fit(X_tr, y_train)
save("tfidf_plain", clf.predict(X_dv))


# ------------------------------- 3) TF-IDF + directional overlap features
# The task is about DIRECTION. These features describe which words are only in
# text1, only in text2, or shared, plus length differences. They change sign
# when you swap the two texts, so the model can learn FORWARD vs BACKWARD.
def tok(s):
    return str(s).lower().replace("'s", " 's").split()


def directional_docs(df):
    only1, only2, shared, num = [], [], [], []
    for a, b in zip(df["text1"], df["text2"]):
        ta, tb = tok(a), tok(b)
        sa, sb = set(ta), set(tb)
        only1.append(" ".join(sorted(sa - sb)))
        only2.append(" ".join(sorted(sb - sa)))
        shared.append(" ".join(sorted(sa & sb)))
        num.append([
            len(ta) - len(tb),                                  # length difference (signed)
            len(sa - sb), len(sb - sa),                          # words unique to each side
            len(sa & sb) / max(len(sa | sb), 1),                 # Jaccard overlap
            float(sa <= sb), float(sb <= sa),                    # is one contained in the other?
        ])
    return only1, only2, shared, np.array(num, dtype=float)


o1_tr, o2_tr, sh_tr, num_tr = directional_docs(train)
o1_dv, o2_dv, sh_dv, num_dv = directional_docs(dev)
v_o1, v_o2, v_sh = (TfidfVectorizer(ngram_range=(1, 1)) for _ in range(3))
X_tr2 = hstack([X_tr, v_o1.fit_transform(o1_tr), v_o2.fit_transform(o2_tr),
                v_sh.fit_transform(sh_tr), num_tr]).tocsr()
X_dv2 = hstack([X_dv, v_o1.transform(o1_dv), v_o2.transform(o2_dv),
                v_sh.transform(sh_dv), num_dv]).tocsr()
clf2 = LogisticRegression(max_iter=5000, C=5.0, random_state=SEED)
clf2.fit(X_tr2, y_train)
save("tfidf_directional", clf2.predict(X_dv2))

pd.DataFrame(SCORES).to_csv(os.path.join(OUT_DIR, "baseline_scores.csv"), index=False)
print("wrote", os.path.join(OUT_DIR, "baseline_scores.csv"))
