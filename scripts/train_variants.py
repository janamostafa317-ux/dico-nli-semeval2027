"""Train A (plain) and C (consistency) with several seeds; save last-epoch logits of dev (+ optional extra file).
GPU needed (Colab T4 ~ 3 min/epoch-run). Example:
  python scripts/train_variants.py --seeds 42 43 44 --out results/runs_v2
  python scripts/train_variants.py --variants C --lam 0.1 --seeds 42 43 44 --out results/lambda_runs
  python scripts/train_variants.py --seeds 42 43 44 --out results/test_runs --predict-file path/to/test_track1.csv
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dico_nli import data, training

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
ap.add_argument("--variants", nargs="+", default=["A", "C"], choices=["A", "C"])
ap.add_argument("--lam", type=float, default=None, help="override consistency lambda for variant C (ablation)")
ap.add_argument("--out", default="results/runs_v2")
ap.add_argument("--data-root", default=None)
ap.add_argument("--predict-file", default=None, help="extra CSV (e.g. test) to predict with each model")
a = ap.parse_args()

root = data.data_root(a.data_root)
tr = data.load(data.split_path(root, "train", "participant_labeled"))
dv = data.load(data.split_path(root, "dev", "participant_labeled"))
sets = {"dev": dv}
if a.predict_file:
    sets["extra"] = data.load(a.predict_file)
os.makedirs(a.out, exist_ok=True)
for seed in a.seeds:
    for v in a.variants:
        tag = v if (v == "A" or a.lam is None) else f"C_lam{a.lam}"
        path = f"{a.out}/{tag}_seed{seed}.npz"
        if os.path.exists(path):
            print("skip", path); continue
        lam = 0.0 if v == "A" else (a.lam if a.lam is not None else training.LAMBDA)
        logits = training.train_run(tr, seed, lam, sets)
        np.savez(path, logits=logits["dev"], **({"extra_logits": logits["extra"]} if "extra" in logits else {}),
                 config=json.dumps(dict(model=training.MODEL, epochs=training.EPOCHS, lr=training.LR, wd=training.WD,
                                        max_len=training.MAX_LEN, units_per_batch=training.UNITS_PER_BATCH,
                                        lam=lam, seed=seed)))
