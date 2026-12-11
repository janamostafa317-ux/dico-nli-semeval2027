"""DeBERTa-v3-base fine-tuning: variant A (plain CE) and variant C (CE + pair-consistency loss).
Requires torch + transformers (see requirements.txt). NOT needed for decoding/evaluation/tests."""
import math
import random

import numpy as np

from . import data
from .labels import INV, L2I

MODEL = "microsoft/deberta-v3-base"
MAX_LEN, EPOCHS, LR, WD, WARMUP, UNITS_PER_BATCH = 32, 6, 2e-5, 1e-2, 0.1, 8
LAMBDA = 1.0  # consistency-loss weight for variant C (chosen a priori, not tuned)


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def encode(tok, df):
    e = tok(df[data.S1].tolist(), df[data.S2].tolist(), truncation=True, max_length=MAX_LEN,
            padding="max_length", return_tensors="pt")
    return dict(e.items())


@__import__("torch").no_grad()
def predict_logits(model, enc, device):
    import torch
    model.eval(); out = []
    for i in range(0, len(enc["input_ids"]), 128):
        out.append(model(**{k: v[i:i + 128].to(device) for k, v in enc.items()}).logits.float().cpu())
    return torch.cat(out).numpy()


def train_run(train_df, seed, lam, eval_sets=None, log=print):
    """Train one model. eval_sets: {name: dataframe}; returns ({name: logits}, tokenizer-free history).
    Logits are taken after the LAST epoch (no checkpoint selection on dev)."""
    import torch
    import torch.nn.functional as Fn
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = encode(tok, train_df)
    y = torch.tensor(train_df[data.LAB].map(L2I).values, dtype=torch.long)
    units = data.build_units(train_df)
    inv = torch.tensor(INV, device=device)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=4).float().to(device)
    no_decay = ["bias", "LayerNorm.weight"]
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": WD},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=LR)
    nb = math.ceil(len(units) / UNITS_PER_BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * EPOCHS * nb), EPOCHS * nb)

    for ep in range(EPOCHS):
        model.train()
        order = np.random.RandomState(seed * 100 + ep).permutation(len(units))
        total = 0.0
        for b in range(nb):
            rows, pairs = [], []
            for o, f in [units[k] for k in order[b * UNITS_PER_BATCH:(b + 1) * UNITS_PER_BATCH]]:
                rows.append(o)
                if f is not None:
                    pairs.append((len(rows) - 1, len(rows))); rows.append(f)
            idx = torch.tensor(rows)
            logits = model(**{k: v[idx].to(device) for k, v in enc.items()}).logits
            loss = Fn.cross_entropy(logits, y[idx].to(device))
            if lam > 0 and pairs:
                po = torch.tensor([p[0] for p in pairs], device=device)
                pf = torch.tensor([p[1] for p in pairs], device=device)
                lo = Fn.log_softmax(logits[po], -1)
                lf = Fn.log_softmax(logits[pf], -1)[:, inv]  # reordered into the original's label order
                loss = loss + lam * 0.5 * ((lo.exp() * (lo - lf)).sum(-1) + (lf.exp() * (lf - lo)).sum(-1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += float(loss)
        log(f"seed {seed} lam {lam} epoch {ep + 1}/{EPOCHS} mean-loss {total / nb:.4f}")

    out = {name: predict_logits(model, encode(tok, df), device) for name, df in (eval_sets or {}).items()}
    del model, opt
    torch.cuda.empty_cache()
    return out
