# DiCo-NLI - SemEval-2027 Task 2, English Track (Track 1)

Directional NLI: for an ordered phrase pair predict FORWARD_ENTAILMENT / BACKWARD_ENTAILMENT / EQUIVALENCE / NEGATIVE_OTHER.
Metrics: Weighted F1, SoftCons, HardCons (official scorer, not reimplemented for reporting).

**Team:** TODO names + course code · **CodaBench team name:** TODO

## What is in this repo
| Path | Purpose |
|---|---|
| `dico_nli/` | labels, data/pair grouping, joint decoding, metrics, DeBERTa training |
| `scripts/get_data.sh` | clones the organizers' repo (data + scorer + starter kit) at commit `2c3e909b...` |
| `scripts/run_baselines.py` | Majority and TF-IDF baselines (plain / directional features) |
| `scripts/train_variants.py` | **GPU**: DeBERTa-v3-base variants A (plain) and C (+consistency loss), seeds 42-44 |
| `scripts/evaluate_variants.py` | **CPU**: from saved logits builds variants A,B,B2,C,D,D2, scored with the official scorer |
| `scripts/predict_test.py` | builds `submission.csv` from test logits |
| `scripts/trial_format_check.py` | end-to-end format check on the official trial files |
| `tests/` | reproduces every number of the dev table from the saved logits |
| `results/` | logits (`runs_v2/`), baseline predictions, dev tables, prediction files |

Variants: A = plain fine-tuning; B/B2 = A + joint decoding of the two directions of a pair (B forbids NEGATIVE_OTHER for pairs, B2 allows it);
C = A + symmetric-KL consistency loss (lambda=1, not tuned); D/D2 = C + joint decoding.

## Reproduce (CPU, ~1 min)
```bash
conda env create -f environment.yml && conda activate dico-nli   # or: pip install -r requirements.txt
bash scripts/run_all.sh
```
## Retrain (GPU, Colab T4)
```bash
pip install -r requirements.txt
bash scripts/get_data.sh
python scripts/train_variants.py --seeds 42 43 44 --out results/runs_v2
python scripts/evaluate_variants.py
```
Fixed: model `microsoft/deberta-v3-base`, max_len 32, lr 2e-5, wd 0.01, 6 epochs, warmup 10%, 8 units (pairs) per batch, grad-clip 1, last-epoch model (no checkpoint picking on dev), seeds 42/43/44.

## Dev results (mean +- std over 3 seeds, official scorer)
| Variant | W-F1 | SoftCons | HardCons |
|---|---|---|---|
| Majority | 0.129 | 0.000 | 0.000 |
| TF-IDF plain | 0.483 | 0.819 | 0.516 |
| TF-IDF directional | 0.608 | 0.848 | 0.646 |
| A plain DeBERTa | 0.827 +- 0.013 | 0.872 | 0.828 |
| B  A + decode | 0.874 +- 0.008 | 1.000 | 0.909 |
| B2 A + decode (NEG allowed) | 0.826 +- 0.017 | 0.901 | 0.845 |
| C  consistency loss | 0.829 +- 0.006 | 0.878 | 0.828 |
| D  C + decode | 0.880 +- 0.007 | 1.000 | 0.910 |
| D2 C + decode (NEG allowed) | 0.831 +- 0.004 | 0.910 | 0.846 |

## IMPORTANT caveats (read before citing numbers)
1. **Dataset-structure artifact.** In train/dev, reversible pairs are never NEGATIVE_OTHER and unpaired rows are always NEGATIVE_OTHER. B/D use the first fact; the gain of B/D over B2/D2 comes largely from it. B2/D2 do not use it and are the honest "no-structure" numbers. If test uses a different pair structure, B/D may not transfer.
2. Joint decoding needs the test file to expose `pair_id` with both directions; we group by `pair_id` + swapped texts (works for `__original/__flipped` and `__forward/__reverse`). Check with organizers that this is allowed.
3. Soft/Hard consistency of 1.000 for B/D is by construction (not a model quality claim).
4. Dev numbers only; no test labels used. The training script was run on Colab; the CPU scripts/tests are what the CI-style check here verifies.
5. Modified official file: in the starter kit `main.py` we changed `torch.from_numpy(self.labels[idx])` to `.long()` (Windows int32 bug). Our own training code does not use the starter kit.
6. Pilot-paper DeBERTa numbers are a different setup (combined track) and not comparable.

AI usage: see `docs/AI_USE_DECLARATION.md`. Contributions: `docs/CONTRIBUTIONS.md`.
