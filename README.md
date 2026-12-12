# DiCo-NLI - SemEval-2027 Task 2, English Track (Track 1)

Directional NLI: for an ordered phrase pair predict `FORWARD_ENTAILMENT` / `BACKWARD_ENTAILMENT` / `EQUIVALENCE` / `NEGATIVE_OTHER`.
Metrics: Weighted F1 (W-F1), SoftCons, HardCons (official scorer from the organizers' repository).

**Course:** NLP Final Project, Fall 2026 - course code 02-24-03403
**Team:** Jana Mostafa Hussein, Lina Abd Elrahman, Ahmed Mohamed Fouad, Rodaina Gomaa Altir
**CodaBench team name:** larj-02-24-03403 (CodaBench competition 18038)

## Status (read first)

The test data of the task is released in January 2027, after the project deadline. **Therefore every number in this
repository is a development-set number; no test labels or test predictions were used or produced.** The code for the
test submission is ready (`scripts/predict_test.py`, see "Test submission") but has not been run on real test data.
The only baseline we compare against is the one we implemented ourselves (majority class and TF-IDF models).

## What is in this repo

|Path|Purpose|
|-|-|
|`dico_nli/`|labels, data/pair grouping, joint decoding, metrics, DeBERTa training|
|`scripts/get_data.sh`|clones the organizers' repo (data + scorer + starter kit) at commit `2c3e909b...`|
|`scripts/run_baselines.py`|Majority and TF-IDF baselines (plain / directional features), scored with the official scorer -> `results/baselines/baseline_scores.csv`|
|`scripts/train_variants.py`|**GPU**: DeBERTa-v3-base variants A (plain) and C (+consistency loss), seeds 42-44; `--lam` for the lambda ablation|
|`scripts/evaluate_variants.py`|**CPU**: from saved logits builds variants A, B, B2, C, D, D2 per seed, official scorer -> `results/dev_results.csv`, `results/dev_summary.csv`|
|`scripts/evaluate_ensemble.py`|**CPU**: 3-seed ensemble (mean log-probabilities) of every variant -> `results/dev_ensemble.csv`|
|`scripts/analyze_lambda.py`|**CPU**: lambda ablation of the consistency loss -> `results/lambda_results.csv`, `results/lambda_summary.csv`|
|`scripts/error_analysis.py`|**CPU**: regenerates `results/error_analysis.md` (error types, confusion matrices, examples)|
|`scripts/predict_test.py`|builds `submission.csv` from test logits (for January)|
|`scripts/trial_format_check.py`|end-to-end format check on the official trial files|
|`tests/`|checks that every dev number (variants A-D) is reproduced from the saved logits|
|`results/`|logits (`runs_v2/`, `lambda_runs/`), baseline predictions, dev tables, prediction files|
|`docs/`|`CONTRIBUTIONS.md`, `AI_USE_DECLARATION.md`|

Variants: **A** = plain fine-tuning; **B/B2** = A + joint decoding of the two directions of a pair (B forbids NEGATIVE_OTHER
for pairs, B2 allows it); **C** = A + symmetric-KL consistency loss (lambda = 1); **D/D2** = C + joint decoding (same two modes).

## Reproduce (CPU only, no GPU needed, about 1-2 minutes)

Requires Python 3.11 and internet access for `git clone` of the official repository.

```bash
conda env create -f environment.yml && conda activate dico-nli    # or: pip install -r requirements.txt
bash scripts/run_all.sh
```

`run_all.sh` runs, in order: `get_data.sh`, `pytest tests`, `run_baselines.py`, `evaluate_variants.py`, `evaluate_ensemble.py`,
`analyze_lambda.py`, `error_analysis.py`, `trial_format_check.py`. On Windows run it from Git Bash, or run the python commands one by one.
The tests compare the freshly computed numbers with the committed `results/dev_results.csv`. The tables below are printed by these scripts.

## Retrain (GPU, Colab T4, about 3 minutes per run)

```bash
pip install -r requirements.txt
bash scripts/get_data.sh
python scripts/train_variants.py --seeds 42 43 44 --out results/runs_v2
python scripts/train_variants.py --variants C --lam 0.1 --seeds 42 43 44 --out results/lambda_runs   # also 1.0 and 3.0
python scripts/evaluate_variants.py
```
On a current Colab (Python 3.13), an old preinstalled protobuf can break loading the DeBERTa tokenizer; `requirements.txt` therefore requires `protobuf>=7.37.0`.

Fixed: model `microsoft/deberta-v3-base`, max_len 32, lr 2e-5, weight decay 0.01, 6 epochs, warmup 10%, 8 units (pairs) per batch,
grad-clip 1, last-epoch model (no checkpoint picking on dev), seeds 42/43/44.

Retraining check: on a fresh Colab T4 with the pinned requirements (Python 3.13, transformers 4.48.3, torch 2.14.1+cu130,
protobuf 7.37.0), retraining variant A with seeds 42, 43, 44 gave logits identical to the committed `results/runs_v2/A_seed*.npz`
(max absolute difference 0.0, same argmax on all 660 rows; mean W-F1 0.827 +- 0.013). This check was done for variant A only, on a T4;
we did not repeat it for variant C with the pinned versions, and other GPUs or library versions may give slightly different logits.
The lambda runs (`results/lambda_runs/`) were produced earlier with transformers 5.24.1 (the model is loaded in fp32 because of NaN losses
with transformers 5.x), not with the 4.48.3 pin; a rerun of C with lambda = 1 in that setting changed about 3% of the argmax predictions of
two seeds compared with `runs_v2/` (same scores within seed std). The exact library versions of the sessions that produced `results/runs_v2/`
were not logged. The committed logits remain the reference for all reported numbers.

## Results (dev set, 660 rows = 277 reversible pairs + 106 single rows; official scorer)

### Baselines (our own; deterministic)

|Baseline|W-F1|SoftCons|HardCons|
|-|-|-|-|
|Majority|0.129|0.000|0.000|
|TF-IDF plain|0.486|0.827|0.523|
|TF-IDF directional|0.608|0.852|0.646|

The TF-IDF baselines depend slightly on the scikit-learn version (the rest of the pipeline does not). With the pinned `environment.yml` (scikit-learn 1.3.2) the values are as above; with a newer scikit-learn (e.g. the latest version from `pip install -r requirements.txt`, checked on a fresh Colab) they are approximately plain 0.48 / 0.82 / 0.52 and directional 0.61 / 0.85 / 0.65 (W-F1 / SoftCons / HardCons); the differences to the table are below 0.01 in every metric.

### Variants (mean +- std over 3 seeds)

|Variant|W-F1|SoftCons|HardCons|
|-|-|-|-|
|A plain DeBERTa|0.827 +- 0.013|0.872 +- 0.008|0.828 +- 0.013|
|B  A + decode|0.874 +- 0.008|1.000|0.909 +- 0.006|
|B2 A + decode (NEG allowed)|0.826 +- 0.017|0.901 +- 0.016|0.845 +- 0.022|
|C  consistency loss|0.829 +- 0.006|0.878 +- 0.012|0.828 +- 0.006|
|D  C + decode|0.880 +- 0.007|1.000|0.910 +- 0.006|
|D2 C + decode (NEG allowed)|0.831 +- 0.004|0.910 +- 0.007|0.846 +- 0.004|

### Lambda ablation (consistency-loss weight; lambda = 0 is variant A; 3 seeds)

|lambda|decoding|W-F1|SoftCons|HardCons|
|-|-|-|-|-|
|0.0|plain|0.827 +- 0.013|0.872 +- 0.008|0.828 +- 0.013|
|0.1|plain|0.826 +- 0.017|0.874 +- 0.010|0.826 +- 0.017|
|1.0|plain|0.826 +- 0.012|0.886 +- 0.011|0.832 +- 0.012|
|3.0|plain|0.834 +- 0.014|0.894 +- 0.011|0.844 +- 0.017|
|0.0|decode, NEG allowed|0.826 +- 0.017|0.901 +- 0.016|0.845 +- 0.022|
|0.1|decode, NEG allowed|0.824 +- 0.018|0.903 +- 0.016|0.841 +- 0.019|
|1.0|decode, NEG allowed|0.828 +- 0.010|0.915 +- 0.004|0.847 +- 0.006|
|3.0|decode, NEG allowed|0.833 +- 0.013|0.904 +- 0.008|0.851 +- 0.014|
|0.0|decode, NEG forbidden|0.874 +- 0.008|1.000|0.909 +- 0.006|
|0.1|decode, NEG forbidden|0.871 +- 0.006|1.000|0.904 +- 0.002|
|1.0|decode, NEG forbidden|0.874 +- 0.007|1.000|0.906 +- 0.004|
|3.0|decode, NEG forbidden|0.881 +- 0.010|1.000|0.915 +- 0.008|

The differences in W-F1 between lambda values are smaller than the seed std, so we do not claim that one lambda is better.
SoftCons and HardCons increase slightly with lambda. lambda = 1 was fixed in advance (not tuned on dev) and is kept as the main setting; the other values are a sensitivity analysis.

### 3-seed ensemble (mean of log-probabilities; this is what `predict_test.py` would submit)

|Variant|W-F1|SoftCons|HardCons|
|-|-|-|-|
|A|0.836|0.884|0.841|
|B|0.884|1.000|0.917|
|B2|0.838|0.903|0.856|
|C|0.832|0.899|0.845|
|D|0.888|1.000|0.921|
|D2|0.836|0.906|0.852|

## Error analysis (summary; details in `results/error_analysis.md`)

Most errors are EQUIVALENCE vs. directional entailment (about 20 and 25 rows per seed for D) and NEGATIVE_OTHER rows predicted as a relation (about 29).
Flipping the direction (FORWARD <-> BACKWARD) is rare (about 5 rows). With NEGATIVE_OTHER allowed for pairs (D2) about 50 genuine relation
rows per seed are predicted as NEGATIVE_OTHER; with it forbidden (D) none are, which explains the gap between D and D2.

## IMPORTANT caveats (read before citing numbers)

1. **Dataset-structure artifact.** In train/dev, reversible pairs are never NEGATIVE_OTHER and unpaired rows are always NEGATIVE_OTHER.
B/D use the first fact; their gain over B2/D2 (about +0.05 W-F1) comes from it. B2/D2 do not use it and are the numbers without this assumption.
If the test set has a different pair structure, B/D may not transfer.
2. Joint decoding needs the file to expose `pair_id` with both directions; we group by `pair_id` + swapped texts (works for `__original/__flipped` and
`__forward/__reverse`). We have not checked with the organizers that this is allowed.
3. SoftCons = 1.000 for B/D is by construction, not a model-quality claim.
4. Dev numbers only; no test labels used.
5. Pilot-paper DeBERTa numbers use a different setup (combined track) and are not comparable.

## Test submission (when the test file is released)

```bash
python scripts/train_variants.py --seeds 42 43 44 --out results/test_runs --predict-file <test_track1_participant_unlabeled.csv>
python scripts/predict_test.py --test-file <test file> --runs results/test_runs --variant C --decode with_neg --out submission.csv
```

`--decode with_neg` makes no assumption about the pair structure; `--decode no_neg` uses it (caveat 1). A new `--out` folder is needed because
`train_variants.py` skips files that already exist.

## AI usage declaration

AI assistants, including Claude (Anthropic) and ChatGPT (OpenAI), were used to support understanding the task, model design, code development
and debugging, running and interpreting experiments, and documentation. All reported results were obtained by running the code in this repository.
The team reviewed the work and takes responsibility for everything submitted. Same text in `docs/AI_USE_DECLARATION.md` and in the paper.

## Individual contributions

Same table as `docs/CONTRIBUTIONS.md` and the paper appendix.

| Member | Code owned | Experiments owned | Analysis owned |
|---|---|---|---|
| Lina Abd Elrahman (Part 1: data and baselines) | `dico_nli/data.py` (loading, grouping rows into reversible pairs and single rows), `dico_nli/labels.py`, `dico_nli/metrics.py` (use of the official scorer), `scripts/run_baselines.py` | Majority, TF-IDF plain and TF-IDF directional baselines (design of the directional overlap features) | Structure of the train/dev data: pairs vs single rows, label counts, the regularity that reversible pairs are never NEGATIVE_OTHER |
| Jana Mostafa Hussein (Part 2: main model and training) | `dico_nli/training.py` (`train_run`: fine-tuning loop, optimizer, schedule, logit export), `scripts/train_variants.py` (including the `--lam` option) | DeBERTa-v3-base fine-tuning of variants A and C (seeds 42, 43, 44) on a Colab T4; training runs for lambda = 0.1, 1.0 and 3.0; fp32 loading fix for the NaN loss; protobuf fix; retraining of variant A with the pinned requirements (logits identical to the committed ones) | Training stability and reproducibility checks |
| Ahmed Mohamed Fouad (Part 3: consistency loss and decoding) | the symmetric-KL consistency loss in `dico_nli/training.py`, `dico_nli/decoding.py` (`decode`, joint pair decoding), `scripts/evaluate_variants.py` (builds variants A, B, B2, C, D, D2 from saved logits) | Variant C (consistency loss); joint decoding variants B, B2, D, D2 (NEGATIVE_OTHER forbidden or allowed for pairs) | Gain from direction constraints vs gain from the dataset regularity (B/D compared with B2/D2) |
| Rodayna Gomaa Altir (Part 4: improvement experiments) | `scripts/evaluate_ensemble.py`, `scripts/analyze_lambda.py`, `scripts/error_analysis.py` | 3-seed log-probability ensemble of every variant; sensitivity of the consistency weight (lambda = 0, 0.1, 1, 3) | Error analysis of variants D and D2: confusion matrices, error types, example errors |

Shared files (written and checked by the whole team): `tests/`, `scripts/run_all.sh`, `scripts/predict_test.py`, `scripts/trial_format_check.py`, the README, the paper and the slides.

## Citations

DeBERTa-v3: He et al., "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing" (2021).
Data, scorer and starter kit: organizers' repository, SemEval-2027 Task 2 DiCo-NLI (https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI).
Libraries: PyTorch, Hugging Face Transformers, scikit-learn, pandas, NumPy, SciPy.

