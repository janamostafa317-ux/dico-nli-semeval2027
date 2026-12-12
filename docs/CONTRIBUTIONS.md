# Individual contributions

Each member owns one part of the project and ran the scripts of that part.
This table is the same as the one in the README and in the paper appendix.

| Member | Code owned | Experiments owned | Analysis owned |
|---|---|---|---|
| Lina Abd Elrahman (Part 1: data and baselines) | `dico_nli/data.py` (loading, grouping rows into reversible pairs and single rows), `dico_nli/labels.py`, `dico_nli/metrics.py` (use of the official scorer), `scripts/run_baselines.py` | Majority, TF-IDF plain and TF-IDF directional baselines (design of the directional overlap features) | Structure of the train/dev data: pairs vs single rows, label counts, the regularity that reversible pairs are never NEGATIVE_OTHER |
| Jana Mostafa Hussein (Part 2: main model and training) | `dico_nli/training.py` (`train_run`: fine-tuning loop, optimizer, schedule, logit export), `scripts/train_variants.py` (including the `--lam` option) | DeBERTa-v3-base fine-tuning of variants A and C (seeds 42, 43, 44) on a Colab T4; training runs for lambda = 0.1, 1.0 and 3.0; fp32 loading fix for the NaN loss; protobuf fix; retraining of variant A with the pinned requirements (logits identical to the committed ones) | Training stability and reproducibility checks |
| Ahmed Mohamed Fouad (Part 3: consistency loss and decoding) | the symmetric-KL consistency loss in `dico_nli/training.py`, `dico_nli/decoding.py` (`decode`, joint pair decoding), `scripts/evaluate_variants.py` (builds variants A, B, B2, C, D, D2 from saved logits) | Variant C (consistency loss); joint decoding variants B, B2, D, D2 (NEGATIVE_OTHER forbidden or allowed for pairs) | Gain from direction constraints vs gain from the dataset regularity (B/D compared with B2/D2) |
| Rodayna Gomaa Altir (Part 4: improvement experiments) | `scripts/evaluate_ensemble.py`, `scripts/analyze_lambda.py`, `scripts/error_analysis.py` | 3-seed log-probability ensemble of every variant; sensitivity of the consistency weight (lambda = 0, 0.1, 1, 3) | Error analysis of variants D and D2: confusion matrices, error types, example errors |

Shared files (written and checked by the whole team): `tests/`, `scripts/run_all.sh`, `scripts/predict_test.py`, `scripts/trial_format_check.py`, the README, the paper and the slides.
