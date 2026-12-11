# Member 1 – Data & Preprocessing Pipeline

**Project:** Contradictory, My Dear Watson – Multilingual Natural Language Inference  
**Course:** Deep Learning (Fall 2026) – Alexandria University, Faculty of Computers and Data Science  
**Role:** Member 1 – Data & Preprocessing Lead

---

## Folder Contents

| File | Description |
| :--- | :--- |
| `Member_1_Data_Preprocessing.ipynb` | Executed Jupyter Notebook covering all 18 sections: EDA, multilingual text cleaning, BPE tokenization, shared vocabulary construction, sequence encoding/padding, stratified 80/20 split, PyTorch `Dataset`/`DataLoader`, sanity checks, and team handoff. |
| `Member_1_Data_Preprocessing.html` | Standalone HTML export of the executed notebook (including all tables and rendered visualizations). |
| `preprocessing_utils.py` | Reusable Python module exporting the entire cleaning, BPE tokenization, vocabulary, `NLIDataset`, `nli_collate_fn`, and `prepare_nli_pipeline` interface for Member 2 and Member 3. |
| `artifacts/bpe_tokenizer_vocab.json` | Serialized BPE merges (`14,041`), shared vocabulary (`16,000` tokens), and metadata saved strictly from the 80% training split. |
| `README.md` | Setup, execution, and team integration guide. |

---

## Key Dataset & Pipeline Specifications

- **Dataset Splits:**
  - Raw `train.csv`: `12,120` rows (`train_split`: `9,696` [80%], `val_split`: `2,424` [20%], stratified jointly on `label` and `lang_abv`, `SEED = 42`).
  - Raw `test.csv`: `5,195` rows (`sample_submission.csv` ID order verified).
- **Target Label Mapping:**
  - `0` → **Entailment** (`34.46%`)
  - `1` → **Neutral** (`32.01%`)
  - `2` → **Contradiction** (`33.53%`)
- **Languages:** `15` languages (`en` 56.68%, plus `zh`, `ar`, `fr`, `sw`, `ur`, `vi`, `ru`, `hi`, `el`, `th`, `es`, `de`, `tr`, `bg` at ~2.8%–3.4% each).
- **Tokenizer & Shared Vocabulary (Built Strictly on Training Split):**
  - `MultilingualBPETokenizer`: language-agnostic Unicode `regex` pre-tokenizer (`[\p{L}\p{M}]+|\p{N}+|[^\s\p{L}\p{M}\p{N}]`) + SentencePiece-style `▁` boundary marker + BPE trained from scratch (`14,041` merges).
  - Overall validation `<UNK>` rate: **0.147%** (`170 / 115,875` tokens).
  - `vocab_size = 16,000` (`PAD_IDX = 0`, `UNK_IDX = 1`).
- **Sequence Lengths & Padding:**
  - `MAX_SEQ_LEN = 96` (covers **99.49%** of training premises and **100.00%** of training hypotheses).
  - Premise and hypothesis sequences are encoded separately and dynamically padded per batch via `nli_collate_fn`.

---

## Running the Notebook

1. **Data Path Configuration:**  
   `load_nli_dataframes(data_path=None)` searches for `train.csv` / `test.csv` or `contradictory-my-dear-watson.zip` in:
   - Explicit `DATA_PATH` parameter or `NLI_DATA_PATH` environment variable
   - `./data/`, `./contradictory-my-dear-watson.zip`, `../data/`, `../contradictory-my-dear-watson.zip`
   - `/kaggle/input/contradictory-my-dear-watson`
2. **Dependencies:** Python 3.10+, `torch`, `pandas`, `numpy`, `scikit-learn`, `regex`, `matplotlib`, `seaborn`.
3. **Run in Jupyter / VS Code / Colab:** Open `Member_1_Data_Preprocessing.ipynb` from `Member_1_Data_Preprocessing/` and run all cells sequentially. Runs cleanly on CPU or GPU.

---

## Integration Guide for Member 2 & Member 3

Member 2 (Simple RNN & LSTM) and Member 3 (Transformer & Kaggle Submission) can initialize the exact shared data pipeline in two lines:

```python
import sys
sys.path.insert(0, "Member_1_Data_Preprocessing")
from preprocessing_utils import prepare_nli_pipeline, PAD_IDX, UNK_IDX, LABEL_TO_NAME

pipeline = prepare_nli_pipeline(
    data_path=None,        # Or path to contradictory-my-dear-watson.zip / folder
    batch_size=64,
    max_seq_len=96,
    target_vocab_size=16000,
    seed=42,
)

train_loader = pipeline["train_loader"]
val_loader   = pipeline["val_loader"]
test_loader  = pipeline["test_loader"]
vocab_size   = pipeline["vocab_size"]  # 16000
```

### Batch Dictionary Structure

Every batch yielded by `train_loader` and `val_loader` is a dictionary:

| Key | Type / Shape | Notes |
| :--- | :--- | :--- |
| `premise_ids` | `torch.LongTensor`, `(B, L_p)` | Dynamically padded (`L_p <= 96`), `PAD_IDX = 0` |
| `hypothesis_ids` | `torch.LongTensor`, `(B, L_h)` | Dynamically padded (`L_h <= 96`), `PAD_IDX = 0` |
| `premise_lengths` | `torch.LongTensor`, `(B,)` | True unpadded token lengths (for `pack_padded_sequence`) |
| `hypothesis_lengths` | `torch.LongTensor`, `(B,)` | True unpadded token lengths |
| `premise_mask` | `torch.BoolTensor`, `(B, L_p)` | `True` = valid token, `False` = `<PAD>` (use `~premise_mask` for PyTorch `src_key_padding_mask`) |
| `hypothesis_mask` | `torch.BoolTensor`, `(B, L_h)` | `True` = valid token, `False` = `<PAD>` |
| `labels` | `torch.LongTensor`, `(B,)` | `0`, `1`, or `2` (**omitted** in `test_loader`) |
| `ids` | `List[str]`, length `B` | Sample IDs (preserves exact `test.csv` order for Kaggle `submission.csv`) |
| `lang_abv` | `List[str]`, length `B` | Language codes for per-language error analysis |
