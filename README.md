# MAT 451E Assignment 1: Character-Level GPT (foundations)

Python + PyTorch implementation of the first stage of a character-level GPT:
vocabulary and encoding, contiguous 90/10 split, shifted input-target batches,
parameter initialization, token/positional embeddings, layer normalization and
single-head causal self-attention, with every numerical check from the assignment.

## Files

| File | Content |
|------|---------|
| `gpt_a1.py` | All functions and all checks (runs top to bottom when executed) |
| `tiny_shakespeare.txt` | Corpus (used as-is, no normalization) |
| `output.txt` | Console output of the run used in the report |
| `report.pdf` | Report: derivations, explained code, verification tables |

## Requirements

- Python 3.10+ (tested with 3.14.0)
- PyTorch (tested with 2.14.1, CPU build)

```
pip install torch
```

## Reproduce

Run from the folder that contains `gpt_a1.py` and `tiny_shakespeare.txt`:

```
python gpt_a1.py > output.txt
```

The script finishes in a few seconds on a CPU. Each check is an `assert`, so a
clean exit (code 0) means every test passed. Paths are relative to the script,
so the folder can be moved anywhere.

## Configuration

| Setting | Value |
|---------|-------|
| Batch size B | 32 |
| Context length T | 64 |
| Width d | 64 |
| Blocks L | 2 (parameters only; Assignment 1 runs block 0 attention) |
| Init std sigma | 0.02 |
| LayerNorm eps | 1e-5 |
| Causal mask value | -1e9 |
| Precision | float64 everywhere |
| Random seed | 451 (`torch.manual_seed`) |

Corpus: N = 1,115,394 characters, V = 65, N_tr = 1,003,854, N_va = 111,540,
SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.

## Conventions (for reuse in Assignment 2)

- Token indices are 0-based: `idx_to_char` is the sorted character list, `char_to_idx` its inverse.
- Weights multiply from the right (`Y = X W`), so `W_QKV` is `d x 3d` with columns ordered Q | K | V.
- Tensors are `(B, T, d)`; attention matrices are `(B, T, T)` with softmax over the last (key) axis.
- Parameter names: `W_E`, `W_P`, `{l}.W_QKV`, `{l}.W_O`, `{l}.W_1`, `{l}.b_1`, `{l}.W_2`, `{l}.b_2`,
  `{l}.ln1_gamma/beta`, `{l}.ln2_gamma/beta`, `lnf_gamma/beta`, `W_voc`.
