"""MAT 451E Assignment 1: character-level GPT foundations."""
from pathlib import Path

import torch

HERE = Path(__file__).parent


# Q1/Q3: corpus, vocabulary, encoding

def load_corpus(path=HERE / "tiny_shakespeare.txt"):
    return Path(path).read_text(encoding="utf-8", newline="")


def build_vocab(text):
    idx_to_char = sorted(set(text))
    char_to_idx = {c: i for i, c in enumerate(idx_to_char)}
    return idx_to_char, char_to_idx


# metni sayılara çevirir.
def encode(text, char_to_idx):
    return [char_to_idx[c] for c in text]

#encoded edilmiş metni decode eder
def decode(ids, idx_to_char):
    return "".join(idx_to_char[i] for i in ids)

# Q2: train/val split, random windows
def split_data(ids):
    data = torch.tensor(ids, dtype=torch.long)
    n_tr = len(data) * 9 // 10  # floor(0.9 N) de olur
    return data[:n_tr], data[n_tr:]


def get_batch(data, B, T):
    """B random windows from ONE split: X = data[r:r+T], Y = data[r+1:r+T+1]."""
    M = len(data)
    assert M > T, f"split length {M} too short for T = {T}"
    r = torch.randint(0, M - T, (B,))  # legal starts 0..M-T-1, i.e. M-T choices
    X = torch.stack([data[i:i + T] for i in r])
    Y = torch.stack([data[i + 1:i + T + 1] for i in r])
    return X, Y, r


# Q4: trainable parameters and initialization
def init_params(V, T=64, d=64, L=2, sigma=0.02, dtype=torch.float64):
    """All trainable tensors: weights ~ N(0, sigma^2), biases = 0, LN gains = 1, no QKV/W_O biases."""
    def weight(*shape):
        return torch.randn(*shape, dtype=dtype) * sigma

    def zeros(n):
        return torch.zeros(1, n, dtype=dtype)

    def ones(n):
        return torch.ones(1, n, dtype=dtype)

    p = {"W_E": weight(V, d), "W_P": weight(T, d)}
    for l in range(L):
        p[f"{l}.W_QKV"] = weight(d, 3 * d)
        p[f"{l}.W_O"] = weight(d, d)
        p[f"{l}.W_1"], p[f"{l}.b_1"] = weight(d, 4 * d), zeros(4 * d)
        p[f"{l}.W_2"], p[f"{l}.b_2"] = weight(4 * d, d), zeros(d)
        p[f"{l}.ln1_gamma"], p[f"{l}.ln1_beta"] = ones(d), zeros(d)
        p[f"{l}.ln2_gamma"], p[f"{l}.ln2_beta"] = ones(d), zeros(d)
    p["lnf_gamma"], p["lnf_beta"] = ones(d), zeros(d)
    p["W_voc"] = weight(d, V)
    for t in p.values():
        t.requires_grad_()  # leaf tensors: autograd will fill t.grad
    return p


if __name__ == "__main__":
    text = load_corpus()
    idx_to_char, char_to_idx = build_vocab(text)
    ids = encode(text, char_to_idx)
    N, V = len(text), len(idx_to_char)
    print(f"N = {N}, V = {V}")
    print("vocabulary:", repr("".join(idx_to_char)))
    assert decode(ids, idx_to_char) == text, "decode(encode(s)) must return s exactly"
    print("round-trip decode(encode(text)) == text: OK")

    torch.manual_seed(451)
    B, T = 32, 64
    train, val = split_data(ids)
    N_tr, N_va = len(train), len(val)
    print(f"N_tr = {N_tr}, N_va = {N_va}")
    assert N_tr + N_va == N

    for name, part in [("train", train), ("val", val)]:
        X, Y, r = get_batch(part, B, T)
        assert X.shape == Y.shape == (B, T)
        assert (r + T <= len(part) - 1).all(), "last target must stay inside the split"
        for b in range(B):  # Y[b, t] is the source character right after X[b, t]
            assert torch.equal(X[b], part[r[b]:r[b] + T])
            assert torch.equal(Y[b], part[r[b] + 1:r[b] + T + 1])
        print(f"{name}: X, Y shape {tuple(X.shape)}, starts in [{r.min()}, {r.max()}], shift check OK")

    params = init_params(V)
    for name, t in params.items():
        print(f"  {name:12s} {tuple(t.shape)}")
    P = sum(t.numel() for t in params.values())
    print(f"P = {P}, formula 128V + 103680 = {128 * V + 103680}")
    assert P == 128 * V + 103680
    assert all(torch.isfinite(t).all() for t in params.values()), "missing/nonfinite entries"
    w = torch.cat([t.detach().flatten() for name, t in params.items() if "W_" in name])
    print(f"all weights pooled: n = {w.numel()}, mean = {w.mean():.2e}, var = {w.var():.6f} (expected 0, 0.0004)")
