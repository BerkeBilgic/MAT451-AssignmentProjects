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


# Q5: token and positional embeddings
def embed(X, W_E, W_P):
    """X: (B, T) indices -> H0: (B, T, d). Row lookup W_E[X] is the same as O_b @ W_E."""
    return W_E[X] + W_P[:X.shape[1]]  # (B, T, d) + (T, d) broadcasts over B


def embed_onehot(X, W_E, W_P):
    """Same as embed, written as the explicit one-hot product O_b W_E from the spec."""
    O = torch.nn.functional.one_hot(X, W_E.shape[0]).to(W_E.dtype)  # (B, T, V)
    return O @ W_E + W_P[:X.shape[1]]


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

    # Q5 exercise: V=4, T=3, d=2, tokens (2,1,4) 1-based = [1,0,3] 0-based
    f64 = torch.float64
    W_E = torch.tensor([[1, 0], [0, 2], [-1, 1], [2, -1]], dtype=f64)
    W_P = torch.tensor([[0, 0], [1, 1], [-1, 1]], dtype=f64)
    H = embed(torch.tensor([[1, 0, 3]]), W_E, W_P)
    print("Q5 exercise H0 =", H[0].tolist())
    assert torch.equal(H[0], torch.tensor([[0, 2], [2, 1], [1, 0]], dtype=f64))

    # Case A1: O selects rows 1,3,2 (1-based) = [0,2,1]; gradient of sum(H) into W_E, W_P
    W_E = torch.tensor([[0.12, -0.07], [-0.03, 0.11], [0.08, 0.04], [-0.09, 0.02]], dtype=f64, requires_grad=True)
    W_P = torch.tensor([[0.01, 0.02], [-0.02, 0.03], [0.04, -0.01]], dtype=f64, requires_grad=True)
    H_ref = torch.tensor([[0.13, -0.05], [0.06, 0.07], [0.01, 0.10]], dtype=f64)
    H = embed_onehot(torch.tensor([[0, 2, 1]]), W_E, W_P)
    err = (H[0] - H_ref).abs().max().item()
    print(f"Case A1: max |H - H_ref| = {err:.2e}")
    assert err < 1e-12
    H.sum().backward()
    print("  dJ/dW_E =", W_E.grad.tolist(), " (row 4 unused -> 0)")
    print("  dJ/dW_P =", W_P.grad.tolist())
    assert torch.equal(W_E.grad, torch.tensor([[1, 1], [1, 1], [1, 1], [0, 0]], dtype=f64))
    assert torch.equal(W_P.grad, torch.ones(3, 2, dtype=f64))

    # Q5 on a real batch: lookup vs one-hot, shape, gradients
    X, _, _ = get_batch(train, B, T)
    H = embed(X, params["W_E"], params["W_P"])
    diff = (H - embed_onehot(X, params["W_E"], params["W_P"])).abs().max().item()
    print(f"real batch: H0 shape {tuple(H.shape)}, max |lookup - one-hot| = {diff:.2e}")
    assert H.shape == (B, T, 64) and diff == 0
    H.sum().backward()  # J = sum(H): dJ/dW_E[v] = (count of v in X) * 1, dJ/dW_P[t] = B * 1
    g_E, g_P = params["W_E"].grad, params["W_P"].grad
    counts = torch.bincount(X.flatten(), minlength=V).to(f64)
    assert torch.equal(g_E, counts[:, None].expand(V, 64))
    assert torch.equal(g_P, torch.full((T, 64), float(B), dtype=f64))
    print(f"  grads finite: {bool(g_E.isfinite().all() and g_P.isfinite().all())}, "
          f"nonzero W_E rows: {int((g_E != 0).any(1).sum())}/{V}, W_P grad = B = {B} everywhere")
