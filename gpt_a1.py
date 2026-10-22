"""MAT 451E Assignment 1: character-level GPT foundations."""
import hashlib
import sys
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


def leak_fraction(tr_starts, va_starts, N, T):
    """Share of validation window characters (T inputs + 1 target) that also sit in some training window,
    and share of validation windows that are covered completely. Starts are global corpus positions."""
    seen = torch.zeros(N, dtype=torch.bool)
    seen[(tr_starts[:, None] + torch.arange(T + 1)).flatten()] = True
    hit = seen[va_starts[:, None] + torch.arange(T + 1)]  # (n_val, T + 1)
    return hit.float().mean().item(), hit.all(1).float().mean().item()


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


# Q6: layer normalization
def layer_norm(H, gamma, beta, eps=1e-5):
    """Normalize every token row over the feature axis (last dim), then scale by gamma, shift by beta."""
    mu = H.mean(-1, keepdim=True)  # (..., T, 1): one mean per token
    C = H - mu
    v = (C * C).mean(-1, keepdim=True)  # population variance (divide by d)
    return C / torch.sqrt(v + eps) * gamma + beta


def layer_norm_backward(x, gamma, g, eps=1e-5):
    """Hand-derived dL/dx from the spec, given upstream g = dL/dy; used to check autograd."""
    c = x - x.mean(-1, keepdim=True)
    s = torch.sqrt((c * c).mean(-1, keepdim=True) + eps)
    xh = c / s
    q = g * gamma
    return (q - q.mean(-1, keepdim=True) - xh * (q * xh).mean(-1, keepdim=True)) / s


def fd_check(J, p, h):
    """Relative error between autograd <grad J, E> and centered difference (J(p+hE) - J(p-hE)) / 2h."""
    E = torch.randn_like(p)
    p.grad = None
    J().backward()
    a = (p.grad * E).sum().item()
    with torch.no_grad():
        p += h * E
        J_plus = J().item()
        p -= 2 * h * E
        J_minus = J().item()
        p += h * E  # restore p
    b = (J_plus - J_minus) / (2 * h)
    return abs(a - b) / max(1, abs(a), abs(b))


# Q7: single-head causal self-attention
def causal_mask(T, dtype=torch.float64):
    """M[i, j] = 0 for j <= i, -1e9 for future keys j > i."""
    return torch.triu(torch.full((T, T), -1e9, dtype=dtype), diagonal=1)


def attention_from_qkv(Q, K, Vm):
    """(..., T, d) inputs -> Z = A Vm and A; softmax over keys (last axis), row max subtracted."""
    T, d = Q.shape[-2:]
    S = Q @ K.transpose(-2, -1) / d ** 0.5 + causal_mask(T, Q.dtype)  # (..., T, T)
    E = torch.exp(S - S.max(-1, keepdim=True).values)
    A = E / E.sum(-1, keepdim=True)
    return A @ Vm, A


def causal_attention(U, W_QKV, W_O):
    """U: (B, T, d) normalized input -> F: (B, T, d) and attention weights A: (B, T, T)."""
    B, T, d = U.shape
    QKV = (U.reshape(B * T, d) @ W_QKV).reshape(B, T, 3 * d)  # one projection for all tokens
    Q, K, Vm = QKV.split(d, dim=-1)  # each (B, T, d); matmul batches over B, never mixes pages
    Z, A = attention_from_qkv(Q, K, Vm)
    return Z @ W_O, A


def attention_backward(U, W_QKV, W_O, G_F):
    """Hand-derived gradients for one example U: (T, d), given G_F = dL/dF; used to check autograd."""
    d = U.shape[1]
    Q, K, Vm = (U @ W_QKV).split(d, dim=-1)
    Z, A = attention_from_qkv(Q, K, Vm)
    G_Z = G_F @ W_O.T
    G_A = G_Z @ Vm.T
    G_S = A * (G_A - (A * G_A).sum(-1, keepdim=True))  # row-wise softmax Jacobian
    G_Q, G_K, G_V = G_S @ K / d ** 0.5, G_S.T @ Q / d ** 0.5, A.T @ G_Z
    W_Q, W_K, W_V = W_QKV.split(d, dim=1)
    return {"W_QKV": U.T @ torch.cat([G_Q, G_K, G_V], 1),  # same Q|K|V order as the forward
            "W_O": Z.T @ G_F,
            "U": G_Q @ W_Q.T + G_K @ W_K.T + G_V @ W_V.T}


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}, seed 451, float64")
    text = load_corpus()
    idx_to_char, char_to_idx = build_vocab(text)
    ids = encode(text, char_to_idx)
    N, V = len(text), len(idx_to_char)
    print(f"N = {N}, V = {V}")
    print("vocabulary:", repr("".join(idx_to_char)))
    assert decode(ids, idx_to_char) == text, "decode(encode(s)) must return s exactly"
    print("round-trip decode(encode(text)) == text: OK")

    # Q3 exercise: "ABACA" with alphabet (A, B, C), window length 3; 1-based code = 0-based code + 1
    x = torch.tensor(encode("ABACA", build_vocab("ABACA")[1])) + 1
    n, T_ex = len(x), 3
    X_ex = torch.stack([x[r:r + T_ex] for r in range(n - T_ex)])  # all n - T = 2 legal starts
    Y_ex = torch.stack([x[r + 1:r + T_ex + 1] for r in range(n - T_ex)])
    print(f"Q3 ABACA: codes {x.tolist()}, X = {X_ex.tolist()}, Y = {Y_ex.tolist()}, shape {tuple(X_ex.shape)}")
    assert x.tolist() == [1, 2, 1, 3, 1]
    assert X_ex.tolist() == [[1, 2, 1], [2, 1, 3]] and Y_ex.tolist() == [[2, 1, 3], [1, 3, 1]]

    torch.manual_seed(451)
    B, T = 32, 64
    train, val = split_data(ids)
    N_tr, N_va = len(train), len(val)
    print(f"N_tr = {N_tr}, N_va = {N_va}")
    assert N_tr + N_va == N
    print(f"legal starts: train {N_tr - T}, val {N_va - T} (both > 0, so each split is long enough for T = {T})")

    # Q1/Q2 leakage experiment: windows for 5000 steps of B = 32, split (a) after vs (b) before sampling
    gen = torch.Generator().manual_seed(451)  # own generator, so the global random stream is unchanged
    n_win = 5000 * B
    starts = torch.randint(0, N - T, (n_win,), generator=gen)
    is_val = torch.rand(n_win, generator=gen) < 0.1  # (a) sample from the whole corpus, then assign 10% to val
    leak_a = leak_fraction(starts[~is_val], starts[is_val], N, T)
    tr_b = torch.randint(0, N_tr - T, (n_win * 9 // 10,), generator=gen)  # (b) split first, sample inside
    va_b = N_tr + torch.randint(0, N_va - T, (n_win // 10,), generator=gen)
    leak_b = leak_fraction(tr_b, va_b, N, T)
    print(f"leakage, split after sampling: {leak_a[0]:.2%} of val characters also in train windows, "
          f"{leak_a[1]:.2%} of val windows fully seen in training")
    print(f"leakage, contiguous split first: {leak_b[0]:.2%} and {leak_b[1]:.2%}")
    assert leak_b == (0.0, 0.0)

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
    x_in = torch.randn(64, dtype=torch.float64)  # fixed input; z = sum_i x_i W_i over 100000 fresh draws of W
    z = x_in @ (torch.randn(64, 100000, dtype=torch.float64) * 0.02)
    print(f"z = x W: mean {z.mean():.2e}, var {z.var():.6f}, sigma^2 ||x||^2 = {0.0004 * (x_in ** 2).sum():.6f}")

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

    # Q6 worked example: h = (1, 3), mean 2, variance 1
    h = torch.tensor([[1.0, 3.0]], dtype=f64)
    ones, zeros = torch.ones(2, dtype=f64), torch.zeros(2, dtype=f64)
    gam, bet = torch.tensor([2.0, 0.5], dtype=f64), torch.tensor([1.0, -1.0], dtype=f64)
    y_plain = layer_norm(h, ones, zeros, eps=0)
    y_affine = layer_norm(h, gam, bet, eps=0)
    y_eps = layer_norm(h, gam, bet)
    print(f"Q6 h=(1,3): mean {h.mean():.0f}, var {h.var(unbiased=False):.0f}, "
          f"LN = {y_plain[0].tolist()}, with gamma/beta = {y_affine[0].tolist()}")
    print(f"  eps=1e-5: {y_eps[0].tolist()}, difference {(y_eps - y_affine)[0].tolist()}")
    assert torch.equal(y_plain, torch.tensor([[-1.0, 1.0]], dtype=f64))
    assert torch.equal(y_affine, torch.tensor([[-1.0, -0.5]], dtype=f64))

    # Q6 numerical tests: nonconstant rows -> mean 0, var 1; constant row -> beta (eps avoids 0/0)
    U = layer_norm(torch.randn(B, T, 64, dtype=f64), torch.ones(64, dtype=f64), torch.zeros(64, dtype=f64))
    mean_err, var_err = U.mean(-1).abs().max().item(), (U.var(-1, unbiased=False) - 1).abs().max().item()
    print(f"  random (B,T,d) rows: max |mean| = {mean_err:.1e}, max |var - 1| = {var_err:.1e}")
    assert mean_err < 1e-12 and var_err < 1e-4
    const = torch.full((1, 4), 5.0, dtype=f64)
    print(f"  constant row: eps=1e-5 -> {layer_norm(const, 1, 0)[0].tolist()}, "
          f"eps=0 -> {layer_norm(const, 1, 0, eps=0)[0].tolist()}")
    U0 = layer_norm(H, params["0.ln1_gamma"], params["0.ln1_beta"])
    print(f"  real H0 rows: mean var before LN {H.var(-1, unbiased=False).mean():.1e}, after LN "
          f"{U0.var(-1, unbiased=False).mean():.4f} (v / (v + eps) < 1 since v is small at init)")

    # Q6 derivatives: hand formula vs autograd, then finite differences
    x = torch.randn(5, 8, dtype=f64, requires_grad=True)
    gam = torch.randn(1, 8, dtype=f64, requires_grad=True)
    bet = torch.randn(1, 8, dtype=f64, requires_grad=True)
    g = torch.randn(5, 8, dtype=f64)  # upstream dL/dy, so L = sum(g * y)
    (g * layer_norm(x, gam, bet)).sum().backward()
    x_hat = layer_norm(x, 1, 0).detach()
    errs = [(x.grad - layer_norm_backward(x, gam, g)).abs().max().item(),
            (gam.grad - (g * x_hat).sum(0)).abs().max().item(),
            (bet.grad - g.sum(0)).abs().max().item()]
    print(f"  backward formula vs autograd (x, gamma, beta): {[f'{e:.1e}' for e in errs]}")
    assert max(errs) < 1e-12
    for step in [1e-3, 1e-4, 1e-5]:
        rel = [fd_check(lambda: (g * layer_norm(x, gam, bet)).sum(), p, step) for p in (x, gam, bet)]
        print(f"  finite difference h={step:.0e}: relative errors (x, gamma, beta) {[f'{r:.1e}' for r in rel]}")
        assert max(rel) < 1e-4  # truncation error is O(h^2) in x; LN is linear in gamma, beta

    # Q7 explicit example: Q = K = [[0,2],[2,1],[1,0]]
    torch.set_printoptions(precision=4, sci_mode=False)
    Q = torch.tensor([[0, 2], [2, 1], [1, 0]], dtype=f64)
    Vm = torch.tensor([[0, 2], [2, 3], [1, 1]], dtype=f64)
    Z, A = attention_from_qkv(Q, Q, Vm)
    print("Q7 explicit: QK^T =\n", Q @ Q.T, "\n masked S =\n", Q @ Q.T / 2 ** 0.5 + causal_mask(3),
          "\n A =\n", A, "\n A Vm =\n", Z)
    print(f"  row sums {A.sum(-1).tolist()}")
    assert torch.equal(Q @ Q.T, torch.tensor([[4, 2, 0], [2, 5, 2], [0, 2, 1]], dtype=f64))
    assert torch.allclose(Z[0], torch.tensor([0, 2], dtype=f64))

    # Q7 numerical verification: Q = K = [[1,0],[0,1],[1,1]]
    Q = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=f64)
    Vm = torch.tensor([[1, 2], [3, 0], [0, 4]], dtype=f64)
    Z, A = attention_from_qkv(Q, Q, Vm)
    print("Q7 verification: masked S =\n", (Q @ Q.T) / 2 ** 0.5 + causal_mask(3), "\n A =\n", A, "\n A Vm =\n", Z)
    assert A[0, 1] == A[0, 2] == A[1, 2] == 0
    assert torch.allclose(A.sum(-1), torch.ones(3, dtype=f64))

    # Benchmark A: B=1, T=3, d=2, V=3, W_Q = W_K = 0, W_V = W_O = I
    W_E = torch.tensor([[1, -1], [2, 0], [0, 2]], dtype=f64)
    X = torch.tensor([[0, 1, 2]])
    H = embed_onehot(X, W_E, torch.zeros(3, 2, dtype=f64))
    U = layer_norm(H, torch.ones(2, dtype=f64), torch.zeros(2, dtype=f64))
    W_QKV = torch.cat([torch.zeros(2, 4, dtype=f64), torch.eye(2, dtype=f64)], 1)
    F, A = causal_attention(U, W_QKV, torch.eye(2, dtype=f64))
    a = (1 + 1e-5) ** -0.5
    U_ref = torch.tensor([[a, -a], [a, -a], [-a, a]], dtype=f64)
    A_ref = torch.tensor([[1, 0, 0], [1 / 2, 1 / 2, 0], [1 / 3, 1 / 3, 1 / 3]], dtype=f64)
    F_ref = torch.tensor([[a, -a], [a, -a], [a / 3, -a / 3]], dtype=f64)
    print("Benchmark A: H =", H[0].tolist(), "row means", H[0].mean(-1).tolist(),
          "row vars", H[0].var(-1, unbiased=False).tolist())
    print(" U =\n", U[0], "\n masked S =\n", causal_mask(3), "\n A =\n", A[0], "\n F =\n", F[0])
    bench_err = max((M[0] - R).abs().max().item() for M, R in [(H, W_E), (U, U_ref), (A, A_ref), (F, F_ref)])
    row_err = (A.sum(-1) - 1).abs().max().item()
    future = A[0][causal_mask(3) != 0].abs().max().item()
    print(f"  max error {bench_err:.1e}, row-sum error {row_err:.1e}, largest future weight {future:.1e}")
    assert bench_err < 1e-5 and row_err < 1e-12 and future < 1e-7

    # Q7 hand-derived backward vs autograd (one example)
    U = torch.randn(5, 4, dtype=f64, requires_grad=True)
    W_QKV = torch.randn(4, 12, dtype=f64, requires_grad=True)
    W_O = torch.randn(4, 4, dtype=f64, requires_grad=True)
    G_F = torch.randn(5, 4, dtype=f64)
    (G_F * causal_attention(U[None], W_QKV, W_O)[0][0]).sum().backward()
    hand = attention_backward(U.detach(), W_QKV.detach(), W_O.detach(), G_F)
    errs = {k: (hand[k] - t.grad).abs().max().item() for k, t in [("W_QKV", W_QKV), ("W_O", W_O), ("U", U)]}
    print("  backward formulas vs autograd:", {k: f"{e:.1e}" for k, e in errs.items()})
    assert max(errs.values()) < 1e-12

    # Case A2: T=5, d=4, B=2, all Gaussian with std 0.02, seed 451
    torch.manual_seed(451)
    H = torch.randn(2, 5, 4, dtype=f64) * 0.02
    W_QKV, W_O = torch.randn(4, 12, dtype=f64) * 0.02, torch.randn(4, 4, dtype=f64) * 0.02
    ln_g, ln_b = torch.ones(4, dtype=f64), torch.zeros(4, dtype=f64)
    U = layer_norm(H, ln_g, ln_b)
    F, A = causal_attention(U, W_QKV, W_O)
    assert F.shape == (2, 5, 4) and A.shape == (2, 5, 5)
    row_err = (A.sum(-1) - 1).abs().max().item()
    future = A[:, causal_mask(5) != 0].abs().max().item()
    H2 = H.clone()
    H2[:, -1] += torch.randn(2, 4, dtype=f64)  # perturb only the final token
    F2, _ = causal_attention(layer_norm(H2, ln_g, ln_b), W_QKV, W_O)
    early = (F2[:, :4] - F[:, :4]).abs().max().item()
    last = (F2[:, 4] - F[:, 4]).abs().max().item()
    loop_F = torch.stack([attention_from_qkv(*(U[b] @ W_QKV).split(4, dim=-1))[0] @ W_O for b in range(2)])
    vec_err = (loop_F - F).abs().max().item()
    print(f"Case A2: F {tuple(F.shape)}, A {tuple(A.shape)}, row-sum error {row_err:.1e}, "
          f"largest future weight {future:.1e}")
    print(f"  perturb last token: rows 0-3 change {early:.1e}, row 4 changes {last:.1e}; "
          f"vectorized vs per-sample {vec_err:.1e}")
    assert row_err < 1e-5 and future < 1e-7 and early < 1e-5 and last > 0 and vec_err < 1e-12

    # Case A3 + minimum acceptance tests: shapes, finiteness, gradients, finite differences
    torch.manual_seed(451)
    delta = 1e-5
    cases = [(1, 3, 2, 4), (2, 5, 4, 7), (4, 8, 8, 12), (1, 1, 4, 5), (2, 6, 4, 3)]  # T=1; repeated char
    for Bc, Tc, dc, Vc in cases:
        repeated = (Bc, Tc, dc, Vc) == (2, 6, 4, 3)
        Xc = torch.zeros(Bc, Tc, dtype=torch.long) if repeated else torch.randint(0, Vc, (Bc, Tc))
        ps = {"W_E": torch.randn(Vc, dc, dtype=f64), "W_P": torch.randn(Tc, dc, dtype=f64),
              "W_QKV": torch.randn(dc, 3 * dc, dtype=f64), "W_O": torch.randn(dc, dc, dtype=f64)}
        for t in ps.values():
            t.requires_grad_()
        G = torch.randn(Bc, Tc, dc, dtype=f64)  # fixed random upstream, J = sum(G * F)
        g1, b0 = torch.ones(dc, dtype=f64), torch.zeros(dc, dtype=f64)

        def J():
            return (G * causal_attention(layer_norm(embed(Xc, ps["W_E"], ps["W_P"]), g1, b0),
                                         ps["W_QKV"], ps["W_O"])[0]).sum()

        Hc = embed(Xc, ps["W_E"], ps["W_P"])
        Fc, Ac = causal_attention(layer_norm(Hc, g1, b0), ps["W_QKV"], ps["W_O"])
        assert torch.equal(Hc, embed_onehot(Xc, ps["W_E"], ps["W_P"]))
        assert Fc.shape == (Bc, Tc, dc) and Fc.isfinite().all()
        assert (Ac.sum(-1) - 1).abs().max() < 1e-12 and (Tc == 1 or Ac[:, causal_mask(Tc) != 0].max() < 1e-7)
        rel = {k: fd_check(J, p, delta) for k, p in ps.items()}  # also fills p.grad
        assert all(p.grad.isfinite().all() for p in ps.values()) and max(rel.values()) < 1e-6
        tag = " (T=1)" if Tc == 1 else " (repeated char)" if repeated else ""
        print(f"Case A3 (B,T,d,V)=({Bc},{Tc},{dc},{Vc}){tag}: finite OK, FD delta={delta:.0e} rel err "
              + ", ".join(f"{k} {r:.1e}" for k, r in rel.items()))

    # Q8 check 6 on the real batch: attention output of block 0
    B_, T_, d_ = U0.shape
    QKV = U0.reshape(B_ * T_, d_) @ params["0.W_QKV"]
    print(f"real batch trace: (BT,d) {(B_ * T_, d_)} -> (BT,3d) {tuple(QKV.shape)} -> (B,T,3d) "
          f"{tuple(QKV.reshape(B_, T_, 3 * d_).shape)} -> S, A (B,T,T) {(B_, T_, T_)} -> F (B,T,d)")
    F, A = causal_attention(U0, params["0.W_QKV"], params["0.W_O"])
    print(f"  F shape {tuple(F.shape)}, finite {bool(F.isfinite().all())}")
    assert F.shape == (B, T, 64) and F.isfinite().all()

    # Case A4: Tiny Shakespeare integration (file identity, decoded shift, causal invariance on real text)
    sha = hashlib.sha256((HERE / "tiny_shakespeare.txt").read_bytes()).hexdigest()
    print(f"Case A4: tiny_shakespeare.txt, N = {N}, V = {V}, SHA-256 = {sha}")
    X, Y, r = get_batch(train, B, T)
    x_txt, y_txt = decode(X[0].tolist(), idx_to_char), decode(Y[0].tolist(), idx_to_char)
    print(f"  decoded X[0] = {x_txt!r}\n  decoded Y[0] = {y_txt!r}")
    s = int(r[0])
    assert x_txt == text[s:s + T] and y_txt == text[s + 1:s + T + 1] and x_txt[1:] == y_txt[:-1]

    def block0(X):
        U = layer_norm(embed(X, params["W_E"], params["W_P"]), params["0.ln1_gamma"], params["0.ln1_beta"])
        return causal_attention(U, params["0.W_QKV"], params["0.W_O"])[0]

    X2 = X.clone()
    X2[:, -1] = (X2[:, -1] + 1) % V  # change only the last input character of every window
    with torch.no_grad():
        F1, F2 = block0(X), block0(X2)
    early = (F2[:, :-1] - F1[:, :-1]).abs().max().item()
    last = (F2[:, -1] - F1[:, -1]).abs().max().item()
    print(f"  real batch: F {tuple(F1.shape)}; change last char -> positions 0..{T - 2} change {early:.1e}, "
          f"position {T - 1} changes {last:.1e}")
    assert F1.shape == (B, T, 64) and early < 1e-12 and last > 0
