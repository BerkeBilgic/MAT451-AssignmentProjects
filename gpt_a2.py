"""MAT 451E Assignment 2: character-level GPT (blocks, loss, training, generation)."""
import hashlib
import math
import sys
import time

import matplotlib
import torch

from gpt_a1 import (HERE, build_vocab, causal_attention, decode, embed, encode, get_batch, init_params,
                    layer_norm, load_corpus, split_data)

matplotlib.use("Agg")  # write the plot to a file, no window
import matplotlib.pyplot as plt  # noqa: E402

f64 = torch.float64
A_GELU = math.sqrt(2 / math.pi)
C_GELU = 0.044715


def load_data():
    """Same vocabulary and contiguous 90/10 split as Assignment 1."""
    text = load_corpus()
    idx_to_char, char_to_idx = build_vocab(text)
    train, val = split_data(encode(text, char_to_idx))
    return train, val, idx_to_char, char_to_idx


# Q1: GELU, feed-forward network, residual block
def gelu(z):
    """Elementwise tanh approximation of GELU."""
    return 0.5 * z * (1 + torch.tanh(A_GELU * (z + C_GELU * z ** 3)))


def gelu_prime(z):
    """Hand-derived g'(z); product rule plus chain rule through tanh."""
    t = torch.tanh(A_GELU * (z + C_GELU * z ** 3))
    return 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * A_GELU * (1 + 3 * C_GELU * z * z)


def feed_forward(D, W_1, b_1, W_2, b_2):
    """(..., T, d) -> (..., T, 4d) -> (..., T, d). Each token row is processed on its own."""
    return gelu(D @ W_1 + b_1) @ W_2 + b_2


def feed_forward_backward(D, W_1, b_1, W_2, G_G):
    """Hand-derived gradients for one example D: (T, d), given G_G = dL/dG; used to check autograd."""
    J = D @ W_1 + b_1
    R = gelu(J)
    G_R = G_G @ W_2.T
    G_J = G_R * gelu_prime(J)
    return {"W_2": R.T @ G_G, "b_2": G_G.sum(0, keepdim=True),
            "W_1": D.T @ G_J, "b_1": G_J.sum(0, keepdim=True),
            "D": G_J @ W_1.T}


def block(H, p, l, trace=None):
    """One pre-norm Transformer block: attention + residual, then feed-forward + residual.
    If a list is passed as trace, the intermediate matrices of this block are appended to it (for checks)."""
    U = layer_norm(H, p[f"{l}.ln1_gamma"], p[f"{l}.ln1_beta"])
    F, A = causal_attention(U, p[f"{l}.W_QKV"], p[f"{l}.W_O"])
    R = H + F
    D = layer_norm(R, p[f"{l}.ln2_gamma"], p[f"{l}.ln2_beta"])
    out = R + feed_forward(D, p[f"{l}.W_1"], p[f"{l}.b_1"], p[f"{l}.W_2"], p[f"{l}.b_2"])
    if trace is not None:
        trace.append({"H": H, "U": U, "A": A, "F": F, "R": R, "D": D, "out": out})
    return out


def q1():
    print("=== Q1: residual connections and feed-forward network ===")

    # GELU: tanh approximation vs exact z * Phi(z)
    z = torch.tensor([-1.0, 0.0, 1.0], dtype=f64)
    approx = gelu(z)
    exact = z * 0.5 * (1 + torch.erf(z / 2 ** 0.5))
    print(f"z = {z.tolist()}\n  tanh approx {approx.tolist()}\n  exact zPhi  {exact.tolist()}\n"
          f"  |difference| {(approx - exact).abs().tolist()}")
    assert (approx - exact).abs().max() < 1e-3 and approx[1] == 0

    # g'(z): hand formula vs autograd
    z = torch.linspace(-4, 4, 81, dtype=f64, requires_grad=True)
    gelu(z).sum().backward()
    err = (z.grad - gelu_prime(z.detach())).abs().max().item()
    print(f"g'(z) formula vs autograd on [-4, 4]: max error {err:.1e}")
    assert err < 1e-12

    # Small case d = 2 (4d = 8): J = (1,-1,0,1,1,0,0,0), so only g(1), g(-1), g(0) = 0 appear
    D = torch.tensor([[1.0, -1.0]], dtype=f64)
    W_1 = torch.tensor([[1, 0, 1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0]], dtype=f64)
    b_1 = torch.tensor([[0, 0, 0, 0, 1, 0, 0, 0]], dtype=f64)
    W_2 = torch.tensor([[1, 0], [0, 1], [0, 0], [1, 1], [0, -1], [0, 0], [0, 0], [0, 0]], dtype=f64)
    b_2 = torch.tensor([[0.5, -0.5]], dtype=f64)
    J = D @ W_1 + b_1
    G = feed_forward(D, W_1, b_1, W_2, b_2)
    g1, gm1 = gelu(torch.tensor(1.0, dtype=f64)), gelu(torch.tensor(-1.0, dtype=f64))
    G_ref = torch.stack([2 * g1 + 0.5, gm1 - 0.5])[None]
    print(f"d = 2 example: W_1 {tuple(W_1.shape)}, b_1 {tuple(b_1.shape)}, W_2 {tuple(W_2.shape)}, "
          f"b_2 {tuple(b_2.shape)}\n  J = {J[0].tolist()}\n  G = {G[0].tolist()} (hand: {G_ref[0].tolist()})")
    assert J[0].tolist() == [1, -1, 0, 1, 1, 0, 0, 0] and (G - G_ref).abs().max() < 1e-14

    # Hand-derived feed-forward gradients vs autograd
    torch.manual_seed(451)
    D = torch.randn(5, 4, dtype=f64, requires_grad=True)
    W_1, b_1 = torch.randn(4, 16, dtype=f64, requires_grad=True), torch.randn(1, 16, dtype=f64, requires_grad=True)
    W_2, b_2 = torch.randn(16, 4, dtype=f64, requires_grad=True), torch.randn(1, 4, dtype=f64, requires_grad=True)
    G_G = torch.randn(5, 4, dtype=f64)  # fixed upstream, L = sum(G_G * G)
    (G_G * feed_forward(D, W_1, b_1, W_2, b_2)).sum().backward()
    hand = feed_forward_backward(D.detach(), W_1.detach(), b_1.detach(), W_2.detach(), G_G)
    errs = {k: (hand[k] - t.grad).abs().max().item()
            for k, t in [("W_1", W_1), ("b_1", b_1), ("W_2", W_2), ("b_2", b_2), ("D", D)]}
    print("backward formulas vs autograd:", {k: f"{e:.1e}" for k, e in errs.items()})
    assert max(errs.values()) < 1e-12

    # Residual: dL/dH = G_R + (dF/dH)^T G_R, the first term is the identity path
    H = torch.randn(5, 4, dtype=f64, requires_grad=True)
    W_QKV, W_O = torch.randn(4, 12, dtype=f64), torch.randn(4, 4, dtype=f64)
    g1_, b0 = torch.ones(4, dtype=f64), torch.zeros(4, dtype=f64)
    G_R = torch.randn(5, 4, dtype=f64)

    def F_of(H, W_O):
        return causal_attention(layer_norm(H[None], g1_, b0), W_QKV, W_O)[0][0]

    (G_R * (H + F_of(H, W_O))).sum().backward()
    full = H.grad.clone()
    H.grad = None
    (G_R * F_of(H, W_O)).sum().backward()
    attn_term = H.grad.clone()
    H.grad = None
    err = (full - (G_R + attn_term)).abs().max().item()
    print(f"residual gradient: ||G_R|| = {G_R.norm():.4f}, ||(dF/dH)^T G_R|| = {attn_term.norm():.4f}, "
          f"|full - sum| = {err:.1e}")
    assert err < 1e-12
    (G_R * (H + F_of(H, torch.zeros(4, 4, dtype=f64)))).sum().backward()  # F = 0: only the identity path is left
    err = (H.grad - G_R).abs().max().item()
    print(f"  W_O = 0, so F = 0: dL/dH equals G_R exactly, max error {err:.1e}")
    assert err == 0

    # Feature mixing vs token mixing: perturb only token row 0
    U = torch.randn(1, 5, 4, dtype=f64)
    U2 = U.clone()
    U2[0, 0] += 1
    W_1, b_1 = W_1.detach(), b_1.detach()
    W_2, b_2 = W_2.detach(), b_2.detach()
    ff_change = (feed_forward(U2, W_1, b_1, W_2, b_2) - feed_forward(U, W_1, b_1, W_2, b_2)).abs().amax((0, 2))
    at_change = (causal_attention(U2, W_QKV, W_O)[0] - causal_attention(U, W_QKV, W_O)[0]).abs().amax((0, 2))
    print(f"perturb token 0, change per output row:\n  feed-forward {[f'{c:.1e}' for c in ff_change]}\n"
          f"  attention    {[f'{c:.1e}' for c in at_change]}")
    assert ff_change[0] > 0 and (ff_change[1:] == 0).all() and (at_change > 0).all()

    # Batched vs flattened batch-time feed-forward
    D_b = torch.randn(3, 5, 4, dtype=f64)
    flat = feed_forward(D_b.reshape(15, 4), W_1, b_1, W_2, b_2).reshape(3, 5, 4)
    err = (flat - feed_forward(D_b, W_1, b_1, W_2, b_2)).abs().max().item()
    print(f"feed-forward batched vs flattened: max difference {err:.1e}")
    assert err == 0

    # Benchmark B, residual part: H = I, F = 0, W_1 = W_2 = 0, b_1 = b_2 = 0
    H = torch.eye(2, dtype=f64)
    F = torch.zeros(2, 2, dtype=f64)
    R = H + F
    z8, z2 = torch.zeros(1, 8, dtype=f64), torch.zeros(1, 2, dtype=f64)
    G = feed_forward(layer_norm(R, torch.ones(2, dtype=f64), torch.zeros(2, dtype=f64)),
                     torch.zeros(2, 8, dtype=f64), z8, torch.zeros(8, 2, dtype=f64), z2)
    print(f"Benchmark B (residual): R = {R.tolist()}, FFN = {G.tolist()}, H_next = {(R + G).tolist()}")
    assert torch.equal(R, H) and torch.equal(G, F) and torch.equal(R + G, H)

    # Case B2: seed 451, B=2, T=5, d=4, d_ff=16, all weights std 0.02, biases 0, gains 1
    torch.manual_seed(451)
    H = torch.randn(2, 5, 4, dtype=f64) * 0.02
    W_1 = (torch.randn(4, 16, dtype=f64) * 0.02).requires_grad_()
    W_2 = (torch.randn(16, 4, dtype=f64) * 0.02).requires_grad_()
    b_1, b_2 = torch.zeros(1, 16, dtype=f64), torch.zeros(1, 4, dtype=f64)
    U = layer_norm(H, torch.ones(4, dtype=f64), torch.zeros(4, dtype=f64))

    def J_obj():
        return ((H + feed_forward(U, W_1, b_1, W_2, b_2)) ** 2).sum()

    J = U @ W_1 + b_1
    G = gelu(J) @ W_2 + b_2
    assert J.shape == (2, 5, 16) and G.shape == (2, 5, 4) and (H + G).shape == (2, 5, 4)
    print(f"Case B2: J {tuple(J.shape)}, G {tuple(G.shape)}, H_next {tuple((H + G).shape)}, objective {J_obj():.6e}")
    J_obj().backward()
    picks = {"W_1": (W_1, torch.randint(0, 4, (5,)), torch.randint(0, 16, (5,))),
             "W_2": (W_2, torch.randint(0, 16, (5,)), torch.randint(0, 4, (5,)))}
    for h in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
        worst_rho, worst_rel = {}, {}
        for name, (p, rows, cols) in picks.items():
            rhos, rels = [], []
            for i, j in zip(rows.tolist(), cols.tolist()):
                with torch.no_grad():
                    p[i, j] += h
                    plus = J_obj().item()
                    p[i, j] -= 2 * h
                    minus = J_obj().item()
                    p[i, j] += h
                a, b = p.grad[i, j].item(), (plus - minus) / (2 * h)
                rhos.append(abs(a - b) / max(1, abs(a), abs(b)))
                rels.append(abs(a - b) / max(abs(a), abs(b)))
            worst_rho[name], worst_rel[name] = max(rhos), max(rels)
        print(f"  h = {h:.0e}: rho (spec) W_1 {worst_rho['W_1']:.1e}, W_2 {worst_rho['W_2']:.1e}; "
              f"|a-b|/max(|a|,|b|) W_1 {worst_rel['W_1']:.1e}, W_2 {worst_rel['W_2']:.1e}")
        if h == 1e-5:
            assert max(worst_rho.values()) < 1e-8 and max(worst_rel.values()) < 1e-5


# Q2: vocabulary projection and cross-entropy
def forward(X, p, L=2, trace=None):
    """X: (B, T) indices -> logits Z: (BT, V). Row r = b * T + t, the same order as Y.reshape(-1)."""
    H = embed(X, p["W_E"], p["W_P"])
    for l in range(L):
        H = block(H, p, l, trace)
    H_bar = layer_norm(H, p["lnf_gamma"], p["lnf_beta"]).reshape(-1, H.shape[-1])  # (BT, d)
    return H_bar @ p["W_voc"]


def log_sum_exp(Z):
    """LSE_r = a_r + log sum_j exp(Z_rj - a_r), a_r = max_j Z_rj. The largest exponent is 0, so no overflow."""
    a = Z.max(1, keepdim=True).values
    return a[:, 0] + torch.log(torch.exp(Z - a).sum(1))


def softmax_rows(Z):
    """P_rj = exp(Z_rj - LSE_r); each row sums to one."""
    return torch.exp(Z - log_sum_exp(Z)[:, None])


def cross_entropy(Z, y):
    """Mean negative log-likelihood: Z: (BT, V), y: (BT,) 0-based targets."""
    return -(Z[torch.arange(len(y)), y] - log_sum_exp(Z)).mean()


def one_hot_rows(y, V):
    return torch.nn.functional.one_hot(y, V).to(f64)


def q2():
    print("=== Q2: vocabulary projection and cross-entropy ===")

    # Numerical example: y = (1, 2) 1-based = [0, 1] 0-based
    Z = torch.tensor([[2, 0, -1], [0, 1, 0]], dtype=f64, requires_grad=True)
    y = torch.tensor([0, 1])
    lse = log_sum_exp(Z)
    nll = lse - Z[torch.arange(2), y]
    L = cross_entropy(Z, y)
    L_ref = 0.5 * (math.log(math.e ** 2 + 1 + math.exp(-1)) - 2 + math.log(2 + math.e) - 1)
    print(f"example: LSE = {lse.tolist()}, NLL = {nll.tolist()}\n  L = {L.item():.12f}, formula {L_ref:.12f}")
    assert abs(L.item() - L_ref) < 1e-14
    L.backward()
    P, E = softmax_rows(Z.detach()), one_hot_rows(y, 3)
    err = (Z.grad - (P - E) / 2).abs().max().item()
    print(f"  P = {P.tolist()}\n  dL/dZ = {Z.grad.tolist()}\n  |autograd - (P-E)/2| = {err:.1e}, "
          f"gradient row sums {Z.grad.sum(1).tolist()}")
    assert err < 1e-14 and Z.grad.sum(1).abs().max() < 1e-14

    # Shifting a row by a constant changes neither probabilities nor loss
    torch.manual_seed(451)
    Z = torch.randn(6, 5, dtype=f64)
    y = torch.randint(0, 5, (6,))
    shifted = Z + 100 * torch.randn(6, 1, dtype=f64)
    d_L = abs(cross_entropy(Z, y) - cross_entropy(shifted, y)).item()
    d_P = (softmax_rows(Z) - softmax_rows(shifted)).abs().max().item()
    print(f"row shift: |loss change| = {d_L:.1e}, max |P change| = {d_P:.1e}")
    assert d_L < 1e-12 and d_P < 1e-12

    # Why the maximum is subtracted: a plain exp overflows above about 709
    Z = torch.tensor([[1000.0, 0.0, -1000.0]], dtype=f64)
    y = torch.tensor([0])
    naive = -(Z[0, 0] - torch.log(torch.exp(Z).sum()))
    print(f"large logits: naive loss = {naive.item()}, log-sum-exp loss = {cross_entropy(Z, y).item()}")
    assert naive.isnan() or naive.isinf()
    assert cross_entropy(Z, y).item() == 0

    # Ordering: PyTorch reads rows first, MATLAB reads columns first
    labels = torch.tensor([[1, 2, 3], [4, 5, 6]])
    row_major, col_major = labels.reshape(-1), labels.T.reshape(-1)
    print(f"ordering: labels {labels.tolist()}\n  PyTorch reshape(-1) {row_major.tolist()}, "
          f"MATLAB labels(:) {col_major.tolist()}")
    assert row_major.tolist() == [1, 2, 3, 4, 5, 6] and col_major.tolist() == [1, 4, 2, 5, 3, 6]
    Z = 5 * one_hot_rows(row_major, 7)  # every row confidently predicts its own label
    right, wrong = cross_entropy(Z, row_major).item(), cross_entropy(Z, col_major).item()
    perm = torch.randperm(6)
    d_perm = abs(cross_entropy(Z[perm], row_major[perm]).item() - right)
    print(f"  loss with matching order {right:.6f}, with mismatched order {wrong:.6f}, "
          f"same permutation of rows and targets changes it by {d_perm:.1e}")
    assert wrong > right and d_perm < 1e-14

    # Chain rule through Z = H_bar W_voc
    H_bar = torch.randn(6, 4, dtype=f64, requires_grad=True)
    W_voc = torch.randn(4, 5, dtype=f64, requires_grad=True)
    y = torch.randint(0, 5, (6,))
    Z = H_bar @ W_voc
    cross_entropy(Z, y).backward()
    G_Z = (softmax_rows(Z.detach()) - one_hot_rows(y, 5)) / 6
    errs = [(W_voc.grad - H_bar.detach().T @ G_Z).abs().max().item(),
            (H_bar.grad - G_Z @ W_voc.detach().T).abs().max().item()]
    print(f"chain rule vs autograd: W_voc {errs[0]:.1e} (shape {tuple(W_voc.grad.shape)}), "
          f"H_bar {errs[1]:.1e} (shape {tuple(H_bar.grad.shape)})")
    assert max(errs) < 1e-14

    # Special values: all-zero logits and a target probability of 0.7
    L0 = cross_entropy(torch.zeros(4, 65, dtype=f64), torch.tensor([0, 7, 30, 64])).item()
    L7 = cross_entropy(torch.log(torch.tensor([[0.7, 0.3]], dtype=f64)), torch.tensor([0])).item()
    print(f"zero logits, V = 65: L = {L0:.6f}, log 65 = {math.log(65):.6f}; "
          f"target p = 0.7: NLL = {L7:.6f}, -log 0.7 = {-math.log(0.7):.6f}")
    assert abs(L0 - math.log(65)) < 1e-14 and abs(L7 + math.log(0.7)) < 1e-14

    # Benchmark B, projection and loss: y = (2, 3) 1-based = [1, 2] 0-based
    H_bar = torch.eye(2, dtype=f64)
    W_voc = torch.zeros(2, 3, dtype=f64, requires_grad=True)
    y = torch.tensor([1, 2])
    Z = H_bar @ W_voc
    L = cross_entropy(Z, y)
    L.backward()
    P, E = softmax_rows(Z.detach()), one_hot_rows(y, 3)
    G_ref = torch.tensor([[1 / 6, -1 / 3, 1 / 6], [1 / 6, 1 / 6, -1 / 3]], dtype=f64)
    errs = {"logits": Z.abs().max().item(), "P": (P - 1 / 3).abs().max().item(),
            "loss": abs(L.item() - math.log(3)), "grad": (W_voc.grad - G_ref).abs().max().item()}
    print(f"Benchmark B: Z = {Z.tolist()}, P = {P.tolist()},\n  E = {E.tolist()}, L = {L.item():.9f}, "
          f"dL/dW_voc = {W_voc.grad.tolist()}\n  errors {({k: f'{e:.1e}' for k, e in errs.items()})}")
    assert max(errs.values()) < 1e-6

    # Case B1: y = (1, 1, 2) 1-based = [0, 0, 1] 0-based
    Z = torch.tensor([[0, 0, 0], [math.log(2), 0, 0], [0, math.log(3), 0]], dtype=f64, requires_grad=True)
    y = torch.tensor([0, 0, 1])
    L = cross_entropy(Z, y)
    L.backward()
    P, E = softmax_rows(Z.detach()), one_hot_rows(y, 3)
    L_ref = (math.log(3) + math.log(2) + math.log(5 / 3)) / 3
    err_L, err_G = abs(L.item() - L_ref), (Z.grad - (P - E) / 3).abs().max().item()
    print(f"Case B1: P = {P.tolist()}\n  correct-class p = {P[torch.arange(3), y].tolist()}\n"
          f"  L = {L.item():.9f}, L_ref = {L_ref:.9f}, loss error {err_L:.1e}, gradient error {err_G:.1e}")
    assert err_L < 1e-6 and err_G < 1e-6

    # Real batch: shapes, flattening order, initial loss vs log V
    torch.manual_seed(451)
    train, _, idx_to_char, _ = load_data()
    V = len(idx_to_char)
    p = init_params(V)
    B, T = 32, 64
    X, Y, _ = get_batch(train, B, T)
    y = Y.reshape(-1)
    Z = forward(X, p)
    L = cross_entropy(Z, y)
    builtin = torch.nn.functional.cross_entropy(Z, y).item()
    print(f"real batch: Z {tuple(Z.shape)}, y {tuple(y.shape)}, initial L = {L.item():.6f}, "
          f"log V = {math.log(V):.6f}, |ours - built-in| = {abs(L.item() - builtin):.1e}")
    assert Z.shape == (B * T, V) and L.isfinite() and abs(L.item() - math.log(V)) < 0.1
    assert abs(L.item() - builtin) < 1e-12
    with torch.no_grad():  # row b * T + t of Z must belong to window b, position t
        per_sample = torch.cat([forward(X[b:b + 1], p) for b in range(B)])
        loop = sum(log_sum_exp(Z[b * T + t][None]) - Z[b * T + t, Y[b, t]] for b in range(B) for t in range(T))
    err_Z, err_L = (per_sample - Z).abs().max().item(), abs(loop.item() / (B * T) - L.item())
    print(f"  row r = b*T + t: per-window logits differ by {err_Z:.1e}, explicit double loop loss differs by {err_L:.1e}")
    assert err_Z < 1e-12 and err_L < 1e-12


# Q3: Adam (gradients come from autograd, loss.backward())
def adam_state(p):
    return {"t": 0, "m": {k: torch.zeros_like(t) for k, t in p.items()},
            "v": {k: torch.zeros_like(t) for k, t in p.items()}}


def adam_step(p, s, eta=1e-3, beta_1=0.9, beta_2=0.999, eps=1e-8):
    """One update of every parameter that has a gradient; uses t.grad, never computes it."""
    s["t"] += 1
    t = s["t"]
    with torch.no_grad():
        for k, theta in p.items():
            if theta.grad is None:  # not in the graph, for example a frozen parameter
                continue
            g = theta.grad
            s["m"][k] = beta_1 * s["m"][k] + (1 - beta_1) * g
            s["v"][k] = beta_2 * s["v"][k] + (1 - beta_2) * g * g
            m_hat = s["m"][k] / (1 - beta_1 ** t)
            v_hat = s["v"][k] / (1 - beta_2 ** t)
            theta -= eta * m_hat / (torch.sqrt(v_hat) + eps)


def zero_grad(p):
    for t in p.values():
        t.grad = None


def q3():
    print("=== Q3: automatic differentiation and Adam ===")
    eta, b1, b2, eps = 1e-3, 0.9, 0.999, 1e-8

    # Scalar exercise: g_1 = 0.2 from m_0 = v_0 = 0
    g = 0.2
    m1, v1 = (1 - b1) * g, (1 - b2) * g * g
    m_hat, v_hat = m1 / (1 - b1), v1 / (1 - b2)
    update = -eta * m_hat / (math.sqrt(v_hat) + eps)
    x = {"x": torch.zeros(1, dtype=f64, requires_grad=True)}
    x["x"].grad = torch.tensor([g], dtype=f64)
    s = adam_state(x)
    adam_step(x, s)
    print(f"scalar exercise: m_1 = {m1:.6f}, v_1 = {v1:.8f}, m_hat = {m_hat:.6f}, v_hat = {v_hat:.6f}\n"
          f"  update by hand {update:.11e}, adam_step {x['x'].item():.11e}, "
          f"without bias correction {-eta * m1 / (math.sqrt(v1) + eps):.6e}")
    assert abs(x["x"].item() - update) < 1e-15 and abs(s["m"]["x"].item() - m1) < 1e-15

    # Benchmark B, Adam: first update from W_voc = 0
    W_voc = torch.zeros(2, 3, dtype=f64, requires_grad=True)
    cross_entropy(torch.eye(2, dtype=f64) @ W_voc, torch.tensor([1, 2])).backward()
    g = W_voc.grad.clone()
    p = {"W_voc": W_voc}
    adam_step(p, adam_state(p))
    expected = -eta * g / (g.abs() + eps)
    rounded = torch.tensor([[-1, 1, -1], [-1, -1, 1]], dtype=f64) * 1e-3
    err_exact, err_rounded = (W_voc - expected).abs().max().item(), (W_voc - rounded).abs().max().item()
    print(f"Benchmark B Adam: W_voc,new = {W_voc.tolist()}\n  error vs -eta g/(|g|+eps) {err_exact:.1e}, "
          f"vs rounded matrix {err_rounded:.1e}")
    assert err_exact < 1e-7 and err_rounded < 1e-7

    # Case B3, optimizer part: one step on a random 2x3 matrix, equations vs adam_step vs torch.optim.Adam
    torch.manual_seed(451)
    theta0 = torch.randn(2, 3, dtype=f64)
    g = torch.randn(2, 3, dtype=f64)
    m1, v1 = (1 - b1) * g, (1 - b2) * g * g
    by_hand = theta0 - eta * (m1 / (1 - b1)) / (torch.sqrt(v1 / (1 - b2)) + eps)
    p = {"t": theta0.clone().requires_grad_()}
    p["t"].grad = g.clone()
    s = adam_state(p)
    adam_step(p, s)
    q = theta0.clone().requires_grad_()
    q.grad = g.clone()
    torch.optim.Adam([q], lr=eta, betas=(b1, b2), eps=eps).step()
    errs = [(p["t"] - by_hand).abs().max().item(), (q - by_hand).abs().max().item(),
            (s["m"]["t"] - m1).abs().max().item(), (s["v"]["t"] - v1).abs().max().item()]
    print(f"Case B3 one step: |adam_step - equations| {errs[0]:.1e}, |torch.optim.Adam - equations| {errs[1]:.1e}, "
          f"m_1 error {errs[2]:.1e}, v_1 error {errs[3]:.1e}")
    assert max(errs) < 1e-6

    # Real model: gradient flow and chain-rule identities
    torch.manual_seed(451)
    train, _, idx_to_char, _ = load_data()
    V = len(idx_to_char)
    B, T, d = 32, 64, 64
    p = init_params(V)
    X, Y, _ = get_batch(train, B, T)
    y = Y.reshape(-1)
    H0 = embed(X, p["W_E"], p["W_P"])
    H0.retain_grad()  # keep the gradient of these intermediate tensors
    H = H0
    for l in range(2):
        H = block(H, p, l)
    H_bar = layer_norm(H, p["lnf_gamma"], p["lnf_beta"]).reshape(-1, d)
    H_bar.retain_grad()
    Z = H_bar @ p["W_voc"]
    Z.retain_grad()
    assert torch.equal(Z, forward(X, p))
    before = p["W_voc"].detach().clone()
    L = cross_entropy(Z, y)
    L.backward()
    assert torch.equal(before, p["W_voc"]), "backward computes gradients, it must not change parameters"
    W_voc, W_E, W_P = p["W_voc"], p["W_E"], p["W_P"]
    G_Z = (softmax_rows(Z.detach()) - one_hot_rows(y, V)) / (B * T)
    O = torch.nn.functional.one_hot(X, V).to(f64)
    errs = {"dL/dZ = (P-E)/BT": (Z.grad - G_Z).abs().max().item(),
            "dL/dW_voc = H_bar^T dL/dZ": (W_voc.grad - H_bar.detach().T @ Z.grad).abs().max().item(),
            "dL/dH_bar = dL/dZ W_voc^T": (H_bar.grad - Z.grad @ W_voc.detach().T).abs().max().item(),
            "dL/dW_E = sum_b O_b^T G_b": (W_E.grad - (O.transpose(1, 2) @ H0.grad).sum(0)).abs().max().item(),
            "dL/dW_P = sum_b G_b": (W_P.grad - H0.grad.sum(0)).abs().max().item()}
    print(f"chain rule on a real batch, dL/dW_voc shape {tuple(W_voc.grad.shape)} = (d, V):")
    for k, e in errs.items():
        print(f"  {k:28s} max error {e:.1e}")
    assert max(errs.values()) < 1e-12

    groups = [("L -> Z", ["W_voc"]), ("Z -> H_bar", ["lnf_gamma", "lnf_beta"]),
              ("H_bar -> H(2) (block 2)", [k for k in p if k.startswith("1.")]),
              ("H(2) -> H(1) (block 1)", [k for k in p if k.startswith("0.")]), ("H(0) -> embeddings", ["W_E", "W_P"])]
    print("trainable parameters on each path:")
    for path, names in groups:
        grads = [p[k].grad for k in names]
        norm = torch.cat([g.flatten() for g in grads]).norm().item()
        print(f"  {path:24s} {len(names):2d} tensors, gradient norm {norm:.3e}")
        assert all(g.isfinite().all() and (g != 0).any() for g in grads)

    # Own Adam vs torch.optim.Adam for several steps on the real model with a fixed batch
    torch.manual_seed(451)
    p1 = init_params(V)
    p2 = {k: t.detach().clone().requires_grad_() for k, t in p1.items()}
    s = adam_state(p1)
    opt = torch.optim.Adam(p2.values(), lr=eta, betas=(b1, b2), eps=eps)
    for _ in range(20):
        zero_grad(p1)
        cross_entropy(forward(X, p1), y).backward()
        adam_step(p1, s)
        opt.zero_grad()
        cross_entropy(forward(X, p2), y).backward()
        opt.step()
    err = max((p1[k] - p2[k]).abs().max().item() for k in p1)
    print(f"20 steps on the real model: max |own Adam - torch.optim.Adam| = {err:.1e}")
    assert err < 1e-10

    # Experiment: cut W_E and W_P out of the graph
    def run(freeze, steps=300):
        torch.manual_seed(451)
        p = init_params(V)
        start = {k: p[k].detach().clone() for k in ("W_E", "W_P")}
        s, losses = adam_state(p), []
        t0 = time.perf_counter()
        for _ in range(steps):
            Xb, Yb, _ = get_batch(train, B, T)
            q = {**p, "W_E": p["W_E"].detach(), "W_P": p["W_P"].detach()} if freeze else p
            loss = cross_entropy(forward(Xb, q), Yb.reshape(-1))
            zero_grad(p)
            loss.backward()
            adam_step(p, s)
            losses.append(loss.item())
        moved = max((p[k] - start[k]).abs().max().item() for k in start)
        return sum(losses[-20:]) / 20, moved, p["W_E"].grad, (time.perf_counter() - t0) / steps

    L_on, moved_on, grad_on, step_time = run(False)
    L_off, moved_off, grad_off, _ = run(True)
    print(f"300 steps, mean of last 20 training losses: embeddings trained {L_on:.4f} (largest change {moved_on:.2e}), "
          f"cut from graph {L_off:.4f} (largest change {moved_off:.1e}, W_E.grad = {grad_off})")
    print(f"  time per step {step_time * 1000:.0f} ms on this machine")
    assert grad_on is not None and grad_off is None and moved_on > 0 and moved_off == 0


# Q4: training schedule, validation, gradient checks
def steps_per_epoch(N_train, B, T):
    return N_train // (B * T)


def total_steps(S_epoch, S_max=0):
    return 50 * S_epoch if S_max == 0 else min(50 * S_epoch, S_max)


def eval_loss(p, X, Y):
    """Loss only: no graph, no gradient, no optimizer step."""
    with torch.no_grad():
        return cross_entropy(forward(X, p), Y.reshape(-1)).item()


def fixed_windows(data, T):
    """All non-overlapping windows data[iT : iT+T] (targets shifted by one): a deterministic evaluation set."""
    starts = torch.arange(0, len(data) - T, T)
    X = torch.stack([data[i:i + T] for i in starts])
    Y = torch.stack([data[i + 1:i + T + 1] for i in starts])
    return X, Y


def fixed_loss(p, X, Y, chunk=256):
    """Mean loss over many windows, evaluated in chunks to keep memory small."""
    total = sum(eval_loss(p, X[i:i + chunk], Y[i:i + chunk]) * len(X[i:i + chunk]) for i in range(0, len(X), chunk))
    return total / len(X)


def generate(p, ids, n, T=64, tau=1.0, greedy=False):
    """Append n tokens; every prediction sees at most the last T tokens and uses only the last row.
    Default: categorical sampling at tau = 1; greedy=True takes the argmax instead."""
    ids = list(ids)
    with torch.no_grad():
        for _ in range(n):
            z = forward(torch.tensor([ids[-T:]]), p)[-1:] / tau  # (1, V) logits of the last position
            probs = softmax_rows(z)[0]
            ids.append(probs.argmax().item() if greedy else torch.multinomial(probs, 1).item())
    return ids


GROUPS = {"embeddings": ("W_E", "W_P"), "attention": ("W_QKV", "W_O"),
          "feed-forward": ("W_1", "b_1", "W_2", "b_2"), "vocabulary": ("W_voc",)}


def grad_norms(p):
    """Frobenius norm of the gradient of each parameter group (all blocks together)."""
    return {g: torch.cat([p[k].grad.flatten() for k in p if k.split(".")[-1] in names]).norm().item()
            for g, names in GROUPS.items()}


def train(p, train_data, val_data, steps, B=32, T=64, eta=1e-3, eval_every=50, preview=None, preview_every=0):
    """Adam training. Returns rows (step, training loss, validation loss, gradient norms)."""
    s, hist = adam_state(p), []
    for step in range(1, steps + 1):
        X, Y, _ = get_batch(train_data, B, T)  # fresh random training windows
        loss = cross_entropy(forward(X, p), Y.reshape(-1))  # training loss: BEFORE the update
        zero_grad(p)
        loss.backward()
        record = step == 1 or step % eval_every == 0
        if record:
            norms = grad_norms(p)
        adam_step(p, s, eta)
        if record:
            Xv, Yv, _ = get_batch(val_data, min(8, B), T)  # held-out windows only
            hist.append((step, loss.item(), eval_loss(p, Xv, Yv), norms))  # validation: AFTER the update
        if preview and step % preview_every == 0:
            preview(step, p)
    return hist


def q4():
    print("=== Q4: training schedule, validation and gradient checks ===")
    train_data, val_data, idx_to_char, char_to_idx = load_data()
    V, B, T = len(idx_to_char), 32, 64
    N_tr = len(train_data)

    # Step budget: S_epoch = floor(N_train / BT); random windows do not visit every character once
    S_epoch = steps_per_epoch(N_tr, B, T)
    print(f"S_epoch = floor({N_tr} / ({B}*{T})) = {S_epoch}, S_total = 50 S_epoch = {total_steps(S_epoch)}, "
          f"S_max = 5000 gives {total_steps(S_epoch, 5000)}")
    assert S_epoch == 490 and total_steps(S_epoch) == 24500 and total_steps(S_epoch, 5000) == 5000
    torch.manual_seed(451)
    seen = torch.zeros(N_tr, dtype=torch.bool)
    starts = torch.randint(0, N_tr - T, (S_epoch * B,))
    seen[(starts[:, None] + torch.arange(T)).flatten()] = True
    print(f"  one epoch of random windows covers {seen.float().mean():.1%} of the training characters "
          f"(1 - exp(-1) = {1 - math.exp(-1):.1%} expected)")

    # Validation protocol on one step
    torch.manual_seed(451)
    p = init_params(V)
    X, Y, _ = get_batch(train_data, B, T)
    s = adam_state(p)
    L_before = cross_entropy(forward(X, p), Y.reshape(-1))
    L_before.backward()
    adam_step(p, s)
    zero_grad(p)
    L_after = eval_loss(p, X, Y)
    print(f"same batch: training loss before the update {L_before.item():.6f}, after it {L_after:.6f}")
    snap_p = {k: t.detach().clone() for k, t in p.items()}
    snap_m = {k: t.clone() for k, t in s["m"].items()}
    Xv, Yv, rv = get_batch(val_data, min(8, B), T)
    eval_loss(p, Xv, Yv)
    unchanged = all(torch.equal(p[k], snap_p[k]) and torch.equal(s["m"][k], snap_m[k]) for k in p)
    no_grad = all(t.grad is None for t in p.values())
    first = N_tr + rv.min().item()
    print(f"validation batch {tuple(Xv.shape)}: smallest global start {first} >= N_train = {N_tr}; "
          f"parameters and Adam moments unchanged: {unchanged}, gradients created: {not no_grad}, Adam t = {s['t']}")
    assert first >= N_tr and unchanged and no_grad and s["t"] == 1

    # Gradient check: single entries theta_k, fixed batch, autograd vs centered difference
    torch.manual_seed(451)
    p = init_params(V)
    s = adam_state(p)
    for _ in range(30):  # move away from the start so that all gradients are sizeable
        Xb, Yb, _ = get_batch(train_data, B, T)
        zero_grad(p)
        cross_entropy(forward(Xb, p), Yb.reshape(-1)).backward()
        adam_step(p, s)
    X, Y, _ = get_batch(train_data, 8, T)  # fixed batch, never resampled below

    def L():
        return cross_entropy(forward(X, p), Y.reshape(-1))

    zero_grad(p)
    L().backward()
    picks = [("W_E", (X[0, 0].item(), 3)), ("W_P", (5, 7)), ("0.W_QKV", (2, 70)), ("1.W_O", (4, 9)),
             ("0.W_1", (1, 100)), ("1.b_2", (0, 3)), ("lnf_gamma", (0, 11)), ("W_voc", (6, char_to_idx["e"]))]
    deltas = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    print("gradient check, |g_AD - g_FD| / |g_AD| for each delta:")
    print("  " + " " * 22 + "".join(f"{d:>10.0e}" for d in deltas))
    worst = 0
    for name, idx in picks:
        g_ad, rel = p[name].grad[idx].item(), []
        for d in deltas:
            with torch.no_grad():
                p[name][idx] += d
                Lp = L().item()
                p[name][idx] -= 2 * d
                Lm = L().item()
                p[name][idx] += d
            g_fd = (Lp - Lm) / (2 * d)
            rel.append(abs(g_ad - g_fd) / abs(g_ad))
            if d == 1e-5:
                worst = max(worst, abs(g_ad - g_fd) / max(1, abs(g_ad), abs(g_fd)))
        print(f"  {name + str(list(idx)):22s}" + "".join(f"{e:10.1e}" for e in rel) + f"   g_AD = {g_ad:+.3e}")
    print(f"  chosen delta = 1e-5: largest rho = |g_AD - g_FD| / max(1, |g_AD|, |g_FD|) = {worst:.1e}")
    assert worst < 1e-8

    finite = all(t.isfinite().all() and t.grad.isfinite().all() for t in p.values())
    norms = grad_norms(p)
    print(f"all parameters and gradients finite: {finite}; gradient norms "
          + ", ".join(f"{k} {v:.3e}" for k, v in norms.items()))
    assert finite and all(v > 0 for v in norms.values())

    # Case B3: complete model on the synthetic sequence ABAB...
    text = "AB" * 1000
    itc, cti = build_vocab(text)
    tr, va = split_data(encode(text, cti))
    torch.manual_seed(451)
    p = init_params(len(itc))
    X, Y, _ = get_batch(tr, B, T)
    L0 = eval_loss(p, X, Y)
    hist = train(p, tr, va, 200, B, T)
    zero_grad(p)
    cross_entropy(forward(X, p), Y.reshape(-1)).backward()
    finite = all(t.grad.isfinite().all() for t in p.values())
    samples = [decode(generate(p, encode(c, cti), 30), itc) for c in "AB"]
    print(f"Case B3 ABAB...: V = {len(itc)}, log V = {math.log(2):.4f}, initial loss {L0:.4f}, "
          f"final training loss {hist[-1][1]:.2e}, validation {hist[-1][2]:.2e}, finite gradients {finite}")
    print(f"  samples {samples}")
    assert abs(L0 - math.log(2)) < 0.05 and hist[-1][1] < 0.01 and finite
    assert samples == ["AB" * 15 + "A", "BA" * 15 + "B"]


def case_b4(steps=None, seed=451, path=HERE / "a2_model.pt"):
    """Full Tiny Shakespeare run: about 15-20 minutes for 24500 float64 steps on a laptop CPU."""
    print("=== Case B4: Tiny Shakespeare end-to-end ===")
    text = load_corpus()
    train_data, val_data, idx_to_char, char_to_idx = load_data()
    V, B, T, N_tr = len(idx_to_char), 32, 64, len(train_data)
    sha = hashlib.sha256((HERE / "tiny_shakespeare.txt").read_bytes()).hexdigest()
    steps = steps or total_steps(steps_per_epoch(N_tr, B, T))
    print(f"tiny_shakespeare.txt, SHA-256 {sha}\n  N = {len(text)}, V = {V}, train {N_tr} (first floor(0.9N)), "
          f"validation {len(val_data)}; B={B}, T={T}, d=64, L=2, eta=1e-3, Adam (0.9, 0.999, 1e-8), "
          f"{steps} steps, seed {seed}, float64")
    prompt = encode("ROMEO: ", char_to_idx)

    def preview(step, p):
        print(f"  step {step} preview: {decode(generate(p, prompt, 80), idx_to_char)!r}", flush=True)

    torch.manual_seed(seed)
    p = init_params(V)
    t0 = time.perf_counter()
    hist = train(p, train_data, val_data, steps, B, T, preview=preview, preview_every=max(steps // 10, 1))
    minutes = (time.perf_counter() - t0) / 60
    for row in hist[:1] + hist[49::50] + hist[-1:]:
        print(f"  step {row[0]:5d}: train {row[1]:.4f}, val {row[2]:.4f}, grad norms "
              + ", ".join(f"{k} {v:.2e}" for k, v in row[3].items()))

    # Stable final estimates on fixed, documented windows; noise of single random validation batches
    Xt, Yt = fixed_windows(train_data, T)
    Xv, Yv = fixed_windows(val_data, T)
    L_tr, L_va = fixed_loss(p, Xt, Yt), fixed_loss(p, Xv, Yv)
    torch.manual_seed(seed + 1)
    noisy = torch.tensor([eval_loss(p, *get_batch(val_data, 8, T)[:2]) for _ in range(100)])
    print(f"training time {minutes:.1f} min\nfixed windows (stride T): train {len(Xt)} windows L = {L_tr:.4f}, "
          f"validation {len(Xv)} windows L = {L_va:.4f}, gap {L_va - L_tr:+.4f}, log V = {math.log(V):.4f}")
    print(f"100 fresh validation batches of 8: mean {noisy.mean():.4f}, std {noisy.std():.4f}, "
          f"range [{noisy.min():.4f}, {noisy.max():.4f}]")

    torch.manual_seed(seed)
    sample = decode(generate(p, prompt, 200), idx_to_char)
    print(f"200-character sample:\n{sample}\n  all characters in the corpus vocabulary: {set(sample) <= set(text)}")

    steps_, tr_, va_ = zip(*[(r[0], r[1], r[2]) for r in hist])
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps_, tr_, label="training batch (before update)", lw=1)
    plt.plot(steps_, va_, label="validation batch of 8 (after update)", lw=1)
    plt.axhline(math.log(V), color="gray", ls="--", label=f"log V = {math.log(V):.3f}")
    plt.xlabel("optimizer step")
    plt.ylabel("cross-entropy (nats)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(HERE / "loss_curve.png", dpi=150)
    torch.save({"params": {k: t.detach() for k, t in p.items()}, "idx_to_char": idx_to_char, "hist": hist,
                "seed": seed, "steps": steps}, path)
    print(f"saved loss_curve.png and {path.name}")
    assert L_va < math.log(V) and set(sample) <= set(text)


# Q5: autoregressive generation
def q5(path=HERE / "a2_model.pt"):
    print("=== Q5: autoregressive generation ===")

    # Probability calculation for z = (2, 1, 0) and temperatures
    z = torch.tensor([[2.0, 1.0, 0.0]], dtype=f64)
    for tau in (1.0, 0.5, 2.0):
        P = softmax_rows(z / tau)[0]
        ref = torch.exp(z[0] / tau) / torch.exp(z[0] / tau).sum()
        H = -(P * P.log()).sum().item()
        print(f"tau = {tau}: z/tau = {(z[0] / tau).tolist()}, p = {[round(x, 4) for x in P.tolist()]}, "
              f"sum {P.sum().item():.15f}, entropy {H:.4f} nats (max log 3 = {math.log(3):.4f})")
        assert (P - ref).abs().max() < 1e-15 and abs(P.sum().item() - 1) < 1e-15
    P = softmax_rows(z)[0]
    cdf = P.cumsum(0)
    u = 0.7
    j = int((cdf < u).sum())  # first index whose cumulative probability reaches u
    print(f"selection: cumulative p = {[round(x, 4) for x in cdf.tolist()]}; u = {u} falls in interval {j} -> token {j}")
    assert j == 1
    torch.manual_seed(451)
    draws = torch.multinomial(P, 100000, replacement=True)
    freq = torch.bincount(draws, minlength=3) / 100000
    print(f"  100000 draws with torch.multinomial: frequencies {[round(x, 4) for x in freq.tolist()]}, "
          f"max |freq - p| = {(freq - P).abs().max():.4f}")
    assert (freq - P).abs().max() < 0.01

    # Trained model from Case B4
    assert path.exists(), f"{path.name} missing: run 'python gpt_a2.py b4' first"
    ck = torch.load(path)
    p, idx_to_char = ck["params"], ck["idx_to_char"]
    text = load_corpus()
    train_data, val_data, _, char_to_idx = load_data()
    assert idx_to_char == load_data()[2], "saved vocabulary order must match"
    T = p["W_P"].shape[0]
    prompt = encode("ROMEO: ", char_to_idx)

    # Context window: a prompt of length T + 5 keeps tokens T+5-T+1 .. T+5 = 6 .. T+5 (1-based)
    ids = val_data[:T + 5].tolist()
    kept = ids[-T:]
    print(f"context: prompt length {len(ids)}, kept 1-based indices 6..{T + 5} = {len(kept)} tokens, "
          f"positions reassigned to 1..{T}")
    assert kept == ids[5:]
    try:
        forward(torch.tensor([ids]), p)
        too_long = "no error"
    except RuntimeError as e:
        too_long = str(e).split("\n")[0]
    print(f"  forward on all {T + 5} tokens fails, W_P has only {T} rows: {too_long}")
    assert too_long != "no error"
    torch.manual_seed(7)
    nxt = generate(p, ids, 1)[-1]
    torch.manual_seed(7)
    manual = torch.multinomial(softmax_rows(forward(torch.tensor([kept]), p)[-1:])[0], 1).item()
    print(f"  next token from generate = {nxt}, from the cropped window by hand = {manual}")
    assert nxt == manual

    # Only the last row predicts something new: row t of a long input equals the last row of the prefix 1..t+1
    with torch.no_grad():
        Z_full = forward(torch.tensor([kept]), p)
        err = max((forward(torch.tensor([kept[:t + 1]]), p)[-1] - Z_full[t]).abs().max().item() for t in range(T))
    print(f"  row t of a {T}-token pass vs last row of the (t+1)-token prefix: max difference {err:.1e}")
    assert err < 1e-12

    # Factorization: step-by-step log-probabilities = one teacher-forced pass over the whole sequence
    torch.manual_seed(451)
    K = 40
    seq = generate(p, prompt, K)
    n = len(prompt)
    with torch.no_grad():
        step_lp = sum(softmax_rows(forward(torch.tensor([seq[:n + k]]), p)[-1:])[0, seq[n + k]].log().item()
                      for k in range(K))
        Z = forward(torch.tensor([seq[:-1]]), p)  # row i predicts seq[i + 1]
        lse = log_sum_exp(Z)
        one_pass = sum((Z[i, seq[i + 1]] - lse[i]).item() for i in range(n - 1, n + K - 1))
    print(f"factorization over K = {K} generated characters: sum of step log p = {step_lp:.10f}, "
          f"one pass = {one_pass:.10f}, per character {-step_lp / K:.4f} nats")
    assert abs(step_lp - one_pass) < 1e-10

    # Reproducibility and validity of samples
    torch.manual_seed(451)
    a = generate(p, prompt, 200)
    torch.manual_seed(451)
    b = generate(p, prompt, 200)
    sample = decode(a, idx_to_char)
    print(f"200-character sample (seed 451, tau = 1, categorical):\n{sample}\n"
          f"  length {len(a)} = {len(prompt)} + 200, same seed same text: {a == b}, "
          f"all characters in the corpus: {set(sample) <= set(text)}")
    assert len(a) == len(prompt) + 200 and a == b and set(sample) <= set(text)

    # Greedy vs sampling, temperatures
    greedy = decode(generate(p, prompt, 200, greedy=True), idx_to_char)
    print(f"greedy argmax decoding:\n{greedy}")
    for tau in (0.5, 2.0):
        torch.manual_seed(451)
        print(f"sampling with tau = {tau}:\n{decode(generate(p, prompt, 200, tau=tau), idx_to_char)}")


# Q6: integration, acceptance tests, Case B5
def attention_loop(U, W_QKV, W_O):
    """Straightforward reference: one sample at a time, separate W_Q, W_K, W_V, library softmax."""
    d = U.shape[-1]
    W_Q, W_K, W_V = W_QKV[:, :d], W_QKV[:, d:2 * d], W_QKV[:, 2 * d:]
    out = []
    for b in range(U.shape[0]):
        Q, K, Vm = U[b] @ W_Q, U[b] @ W_K, U[b] @ W_V
        T = Q.shape[0]
        M = torch.where(torch.arange(T)[None] <= torch.arange(T)[:, None], 0.0, -1e9).to(U.dtype)
        out.append(torch.softmax(Q @ K.T / math.sqrt(d) + M, dim=-1) @ Vm @ W_O)
    return torch.stack(out)


def finite_run(p, X, Y):
    """Forward, loss and backward; returns the loss and whether loss and all gradients are finite."""
    zero_grad(p)
    loss = cross_entropy(forward(X, p), Y.reshape(-1))
    loss.backward()
    ok = loss.isfinite().item() and all(t.grad.isfinite().all() for t in p.values())
    return loss.item(), ok


def q6(path=HERE / "a2_model.pt"):
    print("=== Q6: integration and verification ===")
    train_data, val_data, idx_to_char, char_to_idx = load_data()
    V, B, T, d = len(idx_to_char), 32, 64, 64

    # 1. Parameter shapes and count P = 128 V + 103680
    torch.manual_seed(451)
    p = init_params(V)
    print(f"trainable parameters (V = {V}):")
    for k, t in p.items():
        print(f"  {k:14s} {str(tuple(t.shape)):12s} {t.numel():6d}")
    P = sum(t.numel() for t in p.values())
    print(f"  total P = {P}, 128 V + 103680 = {128 * V + 103680}")
    assert P == 128 * V + 103680

    # 2-4. Embedding output, block input, attention -> first residual, mask and row sums
    X, Y, _ = get_batch(train_data, B, T)
    trace = []
    Z = forward(X, p, trace=trace)
    H0 = embed(X, p["W_E"], p["W_P"])
    t0, t1 = trace
    print(f"embedding output H(0) {tuple(H0.shape)} = block 1 input {tuple(t0['H'].shape)}, "
          f"block 1 output = block 2 input: {torch.equal(t0['out'], t1['H'])}")
    assert H0.shape == (B, T, d) and torch.equal(H0, t0["H"]) and torch.equal(t0["out"], t1["H"])
    F_direct, _ = causal_attention(layer_norm(H0, p["0.ln1_gamma"], p["0.ln1_beta"]), p["0.W_QKV"], p["0.W_O"])
    err_F, err_R = (t0["F"] - F_direct).abs().max().item(), (t0["R"] - (H0 + F_direct)).abs().max().item()
    print(f"attention output F {tuple(t0['F'].shape)} vs direct call: {err_F:.1e}; R = H + F error {err_R:.1e}")
    assert err_F == 0 and err_R == 0
    for l, tr in enumerate(trace):
        A = tr["A"]
        future = A.masked_select(torch.triu(torch.ones(T, T, dtype=torch.bool), 1)).abs().max().item()
        rows = (A.sum(-1) - 1).abs().max().item()
        print(f"  block {l + 1}: A {tuple(A.shape)}, largest future weight {future:.1e}, max |row sum - 1| {rows:.1e}")
        assert future < 1e-300 and rows < 1e-12

    # 5-6. Gradients of W_E, W_P; logits and initial loss
    L = cross_entropy(Z, Y.reshape(-1))
    L.backward()
    for k in ("W_E", "W_P"):
        g = p[k].grad
        print(f"  dL/d{k}: finite {g.isfinite().all().item()}, norm {g.norm():.3e}, nonzero rows "
              f"{int((g.abs().sum(1) > 0).sum())}/{g.shape[0]}")
        assert g.isfinite().all() and g.norm() > 0
    print(f"logits {tuple(Z.shape)} = (BT, V) = ({B * T}, {V}), initial loss {L.item():.6f}, log V {math.log(V):.6f}")
    assert Z.shape == (B * T, V) and L.isfinite() and abs(L.item() - math.log(V)) < 0.1

    # Minimum acceptance tests: losses and gradients stay finite
    print("acceptance tests:")
    torch.manual_seed(451)
    X1, Y1, _ = get_batch(train_data, B, 1)
    loss, ok = finite_run(p, X1, Y1)
    A1 = causal_attention(torch.randn(3, 1, d, dtype=f64), p["0.W_QKV"], p["0.W_O"])[1]
    one_tok = torch.equal(A1, torch.ones(3, 1, 1, dtype=f64))
    print(f"  T = 1 context:          loss {loss:.4f}, finite {ok}, attention matrix is [[1]]: {one_tok}")
    assert ok and one_tok
    X1, Y1, _ = get_batch(train_data, 1, T)
    loss, ok = finite_run(p, X1, Y1)
    print(f"  B = 1 batch:            loss {loss:.4f}, finite {ok}")
    assert ok
    Xr = torch.full((4, T), char_to_idx["a"])
    loss, ok = finite_run(p, Xr, Xr)
    rows_used = int((p["W_E"].grad.abs().sum(1) > 0).sum())
    print(f"  repeated 'aaaa...':     loss {loss:.4f}, finite {ok}, W_E rows with gradient {rows_used}")
    assert ok and rows_used == 1
    torch.manual_seed(451)
    q = init_params(3, T=8)
    Xs = torch.randint(0, 3, (4, 8))
    Ys = torch.randint(0, 3, (4, 8))
    loss, ok = finite_run(q, Xs, Ys)
    print(f"  synthetic V = 3, T = 8:  loss {loss:.4f} (log 3 = {math.log(3):.4f}), finite {ok}, "
          f"P = {sum(t.numel() for t in q.values())}")
    assert ok

    # Causal mask: change a future input token, earlier logits must not move
    t_change = 40
    X2 = X.clone()
    X2[:, t_change] = (X2[:, t_change] + 1) % V
    with torch.no_grad():
        Za, Zb = forward(X, p).reshape(B, T, V), forward(X2, p).reshape(B, T, V)
    before = (Za[:, :t_change] - Zb[:, :t_change]).abs().max().item()
    after = (Za[:, t_change:] - Zb[:, t_change:]).abs().max().item()
    print(f"  change token {t_change}: max logit change at positions < {t_change}: {before:.1e}, "
          f"at positions >= {t_change}: {after:.1e}")
    assert before == 0 and after > 0

    # Vectorized attention vs per-sample loop on a short batch
    U = layer_norm(H0[:4, :16], p["0.ln1_gamma"], p["0.ln1_beta"]).detach()
    err_loop = (causal_attention(U, p["0.W_QKV"], p["0.W_O"])[0] - attention_loop(U, p["0.W_QKV"], p["0.W_O"]))
    err_loop = err_loop.abs().max().item()
    print(f"  vectorized vs per-sample attention (B = 4, T = 16): max |difference| {err_loop:.1e}")
    assert err_loop < 1e-12

    # Case B5: saved weights + held-out Assignment 1 batch, standalone A1 attention vs attention inside A2
    import gpt_a1
    ck = torch.load(path)
    torch.manual_seed(451)
    Xh, _, rh = gpt_a1.get_batch(val_data, 8, T)  # held-out batch built with the Assignment 1 routine
    handoff = HERE / "b5_handoff.pt"
    torch.save({"params": ck["params"], "idx_to_char": ck["idx_to_char"], "X": Xh}, handoff)
    saved = torch.load(handoff)
    w, Xh = saved["params"], saved["X"]
    assert saved["idx_to_char"] == idx_to_char
    trace = []
    with torch.no_grad():
        Z_a2 = forward(Xh, w, trace=trace)
        H = gpt_a1.embed(Xh, w["W_E"], w["W_P"])  # Assignment 1 pipeline, block by block
        print(f"Case B5: held-out batch {tuple(Xh.shape)} from validation starts {rh.min().item()}.."
              f"{rh.max().item()}, trained weights saved to and reloaded from {handoff.name}")
        for l in range(2):
            U = gpt_a1.layer_norm(H, w[f"{l}.ln1_gamma"], w[f"{l}.ln1_beta"])
            F_a1, A_a1 = gpt_a1.causal_attention(U, w[f"{l}.W_QKV"], w[f"{l}.W_O"])
            F_loop = attention_loop(U, w[f"{l}.W_QKV"], w[f"{l}.W_O"])
            e1 = (F_a1 - trace[l]["F"]).abs().max().item()
            e2 = (F_loop - trace[l]["F"]).abs().max().item()
            e3 = (A_a1 - trace[l]["A"]).abs().max().item()
            print(f"  block {l + 1}: |F_A1 - F_A2| {e1:.1e}, |A_A1 - A_A2| {e3:.1e}, |F_loop - F_A2| {e2:.1e}")
            assert max(e1, e2, e3) < 1e-5
            H = trace[l]["out"]
        Z_saved = forward(Xh, ck["params"])
    print(f"  logits from the saved file vs the reloaded copy: {(Z_a2 - Z_saved).abs().max().item():.1e}")
    assert torch.equal(Z_a2, Z_saved)


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}, float64")
    if "b4" in sys.argv:
        case_b4()
    else:
        q1()
        q2()
        q3()
        q4()
        q5()
        q6()
