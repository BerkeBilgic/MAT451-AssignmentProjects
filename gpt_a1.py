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


def split_data(ids):
    """Contiguous 90%/10% split of the encoded corpus, done BEFORE sampling windows."""
    data = torch.tensor(ids, dtype=torch.long)
    n_tr = len(data) * 9 // 10  # floor(0.9 N) in exact integer arithmetic
    return data[:n_tr], data[n_tr:]


def get_batch(data, B, T):
    """B random windows from ONE split: X = data[r:r+T], Y = data[r+1:r+T+1]."""
    M = len(data)
    assert M > T, f"split length {M} too short for T = {T}"
    r = torch.randint(0, M - T, (B,))  # legal starts 0..M-T-1, i.e. M-T choices
    X = torch.stack([data[i:i + T] for i in r])
    Y = torch.stack([data[i + 1:i + T + 1] for i in r])
    return X, Y, r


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
