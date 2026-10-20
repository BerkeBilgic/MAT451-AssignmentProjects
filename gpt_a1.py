"""MAT 451E Assignment 1: character-level GPT foundations."""
from pathlib import Path

HERE = Path(__file__).parent


# ---------- Q1/Q3: corpus, vocabulary, encoding ----------

def load_corpus(path=HERE / "tiny_shakespeare.txt"):
    # newline="" keeps line endings exactly as stored (no silent normalization)
    return Path(path).read_text(encoding="utf-8", newline="")


def build_vocab(text):
    """Sorted unique characters -> bijection f: char -> {0..V-1} and its inverse."""
    itos = sorted(set(text))
    stoi = {c: i for i, c in enumerate(itos)}
    return itos, stoi


def encode(text, stoi):
    return [stoi[c] for c in text]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


if __name__ == "__main__":
    text = load_corpus()
    itos, stoi = build_vocab(text)
    ids = encode(text, stoi)
    N, V = len(text), len(itos)
    print(f"N = {N}, V = {V}")
    print("vocabulary:", repr("".join(itos)))
    assert decode(ids, itos) == text, "decode(encode(s)) must return s exactly"
    print("round-trip decode(encode(text)) == text: OK")
