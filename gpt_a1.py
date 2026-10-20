"""MAT 451E Assignment 1: character-level GPT foundations."""
from pathlib import Path

HERE = Path(__file__).parent


# Q1/Q3: corpus, vocabulary, encoding

def load_corpus(path=HERE / "tiny_shakespeare.txt"):
    # newline="" keeps line endings exactly as stored (no silent normalization)
    return Path(path).read_text(encoding="utf-8", newline="")


def build_vocab(text):
    idx_to_char = sorted(set(text))
    char_to_idx = {c: i for i, c in enumerate(idx_to_char)}
    return idx_to_char, char_to_idx


def encode(text, char_to_idx):
    return [char_to_idx[c] for c in text]


def decode(ids, idx_to_char):
    return "".join(idx_to_char[i] for i in ids)


if __name__ == "__main__":
    text = load_corpus()
    idx_to_char, char_to_idx = build_vocab(text)
    ids = encode(text, char_to_idx)
    N, V = len(text), len(idx_to_char)
    print(f"N = {N}, V = {V}")
    print("vocabulary:", repr("".join(idx_to_char)))
    assert decode(ids, idx_to_char) == text, "decode(encode(s)) must return s exactly"
    print("round-trip decode(encode(text)) == text: OK")
