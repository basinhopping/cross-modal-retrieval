"""
Simple word-level tokenizer for the custom dual-encoder (Model 1).

Builds a vocabulary from training texts and converts text to padded
integer sequences. For Models 2 & 3 we use CLIP/DistilBERT tokenizers instead.
"""

import json
import re
from collections import Counter
from pathlib import Path


class SimpleTokenizer:
    PAD = 0
    UNK = 1

    def __init__(self, vocab: dict[str, int] | None = None, max_len: int = 64):
        self.max_len = max_len
        self.vocab = vocab or {"<PAD>": self.PAD, "<UNK>": self.UNK}
        self.idx2word = {v: k for k, v in self.vocab.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _tokenize(self, text: str) -> list[str]:
        """Lowercase, split on non-alphanumeric, remove empty."""
        text = text.lower().strip()
        tokens = re.split(r"[^a-z0-9]+", text)
        return [t for t in tokens if t]

    def build_vocab(self, texts: list[str], min_freq: int = 2, max_vocab: int = 10000):
        """Build vocabulary from a list of text strings."""
        counter = Counter()
        for text in texts:
            counter.update(self._tokenize(text))

        # Start with special tokens
        self.vocab = {"<PAD>": self.PAD, "<UNK>": self.UNK}
        idx = 2
        for word, count in counter.most_common(max_vocab):
            if count < min_freq:
                break
            self.vocab[word] = idx
            idx += 1

        self.idx2word = {v: k for k, v in self.vocab.items()}
        print(f"Vocabulary built: {self.vocab_size} tokens "
              f"(min_freq={min_freq}, max_vocab={max_vocab})")

    def encode(self, text: str) -> list[int]:
        """Encode text to a padded list of token IDs."""
        tokens = self._tokenize(text)
        ids = [self.vocab.get(t, self.UNK) for t in tokens]
        # Truncate or pad
        ids = ids[:self.max_len]
        ids += [self.PAD] * (self.max_len - len(ids))
        return ids

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"vocab": self.vocab, "max_len": self.max_len}, f)

    @classmethod
    def load(cls, path: str) -> "SimpleTokenizer":
        with open(path) as f:
            data = json.load(f)
        return cls(vocab=data["vocab"], max_len=data["max_len"])
