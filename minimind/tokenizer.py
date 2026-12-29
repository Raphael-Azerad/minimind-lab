"""Character-level tokenizer. Id 0 is reserved for <unk> (any character not seen in the corpus)."""
import json

UNK = "<unk>"


class CharTokenizer:
    def __init__(self, chars):
        chars = [c for c in chars if c != UNK]
        self.itos = [UNK] + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] if 0 < i < len(self.itos) else "?" for i in ids)

    def unknown_chars(self, text):
        return sorted({c for c in text if c not in self.stoi})

    def to_json(self):
        return json.dumps({"itos": self.itos}, ensure_ascii=False)

    @classmethod
    def from_json(cls, s):
        return cls(json.loads(s)["itos"][1:])
