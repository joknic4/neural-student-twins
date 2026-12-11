"""Karakterski tokenizer: svaki karakter je jedan token, plus specijalni tokeni.

Specijalni tokeni su <PAD>, <S>, <T>, <A>, <EOS> i po jedan token za svaku vrstu
zadatka (<subtract>, <convert>, ...). Rečnik se gradi iz svih redova dataseta.
"""
import json
import re
from pathlib import Path

from .serialize import ANSWER, EOS, KIND_TOKENS, PAD, STATE, TASK

SPECIAL_TOKENS = [PAD, STATE, TASK, ANSWER, EOS] + list(KIND_TOKENS.values())
_SPLIT = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")")


def split_tokens(text):
    """Tekst -> lista tokena (specijalni tokeni ostaju celi, ostalo po karakterima)."""
    tokens = []
    for part in _SPLIT.split(text):
        if not part:
            continue
        if part in SPECIAL_TOKENS:
            tokens.append(part)
        else:
            tokens.extend(part)
    return tokens


class CharTokenizer:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.index = {t: i for i, t in enumerate(self.tokens)}
        self.pad_id = self.index[PAD]
        self.answer_id = self.index[ANSWER]
        self.eos_id = self.index[EOS]

    @classmethod
    def build(cls, texts):
        """Rečnik iz zadatih nizova: specijalni tokeni, pa svi karakteri koji se pojave."""
        chars = set()
        for text in texts:
            chars.update(t for t in split_tokens(text) if t not in SPECIAL_TOKENS)
        return cls(SPECIAL_TOKENS + sorted(chars))

    def __len__(self):
        return len(self.tokens)

    def encode(self, text):
        return [self.index[t] for t in split_tokens(text)]

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)

    def save(self, path):
        Path(path).write_text(json.dumps({"tokens": self.tokens}, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["tokens"])
