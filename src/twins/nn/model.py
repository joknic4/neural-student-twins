"""Mali decoder-only transformer (GPT stil), napisan od nule u PyTorch-u.

Mreža čita niz tokena s leva na desno i za svaku poziciju predviđa sledeći token.
"Kauzalno" znači da pozicija vidi samo sebe i tokene pre sebe, nikad one posle, pa
mreža može da piše trag token po token, kao što bi ga pisao učenik.
"""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TwinConfig:
    vocab_size: int
    context: int          # najduži niz koji mreža može da vidi
    n_layer: int = 4      # broj transformer blokova
    d_model: int = 128    # dužina vektora kojim se predstavlja svaki token
    n_head: int = 4       # broj "glava" pažnje u svakom bloku
    d_ff: int = 512       # širina skrivenog sloja u MLP delu
    dropout: float = 0.1

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class CausalSelfAttention(nn.Module):
    """Kauzalna pažnja sa više glava.

    Svaki token pravi tri vektora: upit (q), ključ (k) i vrednost (v). Sličnost upita
    jednog tokena sa ključevima prethodnih tokena određuje koliko će od njihovih
    vrednosti "pokupiti". Više glava radi to paralelno, svaka nad svojim delom vektora.
    """

    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)   # q, k i v odjednom
        self.proj = nn.Linear(config.d_model, config.d_model)      # spajanje glava
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # Donja trougaona matrica: pozicija i sme da gleda samo pozicije 0 … i.
        mask = torch.tril(torch.ones(config.context, config.context, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.context, config.context),
                             persistent=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).split(width, dim=2)
        # (batch, dužina, širina) -> (batch, glava, dužina, širina glave)
        q = q.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.n_head, self.head_dim).transpose(1, 2)
        # Sličnost svakog upita sa svakim ključem, skalirana da softmax ne bude prestrm.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Budući tokeni dobijaju -inf, pa posle softmax-a imaju težinu 0.
        scores = scores.masked_fill(~self.causal_mask[:, :, :length, :length], float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = weights @ v                                        # ponderisan zbir vrednosti
        out = out.transpose(1, 2).contiguous().view(batch, length, width)
        return self.resid_dropout(self.proj(out))


class MLP(nn.Module):
    """Dva linearna sloja sa GELU između: obrada svakog tokena posebno, posle pažnje."""

    def __init__(self, config):
        super().__init__()
        self.fc = nn.Linear(config.d_model, config.d_ff)
        self.proj = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Jedan transformer blok: pažnja pa MLP, svaki sa LayerNorm-om ispred i residual vezom.

    Residual veza (x + ...) znači da blok samo dodaje izmenu na ulaz, što olakšava učenje.
    """

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TwinTransformer(nn.Module):
    """Ceo model: embedding tokena i pozicija, N blokova, završni LayerNorm i izlaz na rečnik."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)   # token -> vektor
        self.position_embedding = nn.Embedding(config.context, config.d_model)   # pozicija -> vektor
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.d_model)
        # Izlaz: vektor -> ocena za svaki token rečnika. Težine su iste kao u token
        # embedding-u (vezane), pa model ima manje parametara i bolje uči na malom rečniku.
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids):
        """ids: (batch, dužina) -> logiti (batch, dužina, veličina rečnika)."""
        length = ids.shape[1]
        assert length <= self.config.context, "niz je duži od konteksta modela"
        positions = torch.arange(length, device=ids.device)
        x = self.dropout(self.token_embedding(ids) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_final(x))


def masked_loss(logits, targets, mask):
    """Cross-entropy samo na tokenima gde je maska 1 (posle <A>, bez paddinga)."""
    losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                             reduction="none")
    mask = mask.reshape(-1)
    return (losses * mask).sum() / mask.sum().clamp(min=1)
