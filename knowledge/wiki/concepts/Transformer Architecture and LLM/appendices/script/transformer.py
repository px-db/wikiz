"""
transformer.py — Implementasi Transformer encoder-decoder sederhana dengan PyTorch.

Mengikuti arsitektur Vaswani et al. (2017), "Attention Is All You Need":
  - Sinusoidal positional encoding
  - Scaled dot-product attention & multi-head attention
  - Position-wise feed-forward network
  - Residual connection + Layer Normalization (Post-LN, seperti paper asli)
  - Encoder (N layer), Decoder (N layer), masking (padding & causal)
  - Greedy decoding untuk inferensi

Konvensi mask: tensor boolean, True = posisi BOLEH diperhatikan, False = diblokir.
Bentuk tensor: B = batch, S = panjang sumber, T = panjang target, D = d_model, H = n_heads.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Positional Encoding
# --------------------------------------------------------------------------- #
class PositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/D)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/D))."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)                               # (max_len, D)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        # exp(-(2i) * ln(10000) / D) == 1 / 10000^(2i/D)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )                                                                # (D/2,)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))                      # (1, max_len, D); bukan parameter

    def forward(self, x: torch.Tensor) -> torch.Tensor:                  # x: (B, L, D)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# --------------------------------------------------------------------------- #
# 2. Attention
# --------------------------------------------------------------------------- #
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """
    q: (B, H, Lq, dk)   k: (B, H, Lk, dk)   v: (B, H, Lk, dv)
    mask: broadcastable ke (B, H, Lq, Lk); True = boleh, False = diblokir.
    Mengembalikan (output, attn_weights).
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)                    # (B, H, Lq, Lk)
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)                         # blokir -> softmax ~ 0
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights                                          # (B, H, Lq, dv)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model harus habis dibagi n_heads"
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = None   # menyimpan bobot atensi terakhir (untuk visualisasi/debug)

    def _split(self, x):                                                 # (B, L, D) -> (B, H, L, dk)
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        B, _, L, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.d_k)  # concat head
        return self.w_o(out)


# --------------------------------------------------------------------------- #
# 3. Feed-Forward, sublayer wrapper
# --------------------------------------------------------------------------- #
class PositionwiseFeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2  (diterapkan independen pada tiap posisi)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class SublayerConnection(nn.Module):
    """Post-LN: LayerNorm(x + Dropout(Sublayer(x))) — sesuai paper asli."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


# --------------------------------------------------------------------------- #
# 4. Encoder & Decoder
# --------------------------------------------------------------------------- #
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub1 = SublayerConnection(d_model, dropout)
        self.sub2 = SublayerConnection(d_model, dropout)

    def forward(self, x, src_mask):
        x = self.sub1(x, lambda z: self.self_attn(z, z, z, src_mask))
        return self.sub2(x, self.ffn)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)   # masked self-attention
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)  # encoder-decoder attention
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub1 = SublayerConnection(d_model, dropout)
        self.sub2 = SublayerConnection(d_model, dropout)
        self.sub3 = SublayerConnection(d_model, dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.sub1(x, lambda z: self.self_attn(z, z, z, tgt_mask))
        x = self.sub2(x, lambda z: self.cross_attn(z, memory, memory, src_mask))
        return self.sub3(x, self.ffn)


class Encoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


# --------------------------------------------------------------------------- #
# 5. Model lengkap
# --------------------------------------------------------------------------- #
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.d_model, self.pad_idx = d_model, pad_idx
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.generator = nn.Linear(d_model, tgt_vocab)                   # proyeksi ke logits kosakata

        for p in self.parameters():                                      # inisialisasi Xavier (Glorot)
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # ---- mask ----
    def make_src_mask(self, src):                                        # (B, S) -> (B, 1, 1, S)
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):                                        # (B, T) -> (B, 1, T, T)
        T = tgt.size(1)
        pad = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)            # (B, 1, 1, T)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))  # (T, T)
        return pad & causal                                              # broadcast -> (B, 1, T, T)

    # ---- sub-modul ----
    def encode(self, src, src_mask):
        x = self.src_embed(src) * math.sqrt(self.d_model)
        return self.encoder(self.pos_enc(x), src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        x = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        return self.decoder(self.pos_enc(x), memory, src_mask, tgt_mask)

    def forward(self, src, tgt):
        """Teacher forcing. Mengembalikan logits (B, T, tgt_vocab)."""
        src_mask, tgt_mask = self.make_src_mask(src), self.make_tgt_mask(tgt)
        memory = self.encode(src, src_mask)
        return self.generator(self.decode(tgt, memory, src_mask, tgt_mask))

    @torch.no_grad()
    def greedy_decode(self, src, bos_idx: int, eos_idx: int, max_len: int = 50):
        self.eval()
        src_mask = self.make_src_mask(src)
        memory = self.encode(src, src_mask)
        ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
        for _ in range(max_len - 1):
            out = self.decode(ys, memory, src_mask, self.make_tgt_mask(ys))
            next_tok = self.generator(out[:, -1]).argmax(-1, keepdim=True)   # (B, 1)
            ys = torch.cat([ys, next_tok], dim=1)
            if (next_tok == eos_idx).all():
                break
        return ys


# --------------------------------------------------------------------------- #
# 6. Demo: tugas "membalik urutan" (toy sequence-to-sequence)
# --------------------------------------------------------------------------- #
def make_batch(batch_size, seq_len, vocab, pad=0, bos=1, eos=2, device="cpu"):
    """Token data bernilai 3..vocab-1. Target = urutan dibalik."""
    data = torch.randint(3, vocab, (batch_size, seq_len), device=device)
    src = data
    rev = data.flip(1)
    bos_col = torch.full((batch_size, 1), bos, device=device)
    eos_col = torch.full((batch_size, 1), eos, device=device)
    tgt_in = torch.cat([bos_col, rev], dim=1)       # input decoder (digeser kanan)
    tgt_out = torch.cat([rev, eos_col], dim=1)      # label (digeser kiri)
    return src, tgt_in, tgt_out


if __name__ == "__main__":
    torch.manual_seed(0)
    V, SEQ = 12, 6
    model = Transformer(V, V, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
    print("Jumlah parameter:", sum(p.numel() for p in model.parameters()))

    optim = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    for step in range(1, 601):
        model.train()
        src, tgt_in, tgt_out = make_batch(64, SEQ, V)
        logits = model(src, tgt_in)                                      # (B, T, V)
        loss = loss_fn(logits.reshape(-1, V), tgt_out.reshape(-1))
        optim.zero_grad()
        loss.backward()
        optim.step()
        if step % 100 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    src, _, tgt_out = make_batch(4, SEQ, V)
    pred = model.greedy_decode(src, bos_idx=1, eos_idx=2, max_len=SEQ + 2)
    for s, p in zip(src, pred):
        print("src :", s.tolist(), "-> pred:", p.tolist()[1:])