---
id: okf:concept:glosarium-transformer-feed-forward-network-ffn
title: Feed-Forward Network (FFN)
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-activation-function
    type: relates_to
    note: FFN menggunakan fungsi aktivasi non-linear seperti ReLU, GELU, atau SwiGLU.
---

# Feed-Forward Network (FFN)

## Definisi

**Feed-Forward Network (FFN)** (*position-wise feed-forward network*) adalah sub-lapisan jaringan saraf *fully-connected* yang diterapkan secara independen dan identik pada setiap posisi token setelah blok atensi.

## Peran dalam Transformer

- Secara klasik terdiri atas dua proyeksi linear dengan [[activation-function|fungsi aktivasi]] di tengah: memperluas dimensi dari $d_{\text{model}}$ ke $d_{\text{ff}}$ (umumnya $4 \times d_{\text{model}}$), lalu memproyeksikannya kembali ke $d_{\text{model}}$.
- Pada LLM modern, arsitektur FFN sering digantikan oleh varian ber-gerbang seperti [[swiglu|SwiGLU]] atau diperluas secara jarang menjadi [[mixture-of-experts-moe|Mixture of Experts (MoE)]].
- FFN menyimpan sebagian besar parameter model dan berperan besar dalam pemrosesan serta penyimpanan pengetahuan faktual.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[activation-function|Activation Function]]
- [[swiglu|SwiGLU]]
- [[mixture-of-experts-moe|Mixture of Experts (MoE)]]
