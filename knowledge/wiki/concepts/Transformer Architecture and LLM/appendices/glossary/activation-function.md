---
id: okf:concept:glosarium-transformer-activation-function
title: Activation Function
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - neural-network
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1606.08415v5/hendrycks2016gaussian.tex
    title: Gaussian Error Linear Units (GELUs)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-feed-forward-network-ffn
    type: relates_to
    note: Fungsi aktivasi non-linear diterapkan di dalam blok Feed-Forward Network.
---

# Activation Function

## Definisi

**Activation Function** (fungsi aktivasi) adalah fungsi non-linear yang diterapkan secara elemen demi elemen (*element-wise*) pada keluaran transformasi linear di dalam jaringan saraf. Tanpa fungsi aktivasi non-linear, tumpukan lapisan linear hanya akan setara dengan satu transformasi linear tunggal dan tidak mampu mempelajari pola kompleks.

## Peran dalam Transformer

Dalam arsitektur Transformer, fungsi aktivasi digunakan terutama di dalam [[feed-forward-network-ffn|Feed-Forward Network (FFN)]]:

- **ReLU** ($\max(0, x)$): digunakan pada arsitektur Transformer asli (Vaswani dkk., 2017).
- **GELU** (*Gaussian Error Linear Unit*): banyak digunakan pada model seperti BERT dan GPT karena kurvanya halus di sekitar nol.
- **[[swiglu|SwiGLU]]**: varian ber-gerbang (*gated*) yang menggabungkan fungsi SiLU/Swish dengan perkalian elemen; banyak dipakai pada LLM modern seperti LLaMA.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[feed-forward-network-ffn|Feed-Forward Network (FFN)]]
- [[swiglu|SwiGLU]]
