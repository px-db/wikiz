---
id: okf:concept:glosarium-transformer-swiglu
title: SwiGLU
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - activation-function
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-2002.05202v1/glu.tex
    title: GLU Variants Improve Transformer (Shazeer, 2020)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-activation-function
    type: implements
    note: SwiGLU adalah fungsi aktivasi gated yang populer pada FFN LLM modern.
---

# SwiGLU

## Definisi

**SwiGLU** (*Swish-Gated Linear Unit*) adalah varian fungsi aktivasi *Gated Linear Unit* (GLU) yang menggunakan fungsi aktivasi Swish/SiLU ($\text{Swish}(x) = x \cdot \sigma(x)$) sebagai gerbang (*gate*) yang dikalikan secara elemen demi elemen dengan proyeksi linear kedua:

$$\text{SwiGLU}(x, W, V) = \text{Swish}(x W) \odot (x V)$$

## Peran dalam Transformer

SwiGLU menggantikan pasangan linear + ReLU/GELU di dalam [[feed-forward-network-ffn|Feed-Forward Network (FFN)]] pada banyak LLM modern (seperti LLaMA, PaLM, dan Mistral) karena terbukti meningkatkan kualitas model dan *perplexity* pada anggaran komputasi yang sama.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[activation-function|Activation Function]]
- [[feed-forward-network-ffn|Feed-Forward Network (FFN)]]
