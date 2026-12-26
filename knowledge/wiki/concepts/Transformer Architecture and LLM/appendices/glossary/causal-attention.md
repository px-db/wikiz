---
id: okf:concept:glosarium-transformer-causal-attention
title: Causal Attention
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - attention-mechanism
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
  - target: okf:concept:glosarium-transformer-self-attention
    type: extends
    note: Causal attention adalah varian self-attention dengan causal mask.
---

# Causal Attention

## Definisi

**Causal Attention** (sering disebut *masked self-attention*) adalah varian [[self-attention|self-attention]] di mana setiap token pada posisi $t$ hanya diperbolehkan memperhatikan token pada posisi $\le t$ (diri sendiri dan token sebelumnya), dan dilarang melihat token masa depan ($> t$).

## Peran dalam Transformer

Mekanisme ini diterapkan menggunakan [[attention-mask|causal mask]] pada blok [[decoder|decoder]] dan menjadi fondasi seluruh LLM *decoder-only* agar proses pelatihan paralel tetap konsisten dengan sifat [[autoregressive-decoding|autoregressive decoding]] saat inferensi.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[self-attention|Self-Attention]]
- [[attention-mask|Attention Mask]]
