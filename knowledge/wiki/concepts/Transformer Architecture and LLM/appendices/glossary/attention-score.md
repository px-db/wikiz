---
id: okf:concept:glosarium-transformer-attention-score
title: Attention Score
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
  - target: okf:concept:glosarium-transformer-attention-weight
    type: relates_to
    note: Attention score dinormalisasi oleh softmax menjadi attention weight.
---

# Attention Score

## Definisi

**Attention Score** adalah nilai skalar mentah (belum dinormalisasi) yang mengukur tingkat kemiripan atau relevansi antara vektor *Query* ($q_i$) dari suatu token dan vektor *Key* ($k_j$) dari token lain.

## Peran dalam Transformer

Pada [[scaled-dot-product-attention|Scaled Dot-Product Attention]], *attention score* dihitung melalui hasil kali titik (*dot product*) yang diskalakan dengan $\sqrt{d_k}$:

$$\text{score}(q_i, k_j) = \frac{q_i \cdot k_j^\top}{\sqrt{d_k}}$$

Setelah [[attention-mask|attention mask]] diterapkan, skor ini melewati fungsi [[softmax|softmax]] untuk menghasilkan [[attention-weight|attention weight]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[attention-weight|Attention Weight]]
- [[scaled-dot-product-attention|Scaled Dot-Product Attention]]
