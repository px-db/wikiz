---
id: okf:concept:glosarium-transformer-scaled-dot-product-attention
title: Scaled Dot-Product Attention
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
  - target: okf:concept:glosarium-transformer-query-key-value-qkv
    type: relates_to
    note: Scaled Dot-Product Attention menerima Q, K, dan V sebagai masukan.
---

# Scaled Dot-Product Attention

## Definisi

**Scaled Dot-Product Attention** adalah operasi inti perhitungan atensi pada Transformer yang memetakan [[query-key-value-qkv|Query ($Q$), Key ($K$), dan Value ($V$)]] menjadi representasi keluaran terbobot:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

## Peran dalam Transformer

Pembagian dengan $\sqrt{d_k}$ (akar [[head-dimension|head dimension]]) mencegah nilai *dot product* menjadi terlalu besar ketika $d_k$ besar, yang jika tidak diskalakan akan mendorong fungsi [[softmax|softmax]] ke area dengan gradien sangat kecil. Operasi ini dijalankan paralel oleh [[multi-head-attention-mha|Multi-Head Attention]] dan dioptimalkan di GPU oleh [[flash-attention|FlashAttention]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[query-key-value-qkv|Query, Key, dan Value (Q, K, V)]]
- [[attention-score|Attention Score]]
- [[softmax|Softmax]]
- [[flash-attention|FlashAttention]]
