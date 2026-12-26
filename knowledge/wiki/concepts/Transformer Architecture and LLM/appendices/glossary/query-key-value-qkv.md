---
id: okf:concept:glosarium-transformer-query-key-value-qkv
title: Query, Key, dan Value (Q, K, V)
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
  - target: okf:concept:glosarium-transformer-scaled-dot-product-attention
    type: relates_to
    note: Q, K, dan V adalah tiga masukan utama bagi Scaled Dot-Product Attention.
---

# Query, Key, dan Value (Q, K, V)

## Definisi

**Query ($Q$)**, **Key ($K$)**, dan **Value ($V$)** adalah tiga vektor hasil proyeksi linear dari representasi masukan yang digunakan dalam mekanisme atensi Transformer (terinspirasi dari sistem temu balik informasi):

- **Query ($Q$)**: vektor "pertanyaan" yang merepresentasikan informasi apa yang sedang dicari oleh suatu token.
- **Key ($K$)**: vektor "label/indeks" yang dicocokkan dengan *Query* untuk menentukan tingkat relevansi ([[attention-score|attention score]]).
- **Value ($V$)**: vektor "isi informasi" yang akan digabungkan secara terbobot berdasarkan [[attention-weight|attention weight]].

## Peran dalam Transformer

Pada [[self-attention|self-attention]], $Q = X W^Q$, $K = X W^K$, dan $V = X W^V$ diproyeksikan dari tensor masukan $X$ yang sama. Pada [[cross-attention|cross-attention]], $Q$ berasal dari [[decoder|decoder]], sedangkan $K$ dan $V$ berasal dari [[encoder|encoder]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[scaled-dot-product-attention|Scaled Dot-Product Attention]]
- [[attention-score|Attention Score]]
- [[attention-weight|Attention Weight]]
