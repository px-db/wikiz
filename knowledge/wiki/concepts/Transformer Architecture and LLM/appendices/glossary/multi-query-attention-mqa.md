---
id: okf:concept:glosarium-transformer-multi-query-attention-mqa
title: Multi-Query Attention (MQA)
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
  - path: raw/papers/arXiv-1911.02150v1/mqa.tex
    title: Fast Transformer Decoding - One Write-Head is All You Need (Shazeer, 2019)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-grouped-query-attention-gqa
    type: relates_to
    note: MQA adalah kasus khusus GQA dengan jumlah kelompok KV = 1.
---

# Multi-Query Attention (MQA)

## Definisi

**Multi-Query Attention (MQA)** adalah varian mekanisme atensi di mana seluruh *Query head* berbagi **satu** pasangan proyeksi *Key* ($K$) dan *Value* ($V$) yang sama, alih-alih memiliki proyeksi $K$ dan $V$ terpisah untuk setiap *head* seperti pada [[multi-head-attention-mha|MHA]].

## Peran dalam Transformer

Dengan berbagi satu *KV head*, ukuran [[kv-cache|KV Cache]] dan kebutuhan *memory bandwidth* selama [[autoregressive-decoding|autoregressive decoding]] menyusut sebesar faktor jumlah *head* $h$. Karena berbagi satu *KV head* terkadang sedikit menurunkan kualitas, [[grouped-query-attention-gqa|Grouped-Query Attention (GQA)]] hadir sebagai kompromi antara MHA dan MQA.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[multi-head-attention-mha|Multi-Head Attention (MHA)]]
- [[grouped-query-attention-gqa|Grouped-Query Attention (GQA)]]
- [[kv-cache|KV Cache]]
