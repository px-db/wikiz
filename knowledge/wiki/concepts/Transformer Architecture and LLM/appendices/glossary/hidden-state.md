---
id: okf:concept:glosarium-transformer-hidden-state
title: Hidden State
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
  - target: okf:concept:glosarium-transformer-d-model
    type: relates_to
    note: Setiap hidden state token memiliki vektor berdimensi d_model.
---

# Hidden State

## Definisi

**Hidden State** adalah tensor aktivasi antara (*intermediate representation*) yang merepresentasikan kondisi setiap token setelah melewati suatu lapisan atau blok Transformer, berbentuk `(batch_size, seq_len, d_model)`.

## Peran dalam Transformer

Berbeda dengan RNN yang membawa satu vektor *hidden state* terkompresi dari langkah ke langkah, Transformer mempertahankan satu vektor *hidden state* kontekstual untuk setiap posisi token pada tiap lapisan. *Hidden state* pada lapisan terakhir kemudian diproyeksikan ke ukuran kosakata untuk menghasilkan [[logits|logits]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[d-model|Model Dimension (d_model)]]
- [[logits|Logits]]
