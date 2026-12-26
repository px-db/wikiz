---
id: okf:concept:glosarium-transformer-embedding
title: Embedding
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
  - target: okf:concept:glosarium-transformer-token
    type: relates_to
    note: Embedding memetakan setiap ID token diskrit menjadi vektor kontinu.
---

# Embedding

## Definisi

**Embedding** (khususnya *token embedding*) adalah representasi vektor bilangan riil berdimensi padat ($d_{\text{model}}$) yang memetakan setiap [[token|token]] diskrit dari [[vocabulary|kosakata]] ke dalam ruang vektor kontinu sehingga token yang bermakna mirip berada pada jarak atau arah yang berdekatan.

## Peran dalam Transformer

Lapisan *embedding* berupa matriks pencarian (*lookup table*) berukuran $|V| \times d_{\text{model}}$. Pada arsitektur Transformer klasik, vektor *token embedding* dijumlahkan dengan [[positional-encoding|positional encoding]] sebelum masuk ke lapisan atensi pertama. Pada beberapa model, bobot matriks *embedding* masukan juga digunakan kembali (*weight tying*) pada proyeksi [[logits|logits]] keluaran.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[token|Token]]
- [[d-model|Model Dimension (d_model)]]
- [[positional-encoding|Positional Encoding]]
