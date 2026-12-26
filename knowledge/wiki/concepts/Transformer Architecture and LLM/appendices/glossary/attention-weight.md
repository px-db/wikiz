---
id: okf:concept:glosarium-transformer-attention-weight
title: Attention Weight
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
  - target: okf:concept:glosarium-transformer-attention-score
    type: derived_from
    note: Attention weight diperoleh dari normalisasi softmax atas attention score.
---

# Attention Weight

## Definisi

**Attention Weight** adalah bobot probabilitas bernilai antara $0$ hingga $1$ (dengan total $1$ per baris) yang dihasilkan oleh fungsi [[softmax|softmax]] terhadap [[attention-score|attention score]]. Bobot ini menentukan seberapa besar kontribusi setiap vektor *Value* ($V$) dalam membentuk representasi keluaran suatu token.

## Peran dalam Transformer

Jika $\alpha_{ij}$ adalah *attention weight* dari token $i$ ke token $j$, maka representasi keluaran token $i$ merupakan jumlah terbobot:

$$\text{output}_i = \sum_j \alpha_{ij} v_j$$

Nilai $\alpha_{ij}$ yang tinggi menunjukkan bahwa token $j$ sangat relevan untuk memahami konteks token $i$.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[attention-score|Attention Score]]
- [[softmax|Softmax]]
