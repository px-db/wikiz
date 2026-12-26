---
id: okf:concept:glosarium-transformer-softmax
title: Softmax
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
  - target: okf:concept:glosarium-transformer-attention-weight
    type: relates_to
    note: Softmax mengubah attention score menjadi distribusi probabilitas attention weight.
---

# Softmax

## Definisi

**Softmax** adalah fungsi normalisasi eksponensial yang memetakan vektor bilangan riil sembarang $z = (z_1, \dots, z_n)$ menjadi distribusi probabilitas di rentang $(0, 1)$ yang berjumlah tepat $1$:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$$

## Peran dalam Transformer

1. **Di dalam mekanisme atensi**: menormalisasi [[attention-score|attention score]] menjadi [[attention-weight|attention weight]].
2. **Di lapisan keluaran LLM**: mengubah [[logits|logits]] kosakata menjadi distribusi probabilitas untuk memilih token berikutnya.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[attention-weight|Attention Weight]]
- [[logits|Logits]]
- [[temperature|Temperature]]
