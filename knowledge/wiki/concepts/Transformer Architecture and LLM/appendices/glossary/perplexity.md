---
id: okf:concept:glosarium-transformer-perplexity
title: Perplexity
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - evaluation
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
---

# Perplexity

## Definisi

**Perplexity (PPL)** adalah metrik evaluasi intrinsik untuk model bahasa yang mengukur seberapa baik model memprediksi urutan [[token|token]] pada suatu korpus uji. Secara matematis, *perplexity* adalah eksponensial dari rata-rata *cross-entropy loss* (negatif *log-likelihood*):

$$\text{PPL}(X) = \exp\left( -\frac{1}{N} \sum_{i=1}^{N} \log P(x_i \mid x_{<i}) \right)$$

## Peran dalam Transformer

Nilai *perplexity* yang **lebih rendah** menandakan model lebih yakin dan akurat dalam memprediksi token berikutnya. Metrik ini sering digunakan untuk memantau konvergensi *pre-training* serta mengukur dampak kompresi seperti [[quantization|quantization]] terhadap kualitas model.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[token|Token]]
- [[quantization|Quantization (Kuantisasi)]]
