---
id: okf:concept:glosarium-transformer-pre-norm-vs-post-norm
title: Pre-Norm dan Post-Norm
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - normalization
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-2002.04745v2/main.tex
    title: On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-layer-normalization
    type: relates_to
    note: Menentukan letak LayerNorm atau RMSNorm terhadap sub-lapisan dan residual connection.
---

# Pre-Norm dan Post-Norm

## Definisi

**Pre-Norm** dan **Post-Norm** adalah dua pola penempatan lapisan normalisasi ([[layer-normalization|LayerNorm]] atau [[rms-norm|RMSNorm]]) relatif terhadap [[residual-connection|residual connection]] dan sub-lapisan (atensi atau FFN) dalam satu blok Transformer:

- **Post-Norm**: $\text{Norm}(x + \text{Sublayer}(x))$ — normalisasi dilakukan *setelah* penjumlahan residual (dipakai pada Transformer asli 2017).
- **Pre-Norm**: $x + \text{Sublayer}(\text{Norm}(x))$ — normalisasi dilakukan *sebelum* masuk ke sub-lapisan.

## Peran dalam Transformer

Skema **Pre-Norm** menjaga jalur residual tetap bersih tanpa hambatan normalisasi, sehingga gradien mengalir lebih stabil pada model yang sangat dalam dan mengurangi ketergantungan pada *learning-rate warmup*. Hampir seluruh LLM modern menggunakan skema *Pre-Norm*.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[layer-normalization|Layer Normalization (LayerNorm)]]
- [[rms-norm|RMSNorm]]
- [[residual-connection|Residual Connection]]
