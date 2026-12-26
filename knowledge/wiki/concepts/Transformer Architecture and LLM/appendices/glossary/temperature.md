---
id: okf:concept:glosarium-transformer-temperature
title: Temperature
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - inference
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
  - target: okf:concept:glosarium-transformer-logits
    type: relates_to
    note: Temperature menskalakan vektor logits sebelum fungsi softmax.
---

# Temperature

## Definisi

**Temperature** ($T > 0$) adalah *hyperparameter* pada saat *sampling* inferensi yang menskalakan [[logits|logits]] sebelum masuk ke fungsi [[softmax|softmax]]:

$$P(x_i) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

## Peran dalam Transformer

- **$T \to 0$ (rendah, misalnya $0{,}1$)**: memperbesar selisih skor sehingga distribusi makin tajam; keluaran lebih deterministik, faktual, dan konsisten.
- **$T = 1$**: menggunakan distribusi probabilitas asli model.
- **$T > 1$ (tinggi)**: meratakan distribusi probabilitas sehingga token berpeluang kecil lebih mungkin terpilih; keluaran lebih variatif dan kreatif namun berisiko melenceng.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[logits|Logits]]
- [[softmax|Softmax]]
- [[top-k-dan-top-p-sampling|Top-k dan Top-p Sampling]]
