---
id: okf:concept:glosarium-transformer-logits
title: Logits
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
  - target: okf:concept:glosarium-transformer-softmax
    type: relates_to
    note: Logits diubah menjadi distribusi probabilitas menggunakan softmax.
---

# Logits

## Definisi

**Logits** adalah vektor skor mentah (bilangan riil tak ternormalisasi) yang dihasilkan oleh lapisan proyeksi linear terakhir (*LM head*) model sebelum melewati fungsi [[softmax|softmax]].

## Peran dalam Transformer

Untuk LLM dengan [[vocabulary|kosakata]] berukuran $|V|$, vektor [[hidden-state|hidden state]] terakhir berdimensi $d_{\text{model}}$ diproyeksikan menjadi vektor *logits* berdimensi $|V|$. Sebelum diubah menjadi probabilitas pemilihan token berikutnya, *logits* dapat dimodifikasi oleh parameter [[temperature|temperature]] serta penapisan [[top-k-dan-top-p-sampling|top-k dan top-p]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[softmax|Softmax]]
- [[temperature|Temperature]]
- [[vocabulary|Vocabulary (Kosakata Model)]]
