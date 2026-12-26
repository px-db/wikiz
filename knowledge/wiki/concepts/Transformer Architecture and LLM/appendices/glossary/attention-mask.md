---
id: okf:concept:glosarium-transformer-attention-mask
title: Attention Mask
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
  - target: okf:concept:glosarium-transformer-causal-attention
    type: relates_to
    note: Causal mask mencegah token melihat token masa depan pada causal attention.
---

# Attention Mask

## Definisi

**Attention Mask** adalah matriks atau tensor penapis (*mask*) yang diterapkan pada [[attention-score|attention score]] sebelum fungsi [[softmax|softmax]] untuk memblokir posisi token tertentu agar tidak mendapat bobot atensi. Posisi yang diblokir diberi nilai sangat negatif ($-\infty$) sehingga setelah *softmax* menghasilkan [[attention-weight|attention weight]] bernilai $0$.

## Jenis Utama dalam Transformer

1. **Padding Mask**: mengabaikan token pengisi (`<pad>`) pada *batch* dengan panjang urutan yang berbeda-beda.
2. **Causal Mask (Look-Ahead Mask)**: matriks segitiga atas yang mencegah token pada posisi $t$ melihat token pada posisi $> t$ dalam [[causal-attention|causal attention]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[causal-attention|Causal Attention]]
- [[softmax|Softmax]]
