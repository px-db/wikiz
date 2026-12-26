---
id: okf:concept:glosarium-transformer-positional-encoding
title: Positional Encoding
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
  - target: okf:concept:glosarium-transformer-rotary-position-embedding-rope
    type: relates_to
    note: RoPE adalah teknik pengodean posisi relatif modern dalam Transformer.
---

# Positional Encoding

## Definisi

**Positional Encoding** adalah mekanisme untuk menyuntikkan informasi urutan atau posisi relatif/absolut setiap [[token|token]] ke dalam arsitektur Transformer, karena operasi [[self-attention|self-attention]] murni bersifat *permutation-equivariant* (tidak peka terhadap urutan kata).

## Peran dalam Transformer

- **Sinusoidal Positional Encoding**: menggunakan fungsi sinus dan kosinus dengan frekuensi berbeda yang dijumlahkan ke [[embedding|token embedding]] (Vaswani dkk., 2017).
- **Learned Positional Embedding**: vektor posisi yang dipelajari sebagai parameter (misalnya pada GPT-2 dan BERT).
- **Relative / Rotary Encoding**: seperti [[rotary-position-embedding-rope|RoPE]] dan ALiBi yang menyisipkan informasi posisi langsung ke perhitungan atensi sehingga lebih baik dalam generalisasi panjang konteks.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[embedding|Embedding]]
- [[rotary-position-embedding-rope|Rotary Position Embedding (RoPE)]]
