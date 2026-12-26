---
id: okf:concept:glosarium-transformer-cross-attention
title: Cross-Attention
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
  - target: okf:concept:glosarium-transformer-encoder
    type: relates_to
    note: Cross-attention mengambil Key dan Value dari keluaran encoder.
  - target: okf:concept:glosarium-transformer-decoder
    type: part_of
    note: Cross-attention berada di dalam blok decoder pada arsitektur encoder-decoder.
---

# Cross-Attention

## Definisi

**Cross-Attention** (*encoder-decoder attention*) adalah mekanisme atensi yang menghubungkan dua urutan berbeda: vektor *Query* ($Q$) berasal dari blok [[decoder|decoder]], sedangkan vektor *Key* ($K$) dan *Value* ($V$) berasal dari keluaran akhir [[encoder|encoder]].

## Peran dalam Transformer

Berbeda dengan [[self-attention|self-attention]] yang beroperasi pada satu urutan yang sama, *cross-attention* memungkinkan *decoder* menyelaraskan dan mengambil informasi relevan dari urutan masukan (misalnya kalimat sumber dalam penerjemahan mesin atau fitur gambar pada model multimodal) saat menghasilkan setiap token keluaran.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[self-attention|Self-Attention]]
- [[encoder|Encoder]]
- [[decoder|Decoder]]
