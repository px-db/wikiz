---
id: okf:concept:glosarium-transformer-dropout
title: Dropout
type: concept
status: active
confidence: 0.94
tags:
  - transformer
  - large-language-model
  - glosarium
  - regularization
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
  - target: okf:concept:glosarium-transformer-residual-connection
    type: relates_to
    note: Pada Transformer asli, dropout diterapkan pada keluaran sub-lapisan sebelum residual addition.
---

# Dropout

## Definisi

**Dropout** adalah teknik regularisasi saat pelatihan jaringan saraf yang secara acak menonaktifkan (mengubah menjadi nol) sebagian elemen aktivasi dengan probabilitas $p$ tertentu agar model tidak mengalami *overfitting*.

## Peran dalam Transformer

- Pada Transformer asli (Vaswani dkk., 2017), *dropout* diterapkan pada jumlah [[embedding|embedding]] + [[positional-encoding|positional encoding]], pada [[attention-weight|attention weight]], serta pada keluaran setiap sub-lapisan sebelum [[residual-connection|residual connection]].
- Pada *pre-training* LLM modern dengan korpus triliunan token, nilai *dropout* sering disetel sangat kecil atau $0$ karena risiko *overfitting* jauh lebih rendah dibandingkan keterbatasan kapasitas model.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[residual-connection|Residual Connection]]
