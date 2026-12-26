---
id: okf:concept:glosarium-transformer-head-dimension
title: Head Dimension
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
  - target: okf:concept:glosarium-transformer-d-model
    type: relates_to
    note: Head dimension umumnya bernilai d_model dibagi jumlah attention head.
---

# Head Dimension

## Definisi

**Head Dimension** ($d_k$ atau $d_{\text{head}}$) adalah ukuran dimensi vektor [[query-key-value-qkv|Query, Key, dan Value]] pada setiap [[attention-head|attention head]] tunggal di dalam [[multi-head-attention-mha|Multi-Head Attention]].

## Peran dalam Transformer

- Umumnya dihitung sebagai $d_k = d_{\text{model}} / h$, di mana $h$ adalah jumlah *head* (misalnya $d_{\text{model}} = 512, h = 8 \Rightarrow d_k = 64$; pada LLM modern sering bernilai $64$ atau $128$).
- Nilai $\sqrt{d_k}$ digunakan sebagai faktor penskala pada [[scaled-dot-product-attention|Scaled Dot-Product Attention]] untuk mencegah magnitudo *dot product* tumbuh terlalu besar dan membuat gradien [[softmax|softmax]] jenuh.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[attention-head|Attention Head]]
- [[d-model|Model Dimension (d_model)]]
- [[scaled-dot-product-attention|Scaled Dot-Product Attention]]
