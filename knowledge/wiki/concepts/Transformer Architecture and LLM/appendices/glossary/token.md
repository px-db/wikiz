---
id: okf:concept:glosarium-transformer-token
title: Token
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - tokenization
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
  - target: okf:concept:glosarium-transformer-tokenization
    type: relates_to
    note: Token adalah unit keluaran dari proses tokenisasi.
---

# Token

## Definisi

**Token** adalah unit dasar teks (dapat berupa kata utuh, potongan kata/*subword*, karakter, tanda baca, maupun token khusus seperti `<bos>` dan `<eos>`) yang diproses oleh model Transformer. Setiap token dipetakan ke sebuah bilangan bulat unik (*token ID*) dalam [[vocabulary|kosakata]] model.

## Peran dalam Transformer

Seluruh ukuran beban komputasi LLM—mulai dari batas [[context-window|context window]], biaya API, hingga panjang [[kv-cache|KV Cache]]—diukur dalam satuan jumlah token. Sebelum diproses oleh lapisan atensi, setiap *token ID* diubah menjadi vektor kontinu melalui lapisan [[embedding|embedding]].

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[tokenization|Tokenization (Tokenisasi)]]
- [[embedding|Embedding]]
- [[vocabulary|Vocabulary (Kosakata Model)]]
