---
id: okf:concept:arsitektur-transformer
title: Arsitektur Transformer
type: concept
status: verified
confidence: 0.97
tags:
  - transformer
  - deep-learning
  - nlp
  - sequence-transduction
created_at: "2026-12-04T14:48:00Z"
updated_at: "2026-12-12T11:14:00Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/why_self_attention.tex
    title: Why Self-Attention
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/results.tex
    title: Transformer Machine Translation Results
    credibility: high
relations:
  - target: okf:concept:mekanisme-self-attention
    type: depends_on
    note: Transformer menggantikan lapisan rekuren dan konvolusi sepenuhnya dengan mekanisme self-attention
  - target: okf:system:transformer-explainer
    type: relates_to
    note: Transformer Explainer memvisualisasikan varian decoder-only Transformer (GPT-2) secara interaktif
  - target: okf:concept:kuantisasi-sub-1-bit
    type: relates_to
    note: Pertumbuhan skala LLM berbasis Transformer memicu kebutuhan kompresi memori sub-1-bit
---

## Ringkasan

**Arsitektur Transformer** yang diperkenalkan oleh Vaswani dkk. (2017) dalam makalah *Attention Is All You Need* adalah model transduksi urutan (*sequence transduction*) yang sepenuhnya mengandalkan [[mekanisme-self-attention|mekanisme atensi]] tanpa menggunakan lapisan rekuren (RNN) maupun konvolusi (CNN).

## Struktur Encoder–Decoder

Pada desain aslinya, Transformer terdiri atas tumpukan *encoder* dan *decoder* dengan dimensi representasi $\dmodel = 512$:

1. **Encoder ($N = 6$ lapisan identik)**: Setiap lapisan memiliki dua sub-lapisan, yaitu *multi-head self-attention* dan *position-wise feed-forward network* (FFN) berdimensi dalam $d_{\text{ff}} = 2048$. Setiap sub-lapisan dibungkus koneksi residual dan normalisasi lapisan ($\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$).
2. **Decoder ($N = 6$ lapisan identik)**: Menambahkan sub-lapisan ketiga berupa *encoder-decoder attention* di atas keluaran *encoder*, serta menerapkan *causal masking* pada *self-attention* *decoder* agar posisi $i$ hanya dapat memperhatikan posisi $< i$ guna menjaga sifat otoregresif.
3. **Positional Encoding**: Karena tidak memiliki rekurensi maupun konvolusi, Transformer menyuntikkan informasi urutan melalui fungsi sinus dan kosinus dengan panjang gelombang geometrik dari $2\pi$ hingga $10000 \cdot 2\pi$.

## Perbandingan Kompleksitas Lapisan

| Jenis Lapisan | Kompleksitas per Lapisan | Operasi Sekuensial | Panjang Jalur Maksimum |
| :--- | :--- | :--- | :--- |
| **Self-Attention** | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| **Recurrent (RNN)** | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |
| **Convolutional (CNN)** | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k(n))$ |

Dengan operasi sekuensial $O(1)$ dan panjang jalur antar-posisi $O(1)$, Transformer jauh lebih mudah diparalelkan dan lebih efektif mempelajari dependensi jarak jauh ketika panjang urutan $n$ lebih kecil daripada dimensi representasi $d$.

## Hasil Empiris Awal (WMT 2014)

- **Inggris–Jerman (EN-DE)**: `Transformer (big)` mencapai **28,4 BLEU**, melampaui seluruh model tunggal maupun *ensemble* sebelumnya dengan biaya latih $2{,}3 \times 10^{19}$ FLOPs (3,5 hari pada 8 GPU P100).
- **Inggris–Prancis (EN-FR)**: Mencapai **41,8 BLEU** untuk model tunggal dengan biaya komputasi jauh lebih rendah dibandingkan model berbasis RNN/CNN sebelumnya.

## Halaman Terkait

- [[mekanisme-self-attention|Mekanisme Self-Attention]]
- [[transformer-explainer|Transformer Explainer]]
- [[kuantisasi-sub-1-bit|Kuantisasi Sub-1-Bit untuk LLM]]
- [[evolusi-transformer-ke-kuantisasi-sub-1-bit|Sintesis: Dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit]]
