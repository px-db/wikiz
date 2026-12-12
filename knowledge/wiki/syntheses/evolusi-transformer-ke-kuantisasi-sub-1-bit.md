---
id: okf:synthesis:evolusi-transformer-ke-kuantisasi-sub-1-bit
title: Evolusi dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit
type: synthesis
status: active
confidence: 0.94
tags:
  - sintesis
  - transformer
  - visualisasi
  - kuantisasi
  - sub-1-bit
created_at: "2026-12-04T14:48:00Z"
updated_at: "2026-12-12T11:14:00Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need
    credibility: high
  - path: raw/papers/arXiv-2408.04619v2/main.tex
    title: Transformer Explainer
    credibility: high
  - path: raw/papers/arXiv-2506.13771v5/main.tex
    title: LittleBit
    credibility: high
  - path: raw/papers/arXiv-2603.00042v2/main.tex
    title: LittleBit-2
    credibility: high
relations:
  - target: okf:concept:arsitektur-transformer
    type: derived_from
    note: Fondasi arsitektur jaringan saraf berbasis atensi penuh
  - target: okf:concept:mekanisme-self-attention
    type: derived_from
    note: Operasi Q/K/V paralel yang menjadi pusat baik untuk interpretabilitas maupun kompresi KV-cache
  - target: okf:system:transformer-explainer
    type: derived_from
    note: Menjembatani kompleksitas Transformer bagi pembelajar non-ahli
  - target: okf:system:littlebit
    type: derived_from
    note: Membawa LLM berbasis Transformer ke rezim memori sub-1-bit
  - target: okf:system:littlebit-2
    type: derived_from
    note: Menyempurnakan faktorisasi laten biner melalui penyelarasan geometri spektral
---

## Ringkasan

Sintesis ini merangkum benang merah antara empat makalah riset yang tersimpan di `knowledge/raw/`, mulai dari lahirnya [[arsitektur-transformer|Arsitektur Transformer]], upaya demokratisasi pemahamannya lewat [[transformer-explainer|Transformer Explainer]], hingga kompresi ekstrem LLM melalui [[littlebit|LittleBit]] dan [[littlebit-2|LittleBit-2]].

## Tiga Poros Perkembangan

| Dimensi | Fondasi (2017) | Interpretabilitas & Edukasi (CHI '26) | Kompresi Ekstrem Sub-1-Bit (NeurIPS '25 & ICML '26) |
| :--- | :--- | :--- | :--- |
| **Karya Utama** | *Attention Is All You Need* | *Transformer Explainer* | *LittleBit* & *LittleBit-2* |
| **Fokus Masalah** | Paralelisasi & dependensi jarak jauh tanpa RNN/CNN | Kesenjangan pemahaman non-ahli atas alur data Transformer | Tembok memori VRAM (*memory wall*) pada LLM skala miliaran parameter |
| **Mekanisme Inti** | [[mekanisme-self-attention|Scaled Dot-Product & Multi-Head Attention]] | Aliran token interaktif + ekspansi abstraksi + kontrol *temperature/top-k/top-p* | [[kuantisasi-sub-1-bit|Faktorisasi laten biner]] ($\mathbf{h}, \mathbf{g}, \boldsymbol{\ell}$), Dual-SVID, Residual, & Joint-ITQ |
| **Dampak Kunci** | 28,4 BLEU (EN-DE), menjadi tulang punggung LLM modern | Akurasi kuis 73,3% ($n=90$), >490 ribu pengguna di peramban | Bobot inti $<1\%$ ($0{,}1$ bpp), kompresi KV-cache $21{,}3\times$, *kernel speedup* $11{,}6\times$ |

## Keterkaitan Teknis Lintas Lapisan

1. **Dari Operasi Matriks ke Demokratisasi**: Kesederhanaan struktural blok berulang pada [[arsitektur-transformer|Transformer]] (*embedding* → *masked multi-head attention* → MLP) memungkinkan [[transformer-explainer|Transformer Explainer]] menjalankan GPT-2 langsung di peramban sekaligus memperlihatkan aliran $Q, K, V$ secara visual.
2. **Dari Struktur Matriks ke Kompresi Sub-1-Bit**: Matriks proyeksi pada *attention* dan MLP Transformer ternyata memiliki spektrum nilai singular *heavy-tailed* ($\gamma \le 0{,}5$). Karakteristik ini dimanfaatkan oleh [[littlebit|LittleBit]] untuk mengganti matriks bobot FP16 dengan faktor biner berperingkat rendah (sekaligus memadatkan KV-cache secara alami).
3. **Dari Kompresi Naif ke Geometri Laten**: [[littlebit-2|LittleBit-2]] menutup celah kinerja 1-bit dan sub-1-bit dengan menyadari bahwa vektor singular SVD standar bersifat *spiky* terhadap kuantisasi biner; rotasi ortogonal lewat **Joint-ITQ** menyelaraskan geometri laten tanpa membebani jalur inferensi.
