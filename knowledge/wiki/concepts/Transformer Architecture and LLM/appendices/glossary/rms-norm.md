---
id: okf:concept:glosarium-transformer-rms-norm
title: RMSNorm
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - glosarium
  - normalization
created_at: "2026-12-26T00:00:00Z"
updated_at: "2026-12-26T00:00:00Z"
sources:
  - path: raw/papers/arXiv-1910.07467v1/neurips_2019.tex
    title: Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)
    credibility: high
relations:
  - target: okf:concept:glosarium-transformer
    type: part_of
    note: Istilah ini merupakan bagian dari Glosarium Transformer dan LLM.
  - target: okf:concept:glosarium-transformer-layer-normalization
    type: extends
    note: RMSNorm menyederhanakan LayerNorm dengan menghilangkan pemusatan rata-rata.
---

# RMSNorm

## Definisi

**RMSNorm** (*Root Mean Square Layer Normalization*) adalah varian penyederhanaan dari [[layer-normalization|Layer Normalization]] yang menormalisasi vektor aktivasi $x \in \mathbb{R}^d$ hanya menggunakan akar rata-rata kuadrat (*root mean square*) tanpa menghitung atau mengurangi nilai rata-rata ($\mu$):

$$\bar{x}_i = \frac{x_i}{\text{RMS}(x)} \cdot \gamma_i, \quad \text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}$$

## Peran dalam Transformer

Dengan menghilangkan operasi *mean-centering* dan parameter bias $\beta$, RMSNorm mengurangi beban komputasi dan latensi memori sekitar 10–40% dibandingkan LayerNorm standar sambil menjaga stabilitas pelatihan yang setara. RMSNorm menjadi standar pada LLM modern seperti LLaMA, Gemma, dan Qwen.

## Rujukan

- [[index|Glosarium Transformer dan LLM]]
- [[layer-normalization|Layer Normalization (LayerNorm)]]
- [[pre-norm-vs-post-norm|Pre-Norm dan Post-Norm]]
