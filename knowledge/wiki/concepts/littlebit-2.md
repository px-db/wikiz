---
id: okf:system:littlebit-2
title: LittleBit-2 (Penyelarasan Geometri Laten Sub-1-Bit)
type: system
status: verified
confidence: 0.96
tags:
  - littlebit-2
  - joint-itq
  - kuantisasi
  - sub-1-bit
  - spectral-analysis
created_at: "2026-12-04T14:48:00Z"
updated_at: "2026-12-12T11:14:00Z"
sources:
  - path: raw/papers/arXiv-2603.00042v2/main.tex
    title: "LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment (Lee & Kim, ICML 2026)"
    credibility: high
relations:
  - target: okf:system:littlebit
    type: extends
    note: Memperbaiki inisialisasi LittleBit tanpa mengubah grafik komputasi saat inferensi
  - target: okf:concept:kuantisasi-sub-1-bit
    type: implements
    note: Memaksimalkan Spectral Energy Gain agar aproksimasi Low-Rank Binary unggul di lebih banyak lapisan
---

## Ringkasan

**LittleBit-2** (Lee & Kim, ICML 2026) adalah kerangka kerja lanjutan dari [[littlebit|LittleBit]] yang mengatasi *Latent Geometry Misalignment* pada faktor SVD melalui rotasi ortogonal internal (**Joint-ITQ**), menghasilkan distribusi laten bimodal yang selaras dengan simpul hiperkubus biner $\{\pm 1\}$ **tanpa menambah *overhead* inferensi**.

## Diagnosis: Latent Geometry Misalignment

Meskipun [[kuantisasi-sub-1-bit|kuantisasi sub-1-bit]] secara teoretis unggul pada spektrum *heavy-tailed*, LittleBit-2 membuktikan *Distortion-Geometry Duality*:

$$\lambda(\mathbf{u}) = 1 - \frac{1}{r}\left(\frac{\|\mathbf{u}\|_1}{\|\mathbf{u}\|_2}\right)^2$$

Faktor SVD standar ternyata memiliki koherensi koordinat tinggi (distribusi *spiky* dengan *kurtosis* $\approx 16{,}8$ dan distorsi puncak $\lambda_{\max} \approx 0{,}88$ pada lapisan tengah Llama-2 7B), sehingga mayoritas elemen mengumpul di sekitar nol dan mengalami osilasi tanda saat QAT.

## Solusi: Internal Latent Rotation & Joint-ITQ

Memanfaatkan sifat invariansi rotasi ortogonal ($\hat{U}\hat{V}^\top = (\hat{U}R)(\hat{V}R)^\top$ untuk $R^\top R = I_r$), LittleBit-2 memperkenalkan dua tahap pra-kondisi geometri hanya pada fase inisialisasi:

1. **Rotasi Ortogonal Acak (*Coarse Alignment*)**: Berdasarkan *Levy's Lemma*, rotasi acak mengubah distribusi *spiky* menjadi mendekati Gaussian isotropik dan menurunkan ekspektasi distorsi ke batas Gaussian $1 - 2/\pi \approx 0{,}36$ (maksimum $\lambda$ turun dari $0{,}88$ ke $0{,}43$).
2. **Joint Iterative Quantization (Joint-ITQ)**: Merumuskan penyelarasan gabungan $Z = [\hat{U}; \hat{V}]$ terhadap target biner $B \in \{\pm 1\}^{(d_{\text{in}}+d_{\text{out}})\times r}$ melalui masalah *Orthogonal Procrustes*:
   $$\min_{R, B} \|B - ZR\|_F^2 \quad \text{s.t.} \quad R^\top R = I_r$$
   Optimasi bergantian selama ~50 iterasi memindahkan massa distribusi menjauhi nol menjadi **distribusi bimodal** di simpul $\{\pm 1\}$, menekan distorsi rata-rata ke **$0{,}30$** (melampaui batas Gaussian) serta mendorong ambang *Spectral Break-Even* naik dari $\gamma^* \approx 0{,}36$ ke **$\gamma^* \approx 0{,}51$**.

## Hasil Empiris Utama

- **Llama-3 8B (WikiText-2 PPL)**: Pada $1{,}0$ bpp mencapai **11,53** (mengungguli LittleBit $16{,}30$ dan OneBit $13{,}09$, serta akurasi rata-rata *zero-shot* naik dari $47{,}11\%$ ke **$57{,}33\%$**). Pada $0{,}55$ bpp mencapai **14,01** (LittleBit $18{,}47$, STBLLM $241{,}96$), dan pada $0{,}1$ bpp mencapai **23,74**.
- **Llama-2 7B & 13B**: Mengatasi anomali penskalaan LittleBit pada 13B, menaikkan akurasi *zero-shot* $1{,}0$ bpp dari $51{,}49\%$ menjadi **$60{,}53\%$** (PPL $7{,}37$).
- **Gemma-3 27B (0,1 bpp)**: Mencapai PPL **16,38** dan akurasi rata-rata **47,06%**, jauh lebih stabil daripada *Tiny-Rank FP* (PPL $37{,}53$).
- **Kecepatan Inferensi**: Tetap mempertahankan arsitektur inferensi identik dengan LittleBit ($11{,}6\times$ *kernel speedup* dan $2{,}46\times$ *end-to-end decoding speedup* pada $0{,}1$ bpp) tanpa biaya transformasi Hadamard daring seperti pada QuIP# atau QuaRot.

## Halaman Terkait

- [[littlebit|LittleBit: Kuantisasi Ultra Rendah-Bit via Faktorisasi Laten]]
- [[kuantisasi-sub-1-bit|Kuantisasi Sub-1-Bit untuk LLM]]
- [[evolusi-transformer-ke-kuantisasi-sub-1-bit|Sintesis: Dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit]]
