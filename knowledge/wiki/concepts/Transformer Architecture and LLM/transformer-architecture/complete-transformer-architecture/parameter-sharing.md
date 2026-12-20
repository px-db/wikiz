---
id: okf:concept:parameter-sharing
title: "Parameter Sharing"
type: concept
description: "Materi pembelajaran akademik tentang parameter sharing (weight tying, cross-layer sharing, KV sharing) pada arsitektur Transformer, dari fundamental hingga formulasi matematis dan contoh numerik."
tags: [transformer, parameter-sharing, deep-learning, model-compression, nlp, bahasa-indonesia]
status: draft
confidence: 0.5
created_at: "2026-12-20T00:00:00Z"
updated_at: "2026-12-20T00:00:00Z"
generated: { by: "anthropic-assistant/claude", at: "2026-12-20T00:00:00Z" }
x-tutor-language: "id"
x-tutor-context: "Complete Transformer Architecture"
sources:
  - { id: okf-spec, resource: "https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md", title: "Open Knowledge Format (OKF) Specification v0.3", author: "team:google-cloud" }
  - { id: vaswani2017, resource: "https://arxiv.org/abs/1706.03762", title: "Attention Is All You Need (NeurIPS 2017)", author: "team:vaswani-et-al" }
  - { id: goodfellow2016, resource: "https://www.deeplearningbook.org/contents/regularization.html", title: "Deep Learning, Ch. 7 Regularization, Sec. 7.9 Parameter Tying and Parameter Sharing (MIT Press, 2016)", author: "team:goodfellow-bengio-courville" }
  - { id: devlin2019, resource: "https://arxiv.org/abs/1810.04805", title: "BERT: Pre-training of Deep Bidirectional Transformers (NAACL 2019)", author: "team:devlin-et-al" }
  - { id: lan2020, resource: "https://arxiv.org/abs/1909.11942", title: "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations (ICLR 2020)", author: "team:lan-et-al" }
  - { id: dehghani2019, resource: "https://arxiv.org/abs/1807.03819", title: "Universal Transformers (ICLR 2019)", author: "team:dehghani-et-al" }
  - { id: graves2016, resource: "https://arxiv.org/abs/1603.08983", title: "Adaptive Computation Time for Recurrent Neural Networks (2016)", author: "human:alex-graves" }
  - { id: takase2023, resource: "https://arxiv.org/abs/2104.06022", title: "Lessons on Parameter Sharing across Layers in Transformers (SustaiNLP 2023)", author: "team:takase-kiyono" }
  - { id: reid2021, resource: "https://arxiv.org/abs/2101.00234", title: "Subformer: Exploring Weight Sharing for Parameter Efficiency in Generative Transformers (Findings of EMNLP 2021)", author: "team:reid-marrese-taylor-matsuo" }
  - { id: pires2023, resource: "https://arxiv.org/abs/2309.01826", title: "One Wide Feedforward is All You Need (2023)", author: "team:pires-et-al" }
  - { id: shazeer2019, resource: "https://arxiv.org/abs/1911.02150", title: "Fast Transformer Decoding: One Write-Head is All You Need (2019)", author: "human:noam-shazeer" }
  - { id: ainslie2023, resource: "https://arxiv.org/abs/2305.13245", title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (EMNLP 2023)", author: "team:ainslie-et-al" }
  - { id: brandon2024, resource: "https://arxiv.org/abs/2405.12981", title: "Reducing Transformer Key-Value Cache Size with Cross-Layer Attention (2024)", author: "team:brandon-et-al" }
  - { id: sun2024, resource: "https://arxiv.org/abs/2405.05254", title: "You Only Cache Once: Decoder-Decoder Architectures for Language Models (2024)", author: "team:sun-et-al" }
  - { id: deepseek2024, resource: "https://arxiv.org/abs/2405.04434", title: "DeepSeek-V2: Multi-head Latent Attention (2024)", author: "team:deepseek-ai" }
  - { id: press2017, resource: "https://arxiv.org/abs/1608.05859", title: "Using the Output Embedding to Improve Language Models (EACL 2017)", author: "team:press-wolf" }
  - { id: inan2017, resource: "https://arxiv.org/abs/1611.01462", title: "Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling (ICLR 2017)", author: "team:inan-khosravi-socher" }
  - { id: kitaev2020, resource: "https://arxiv.org/abs/2001.04451", title: "Reformer: The Efficient Transformer (ICLR 2020)", author: "team:kitaev-kaiser-hawthorne" }
  - { id: bai2019, resource: "https://arxiv.org/abs/1909.01377", title: "Deep Equilibrium Models (NeurIPS 2019)", author: "team:bai-kolter-koltun" }
  - { id: rajbhandari2020, resource: "https://arxiv.org/abs/1910.02054", title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (SC 2020)", author: "team:rajbhandari-et-al" }
  - { id: touvron2023, resource: "https://arxiv.org/abs/2307.09288", title: "Llama 2: Open Foundation and Fine-Tuned Chat Models (2023)", author: "team:touvron-et-al" }
  - { id: chowdhery2022, resource: "https://arxiv.org/abs/2204.02311", title: "PaLM: Scaling Language Modeling with Pathways (2022)", author: "team:chowdhery-et-al" }
  - { id: kopiczko2024, resource: "https://arxiv.org/abs/2310.11454", title: "VeRA: Vector-based Random Matrix Adaptation (ICLR 2024)", author: "team:kopiczko-blankevoort-asano" }
  - { id: fedus2022, resource: "https://arxiv.org/abs/2101.03961", title: "Switch Transformers: Scaling to Trillion Parameter Models (JMLR 2022)", author: "team:fedus-zoph-shazeer" }
  - { id: hf-gpt2, resource: "https://huggingface.co/docs/transformers/model_doc/gpt2", title: "HuggingFace Transformers Documentation: GPT-2 (GPT2LMHeadModel, tied weights)", author: "team:huggingface" }
relations: []
---

# Parameter Sharing dalam Arsitektur Transformer Lengkap

> [!info] Catatan Format dan Kepatuhan OKF (Open Knowledge Format)
> Dokumen ini disusun mengikuti **OKF v0.3** yang diverifikasi langsung dari repositori resminya.[^okf-spec] Konvensi normatif yang dipenuhi:
> - Berkas diawali blok **YAML frontmatter** dengan kunci wajib `type` (non-empty), serta kunci opsional `title`, `description`, `tags`, `status`, `generated`, dan keluarga provenance `sources` (§4–§5 SPEC).
> - **Atribusi per-klaim** menggunakan *footnote* Markdown yang labelnya dikunci ke `sources[].id` (§5.1), bukan daftar sitasi posisional. Metadata sumber lengkap dan dapat dibaca mesin berada di frontmatter.
> - **Tautan internal** memakai Markdown link standar dengan fragmen ter-*percent-encode* (§6). Sesuai §6.1 SPEC, `[[WikiLinks]]` **bukan** link dalam OKF; karena itu WikiLinks hanya dipakai dalam satu callout Obsidian opsional yang ditandai eksplisit (Bagian 8).
> - **Batasan yang dinyatakan jujur:** (1) Mermaid, callout Obsidian, dan matematika `$...$` adalah ekstensi di luar CommonMark yang direkomendasikan OKF (§4.2, level *SHOULD*); pada consumer OKF berbasis CommonMark murni, semuanya terdegradasi secara anggun menjadi *code block*/kutipan/teks, dan tidak melanggar aturan konformitas §11. (2) Dokumen ini adalah **satu concept document**; metadata tingkat bundle (`okf_version`) ditempatkan pada `index.md` root bundle — contoh pengemasan disediakan di bawah. (3) Tidak ada peristiwa `verified`, sehingga *trust tier* dokumen ini adalah **unverified**; telaah manusia dianjurkan sebelum penggunaan produksi.


**Peta Dokumen**

1. [Prasyarat dan Fundamental](#1.%20Prasyarat%20dan%20Fundamental)
2. [Pernyataan Masalah dan Motivasi](#2.%20Pernyataan%20Masalah%20dan%20Motivasi)
3. [Definisi dan Konsep Inti](#3.%20Definisi%20dan%20Konsep%20Inti)
4. [Penjelasan Teknis Mendalam](#4.%20Penjelasan%20Teknis%20Mendalam)
5. [Formulasi Matematis](#5.%20Formulasi%20Matematis)
6. [Diagram dan Penjelasan Visual](#6.%20Diagram%20dan%20Penjelasan%20Visual)
7. [Contoh Numerik dan Ilustrasi Praktis](#7.%20Contoh%20Numerik%20dan%20Ilustrasi%20Praktis)
8. [Ringkasan dan Poin Kunci](#8.%20Ringkasan%20dan%20Poin%20Kunci)
9. [Kartu Referensi Cepat (Cheatsheet)](#9.%20Kartu%20Referensi%20Cepat%20Cheatsheet)
10. [Asesmen Pemahaman](#10.%20Asesmen%20Pemahaman)
11. [Jawaban dan Pembahasan Asesmen](#11.%20Jawaban%20dan%20Pembahasan%20Asesmen)
12. [Referensi](#12.%20Referensi)

---

## 1. Prasyarat dan Fundamental

### 1.1 Anatomi singkat arsitektur Transformer

Transformer adalah arsitektur jaringan saraf untuk pemodelan sekuens yang sepenuhnya berbasis *attention*, tanpa recurrence dan konvolusi.[^vaswani2017] Alur datanya:

1. **Tokenisasi dan embedding.** Token diskret dipetakan ke vektor berdimensi $d$ (disebut `d_model`) melalui matriks embedding $\mathbf{E} \in \mathbb{R}^{V \times d}$, dengan $V$ ukuran vocabulary. Informasi posisi ditambahkan melalui *positional encoding/embedding*.
2. **Tumpukan blok (layer).** Sebanyak $L$ blok identik secara struktur (tetapi **berbeda parameter** pada desain standar) dijalankan berurutan. Setiap blok berisi:
   - **Multi-Head Self-Attention (MHA)** dengan $h$ head; proyeksi linear $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V, \mathbf{W}_O$.
   - **Feed-Forward Network (FFN)** position-wise: dua transformasi linear dengan dimensi dalam $d_{ff}$ (umumnya $d_{ff} = 4d$) dan nonlinieritas di antaranya.
   - **Residual connection** dan **Layer Normalization (LayerNorm)** di sekitar tiap sub-layer.[^vaswani2017]
3. **Kepala output (head).** Untuk pemodelan bahasa, vektor hidden terakhir diproyeksikan ke $V$ logits, lalu di-*softmax* menjadi distribusi token berikutnya.

Varian arsitektur: **encoder-only** (mis. BERT[^devlin2019]), **decoder-only** (mis. GPT-2, Llama), dan **encoder–decoder** (Transformer asli untuk translasi). Blok decoder menambahkan *masked self-attention* dan (pada encoder–decoder) *cross-attention*.

Konfigurasi Transformer base asli: $L=6$, $d=512$, $d_{ff}=2048$, $h=8$, sekitar 65 juta parameter.[^vaswani2017] BERT-base: $L=12$, $d=768$, $h=12$, sekitar 110 juta parameter; BERT-large: $L=24$, $d=1024$, sekitar 340 juta parameter.[^devlin2019]

### 1.2 Parameter, aktivasi, dan memori: lima hal yang berbeda

Kesalahpahaman paling umum tentang efisiensi model berasal dari mencampuradukkan lima jenis "memori":

| Jenis | Apa isinya | Kapan ada | Dipengaruhi parameter sharing? |
|---|---|---|---|
| **Parameter (weights)** | Nilai bobot yang dipelajari, mis. $\mathbf{W}_Q$ | Selalu (training & inference) | **Ya, langsung** (jumlah bobot unik berkurang) |
| **Gradien** | $\partial \mathcal{L}/\partial \theta$ per parameter | Training | Ya (satu gradien per bobot unik) |
| **Optimizer state** | Momentum/variance Adam, master weights fp32 | Training | Ya (proporsional terhadap jumlah parameter) |
| **Aktivasi** | Nilai antara per token per layer | Training (disimpan untuk backprop); inference (sementara) | **Tidak langsung** — jumlah layer yang dieksekusi tetap |
| **KV cache** | Vektor key/value token masa lalu per layer | Inference autoregresif | Hanya oleh sharing yang menyasar K/V (MQA/GQA/CLA) |

Selain itu, **hyperparameter** (mis. $L$, $d$, learning rate) adalah konfigurasi yang ditetapkan manusia, bukan nilai yang dipelajari — jangan tertukar dengan parameter.

### 1.3 Alat matematika minimal

- **Parameter lapisan linear.** Lapisan `Linear(in, out)` memiliki $\text{in} \times \text{out}$ bobot, ditambah $\text{out}$ bias jika digunakan. Menghitung parameter model = menjumlahkan semua matriks bobot, bias, dan parameter LayerNorm.
- **Aturan rantai (chain rule).** Jika $\mathcal{L}$ bergantung pada $\theta$ melalui beberapa jalur, gradien total adalah **jumlah** gradien tiap jalur. Ini adalah jantung matematika parameter sharing (Bagian 5, Persamaan 1).
- **Gradient descent.** Pembaruan $\theta \leftarrow \theta - \eta \, \nabla_\theta \mathcal{L}$, dengan $\eta$ learning rate.
- **Notasi bentuk (shape).** Vektor kolom $\in \mathbb{R}^{d}$; matriks $\in \mathbb{R}^{m \times n}$; indeks posisi token $i \in \{1,\dots,s\}$.

### 1.4 Kapasitas, regularisasi, dan inductive bias

Kapasitas model tumbuh dengan jumlah parameter bebas; kapasitas berlebih berisiko *overfitting*, kapasitas kurang berisiko *underfitting*. **Regularisasi** adalah segala modifikasi yang menekan generalization error. Salah satu bentuk regularisasi klasik adalah **parameter tying / parameter sharing**: memaksa dua komponen atau lebih memakai bobot yang sama, sehingga derajat kebebasan berkurang.[^goodfellow2016]

Dua preseden historis (dibahas eksplisit dalam Goodfellow et al., §7.9):[^goodfellow2016]

- **CNN:** kernel konvolusi yang sama digeser ke seluruh lokasi spasial → hemat parameter dan menghasilkan *equivariance* terhadap translasi.
- **RNN:** sel recurrent yang sama diterapkan pada setiap langkah waktu → model memproses sekuens sepanjang apa pun dengan parameter tetap.

**Inductive bias** adalah asumsi struktural yang dibawa arsitektur sebelum melihat data. Sharing antar-waktu pada RNN membawa asumsi "aturan transisi bersifat stasioner"; sharing antar-layer pada Transformer membawa asumsi "transformasi antar-layer dapat berupa penyempurnaan iteratif yang sama" — gagasan yang diformalkan oleh Universal Transformer.[^dehghani2019]

### 1.5 Bagaimana prasyarat ini terhubung ke topik

Parameter sharing pada Transformer adalah penerapan gagasan tying di atas pada **sumbu-sumbu spesifik arsitektur Transformer**: sumbu posisi token, sumbu kedalaman (layer), sumbu head attention, dan sumbu komponen (embedding input vs output). Untuk memahaminya Anda perlu: menghitung parameter per komponen (1.3), membedakan parameter dari aktivasi/KV cache (1.2), dan memahami gradien multi-jalur (1.3–1.4).

---

## 2. Pernyataan Masalah dan Motivasi

### 2.1 Masalah inti: parameter tumbuh along dua sumbu yang mahal

Jumlah parameter Transformer standar (diabaikan bias dan LayerNorm) kira-kira:

$$N \;\approx\; \underbrace{V d}_{\text{embedding}} \;+\; \underbrace{L \cdot 12 d^{2}}_{\text{tumpukan blok}}$$

(blok menyumbang $4d^2$ untuk attention dan $8d^2$ untuk FFN bila $d_{ff}=4d$; lihat Persamaan 2–3). Konsekuensinya:

1. **Memori training meledak.** Dengan resep Adam mixed-precision standar, kebutuhan memori untuk weights + gradien + optimizer states kira-kira **16 byte per parameter** ($2+2+12$).[^rajbhandari2020] Model 7 miliar parameter → sekitar 112 GB hanya untuk status pelatihan, belum aktivasi.
2. **Komunikasi terdistribusi mahal.** Overhead komunikasi pada training terdistribusi proporsional terhadap jumlah parameter — ini motivasi eksplisit ALBERT.[^lan2020]
3. **Deployment terbatas.** Perangkat edge/mobile tidak mampu menampung model besar; checkpoint besar juga mahal untuk disimpan, dikirim, dan di-*serve*.
4. **Menambah kedalaman = menambah parameter.** Pada desain standar, setiap layer baru menambah $\approx 12d^2$ parameter. Kedalaman (yang bermanfaat untuk komposisi representasi) menjadi mahal secara linier.

### 2.2 Masalah kedua: bandwidth KV cache saat decoding

Pada inference autoregresif, setiap token baru harus membaca kembali seluruh tensor key/value masa lalu dari memori. Shazeer menunjukkan bahwa lambatnya decoding inkremental bukan karena FLOPs, melainkan karena **biaya bandwidth memori** untuk memuat tensor K dan V yang besar secara berulang.[^shazeer2019] Ukuran KV cache tumbuh linier terhadap $L$, panjang sekuens $s$, batch $b$, dan jumlah KV head — pada konteks panjang dan batch besar, ini menjadi bottleneck utama (lihat Persamaan 5 dan Contoh 3).

### 2.3 Keterbatasan pendekatan konvensional

| Pendekatan | Mengurangi apa | Keterbatasan |
|---|---|---|
| **Pruning** | Bobot tidak penting | Sparsity tak terstruktur sulit dipercepat di hardware; perlu fine-tuning pemulihan |
| **Quantization** | Byte per parameter | Ortogonal (bisa dikombinasi), tetapi tidak mengurangi jumlah parameter; ada risiko degradasi pada bit sangat rendah |
| **Knowledge distillation** | Ukuran model murid | Butuh model guru, data, dan pelatihan ulang penuh; arsitektur murid harus dirancang sendiri |
| **Gradient checkpointing / reversible layers** | Memori **aktivasi** | Tidak mengurangi parameter sama sekali; menukar memori dengan komputasi tambahan (Reformer memakai reversible layers untuk ini)[^kitaev2020] |
| **Model parallelism** | Beban per perangkat | Total parameter tetap; menambah kompleksitas sistem dan komunikasi |
| **Mixture-of-Experts (MoE)** | Komputasi per token (aktif sebagian) | Justru **menambah** total parameter secara masif; arah desainnya berlawanan dengan sharing[^fedus2022] |

### 2.4 Mengapa parameter sharing diperlukan, dan signifikansi praktisnya

Parameter sharing menyerang masalah pada **level arsitektur**, bukan pasca-pelatihan:

1. **Reduksi eksak jumlah parameter unik** tanpa mengubah jumlah operasi forward — kedalaman boleh tetap $L$, tetapi bobotnya dipakai bersama (ALBERT: konfigurasi setara BERT-large dengan **~18× lebih sedikit parameter**, 18M vs 334M).[^lan2020]
2. **Regularisasi bawaan**: sharing menstabilkan transisi antar-layer dan membantu generalization.[^lan2020]
3. **Prior komputasi iteratif**: model dengan blok bersama dapat diperlakukan sebagai sistem recurrent/iteratif yang mampu generalisasi algoritmik lebih baik; Universal Transformer bahkan Turing-complete di bawah asumsi tertentu.[^dehghani2019]
4. **Mengurangi bandwidth KV cache** secara struktural melalui sharing K/V antar-head dan antar-layer — kunci inference LLM modern.

**Bukti adopsi nyata:** Transformer asli dan GPT-2 mengikat embedding input–output;[^vaswani2017][^hf-gpt2] ALBERT memakai cross-layer sharing penuh;[^lan2020] PaLM memakai Multi-Query Attention;[^chowdhery2022] Llama 2 70B memakai Grouped-Query Attention;[^touvron2023] riset terbaru (CLA, YOCO) memperluas sharing ke antar-layer untuk KV cache.[^brandon2024][^sun2024]

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi formal

> [!note] Definisi: Parameter Sharing (Weight Tying / Parameter Tying)
> **Parameter sharing** adalah kendala arsitektural yang memaksa dua atau lebih "situs pemakaian" (komponen, posisi, layer, atau head) menggunakan **bobot terlatih yang identik secara fisik** — satu tensor yang sama di memori, bukan dua tensor yang kebetulan bernilai sama. Secara formal, jika $\theta_i$ adalah parameter situs ke-$i$ dan $\kappa$ adalah pemetaan ke indeks kanonik, maka $\theta_i = \theta_{\kappa(i)}$ untuk semua $i$ (Bagian 5, Persamaan 1). Ini adalah **hard sharing**; versi lunak (*soft sharing*) hanya memberi penalti $\lVert \theta_i - \theta_j \rVert^2$ tanpa memaksa kesamaan eksak, dan tidak mengurangi jumlah parameter.[^goodfellow2016]

Konsekuensi langsung: jumlah parameter unik turun, memori weights/gradien/optimizer turun, tetapi **jumlah operasi forward tidak berubah** selama jumlah situs pemakaian tetap.

### 3.2 Taksonomi sharing pada Transformer (sumbu sharing)

| Sumbu | Apa yang dibagi | Contoh | Efek utama |
|---|---|---|---|
| **Antar-posisi** (inherent) | $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V$, FFN yang sama untuk semua token | Transformer standar (sudah bawaan)[^vaswani2017] | Parameter tidak tumbuh dengan panjang sekuens |
| **Antar-layer** (cross-layer) | Seluruh blok atau sub-komponen (attention/FFN) | ALBERT (all-shared), Universal Transformer, DEQ, pola SEQUENCE/CYCLE/CYCLE-REV, Subformer | Parameter blok tidak tumbuh dengan kedalaman $L$ |
| **Antar-head** (KV sharing) | Proyeksi K/V dipakai bersama oleh beberapa query head | MQA ($n_{kv}=1$), GQA ($n_{kv}=g$), shared-QK Reformer | KV cache dan bandwidth turun faktor $h/n_{kv}$ |
| **Antar-komponen** (weight tying) | Matriks embedding input = matriks proyeksi output softmax | Transformer asli, GPT-2 | Hemat $Vd$ parameter; regularisasi |
| **Antar-layer untuk KV** | Aktivasi K/V satu layer dipakai layer lain | CLA, YOCO | KV cache turun faktor additional $\approx c$ |
| **Antar-layer untuk adapter** (PEFT) | Matriks adaptasi low-rank dibekukan & dibagi | VeRA | Parameter *trainable* turun drastis saat fine-tuning |

### 3.3 Konsep yang sering tertukar

> [!warning] Lima pembedaan penting
> 1. **Sharing ≠ factorization.** ALBERT memakai *keduanya*: cross-layer sharing (satu blok dipakai $L$ kali) **dan** factorized embedding ($\mathbf{E}$ dipecah menjadi $V\times e$ dan $e\times d$). Factorization adalah dekomposisi low-rank satu matriks menjadi dua matriks lebih kecil — bukan pemakaian ulang bobot yang sama.[^lan2020]
> 2. **Sharing ≠ kompresi KV ala MLA.** Multi-head Latent Attention (DeepSeek-V2) **mengompresi** K/V ke vektor laten low-rank, bukan sekadar memakai head yang sama bersama; ia reported mengurangi KV cache 93,3% dibanding baseline dense 67B mereka.[^deepseek2024]
> 3. **Sharing parameter ≠ sharing aktivasi.** Reversible layers dan gradient checkpointing menghemat memori **aktivasi**, bukan parameter.[^kitaev2020]
> 4. **Sharing ≠ replikasi data-parallel.** Replika model pada data parallelism adalah salinan sinkron untuk throughput; tying adalah kendala struktural di dalam satu model.
> 5. **Sharing ≠ MoE.** MoE menambah parameter dan mengaktifkan subset per token (conditional computation); sharing mengurangi parameter dengan komputasi penuh yang tetap.[^fedus2022]

### 3.4 Terminologi kunci

- **Weight tying / tied embeddings**: kasus khusus sharing antar-komponen (embedding ↔ softmax).[^press2017]
- **All-shared / shared-attention / shared-FFN**: strategi sharing antar-layer (seluruh blok / hanya attention / hanya FFN).[^lan2020]
- **$n_{kv}$**: jumlah head key/value yang distinct; MHA: $n_{kv}=h$, GQA: $n_{kv}=g$, MQA: $n_{kv}=1$.[^ainslie2023][^shazeer2019]
- **KV cache**: penyimpanan aktivasi K/V token masa lalu untuk decoding autoregresif.
- **Uptraining**: pelatihan lanjutan singkat untuk mengonversi checkpoint MHA menjadi MQA/GQA (±5% komputasi pretraining awal pada resep GQA).[^ainslie2023]
- **Adaptive Computation Time (ACT)**: mekanisme halting dinamis per posisi (Graves), dipakai Universal Transformer untuk menentukan jumlah iterasi sharing.[^graves2016][^dehghani2019]
- **Fixed point / equilibrium**: keadaan $z^\ast = f_\theta(z^\ast, x)$;极限 dari sharing antar-layer tak hingga (DEQ).[^bai2019]

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Sharing antar-posisi: Transformer sudah "sharing" sejak lahir

Poin fundamental yang sering terlewat: **FFN Transformer diterapkan ke setiap posisi secara terpisah dan identik**. Vaswani et al. menyatakan bahwa transformasi linear FFN sama across positions tetapi berbeda antar-layer, dan menyamakannya dengan "dua konvolusi dengan kernel size 1".[^vaswani2017] Proyeksi attention $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ juga diterapkan ke semua posisi dengan bobot yang sama.

**Ilustrasi mini.** Misalkan $\mathbf{W} = \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix}$, token posisi 1 punya $x_1=(1,1)^\top$ dan posisi 2 punya $x_2=(2,3)^\top$. Maka $\mathbf{W}x_1=(1,2)^\top$ dan $\mathbf{W}x_2=(2,6)^\top$: **bobot sama, input berbeda, output berbeda**. Inilah sharing antar-posisi — analog kernel CNN yang digeser, atau sel RNN yang dipakai berulang. Tanpa informasi posisi, self-attention bersifat *permutation-equivariant*; positional encoding memecah simetri ini agar urutan token bermakna.[^vaswani2017]

Ketika literatur menyebut "parameter sharing pada Transformer", yang dimaksud hampir selalu adalah sharing pada sumbu **lain**: layer, head, atau komponen.

### 4.2 Weight tying: embedding input ↔ proyeksi output

**Mekanisme.** Model bahasa memiliki dua matriks besar berbentuk sama: embedding input $\mathbf{E} \in \mathbb{R}^{V \times d}$ (lookup baris ke-token) dan matriks proyeksi pre-softmax $\mathbf{W}_{out} \in \mathbb{R}^{V \times d}$ (logits $z = \mathbf{W}_{out} h$). *Tying* menetapkan $\mathbf{W}_{out} = \mathbf{E}$ — satu matriks dipakai dua kali.[^vaswani2017][^press2017]

**Fakta dan temuan terverifikasi:**
- Transformer asli membagi matriks yang sama antara **kedua lapisan embedding (encoder & decoder) dan transformasi linear pre-softmax**, dengan bobot embedding dikali $\sqrt{d_{model}}$ saat lookup.[^vaswani2017]
- Press & Wolf menunjukkan matriks output adalah word embedding yang valid, merekomendasikan tying, menganalisis aturan update-nya, dan melaporkan penurunan perplexity signifikan serta model translasi yang menyusut **hingga kurang dari setengah ukuran semula tanpa merusak performa**.[^press2017]
- Inan et al. menurunkan tying dari kerangka teori loss untuk language modeling.[^inan2017]
- Implementasi GPT-2 (`GPT2LMHeadModel`) mendokumentasikan kepala LM sebagai "linear layer with weights tied to the input embeddings".[^hf-gpt2]

**Mengapa masuk akal?** Baris $\mathbf{E}[t]$ merepresentasikan makna token $t$; logit token $t$ adalah kesesuaian hidden state dengan makna token tersebut ($z_t = \mathbf{E}[t] \cdot h$). Representasi "apa itu token $t$" dan "bagaimana mengenali token $t$" secara semantik adalah objek yang sama. Tying juga membuat setiap baris embedding menerima sinyal gradien dari **kedua jalur** (input dan output) pada setiap langkah — embedding token langka pun mendapat update dari jalur output.[^press2017]

**Syarat valid:** vocabulary input dan output harus sama (atau dipetakan ke ruang yang sama) dan dimensinya harus $d$. Pada encoder–decoder dengan vocabulary sumber/target berbeda, tying penuh tidak langsung berlaku (Transformer asli memakai vocabulary BPE bersama sumber–target).[^vaswani2017]

### 4.3 Cross-layer parameter sharing

#### 4.3.1 Full-block sharing: ALBERT dan Universal Transformer

**ALBERT** menetapkan default **all-shared**: seluruh parameter blok (attention **dan** FFN) dibagi ke semua $L$ layer; parameter tidak tumbuh dengan kedalaman.[^lan2020] Digabung dengan factorized embedding ($e=128$), ALBERT-base hanya ~12M parameter. ALBERT juga melaporkan bahwa sharing **menstabilkan** transisi antar-layer (jarak L2 dan cosine similarity input–output per layer jauh lebih mulus daripada BERT), dan bertindak sebagai regularisasi. Menariknya, embedding antar-layer ALBERT **berosilasi, tidak konvergen ke titik tetap** — berbeda dari klaim equilibrium DEQ.[^lan2020]

**Universal Transformer (UT)** menerapkan blok yang sama secara **recurrent sepanjang kedalaman**, paralel antar-posisi, ditambah: (a) *coordinate/depth embedding* agar iterasi ke-$t$ dapat dibedakan, dan (b) **ACT** — mekanisme halting dinamis per posisi yang menentukan berapa iterasi tiap token. UT mengungguli Transformer standar pada tugas algoritmik dan LAMBADA, serta +0,9 BLEU pada WMT14 En–De; di bawah asumsi tertentu UT Turing-complete.[^dehghani2019][^graves2016]

**Deep Equilibrium Models (DEQ)** adalah极限 konseptualnya: alih-alih $L$ iterasi, cari langsung titik tetap $z^\ast = f_\theta(z^\ast, x)$ dengan root-finding; backpropagasi melalui **implicit differentiation** tanpa menyimpan aktivasi antara — model weight-tied berkedalaman "tak hingga" dengan memori aktivasi konstan.[^bai2019]

#### 4.3.2 Sharing parsial: attention-only vs FFN-only

Tidak semua komponen sama "amannya" untuk dibagi. Ablasi ALBERT (konfigurasi base, skor rata-rata downstream; Tabel 4 paper):[^lan2020]

| Strategi ($e=128$) | Parameter | Avg |
|---|---|---|
| not-shared (gaya BERT, embedding tetap terfaktorisasi) | 89M | 81,6 |
| shared-attention (hanya attention dibagi) | 64M | 81,7 |
| shared-FFN (hanya FFN dibagi) | 38M | 80,2 |
| all-shared (ALBERT) | 12M | 80,1 |

Interpretasi: pada setting ini, **mayoritas penurunan kualitas berasal dari sharing FFN**, sedangkan sharing attention saja hampir tanpa penurunan. Dengan $e=768$, penurunan all-shared lebih besar (−2,5 Avg) daripada dengan $e=128$ (−1,5 Avg). Ini menunjukkan interaksi antara factorization dan sharing, dan bahwa "share apa" adalah keputusan desain yang bernuansa, bukan biner.

#### 4.3.3 Pola penugasan: SEQUENCE, CYCLE, CYCLE (REV)

Takase & Kiyono me-relaksasi all-shared menjadi pola penugasan $M$ set parameter ke $L$ layer, dan mengusulkan tiga strategi: **SEQUENCE, CYCLE, CYCLE (REV)**; strategi mereka efisien dalam ukuran parameter **dan waktu komputasi**, serta tetap efektif pada rezim data besar (WMT).[^takase2023] Ilustrasi pola untuk $L=6$, $M=3$:

```text
SEQUENCE    : θ1 θ1 θ2 θ2 θ3 θ3   (setiap set dipakai berurutan)
CYCLE       : θ1 θ2 θ3 θ1 θ2 θ3   (set diulang secara siklik)
CYCLE (REV) : θ1 θ2 θ3 θ3 θ2 θ1   (siklus lalu cermin)
```

Pola siklik menjaga "keragaman transformasi" antar-layer bertetangga sambil tetap membagi bobot; paper melaporkan variasi performa bergantung arsitektur (a.l. perilaku pada Post-LN).[^takase2023]

**Subformer** (generative Transformer: LM, translasi, summarization) memakai **sandwich-style sharing**: layer-layer tengah suatu blok dibagi, tetapi **layer pertama dan terakhir dibiarkan independen**, sehingga bagian "masuk" dan "keluar" tumpukan tetap ekspresif; dilaporkan reduksi parameter 25–70% dengan performa kompetitif.[^reid2021]

**One Wide Feedforward** membawa gagasan ke ekstrem komponen: FFN sangat redundan; satu FFN **lebar** yang dibagi across layer encoder, dengan FFN decoder dihapus, hanya menurunkan akurasi secara modest pada model translasi.[^pires2023]

#### 4.3.4 Memecah simetri kedalaman

Jika blok identik dijalankan berulang tanpa penanda kedalaman, model kehilangan cara membedakan "iterasi ke-2" dari "ke-5". Solusi praktis: **depth/time embedding** (UT), mempertahankan LayerNorm atau komponen kecil per-layer tetap independen (varian parsial), atau pola penugasan siklik. ALBERT sendiri membagi semuanya dan tetap bekerja baik, dengan dinamika antar-layer yang mulus.[^lan2020][^dehghani2019]

### 4.4 Sharing antar-head: MQA, GQA, dan shared-QK

**Baseline MHA.** Setiap head $i$ memiliki $\mathbf{W}_Q^{(i)}, \mathbf{W}_K^{(i)}, \mathbf{W}_V^{(i)}$; jumlah KV head $n_{kv} = h$. KV cache menyimpan $h$ pasang vektor K/V per token per layer.

**Multi-Query Attention (MQA).** Semua query head memakai **satu** pasang proyeksi K/V bersama ($n_{kv}=1$). Motivasinya murni inference: tensor K/V yang dibaca berulang saat decoding menyusut faktor $h$, sehingga kebutuhan bandwidth memori turun drastis; kualitas hanya terdegradasi minor.[^shazeer2019] Parameter proyeksi K+V turun dari $2d^2$ menjadi $2d\,d_h$. Dipakai antara lain oleh PaLM.[^chowdhery2022]

**Grouped-Query Attention (GQA).** Jalan tengah: $h$ query head dibagi ke $g$ grup; tiap grup memakai satu pasang K/V ($n_{kv}=g$, dengan $1 < g < h$). GQA mencapai kualitas **mendekati MHA** dengan kecepatan **mendekati MQA**. Resep praktisnya: konversi checkpoint MHA yang sudah ada (proyeksi KV digabung per grup) lalu **uptraining hanya ±5% dari komputasi pretraining awal** — tidak perlu melatih model terpisah dari nol.[^ainslie2023] Llama 2 70B memakai GQA (8 KV head untuk 64 query head).[^touvron2023]

**Shared-QK (Reformer).** Bentuk sharing lain pada sumbu head: proyeksi query dan key dibuat sama ($\mathbf{W}_Q=\mathbf{W}_K$, dengan normalisasi yang membedakan keduanya); eksperimen Reformer menunjukkan sharing Q–K tidak merusak akurasi secara berarti. Catatan: LSH attention dan reversible layers pada Reformer adalah teknik efisiensi **komputasi/aktivasi**, bukan sharing parameter.[^kitaev2020]

### 4.5 Sharing KV antar-layer: CLA dan YOCO

**Cross-Layer Attention (CLA).** MQA/GQA membagi K/V antar-head **di dalam** satu layer; CLA melangkah lebih jauh dengan membagi head K/V **antar-layer berdekatan** — hanya sebagian layer yang menghitung K/V, layer lain memakai ulang. Pada eksperimen model 1B dan 3B yang dilatih dari nol, CLA memberi reduksi KV cache **2× tambahan** di atas MQA dengan akurasi hampir sama, sebuah Pareto improvement pada trade-off memori/akurasi.[^brandon2024]

**YOCO (You Only Cache Once).** Arsitektur decoder–decoder: paruh pertama (*self-decoder*) menghasilkan **satu KV cache global**; paruh kedua (*cross-decoder*) melakukan cross-attention ke cache global tersebut — KV hanya di-cache sekali untuk seluruh model.[^sun2024]

**Pembeda terkait — MLA.** Multi-head Latent Attention (DeepSeek-V2) mengompresi K/V ke laten low-rank bersama; ini **kompresi**, bukan tying murni, tetapi bertujuan sama (KV cache kecil) dan dilaporkan mengurangi KV cache 93,3% dibanding baseline dense 67B mereka.[^deepseek2024]

### 4.6 Dinamika pelatihan dengan bobot bersama

1. **Gradien terakumulasi.** Bobot bersama menerima **jumlah** gradien dari semua situs pemakaian (Persamaan 1). Jika $L$ situs memberi kontribusi searah, magnitudo gradien efektif membesar $\approx L\times$; langkah efektif $\eta \cdot g$ ikut membesar. Implikasi praktis: penyetelan learning rate/warmup dan clipping perlu diperhatikan; ini analisis umum dari aturan rantai, bukan klaim resep universal.
2. **Interferensi gradien.** Kontribusi antar-situs bisa saling menguatkan atau meniadakan; bobot bersama harus menjadi transformasi yang "baik untuk semua konteks" — persis efek regularisasi yang dilaporkan ALBERT (transisi lebih mulus, training stabil).[^lan2020]
3. **Kapasitas vs kedalaman terpisah.** Sharing memutus ikatan "dalam = besar": model bisa dalam secara komputasi namun kecil secara parameter. Risiko: *underfitting* bila kapasitas bersama terlalu kecil (lihat penurunan Avg all-shared pada 4.3.2).
4. **FLOPs tidak turun, wall-clock bisa turun.** Cross-layer sharing dan weight tying tidak mengurangi jumlah operasi forward. Namun wall-clock training dapat membaik karena komunikasi gradien/parameter berkurang (ALBERT-large reported ~1,7× throughput data lebih cepat pada jumlah TPU yang sama). Sebaliknya, ALBERT-xxlarge ~3× **lebih lambat** karena $d=4096$ memperbesar komputasi — bukti bahwa **jumlah parameter ≠ biaya komputasi**.[^lan2020] Takase & Kiyono juga melaporkan strategi mereka efisien dalam waktu komputasi dibanding all-shared.[^takase2023] MQA/GQA mengurangi sedikit FLOPs proyeksi K/V dan sangat mengurangi pembacaan memori saat decoding.[^shazeer2019][^ainslie2023]

### 4.7 Sharing pada parameter-efficient fine-tuning (PEFT)

**VeRA** membekukan **sepasang matriks acak yang sama untuk semua layer** yang diadaptasi, dan hanya melatih vektor penskala kecil per layer — mengurangi parameter trainable ~10× dibanding LoRA dengan performa sebanding.[^kopiczko2024] Ini menunjukkan prinsip sharing juga berlaku pada ruang adaptasi, bukan hanya arsitektur dasar.

### 4.8 Keunggulan, keterbatasan, dan panduan praktis

| Aspek | Keunggulan | Keterbatasan / risiko |
|---|---|---|
| Memori parameter | Turun eksak (faktor $\approx L$ untuk bodi model; $Vd$ untuk tying) | Tidak mengurangi aktivasi training (kecuali DEQ) |
| Komputasi | Tidak bertambah; wall-clock bisa membaik via komunikasi | Tidak turun untuk cross-layer sharing; model bisa tetap lambat |
| Kualitas | Regularisasi; tying sering improves perplexity | All-sharing dapat menurunkan kualitas (terutama FFN); MQA degradasi minor |
| Inference | KV sharing memangkas bandwidth & cache | Perlu uptraining (GQA) atau desain dari awal (CLA) |
| Fleksibilitas | Kedalaman bebas parameter | Simetri kedalaman perlu dipecah; ekspresivitas per-layer berkurang |

**Panduan memilih:**
- Ingin checkpoint kecil untuk deployment/pretraining hemat memori → **cross-layer sharing + factorized embedding** (gaya ALBERT), atau pola CYCLE bila all-shared terlalu agresif.
- Model bahasa dengan vocabulary besar → **weight tying** hampir selalu menguntungkan.[^press2017]
- Decoding LLM lambat karena KV cache → **GQA** (kualitas mendekati MHA, konversi murah dari checkpoint MHA), **MQA** bila agresif, **CLA/YOCO** untuk reduksi antar-layer, **MLA** bila terbuka pada kompresi laten.
- Fine-tuning banyak tugas dengan budget kecil → **adapter bersama** (gaya VeRA).

---

## 5. Formulasi Matematis

### 5.0 Tabel notasi global

| Simbol | Makna | Satuan/tipe |
|---|---|---|
| $L$ | jumlah layer/blok yang dieksekusi | integer |
| $L_{kv}$ | jumlah layer yang **menghasilkan** KV distinct | integer |
| $d$ | dimensi model (`d_model`) | integer |
| $d_{ff}$ | dimensi dalam FFN (umumnya $4d$) | integer |
| $h$ | jumlah query head | integer |
| $d_h$ | dimensi per head, $d_h = d/h$ | integer |
| $n_{kv}$ | jumlah KV head distinct | integer |
| $g$ | jumlah grup GQA ($n_{kv}=g$) | integer |
| $V$ | ukuran vocabulary | integer |
| $e$ | dimensi embedding terfaktorisasi (ALBERT; paper menulis $E$) | integer |
| $s$ | panjang sekuens (jumlah token di cache) | integer |
| $b$ | batch size | integer |
| $p$ | byte per elemen numerik (2 untuk fp16/bf16, 4 untuk fp32) | byte |
| $N$ | jumlah parameter unik | integer |
| $\theta$ | parameter generik (skalar/vektor/matriks) | real |
| $\eta$ | learning rate | real positif |
| $\mathcal{L}$ | fungsi loss | real |
| $\mathbf{E}$ | matriks embedding $\in \mathbb{R}^{V \times d}$ | matriks |
| $h$ (vektor, konteks jelas) | hidden state $\in \mathbb{R}^{d}$; ditulis $\mathbf{h}$ bila perlu dibedakan dari jumlah head | vektor |

### 5.1 Persamaan 1 — Kendala tying dan aturan jumlah gradien

$$\theta_i = \theta_{\kappa(i)} \quad \forall i \in \{1,\dots,M\}, \qquad \frac{\partial \mathcal{L}}{\partial \theta_k} \;=\; \sum_{i:\,\kappa(i)=k} \frac{\partial \mathcal{L}}{\partial \theta_i}$$

- **Simbol:** $M$ = jumlah situs pemakaian; $\kappa:\{1,\dots,M\}\to\{1,\dots,K\}$ = pemetaan tying ke $K$ parameter kanonik ($K \le M$); $\theta_k$ = parameter kanonik ke-$k$; $\partial\mathcal{L}/\partial\theta_i$ = gradien "seolah-olah situs $i$ punya bobot sendiri" (dihitung backprop lokal situs tersebut).
- **Cara membaca:** "Parameter setiap situs $i$ sama dengan parameter kanonik $\kappa(i)$; gradien loss terhadap parameter kanonik $k$ sama dengan jumlah gradien seluruh situs yang dipetakan ke $k$."
- **Intuisi:** satu bobot memikul tanggung jawab semua pemakaiannya; sinyal belajar dari semua situs dijumlahkan. Turunan: pandang $\theta_i$ sebagai salinan virtual, lalu terapkan aturan rantai multi-jalur.
- **Asumsi/validitas:** hard tying eksak; $\mathcal{L}$ terdiferensiasi terhadap parameter; berlaku untuk semua varian (layer, head, komponen). Inilah sebabnya autograd framework "otomatis benar" untuk tied weights — ia mengakumulasi kontribusi.
- **Peran:** fondasi seluruh topik; menjelaskan efek regularisasi, isu skala learning rate (4.6), dan gradien dua jalur weight tying (5.4).

### 5.2 Persamaan 2 — Parameter satu blok Transformer (encoder-style, Pre/Post-LN)

$$P_{\text{blok}} \;=\; \underbrace{4d^{2}}_{\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V,\mathbf{W}_O} \;+\; \underbrace{2\,d\,d_{ff}}_{\text{FFN}} \;+\; \underbrace{d_{ff} + 9d}_{\text{bias} + \text{LayerNorm}} \;\;\xrightarrow{\;d_{ff}=4d\;}\;\; 12d^{2} + 13d \;\approx\; 12d^{2}$$

- **Simbol:** $4d^2$ = empat matriks proyeksi attention berukuran $d\times d$ (setara gabungan seluruh head karena $h \cdot d_h = d$); $2 d\, d_{ff}$ = dua matriks FFN; $d_{ff}+9d$ = bias FFN ($d_{ff}+d$), bias attention ($4d$), dan dua LayerNorm masing-masing $\gamma,\beta \in \mathbb{R}^d$ ($4d$).
- **Cara membaca:** "Parameter satu blok sama dengan empat $d$ kuadrat plus dua $d$ kali $d_{ff}$, ditambah suku orde-$d$ dari bias dan LayerNorm; untuk $d_{ff}=4d$ mendekati dua belas $d$ kuadrat."
- **Intuisi:** biaya parameter blok didominasi suku kuadratik $d$; komponen orde-$d$ dapat diabaikan untuk estimasi kasar.
- **Asumsi:** MHA standar ($n_{kv}=h$), satu FFN, dua LayerNorm, residual tanpa parameter. Blok **decoder dengan cross-attention** menambah $4d^2 + 4d$ (proyeksi + bias) dan satu LayerNorm ($2d$). GQA/MQA mengubah suku $4d^2$ menjadi $(2 + 2 n_{kv}/h)\,d^2$.
- **Peran:** batu bata untuk semua perhitungan parameter di Bagian 7 dan asesmen.

### 5.3 Persamaan 3 — Parameter total: standar vs sharing vs ALBERT

$$N_{\text{std}} \approx Vd + 12Ld^{2}, \qquad N_{\text{shared}} \approx Vd + 12d^{2}, \qquad N_{\text{ALBERT}} \approx Ve + ed + 12d^{2}$$

- **Simbol:** $Vd$ = embedding token; $12Ld^2$ = $L$ blok independen; $12d^2$ = **satu** blok bersama; $Ve + ed$ = embedding terfaktorisasi (lookup $V\times e$, proyeksi $e\times d$).
- **Cara membaca:** "Model standar menyimpan embedding $Vd$ ditambah dua belas $L$ $d$ kuadrat; model all-shared menyimpan embedding yang sama ditambah hanya dua belas $d$ kuadrat; ALBERT mengganti $Vd$ dengan $Ve$ plus $ed$."
- **Intuisi:** sharing memangkas suku yang tumbuh dengan $L$ menjadi konstan; factorization memangkas suku yang tumbuh dengan $V\!\cdot\!d$ menjadi $V\!\cdot\!e$ (dengan $e \ll d$). Rasio bodi model $\approx L$.
- **Asumsi:** mengabaikan bias/LN/positional embedding/kepala tugas; output head diasumsikan tied atau tidak dihitung (jika untied, tambah $Vd$). Embedding factorization ALBERT: $\mathcal{O}(V\!\times\!H) \to \mathcal{O}(V\!\times\!E + E\!\times\!H)$.[^lan2020]
- **Peran:** menjelaskan secara kuantitatif mengapa ALBERT-base ~12M vs BERT-base ~110M (Contoh 1).

### 5.4 Persamaan 4 — Weight tying embedding–softmax

$$\mathbf{x}_t = \sqrt{d}\;\mathbf{E}[t], \qquad z = \mathbf{E}\,\mathbf{h}, \qquad \hat{p}(y \mid x) = \mathrm{softmax}(z), \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{E}} = \Big(\frac{\partial \mathcal{L}}{\partial \mathbf{E}}\Big)_{\!\text{jalur input}} + \Big(\frac{\partial \mathcal{L}}{\partial \mathbf{E}}\Big)_{\!\text{jalur output}}$$

- **Simbol:** $\mathbf{E}[t]$ = baris ke-$t$ (embedding token $t$); $\sqrt{d}$ = faktor skala lookup khas Transformer asli; $\mathbf{h}\in\mathbb{R}^d$ = hidden state posisi terakhir; $z\in\mathbb{R}^V$ = logits; $\hat p$ = distribusi prediksi token.
- **Cara membaca:** "Embedding token adalah baris $\mathbf{E}$ dikali akar $d$; logits adalah $\mathbf{E}$ dikali hidden state; gradien $\mathbf{E}$ adalah jumlah kontribusi jalur input dan jalur output."
- **Intuisi:** logit token $t$ = produk titik antara hidden state dan embedding token $t$ — kesamaan semantik. Satu matriks, dua peran; gradiennya kasus khusus Persamaan 1 dengan $M=2$ (atau 3 pada encoder–decoder tying penuh).
- **Asumsi:** vocabulary input=output, dimensi cocok; skala $\sqrt{d}$ adalah konvensi Vaswani et al. (bukan keharusan universal).[^vaswani2017]
- **Peran:** formalisasi teknik tying paling tua dan paling luas dipakai; dasar Contoh 2.

### 5.5 Persamaan 5 — Ukuran KV cache dan faktor reduksi sharing

$$M_{\text{KV}} \;=\; 2 \cdot b \cdot s \cdot L_{kv} \cdot n_{kv} \cdot d_h \cdot p \quad \text{byte}$$

- **Simbol:** faktor $2$ = tensor K **dan** V; $b$ batch; $s$ token tersimpan; $L_{kv}$ layer penghasil KV distinct; $n_{kv}$ KV head; $d_h$ dimensi per head; $p$ byte/elemen.
- **Cara membaca:** "Ukuran KV cache sama dengan dua kali batch kali panjang sekuens kali jumlah layer KV kali jumlah KV head kali dimensi head kali byte per elemen."
- **Intuisi dan konsekuensi:** MHA: $n_{kv}=h$, $L_{kv}=L$. GQA: $n_{kv}=g$ → cache $\div\, h/g$. MQA: $n_{kv}=1$ → cache $\div\, h$. CLA-$c$ (KV diproduksi tiap $c$ layer): $L_{kv}=L/c$ → cache tambahan $\div\, c$. Faktor-faktor ini **berkalian** (GQA-8 + CLA-2 pada model $h=32$: $\div 4 \times \div 2 = \div 8$).[^shazeer2019][^ainslie2023][^brandon2024]
- **Asumsi:** decoder autoregresif, cache dense tanpa kuantisasi/paging, $d_h$ seragam; YOCO ekstremnya membuat $L_{kv}$ efektif = bagian self-decoder saja (satu cache global).[^sun2024]
- **Peran:** persamaan kunci efisiensi inference; dasar Contoh 3 dan soal numerik asesmen.

### 5.6 Persamaan 6 — Sharing sebagai rekurensi kedalaman (UT) dan titik tetap (DEQ)

$$\mathbf{h}^{(t)} = f_\theta\!\big(\mathbf{h}^{(t-1)},\, t\big), \quad t=1,\dots,T \qquad\text{(UT: } \theta \text{ sama untuk semua } t\text{)}$$

$$z^\ast = f_\theta(z^\ast, x), \qquad \frac{\partial \mathcal{L}}{\partial \theta} \;=\; \frac{\partial \mathcal{L}}{\partial z^\ast}\,\big(I - J_{f_\theta}(z^\ast)\big)^{-1}\,\frac{\partial f_\theta(z^\ast, x)}{\partial \theta}$$

- **Simbol:** $\mathbf{h}^{(t)}$ = state setelah iterasi ke-$t$; $f_\theta$ = blok bersama (self-attention + FFN) berparameter $\theta$; $t$ = indeks kedalaman/waktu (dapat disuntikkan sebagai embedding); $T$ = jumlah iterasi (UT: bisa dinamis via ACT); $z^\ast$ = titik tetap; $J_{f_\theta}(z^\ast)$ = Jacobian $f$ terhadap $z$ di titik tetap; $I$ = matriks identitas.
- **Cara membaca:** "State iterasi ke-$t$ adalah fungsi blok yang sama atas state sebelumnya dan indeks iterasi; DEQ mencari state yang tidak berubah lagi oleh $f$; gradien terhadap $\theta$ diperoleh dengan mengalikan gradien output, invers dari identitas minus Jacobian, dan turunan parsial $f$ terhadap $\theta$."
- **Intuisi:** sharing antar-layer = menerapkan "penyempurna representasi" yang sama berulang kali (prior komputasi iteratif). DEQ melompat langsung ke hasil akhir iterasi tak hingga; implicit function theorem memberi gradien **tanpa membuka gulungan iterasi**, sehingga memori aktivasi konstan terhadap kedalaman.[^bai2019]
- **Asumsi/validitas:** iterasi konvergen ke titik tetap (mis. $f$ kontraktif di sekitar $z^\ast$); $(I - J)$ invertible; formula gradien DEQ adalah hasil implicit differentiation pada persamaan $z^\ast - f_\theta(z^\ast,x)=0$. UT tidak mensyaratkan konvergensi (jumlah iterasi berhingga/ACT); ALBERT bahkan mengamati osilasi, bukan konvergensi.[^lan2020]
- **Peran:** menghubungkan parameter sharing dengan teori sistem dinamis dan komputasi adaptif — sisi paling "advanced" dari topik.

### 5.7 Persamaan 7 — Memori pelatihan dan mengapa reduksi parameter berlipat ganda

$$M_{\text{train}} \;\approx\; \underbrace{2N}_{\text{weights fp16}} + \underbrace{2N}_{\text{gradien fp16}} + \underbrace{12N}_{\text{Adam: master fp32 + momentum + variance}} \;=\; 16N \ \text{byte}$$

- **Simbol:** $N$ parameter unik; koefisien byte per parameter sesuai resep mixed-precision Adam standar yang dianalisis ZeRO.[^rajbhandari2020]
- **Cara membaca:** "Memori status pelatihan kira-kira enam belas byte per parameter: dua untuk weights, dua untuk gradien, dua belas untuk optimizer states."
- **Intuisi:** setiap parameter yang dihemat oleh sharing menghemat **16 byte** memori training (bukan hanya 2–4 byte checkpoint). Untuk $N=7\times 10^9$: $16N = 112$ GB.
- **Asumsi:** Adam mixed-precision tanpa sharding/offload; resep lain (SGD, 8-bit Adam, ZeRO) mengubah konstanta, bukan prinsipnya.
- **Peran:** mengkuantifikasi motivasi Bagian 2 dan menunjukkan leverage ekonomi dari sharing.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Taksonomi parameter sharing

```mermaid
flowchart TD
    A["Parameter Sharing pada Transformer"] --> B["Antar-posisi (inherent)"]
    A --> C["Antar-layer (cross-layer)"]
    A --> D["Antar-head: KV sharing"]
    A --> E["Antar-komponen: weight tying"]
    A --> F["Antar-layer: KV sharing"]
    B --> B1["W_Q, W_K, W_V, FFN sama untuk semua token"]
    C --> C1["Full-block: ALBERT, Universal Transformer, DEQ"]
    C --> C2["Parsial: shared-attention / shared-FFN"]
    C --> C3["Pola: SEQUENCE, CYCLE, CYCLE-REV, sandwich"]
    D --> D1["MQA: n_kv = 1"]
    D --> D2["GQA: n_kv = g"]
    D --> D3["Shared-QK: W_Q = W_K (Reformer)"]
    E --> E1["Embedding input = matriks softmax output"]
    F --> F1["CLA: KV dipakai bersama antar-layer berdekatan"]
    F --> F2["YOCO: satu KV cache global"]
```

**Penjelasan.** Akar adalah konsep tying; cabang-cabangnya adalah **sumbu** sharing (3.2). Perhatikan dua cabang berbeda yang sama-sama menyangkut KV: cabang *antar-head* mengubah $n_{kv}$ (di dalam layer), cabang *antar-layer KV* mengubah $L_{kv}$ (antar layer). Keduanya berkalian pada Persamaan 5. Cabang antar-posisi ditandai *inherent* karena sudah ada di Transformer standar.

### 6.2 Kedalaman tanpa sharing vs dengan sharing

```mermaid
flowchart LR
    subgraph S1["Tanpa sharing: L blok independen"]
        X0["Embedding"] --> B1["Blok 1 (theta 1)"] --> B2["Blok 2 (theta 2)"] --> B3["..."] --> BL["Blok L (theta L)"] --> Y1["Output"]
    end
    subgraph S2["Dengan sharing: satu blok theta dipakai L kali"]
        X1["Embedding"] --> BS["Blok bersama (theta)"]
        BS -->|"diulang L kali (recurrent depth)"| BS
        BS --> Y2["Output"]
    end
```

**Penjelasan.** Kedua sisi mengeksekusi **jumlah operasi yang sama** ($L$ kali blok). Sisi kiri menyimpan $L$ set parameter ($\approx 12Ld^2$); sisi kanan menyimpan satu set ($\approx 12d^2$) — panah loop merepresentasikan pemakaian ulang bobot yang sama, persis rekurensi UT (Persamaan 6). Aktivasi per iterasi tetap berbeda; yang identik adalah bobotnya.

### 6.3 MHA vs GQA vs MQA

```mermaid
flowchart TD
    subgraph MHA["MHA: n_kv = h"]
        Q1["Q head 1"] --> H1["Attention head 1"]
        K1["K/V head 1"] --> H1
        Q2["Q head 2"] --> H2["Attention head 2"]
        K2["K/V head 2"] --> H2
        QH["Q head h"] --> HH["Attention head h"]
        KH["K/V head h"] --> HH
    end
    subgraph GQA["GQA: contoh h = 4, g = 2"]
        GQ1["Q head 1 dan 2"] --> GH1["Grup 1"]
        GK1["K/V bersama 1"] --> GH1
        GQ2["Q head 3 dan 4"] --> GH2["Grup 2"]
        GK2["K/V bersama 2"] --> GH2
    end
    subgraph MQA["MQA: n_kv = 1"]
        MQ["Q head 1 ... h"] --> MH["Semua head"]
        MK["K/V tunggal bersama"] --> MH
    end
```

**Penjelasan.** Query head tetap banyak dan independen di ketiga varian; yang berubah adalah **berapa banyak pasang K/V distinct**. MHA menyimpan $h$ pasang per token per layer; GQA menyimpan $g$; MQA menyimpan 1. Karena KV cache = yang dibaca berulang saat decoding, pengurangan ini langsung memangkas bandwidth (Persamaan 5).[^shazeer2019][^ainslie2023]

### 6.4 Alur data weight tying

```mermaid
flowchart LR
    T["Token id t"] --> E["Matriks embedding E (V x d)"]
    E -->|"baris ke-t, dikali akar d"| X["x = embedding token"]
    X --> TR["L blok Transformer"]
    TR --> H["Hidden state h (d)"]
    H --> Z["Logits z = E h (V)"]
    E -.->|"bobot yang sama (tied)"| Z
    Z --> P["softmax: distribusi token berikutnya"]
```

**Penjelasan.** Matriks $\mathbf{E}$ muncul di **dua** tempat: sebagai lookup input (panah solid) dan sebagai proyeksi logits (panah putus-putus = bobot yang sama, bukan salinan). Saat backprop, gradien mengalir ke $\mathbf{E}$ dari kedua jalur dan dijumlahkan (Persamaan 4). Hemat $Vd$ parameter; pada model vocabulary besar ini bisa puluhan juta parameter (Contoh 2).

### 6.5 Akumulasi gradien pada bobot bersama

```mermaid
flowchart TD
    L1["Situs pemakaian 1: gradien g1"] --> SUM["g_total = g1 + g2 + ... + gL"]
    L2["Situs pemakaian 2: gradien g2"] --> SUM
    LL["Situs pemakaian L: gradien gL"] --> SUM
    SUM --> UPD["theta baru = theta - eta x g_total"]
    UPD -.->|"bobot terbaru dipakai lagi di semua situs"| L1
```

**Penjelasan.** Setiap situs pemakaian menyumbang gradien (dihitung backprop lokal); semuanya dijumlahkan menjadi satu update untuk satu bobot (Persamaan 1). Panah putus-putus menutup loop: bobot hasil update langsung dipakai semua situs pada langkah berikutnya. Inilah mekanisme yang membuat sharing terasa seperti "melatih satu transformasi dengan $L$ kali lipat sinyal" — sekaligus alasan mengapa skala learning rate perlu diperhatikan (4.6).

---

## 7. Contoh Numerik dan Ilustrasi Praktis

### 7.1 Contoh 1 — BERT-base vs ALBERT-base: menghitung parameter langkah demi langkah

**Setup.** BERT-base: $L=12$, $d=768$, $d_{ff}=3072$, $V=30522$, posisi maksimum 512, token-type 2. ALBERT-base: $L=12$ (all-shared), $d=768$, $d_{ff}=3072$, $V=30000$, $e=128$.[^devlin2019][^lan2020]

**Langkah 1 — Parameter satu blok (Persamaan 2, dengan bias & LayerNorm):**

| Komponen | Perhitungan | Hasil |
|---|---|---|
| Attention $4(d^2+d)$ | $4 \times (768^2 + 768) = 4 \times 590{,}592$ | 2.362.368 |
| FFN | $(768{\cdot}3072 + 3072) + (3072{\cdot}768 + 768)$ | 4.722.432 |
| 2 LayerNorm | $2 \times 2 \times 768$ | 3.072 |
| **Total per blok** | | **7.087.872** |

**Langkah 2 — BERT-base (12 blok independen):**
- Blok: $12 \times 7.087.872 = 85.054.464$.
- Embedding: word $30522{\times}768 = 23.440.896$; posisi $512{\times}768 = 393.216$; token-type $2{\times}768 = 1.536$; LayerNorm embedding $1.536$ → total **23.837.184**.
- **Total bodi encoder = 108.891.648 ≈ 108,9M.** (+ pooler $768^2+768 = 590.592$ → ≈109,5M; kepala MLM/NSP menambah sisanya sehingga literatur melaporkan ~110M[^devlin2019]; tabel ALBERT menghitung konfigurasi BERT mereka sebagai 108M[^lan2020] — perbedaan kecil ini berasal dari komponen mana yang ikut dihitung.)

**Langkah 3 — ALBERT-base (1 blok bersama + embedding terfaktorisasi):**
- Lookup: $30000 \times 128 = 3.840.000$; proyeksi $128{\times}768 + 768 = 99.072$; posisi $393.216$; token-type $1.536$; LayerNorm $1.536$ → embedding total **4.335.360**.
- Blok bersama: **7.087.872** (dipakai 12 kali, disimpan sekali).
- **Total = 11.423.232 ≈ 11,4M**; dengan pooler ≈ **12,0M** — cocok dengan angka 12M pada paper.[^lan2020]

**Langkah 4 — Interpretasi.** Rasio bodi $\approx 108{,}9/11{,}4 \approx 9{,}5\times$. Penghematan datang dari dua sumber terpisah: blok $85{,}1\text{M} \to 7{,}1\text{M}$ (sharing, faktor 12) dan embedding $23{,}8\text{M} \to 4{,}3\text{M}$ (factorization). Kedalaman komputasi tetap 12 — FLOPs forward praktis tidak berubah. Konfigurasi lain ALBERT: large 18M, xlarge 60M, xxlarge 235M (vs BERT-large 334M pada tabel yang sama).[^lan2020]

### 7.2 Contoh 2 — Weight tying pada decoder kecil

**Setup.** Decoder-only: $V=32000$, $d=512$, $L=6$, $d_{ff}=2048$, posisi maksimum 512. Abaikan bias/LayerNorm (estimasi orde utama).

**Langkah 1 — Blok:** $12d^2 = 12 \times 512^2 = 3.145.728$; enam blok $= 18.874.368$.
**Langkah 2 — Embedding:** $Vd = 32000 \times 512 = 16.384.000$; posisi $512 \times 512 = 262.144$.
**Langkah 3 — Dua desain:**

| Desain | Perhitungan | Total |
|---|---|---|
| Untied (output head terpisah) | $18.874.368 + 2{\times}16.384.000 + 262.144$ | **51.904.512 ≈ 51,9M** |
| Tied (satu $\mathbf{E}$ untuk input & output) | $18.874.368 + 16.384.000 + 262.144$ | **35.520.512 ≈ 35,5M** |

**Langkah 4 — Interpretasi.** Tying menghemat **16.384.000 parameter (≈31,6%)** tanpa mengubah satu pun operasi forward. Perhatikan embedding menyumbang ~32% model untied — pada vocabulary besar, tying adalah "low-hanging fruit". Press & Wolf bahkan melaporkan model translasi menyusut hingga kurang dari setengah tanpa degradasi.[^press2017] Memori training yang dihemat $\approx 16 \times 16{,}4\text{M} \approx 262$ MB (Persamaan 7).

### 7.3 Contoh 3 — KV cache: MHA vs GQA-8 vs MQA vs CLA

**Setup.** Model kelas 7B: $L=32$, $d=4096$, $h=32$, $d_h=128$; decoding $b=1$, $s=4096$ token, fp16 ($p=2$). Gunakan Persamaan 5.

**Langkah 1 — Elemen per token per layer (MHA):** $2 \times n_{kv} \times d_h = 2 \times 32 \times 128 = 8192$ elemen.
**Langkah 2 — Total MHA:** $8192 \times s \times L \times p = 8192 \times 4096 \times 32 \times 2 = 2.147.483.648$ byte $= \mathbf{2\ GiB}$.
**Langkah 3 — Varian sharing:**

| Varian | $n_{kv}$ | $L_{kv}$ | Perhitungan | KV cache |
|---|---|---|---|---|
| MHA | 32 | 32 | $2{\cdot}4096{\cdot}32{\cdot}32{\cdot}128{\cdot}2$ | **2 GiB** |
| GQA-8 | 8 | 32 | faktor $\div\,32/8 = \div 4$ | **512 MiB** |
| MQA | 1 | 32 | faktor $\div\,32$ | **64 MiB** |
| GQA-8 + CLA-2 | 8 | 16 | faktor $\div 4 \times \div 2 = \div 8$ | **256 MiB** |

**Langkah 4 — Interpretasi.** Untuk **satu** permintaan 4K token, MHA menuntut 2 GiB cache yang dibaca ulang tiap langkah decoding; batch 32 → 64 GiB, melampaui banyak GPU. GQA-8 memangkasnya 4× dengan kualitas mendekati MHA setelah uptraining ±5% komputasi;[^ainslie2023] CLA menggandakan penghematan di atas MQA dengan akurasi hampir sama.[^brandon2024] Inilah alasan teknis di balik adopsi GQA pada LLM produksi.[^touvron2023]

### 7.4 Contoh 4 — Gradien bobot bersama: mainan dua langkah

**Setup.** Skalar $w$ dipakai dua kali berurutan: $y = w\,(w\,x) = w^2 x$; loss $\mathcal{L} = \tfrac12 (y - t)^2$. Ambil $x=2$, $w=3$, target $t=10$.

**Langkah 1 — Forward:** $y = 3^2 \times 2 = 18$; error $= y - t = 8$.
**Langkah 2 — Gradien via aturan rantai:** $\dfrac{\partial \mathcal{L}}{\partial w} = (y-t)\cdot 2wx = 8 \times 2 \times 3 \times 2 = \mathbf{96}$.
**Langkah 3 — Verifikasi aturan jumlah (Persamaan 1).** Seolah-olah dua bobot terpisah $w_1=w_2=3$:
- Situs 2 (luar): $\partial\mathcal{L}/\partial w_2 = (y-t)\cdot w_1 x = 8 \times 6 = 48$.
- Situs 1 (dalam): $\partial\mathcal{L}/\partial w_1 = (y-t)\cdot w_2 x = 8 \times 6 = 48$.
- Jumlah $= 48 + 48 = \mathbf{96}$ ✓ — persis gradien bobot bersama.

**Langkah 4 — Interpretasi.** Dengan $\eta = 0{,}001$, bobot bersama melangkah $0{,}096$; bobot terpisah masing-masing hanya $0{,}048$. Sharing menggandakan langkah efektif pada contoh ini — ilustrasi konkret mengapa learning rate/warmup perlu disetel ulang saat mengubah derajat sharing, dan mengapa tiap bobot bersama menerima sinyal dari seluruh pemakaiannya.

---

## 8. Ringkasan dan Poin Kunci

1. **Definisi tunggal, banyak sumbu.** Parameter sharing = kendala hard $\theta_i = \theta_{\kappa(i)}$. Pada Transformer ia bekerja pada sumbu posisi (sudah bawaan), layer (ALBERT/UT/DEQ/pola), head (MQA/GQA/shared-QK), komponen (weight tying), dan KV antar-layer (CLA/YOCO).
2. **Parameter ≠ komputasi ≠ bandwidth.** Cross-layer sharing dan tying memangkas **parameter** (dan memori training $\approx 16$ byte/param) tanpa memangkas FLOPs; KV sharing memangkas **cache dan bandwidth** decoding. Tiga masalah berbeda, tiga keluarga solusi berbeda.
3. **Matematika inti satu:** gradien bobot bersama = **jumlah** gradien semua situs pemakaian (aturan rantai). Semua varian — dari tying embedding hingga DEQ — adalah instansiasi prinsip ini.
4. **Sharing adalah regularisasi dan inductive bias.** Ia mengurangi derajat kebebasan (ALBERT: transisi antar-layer lebih mulus, training stabil) dan membawa prior "penyempurnaan iteratif" (UT/DEQ). Harganya: risiko underfitting bila kapasitas bersama terlalu kecil — komponen yang dibagi harus dipilih cermat (ablasi ALBERT: FFN lebih sensitif daripada attention).
5. **Angka yang perlu diingat:** blok $\approx 12d^2$; ALBERT-base ~12M vs BERT-base ~110M; tying hemat $Vd$; KV cache $= 2\,b\,s\,L_{kv}\,n_{kv}\,d_h\,p$ byte; GQA-8 pada $h=32$ → cache $\div 4$; CLA → $\div 2$ tambahan.
6. **Koneksi antar konsep:** factorization (ALBERT) dan kompresi laten (MLA) adalah *sepupu* sharing yang sering muncul bersamanya tetapi berbeda mekanisme; MoE adalah arah berlawanan (parameter naik, komputasi selektif); checkpointing/reversible menghemat aktivasi, bukan parameter.

> [!tip] Tautan Obsidian opsional (ekstensi Obsidian, bukan link OKF)
> Sesuai §6.1 SPEC OKF, WikiLinks berikut tidak dihitung sebagai link OKF; sediakan catatan terkait ini di vault Anda bila diinginkan: [[Self-Attention]] · [[Layer Normalization]] · [[KV Cache]] · [[Mixture of Experts]] · [[ALBERT]]

---

## 9. Kartu Referensi Cepat (Cheatsheet)

**Definisi ringkas**

| Istilah | Definisi satu baris |
|---|---|
| Parameter sharing / tying | Kendala hard: beberapa situs memakai satu tensor bobot yang sama |
| Weight tying (embedding) | $\mathbf{E}_{input} = \mathbf{W}_{output}$; hemat $Vd$ |
| Cross-layer sharing | Satu blok/sub-komponen dipakai $L$ layer (all-shared / shared-attn / shared-FFN) |
| MQA / GQA | KV head bersama: $n_{kv}=1$ / $n_{kv}=g$ ($1<g<h$) |
| CLA / YOCO | KV dipakai bersama antar-layer / satu KV cache global |
| Factorized embedding | $V{\times}d \to V{\times}e + e{\times}d$ (dekomposisi, bukan tying) |
| Uptraining (GQA) | Konversi checkpoint MHA + latihan lanjutan ±5% compute pretraining |
| ACT / DEQ | Halting dinamis per posisi / titik tetap $z^\ast=f_\theta(z^\ast,x)$ |

**Persamaan esensial**

| # | Persamaan | Fungsi |
|---|---|---|
| 1 | $\partial\mathcal{L}/\partial\theta_k = \sum_{i:\kappa(i)=k} \partial\mathcal{L}/\partial\theta_i$ | Gradien bobot bersama |
| 2 | $P_{\text{blok}} \approx 12d^2$ (bila $d_{ff}=4d$; eksak $12d^2+13d$) | Parameter per blok |
| 3 | $N_{\text{std}} \approx Vd + 12Ld^2$; $N_{\text{ALBERT}} \approx Ve + ed + 12d^2$ | Parameter model |
| 4 | $z = \mathbf{E}\mathbf{h}$ (tied); lookup $\times\sqrt{d}$ (Vaswani) | Tying input–output |
| 5 | $M_{\text{KV}} = 2\,b\,s\,L_{kv}\,n_{kv}\,d_h\,p$ byte | KV cache |
| 6 | $z^\ast = f_\theta(z^\ast,x)$; $\partial\mathcal{L}/\partial\theta = \partial\mathcal{L}/\partial z^\ast (I-J)^{-1} \partial f/\partial\theta$ | DEQ |
| 7 | $M_{\text{train}} \approx 16N$ byte (Adam mixed-precision) | Memori training |

**Simbol:** $L$ layer; $L_{kv}$ layer penghasil KV; $d$ d_model; $d_{ff}$ FFN dalam; $h$ query head; $d_h=d/h$; $n_{kv}$ KV head; $g$ grup GQA; $V$ vocab; $e$ dim embedding faktor; $s$ sekuens; $b$ batch; $p$ byte/elemen; $N$ parameter; $\eta$ learning rate.

**Faktor reduksi KV:** GQA $\div(h/g)$ · MQA $\div h$ · CLA-$c$ $\div c$ (berkalian).

**Pola cross-layer ($L=6$, $M=3$):** SEQUENCE `112233` · CYCLE `123123` · CYCLE-REV `123321` · sandwich: tengah dibagi, ujung independen.

**Panduan cepat:** checkpoint kecil → ALBERT-style; vocab besar → tying; decoding lambat → GQA/MQA (+CLA); fine-tuning murah → adapter bersama (VeRA); komputasi adaptif → UT/ACT; memori aktivasi konstan → DEQ.

**Konfigurasi rujukan:** BERT-base $d{=}768, L{=}12$; ALBERT $e{=}128$; Llama-2 70B GQA $h{=}64, n_{kv}{=}8$; PaLM MQA.

---

## 10. Asesmen Pemahaman

**Soal 1 (Konseptual).** Jelaskan mengapa cross-layer parameter sharing mengurangi jumlah parameter bodi model kira-kira faktor $L$ tetapi **tidak** mengurangi FLOPs forward. Bandingkan arah desain ini dengan Mixture-of-Experts dari sisi (jumlah parameter, komputasi per token).

**Soal 2 (Analitis).** Untuk masing-masing teknik — (a) weight tying embedding–softmax, (b) GQA, (c) CLA, (d) ALBERT all-shared — identifikasi: apa yang dibagi, variabel mana pada Persamaan 3/5 yang berubah, dan apakah efek utamanya pada memori training, kualitas, atau bandwidth inference. Teknik mana yang dapat diterapkan ke checkpoint MHA yang sudah terlatih tanpa pretraining ulang penuh, dan bagaimana caranya?

**Soal 3 (Numerik).** Encoder dengan $L=12$, $d=768$, $d_{ff}=3072$, $V=30522$; abaikan bias, LayerNorm, dan positional embedding; output head diasumsikan tied/tidak dihitung. (a) Hitung parameter model standar. (b) Hitung parameter versi ALBERT-style (all-shared + factorized embedding $e=128$). (c) Hitung rasio dan persentase penghematan.

**Soal 4 (Numerik).** Model decoder $L=32$, $d=4096$, $h=32$, $d_h=128$, fp16, $b=1$, konteks $s=8192$ token. Hitung ukuran KV cache untuk MHA, GQA dengan $g=8$, dan MQA (dalam GiB/MiB), beserta faktor reduksinya. Berapa batch maksimum yang muat dalam 40 GiB untuk masing-masing varian (abaikan memori lain)?

**Soal 5 (Analitis–matematis).** (a) Turunkan aturan jumlah gradien untuk parameter $\theta$ yang dipakai di $L$ situs (Persamaan 1) dari aturan rantai. (b) Jelaskan satu implikasi praktisnya terhadap penyetelan learning rate. (c) Sebutkan kondisi matematis agar formula gradien implisit DEQ valid, dan mengapa DEQ tidak perlu menyimpan aktivasi tiap iterasi.

---

## 11. Jawaban dan Pembahasan Asesmen

### Jawaban 1

Sharing mengubah **penyimpanan**, bukan **eksekusi**: model tetap menjalankan $L$ blok per forward, sehingga jumlah operasi ($\propto L \cdot 12d^2$ per token) tidak berubah; yang disimpan hanya satu set bobot ($12d^2$), sehingga parameter bodi turun faktor $\approx L$ (Persamaan 3). Gradien dan optimizer state ikut menyusut karena proporsional terhadap parameter unik (Persamaan 7). **MoE adalah arah berlawanan:** ia menambah banyak set FFN (expert) sehingga total parameter naik masif, tetapi router mengaktifkan hanya sebagian kecil per token — komputasi per token hampir tetap sementara kapasitas naik.[^fedus2022] Ringkas: *sharing = komputasi tetap, parameter turun; MoE = parameter naik, komputasi selektif.*

### Jawaban 2

| Teknik | Yang dibagi | Variabel berubah | Efek utama |
|---|---|---|---|
| (a) Weight tying | $\mathbf{E}$ input = matriks output | $N$: suku $Vd$ kedua dihapus (Persamaan 3/4) | Memori training + regularisasi (perplexity sering membaik)[^press2017] |
| (b) GQA | Proyeksi K/V per grup query head | $n_{kv}: h \to g$ (Persamaan 5); suku $4d^2 \to (2+2g/h)d^2$ | Bandwidth & KV cache inference $\div h/g$; kualitas mendekati MHA[^ainslie2023] |
| (c) CLA | Aktivasi K/V antar-layer berdekatan | $L_{kv}: L \to L/c$ (Persamaan 5) | KV cache $\div c$ tambahan; umumnya desain dari awal[^brandon2024] |
| (d) ALBERT all-shared | Seluruh blok antar-layer | $12Ld^2 \to 12d^2$ (Persamaan 3) | Memori training/komunikasi; risiko penurunan kualitas (terutama FFN)[^lan2020] |

**Konversi checkpoint:** **GQA** — checkpoint MHA dikonversi (proyeksi K/V digabung per grup) lalu **uptraining ±5% komputasi pretraining awal**; kualitas mendekati MHA dengan kecepatan mendekati MQA.[^ainslie2023] Weight tying juga dapat diterapkan pasca-hoc dengan fine-tuning, tetapi resep uptraining 5% yang terverifikasi adalah milik GQA.

### Jawaban 3

**(a) Standar.** Blok: $12d^2 = 12 \times 768^2 = 12 \times 589.824 = 7.077.888$. Dua belas blok: $12 \times 7.077.888 = 84.934.656$. Embedding: $30522 \times 768 = 23.440.896$. Total: $84.934.656 + 23.440.896 = \mathbf{108.375.552 \approx 108{,}4\text{M}}$.

**(b) ALBERT-style.** Lookup: $30522 \times 128 = 3.906.816$. Proyeksi: $128 \times 768 = 98.304$. Satu blok bersama: $7.077.888$. Total: $3.906.816 + 98.304 + 7.077.888 = \mathbf{11.083.008 \approx 11{,}1\text{M}}$.

**(c)** Rasio $= 108.375.552 / 11.083.008 \approx \mathbf{9{,}78\times}$. Penghematan $= 1 - 1/9{,}78 \approx \mathbf{89{,}8\%}$. Interpretasi: dua mekanisme berbeda berkontribusi — sharing memangkas $84{,}9\text{M} \to 7{,}1\text{M}$, factorization memangkas $23{,}4\text{M} \to 4{,}0\text{M}$; hasil akhirnya konsisten dengan orde 12M vs 110M pada literatur (perbedaan kecil karena bias/LN/komponen tambahan yang diabaikan di sini).[^lan2020][^devlin2019]

### Jawaban 4

Persamaan 5: $M_{\text{KV}} = 2\,b\,s\,L\,n_{kv}\,d_h\,p$, dengan $s=8192$, $L=32$, $d_h=128$, $p=2$, $b=1$.

- **MHA** ($n_{kv}=32$): $2 \times 8192 \times 32 \times 32 \times 128 \times 2 = 4.294.967.296$ byte $= \mathbf{4\ GiB}$ per permintaan.
- **GQA-8** ($n_{kv}=8$): $\div\,32/8 = \div 4$ → $1.073.741.824$ byte $= \mathbf{1\ GiB}$.
- **MQA** ($n_{kv}=1$): $\div\,32$ → $134.217.728$ byte $= \mathbf{128\ MiB}$.

**Batch maksimum dalam 40 GiB** (hanya KV): MHA $\lfloor 40/4 \rfloor = \mathbf{10}$; GQA-8 $\lfloor 40/1 \rfloor = \mathbf{40}$; MQA $\lfloor 40 \times 1024 / 128 \rfloor = \mathbf{320}$. Interpretasi: sharing KV menaikkan kapasitas batch/context secara dramatis pada anggaran memori yang sama — inilah Pareto improvement yang dilaporkan CLA dan alasan adopsi GQA di produksi.[^brandon2024][^touvron2023]

### Jawaban 5

**(a) Derivasi.** Perlakukan tiap situs seolah memiliki salinan virtual $\theta^{(1)},\dots,\theta^{(L)}$ dengan kendala $\theta^{(l)} = \theta$. Loss viewed sebagai $\mathcal{L}(\theta^{(1)},\dots,\theta^{(L)})$. Aturan rantai multivariabel:
$$\frac{d\mathcal{L}}{d\theta} = \sum_{l=1}^{L} \frac{\partial \mathcal{L}}{\partial \theta^{(l)}} \cdot \frac{d\theta^{(l)}}{d\theta} = \sum_{l=1}^{L} \frac{\partial \mathcal{L}}{\partial \theta^{(l)}},$$
karena $d\theta^{(l)}/d\theta = 1$ untuk semua $l$. Setiap suku dihitung backprop lokal situs tersebut; autograd mengakumulasinya secara otomatis. (Verifikasi numerik: Contoh 4, $96 = 48+48$.)

**(b) Implikasi praktis.** Jika kontribusi $L$ situs cenderung searah, $\lVert g_{\text{total}} \rVert$ membesar $\approx L\times$ dibanding satu situs, sehingga langkah efektif $\eta \cdot g$ membesar; learning rate yang stabil untuk model untied bisa menjadi terlalu agresif untuk model tied — perlu penyetelan ulang (mis. menurunkan $\eta$, memperpanjang warmup, atau memakai clipping). Sebaliknya, kontribusi yang berlawanan arah dapat saling meniadakan; keduanya adalah manifestasi sharing sebagai kendala optimisasi.

**(c) Kondisi DEQ.** (i) Iterasi/root-finding **konvergen** ke titik tetap $z^\ast$ (mis. $f$ kontraktif di sekitarnya); (ii) $(I - J_{f_\theta}(z^\ast))$ **invertible**, agar implicit function theorem berlaku dan $z^\ast$ terdiferensiasi terhadap $\theta$; (iii) turunan ada dan terdefinisi baik. DEQ tidak menyimpan aktivasi tiap iterasi karena gradien dihitung **dari persamaan titik tetap itu sendiri** — $\partial\mathcal{L}/\partial\theta = \partial\mathcal{L}/\partial z^\ast (I-J)^{-1} \partial f/\partial\theta$ — hanya membutuhkan $z^\ast$ dan evaluasi lokal $f$, bukan gulungan seluruh riwayat iterasi; memori aktivasi menjadi konstan terhadap "kedalaman".[^bai2019]

---

## 12. Referensi

Seluruh atribusi klaim dalam dokumen ini menggunakan footnote yang dikunci ke `sources[].id` pada frontmatter (konvensi OKF v0.3 §5.1); definisi footnote berikut berfungsi sebagai daftar pustaka yang dapat dibaca manusia. Tautan mengarah ke sumber primer (arXiv/ACL/proceedings/dokumentasi resmi).

[^okf-spec]: Open Knowledge Format (OKF) Specification v0.3 — repositori resmi: https://github.com/open-knowledge-format/open-knowledge-format (SPEC.md).
[^vaswani2017]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762 — §3.1–3.5 (arsitektur, FFN position-wise, sharing embedding–softmax ×√d_model), Tabel 3 (65M base).
[^goodfellow2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. Bab 7, §7.9 "Parameter Tying and Parameter Sharing". https://www.deeplearningbook.org/contents/regularization.html
[^devlin2019]: Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019. https://arxiv.org/abs/1810.04805 — BERT-base 110M, BERT-large 340M.
[^lan2020]: Lan, Z., Chen, M., Goodman, S., Gimpel, K., Sharma, P., & Soricut, R. (2020). *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations*. ICLR 2020. https://arxiv.org/abs/1909.11942 — factorized embedding, all-shared default, Tabel 1 (12/18/60/235M; BERT 108M/334M), Tabel 4 (ablasi sharing), Gbr. 1 (stabilisasi, osilasi), throughput 1,7×/3×.
[^dehghani2019]: Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2019). *Universal Transformers*. ICLR 2019. https://arxiv.org/abs/1807.03819 — recurrent weight sharing, ACT, Turing-completeness bersyarat, +0,9 BLEU WMT14 En–De.
[^graves2016]: Graves, A. (2016). *Adaptive Computation Time for Recurrent Neural Networks*. arXiv:1603.08983. https://arxiv.org/abs/1603.08983
[^takase2023]: Takase, S., & Kiyono, S. (2023). *Lessons on Parameter Sharing across Layers in Transformers*. SustaiNLP 2023 (arXiv 2021). https://arxiv.org/abs/2104.06022 — strategi SEQUENCE, CYCLE, CYCLE (REV); efisiensi parameter dan waktu komputasi.
[^reid2021]: Reid, M., Marrese-Taylor, E., & Matsuo, Y. (2021). *Subformer: Exploring Weight Sharing for Parameter Efficiency in Generative Transformers*. Findings of EMNLP 2021. https://arxiv.org/abs/2101.00234 — sandwich-style sharing (layer tengah dibagi, pertama/terakhir independen); kode: https://github.com/machelreid/subformer (reduksi 25–70%).
[^pires2023]: Pires, T. P., Lopes, A. V., Assogba, Y., & Setiawan, H. (2023). *One Wide Feedforward is All You Need*. arXiv:2309.01826. https://arxiv.org/abs/2309.01826 — FFN redundan; satu FFN lebar bersama di encoder, FFN decoder dihapus.
[^shazeer2019]: Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. arXiv:1911.02150. https://arxiv.org/abs/1911.02150 — MQA; bottleneck bandwidth memori K/V saat decoding inkremental.
[^ainslie2023]: Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023. https://arxiv.org/abs/2305.13245 — GQA; uptraining 5% komputasi pretraining.
[^brandon2024]: Brandon, W., Mishra, M., Nrusimha, A., Panda, R., & Ragan-Kelley, J. (2024). *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention*. arXiv:2405.12981. https://arxiv.org/abs/2405.12981 — CLA; 2× reduksi tambahan di atas MQA; eksperimen 1B/3B.
[^sun2024]: Sun, Y., Dong, L., Zhu, Y., Huang, S., Wang, W., Ma, S., Zhang, Q., Wang, J., & Wei, F. (2024). *You Only Cache Once: Decoder-Decoder Architectures for Language Models*. arXiv:2405.05254. https://arxiv.org/abs/2405.05254 — YOCO; self-decoder + cross-decoder, satu KV cache global.
[^deepseek2024]: DeepSeek-AI (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434. https://arxiv.org/abs/2405.04434 — Multi-head Latent Attention; kompresi KV low-rank; reported reduksi KV cache 93,3% vs baseline dense 67B.
[^press2017]: Press, O., & Wolf, L. (2017). *Using the Output Embedding to Improve Language Models*. EACL 2017. https://arxiv.org/abs/1608.05859 — tying input–output embedding; penurunan perplexity; model NMT < setengah ukuran semula.
[^inan2017]: Inan, H., Khosravi, K., & Socher, R. (2017). *Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling*. ICLR 2017. https://arxiv.org/abs/1611.01462
[^kitaev2020]: Kitaev, N., Kaiser, Ł., & Levskaya, A. (2020). *Reformer: The Efficient Transformer*. ICLR 2020. https://arxiv.org/abs/2001.04451 — shared-QK attention; LSH attention; reversible layers (memori aktivasi).
[^bai2019]: Bai, S., Kolter, J. Z., & Koltun, V. (2019). *Deep Equilibrium Models*. NeurIPS 2019. https://arxiv.org/abs/1909.01377 — weight-tied fixed point; implicit differentiation tanpa menyimpan aktivasi antara.
[^rajbhandari2020]: Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2020). *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*. SC 2020. https://arxiv.org/abs/1910.02054 — analisis memori Adam mixed-precision (2+2+12 = 16 byte/parameter).
[^touvron2023]: Touvron, H., et al. (2023). *Llama 2: Open Foundation and Fine-Tuned Chat Models*. arXiv:2307.09288. https://arxiv.org/abs/2307.09288 — GQA pada model 70B (8 KV head).
[^chowdhery2022]: Chowdhery, A., et al. (2022). *PaLM: Scaling Language Modeling with Pathways*. arXiv:2204.02311. https://arxiv.org/abs/2204.02311 — multi-query attention.
[^kopiczko2024]: Kopiczko, D. J., Blankevoort, T., & Asano, Y. M. (2024). *VeRA: Vector-based Random Matrix Adaptation*. ICLR 2024. https://arxiv.org/abs/2310.11454 — matriks acak beku bersama antar-layer + vektor penskala trainable; ~10× lebih sedikit parameter trainable dari LoRA.
[^fedus2022]: Fedus, W., Zoph, B., & Shazeer, N. (2022). *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR. https://arxiv.org/abs/2101.03961 — MoE: parameter naik, komputasi per token selektif.
[^hf-gpt2]: HuggingFace. *Transformers Documentation: GPT-2*. https://huggingface.co/docs/transformers/model_doc/gpt2 — GPT2LMHeadModel: "linear layer with weights tied to the input embeddings".