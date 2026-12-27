---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:parallel-processing
title: Parallel Processing
description: "Materi belajar mandiri tentang paralelisme pada arsitektur, training, dan inference Transformer, bagian dari bab Introduction to Transformer."
type: Learning Material
tags: [artificial-intelligence, deep-learning, transformer, parallel-processing]
status: draft
generated: { by: "claude-sonnet/5.6", at: "2026-12-27T00:00:00Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sutskever, Vinyals, Le (2014), Sequence to Sequence Learning with Neural Networks"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Bahdanau, Cho, Bengio (2015), Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Ba, Kiros, Hinton (2016), Layer Normalization"
  - id: amdahl1967
    resource: https://doi.org/10.1145/1465482.1465560
    title: "Amdahl (1967), Validity of the single processor approach to achieving large scale computing capabilities"
  - id: gustafson1988
    resource: https://doi.org/10.1145/42411.42415
    title: "Gustafson (1988), Reevaluating Amdahl's law"
  - id: brent1974
    resource: https://doi.org/10.1145/321812.321815
    title: "Brent (1974), The parallel evaluation of general arithmetic expressions"
  - id: huang2019
    resource: https://arxiv.org/abs/1811.06965
    title: "Huang et al. (2019), GPipe"
  - id: shoeybi2019
    resource: https://arxiv.org/abs/1909.08053
    title: "Shoeybi et al. (2019), Megatron-LM"
  - id: rajbhandari2020
    resource: https://arxiv.org/abs/1910.02054
    title: "Rajbhandari et al. (2020), ZeRO"
  - id: dao2022
    resource: https://arxiv.org/abs/2205.14135
    title: "Dao et al. (2022), FlashAttention"
  - id: pope2022
    resource: https://arxiv.org/abs/2211.05102
    title: "Pope et al. (2022), Efficiently Scaling Transformer Inference"
  - id: yu2022
    resource: https://www.usenix.org/conference/osdi22/presentation/yu
    title: "Yu et al. (2022), Orca: A Distributed Serving System for Transformer-Based Generative Models"
  - id: leviathan2023
    resource: https://arxiv.org/abs/2211.17192
    title: "Leviathan, Kalman, Matias (2023), Fast Inference from Transformers via Speculative Decoding"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format, Specification v0.3"
---

# Parallel Processing pada Transformer

**Bab:** Introduction to Transformer

> [!abstract] Gagasan inti
> Di dalam **satu layer**, Transformer menghitung representasi semua posisi token secara serentak, karena output posisi ke-$i$ tidak menunggu output posisi ke-$(i-1)$ pada layer yang sama. Namun **antar-layer** tetap berurutan, dan **autoregressive generation** tetap menghasilkan token satu per satu (pada decoding standar).

**Tujuan pembelajaran.** Setelah mempelajari materi ini, Anda diharapkan mampu:

1. menjelaskan mengapa self-attention dapat diparalelkan sedangkan RNN tidak (sepanjang dimensi waktu);
2. membedakan bagian Transformer yang paralel dan yang sekuensial;
3. menghitung speedup, efficiency, dan batas paralelisme;
4. membedakan data, tensor, pipeline, dan sequence parallelism.

**Daftar isi**

- [1. Prasyarat](#1.%20Pengetahuan%20Prasyarat%20dan%20Fundamental)
- [2. Masalah dan motivasi](#2.%20Rumusan%20Masalah%20dan%20Motivasi)
- [3. Definisi](#3.%20Definisi%20dan%20Konsep%20Inti)
- [4. Penjelasan teknis](#4.%20Penjelasan%20Teknis%20Mendalam)
- [5. Formulasi matematis](#5.%20Formulasi%20Matematis)
- [6. Diagram](#6.%20Diagram%20dan%20Penjelasan%20Visual)
- [7. Contoh numerik](#7.%20Contoh%20Numerik%20dan%20Ilustrasi%20Praktis)
- [8. Rangkuman](#8.%20Rangkuman%20dan%20Poin%20Penting)
- [9. Cheatsheet](#9.%20Quick%20Reference%20Card)
- [10. Asesmen](#10.%20Asesmen%20Pengetahuan)
- [11. Jawaban](#11.%20Jawaban%20dan%20Pembahasan)

---

## 1. Pengetahuan Prasyarat dan Fundamental

### 1.1 Token, embedding, dan tensor

- **Token**: unit teks yang diproses model (kata, potongan kata, atau karakter).
- **Embedding**: vektor berdimensi $d_{\text{model}}$ yang merepresentasikan satu token.
- **Sequence**: deretan $n$ token. Jika embedding-nya ditumpuk per baris, diperoleh matriks $X \in \mathbb{R}^{n \times d_{\text{model}}}$.
- **Batch**: $B$ sequence yang diproses bersama, membentuk tensor $B \times n \times d_{\text{model}}$.

Dimensi tensor ini penting karena setiap dimensi adalah **peluang paralelisme** yang berbeda: $B$ (antar-contoh), $n$ (antar-posisi), dan $d_{\text{model}}$ (antar-fitur).

### 1.2 Perkalian matriks

Untuk $A \in \mathbb{R}^{m \times k}$ dan $C \in \mathbb{R}^{k \times r}$:

$$(AC)_{ij} = \sum_{l=1}^{k} A_{il}\,C_{lj}$$

Setiap elemen $(i,j)$ dapat dihitung tanpa menunggu elemen lain. Inilah sebabnya perkalian matriks sangat cocok untuk hardware paralel, dan mengapa Transformer dirumuskan sebagai operasi matriks.

### 1.3 Hardware paralel

| Istilah | Arti | Relevansi |
|---|---|---|
| SIMD (Single Instruction, Multiple Data) | Satu instruksi diterapkan ke banyak data | Vector unit pada CPU |
| SIMT (Single Instruction, Multiple Threads) | Model eksekusi GPU: banyak thread menjalankan instruksi yang sama | Ribuan operasi aritmetika serentak |
| Accelerator | GPU, TPU, atau NPU | Dioptimalkan untuk operasi tensor |
| Memory bandwidth | Laju transfer data memori ke unit komputasi | Sering menjadi bottleneck |
| Interconnect | Jalur komunikasi antar-device | Menentukan biaya distributed training |

### 1.4 Dependensi data

Dua operasi dapat dijalankan paralel hanya jika tidak ada yang membutuhkan hasil yang lain. Hubungan ini digambarkan sebagai **computation graph** berbentuk DAG (Directed Acyclic Graph). Panjang jalur dependensi terpanjang disebut **span** atau **critical path**. Menambah prosesor tidak dapat memperpendek critical path.

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah

Banyak tugas AI memproses data berurutan: terjemahan, peringkasan, pengenalan suara, dan pemodelan bahasa. Model harus menangkap hubungan antar-token, termasuk yang jaraknya jauh, **dan** harus dapat dilatih pada data yang sangat besar dalam waktu yang wajar.

### 2.2 Keterbatasan pendekatan sebelumnya

**Recurrent Neural Network (RNN), termasuk LSTM dan GRU**, memperbarui hidden state secara berurutan:

$$h_t = \tanh\left(W_h h_{t-1} + W_x x_t + b\right)$$

Karena $h_t$ membutuhkan $h_{t-1}$, sebuah sequence sepanjang $n$ memerlukan $n$ langkah berantai. Banyak sequence dapat diproses bersama dalam batch, tetapi sumbu waktu tidak dapat diparalelkan.[^vaswani2017]

Model encoder-decoder berbasis RNN awal juga memadatkan seluruh input ke satu vektor berukuran tetap.[^sutskever2014] Attention diperkenalkan untuk mengatasi bottleneck ini, tetapi pada awalnya masih digabungkan dengan RNN.[^bahdanau2015]

**Convolutional sequence models** dapat menghitung banyak posisi secara paralel, tetapi satu layer hanya melihat jendela lokal selebar $k$. Hubungan jarak jauh memerlukan banyak layer (atau dilated convolution).[^vaswani2017]

### 2.3 Solusi Transformer

Vaswani et al. (2017) mengusulkan arsitektur yang menghilangkan recurrence dan convolution, lalu mengandalkan attention. Dalam satu self-attention layer, setiap posisi dapat langsung "melihat" semua posisi lain yang diizinkan, dan semua posisi dihitung serentak.[^vaswani2017]

### 2.4 Signifikansi praktis

- Training model bahasa berskala besar menjadi lebih layak secara waktu.
- Accelerator dapat dimanfaatkan lebih efisien melalui operasi matriks besar.
- Diterapkan pada machine translation, chatbot berbasis LLM, code generation, Vision Transformer, speech recognition, dan pemodelan protein.

> [!warning] Hal yang perlu diluruskan
> Keunggulan Transformer **bukan** karena total komputasinya selalu lebih sedikit. Self-attention berbiaya $O(n^2 d)$ per layer, sehingga untuk $n$ besar biayanya dapat melebihi RNN. Keunggulannya adalah **rantai dependensi yang pendek**.

## 3. Definisi dan Konsep Inti

### 3.1 Definisi

**Parallel processing** adalah eksekusi beberapa bagian komputasi pada saat yang sama oleh beberapa unit pemroses, dengan tujuan mempercepat penyelesaian atau memperbesar ukuran masalah yang dapat ditangani.

Dalam konteks Transformer, istilah ini memiliki dua tingkat yang perlu dibedakan:

1. **Parallelism arsitektural (algoritmik)**: struktur matematis model memungkinkan komputasi serentak (misalnya antar-posisi dan antar-head).
2. **Parallelism sistem**: komputasi atau data dibagi ke banyak device (data, tensor, pipeline, sequence parallelism).

### 3.2 Konsep yang sering tertukar

| Konsep | Perbedaan |
|---|---|
| Concurrency vs Parallelism | Concurrency: banyak tugas berkembang dalam periode yang sama (boleh bergantian). Parallelism: benar-benar dieksekusi serentak. |
| Parallel vs Distributed computing | Distributed memakai beberapa node dengan memori terpisah yang berkomunikasi lewat jaringan. Parallel bisa terjadi dalam satu chip. |
| Latency vs Throughput | Latency: waktu untuk satu permintaan. Throughput: jumlah pekerjaan per satuan waktu. Batching menaikkan throughput, tetapi dapat menambah latency. |
| Multi-head vs Multi-GPU | Head adalah bagian dari model. Semua head dapat berada pada **satu** GPU. |
| Paralel saat training vs saat generation | Training dengan teacher forcing memproses semua posisi sekaligus. Generation standar menambah satu token per langkah. |
| Parallelizable vs Gratis | Operasi paralel tetap memerlukan memori, komunikasi, dan sinkronisasi. |

## 4. Penjelasan Teknis Mendalam

### 4.1 Intuisi: rapat meja bundar

RNN mirip **pesan berantai**: orang ke-5 baru mendapat informasi setelah orang ke-1 sampai ke-4 bergiliran. Self-attention mirip **rapat meja bundar**: setiap peserta menyiapkan pertanyaan (query), label topik (key), dan isi (value), lalu semua peserta membaca catatan yang relevan secara bersamaan.

Batas analogi ini: peserta "membaca" representasi dari **layer sebelumnya**, bukan hasil baru peserta lain pada ronde yang sama. Justru karena itulah tidak ada antrean.

### 4.2 Self-attention: dari loop ke matriks

Setiap embedding diproyeksikan menjadi query, key, dan value:

1. **Proyeksi**: $Q = XW^Q$, $K = XW^K$, $V = XW^V$.
2. **Score**: $S = QK^\top / \sqrt{d_k}$, menghasilkan $n \times n$ skor.
3. **Softmax** per baris, menghasilkan attention weights.
4. **Weighted sum**: $Z = AV$.

Keempat tahap **berurutan satu sama lain**, tetapi **di dalam setiap tahap** pekerjaannya paralel. Dependensi yang tersisa di tahap 3 adalah penjumlahan untuk penyebut softmax. Ini berupa **reduction**, yang dapat dikerjakan sebagai pohon penjumlahan sedalam sekitar $\log_2 n$.

### 4.3 Multi-head attention

Model menjalankan $h$ attention head dengan proyeksi berbeda, biasanya dengan $d_k = d_v = d_{\text{model}}/h$. Antar-head tidak saling bergantung, sehingga dapat dihitung serentak, lalu digabung (concatenate) dan diproyeksikan dengan $W^O$.[^vaswani2017]

Secara implementasi, head biasanya **bukan** $h$ proses terpisah. Tensor diubah bentuknya menjadi $B \times h \times n \times d_k$, lalu dihitung dengan satu operasi batched matrix multiplication.

### 4.4 Position-wise Feed-Forward Network (FFN)

FFN yang sama (bobot identik) diterapkan ke setiap posisi secara independen. Tidak ada pertukaran informasi antar-token di sini, sehingga $n$ posisi dapat dihitung paralel.[^vaswani2017]

### 4.5 Residual connection dan Layer Normalization

Setiap sub-layer dibungkus residual connection dan layer normalization.[^vaswani2017] Layer Normalization menghitung statistik pada fitur **satu token**, sehingga tidak menambah dependensi antar-token maupun antar-contoh.[^ba2016]

### 4.6 Positional encoding: konsekuensi dari paralelisme

Self-attention tanpa informasi posisi bersifat **permutation equivariant**: jika urutan input diacak, output ikut teracak dengan pola yang sama, tanpa mengetahui urutan asli. Karena recurrence dihapus, informasi urutan harus ditambahkan secara eksplisit melalui **positional encoding**.[^vaswani2017]

### 4.7 Decoder: masked self-attention

Decoder tidak boleh melihat token masa depan. Saat training, seluruh target sequence (digeser satu posisi ke kanan) sudah tersedia. **Causal mask** menutup akses ke posisi masa depan, sehingga prediksi semua posisi dapat dihitung serentak tanpa "menyontek".[^vaswani2017] Teknik memberi token sebelumnya yang benar (ground truth) sebagai input disebut **teacher forcing**.

**Cross-attention** (query dari decoder, key dan value dari encoder) juga paralel antar-posisi setelah output encoder selesai.

### 4.8 Apa yang tetap sekuensial?

| Bagian | Sifat | Alasan |
|---|---|---|
| Posisi token dalam satu layer | Paralel | Hanya bergantung pada output layer sebelumnya |
| Attention head | Paralel | Proyeksi independen |
| FFN antar-posisi | Paralel | Tidak ada interaksi antar-posisi |
| Layer $l$ dan $l+1$ | Sekuensial | Layer $l+1$ memakai output layer $l$ |
| Attention lalu FFN | Sekuensial | Dalam arsitektur asli, FFN memakai output attention |
| Forward lalu backward pass | Sekuensial | Gradient membutuhkan hasil forward |
| Autoregressive generation | Sekuensial antar-token | Token ke-$t+1$ bergantung pada token ke-$t$ |

### 4.9 Paralelisme tingkat sistem saat training

**Data parallelism.** Setiap device memiliki salinan model dan memproses bagian batch yang berbeda. Gradient dirata-rata (operasi **all-reduce**) sebelum update. Sederhana, tetapi setiap device harus menampung model penuh. **ZeRO** mengurangi redundansi ini dengan mempartisi optimizer state, gradient, dan parameter antar-device.[^rajbhandari2020]

**Tensor (intra-layer) parallelism.** Matriks bobot di dalam satu layer dipotong dan dibagi ke beberapa device. Cocok untuk layer yang terlalu besar, tetapi memerlukan komunikasi intensif.[^shoeybi2019]

**Pipeline parallelism.** Layer dibagi menjadi beberapa tahap (stage) pada device berbeda. Batch dipecah menjadi **micro-batch** agar device dapat bekerja bersamaan seperti lini perakitan. Waktu menganggur saat pipeline terisi dan terkuras disebut **pipeline bubble**.[^huang2019]

**Sequence / context parallelism.** Dimensi panjang sequence dibagi antar-device. Untuk attention, device perlu bertukar key dan value atau hasil parsial.

**Expert parallelism.** Pada model Mixture-of-Experts (MoE), expert yang berbeda ditempatkan pada device berbeda.

Metode-metode ini sering dikombinasikan.

### 4.10 Paralelisme saat inference

Inference LLM memiliki dua fase:

- **Prefill**: seluruh prompt diproses paralel. Cenderung dibatasi komputasi.
- **Decode**: token dihasilkan satu per satu. Sering dibatasi memory bandwidth.[^pope2022]

Teknik penting:

- **KV cache**: menyimpan key dan value token lama agar tidak dihitung ulang. Harganya adalah memori.[^pope2022]
- **Continuous batching** (iteration-level scheduling): permintaan baru dapat masuk ke batch di sela iterasi, tanpa menunggu semua permintaan lama selesai.[^yu2022]
- **Speculative decoding**: model kecil mengusulkan beberapa token, lalu model besar memverifikasinya secara paralel. Skema penerimaan-penolakan yang tepat menjaga distribusi output model besar.[^leviathan2023]

### 4.11 Asumsi, kelebihan, dan keterbatasan

**Asumsi ideal** analisis paralelisme: prosesor cukup banyak, beban seimbang, serta biaya komunikasi dan akses memori diabaikan. Dalam praktik, asumsi ini jarang terpenuhi.

| Kelebihan | Keterbatasan |
|---|---|
| Dependensi antar-posisi pendek dalam satu layer | Komputasi attention tumbuh kuadratik terhadap $n$ |
| Memanfaatkan optimasi matriks pada accelerator | Menyimpan matriks attention secara eksplisit butuh memori $O(n^2)$ |
| Dapat diskalakan ke banyak device | Komunikasi dan sinkronisasi membatasi speedup |
| Informasi jarak jauh dicapai dalam satu layer | Generation standar tetap token demi token |

> [!info] FlashAttention
> FlashAttention menghitung attention secara **exact** dengan tiling yang memperhatikan hierarki memori. Teknik ini mengurangi akses memori dan menghindari penyimpanan matriks $n \times n$ penuh, tetapi jumlah operasi aritmetikanya tetap kuadratik.[^dao2022]

### 4.12 Use case

| Skenario | Paralelisme yang membantu |
|---|---|
| Fine-tuning model kecil pada 4 GPU | Data parallelism |
| Model tidak muat di satu GPU | Pipeline, tensor, atau parameter partitioning |
| Dokumen sangat panjang | Sequence parallelism dan attention hemat memori |
| Layanan chatbot dengan banyak pengguna | Continuous batching dan KV cache |

## 5. Formulasi Matematis

Konvensi notasi: vektor token disusun sebagai **baris** matriks.

### 5.1 Speedup dan efficiency

$$S(p) = \frac{T_1}{T_p}, \qquad E(p) = \frac{S(p)}{p}$$

**Cara baca:** "speedup pada $p$ prosesor sama dengan waktu satu prosesor dibagi waktu $p$ prosesor; efficiency adalah speedup dibagi $p$."

| Simbol | Arti |
|---|---|
| $p$ | Jumlah prosesor atau device |
| $T_1$ | Waktu eksekusi dengan satu prosesor |
| $T_p$ | Waktu eksekusi dengan $p$ prosesor |
| $S(p)$ | Speedup |
| $E(p)$ | Efficiency, idealnya 1 |

- **Hubungan dan intuisi:** $E$ menunjukkan fraksi kapasitas hardware yang benar-benar menjadi percepatan.
- **Asumsi:** beban kerja yang dibandingkan identik.
- **Peran:** ukuran dasar keberhasilan paralelisasi.

### 5.2 Amdahl's Law

$$S(p) = \frac{1}{(1-f) + \dfrac{f}{p}}, \qquad \lim_{p \to \infty} S(p) = \frac{1}{1-f}$$

**Cara baca:** "speedup sama dengan satu dibagi jumlah fraksi sekuensial dan fraksi paralel per prosesor."

| Simbol | Arti |
|---|---|
| $f$ | Fraksi waktu (pada satu prosesor) yang dapat diparalelkan, $0 \le f < 1$ untuk limit |
| $1-f$ | Fraksi sekuensial |
| $p$ | Jumlah prosesor |

- **Intuisi:** bagian sekuensial menjadi penghambat yang tidak dapat dihilangkan dengan menambah hardware.
- **Asumsi:** ukuran masalah tetap (strong scaling), bagian paralel terbagi sempurna, tanpa overhead.[^amdahl1967]
- **Peran:** memperkirakan batas percepatan sebelum membeli lebih banyak device.

### 5.3 Gustafson's Law

$$S_G(p) = (1-\phi) + \phi\,p$$

**Cara baca:** "scaled speedup sama dengan fraksi sekuensial ditambah fraksi paralel dikali jumlah prosesor."

| Simbol | Arti |
|---|---|
| $\phi$ | Fraksi waktu paralel yang diukur pada sistem paralel |
| $p$ | Jumlah prosesor |
| $S_G(p)$ | Scaled speedup |

- **Intuisi:** dengan hardware lebih banyak, orang sering memperbesar masalah (batch atau model lebih besar).[^gustafson1988]
- **Asumsi:** ukuran masalah bertambah bersama $p$ (weak scaling), tanpa overhead tambahan.
- **Peran:** melengkapi Amdahl. Perhatikan bahwa $\phi$ dan $f$ **didefinisikan berbeda**.

### 5.4 Model work dan span

$$\max\left(\frac{W}{p},\, D\right) \le T_p \le \frac{W}{p} + D$$

**Cara baca:** "waktu dengan $p$ prosesor paling sedikit sebesar yang terbesar antara work per prosesor dan span, serta paling banyak jumlah keduanya (dengan greedy scheduling)."

| Simbol | Arti |
|---|---|
| $W$ | Work: total operasi dalam computation graph |
| $D$ | Span atau depth: panjang critical path |
| $p$ | Jumlah prosesor identik |
| $T_p$ | Waktu dalam satuan operasi |

- **Intuisi:** $W/p$ adalah batas kapasitas, $D$ adalah batas dependensi.
- **Asumsi:** setiap operasi berbiaya satu satuan, tanpa biaya komunikasi. Batas atas dikenal dari hasil Brent.[^brent1974]
- **Peran:** menjelaskan formal mengapa Transformer (span kecil terhadap $n$) lebih ramah paralel daripada RNN (span sebanding $n$).

### 5.5 Query, key, value

$$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$

**Cara baca:** "Q sama dengan X dikali bobot query," dan seterusnya.

| Simbol | Dimensi | Arti |
|---|---|---|
| $X$ | $n \times d_{\text{model}}$ | Representasi input |
| $W^Q, W^K$ | $d_{\text{model}} \times d_k$ | Bobot proyeksi yang dipelajari |
| $W^V$ | $d_{\text{model}} \times d_v$ | Bobot proyeksi yang dipelajari |
| $Q, K$ | $n \times d_k$ | Query dan key |
| $V$ | $n \times d_v$ | Value |

- **Intuisi:** query = "apa yang dicari", key = "apa yang ditawarkan", value = "isi yang diambil".
- **Asumsi:** self-attention, sehingga ketiganya berasal dari $X$ yang sama.
- **Peran:** tiap baris dihitung independen sehingga paralel.

### 5.6 Scaled dot-product attention

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Bentuk per posisi:

$$z_i = \sum_{j=1}^{n} \alpha_{ij}\, v_j, \qquad \alpha_{ij} = \frac{\exp\left(q_i \cdot k_j / \sqrt{d_k}\right)}{\sum_{m=1}^{n} \exp\left(q_i \cdot k_m / \sqrt{d_k}\right)}$$

**Cara baca:** "output posisi ke-$i$ adalah jumlah value semua posisi, masing-masing dibobot oleh softmax dari kecocokan query $i$ dengan key $j$."

| Simbol | Arti |
|---|---|
| $q_i, k_j, v_j$ | Baris ke-$i$ dari $Q$, baris ke-$j$ dari $K$ dan $V$ |
| $\alpha_{ij}$ | Bobot perhatian posisi $i$ terhadap posisi $j$; $\alpha_{ij} \ge 0$ dan $\sum_j \alpha_{ij} = 1$ |
| $z_i$ | Output posisi ke-$i$ |
| $d_k$ | Dimensi query dan key |
| $n$ | Panjang sequence |

- **Mengapa $\sqrt{d_k}$:** jika komponen $q$ dan $k$ independen dengan mean 0 dan variance 1, variance $q \cdot k$ adalah $d_k$. Pembagian ini mencegah softmax masuk ke daerah dengan gradient sangat kecil.[^vaswani2017]
- **Hubungan paralel:** rumus $z_i$ tidak memuat $z_{i-1}$. Inilah dasar paralelisme antar-posisi.
- **Asumsi:** softmax diterapkan per baris; $Q, K, V$ sudah tersedia.
- **Peran:** mekanisme pertukaran informasi antar-token.

### 5.7 Causal mask

$$A = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right), \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}$$

**Cara baca:** "tambahkan minus tak hingga pada skor posisi masa depan sebelum softmax."

| Simbol | Arti |
|---|---|
| $M$ | Matriks mask $n \times n$ |
| $i$ | Posisi yang bertanya |
| $j$ | Posisi yang dilihat |
| $A$ | Matriks attention weights |

- **Intuisi:** $\exp(-\infty) = 0$, sehingga bobot posisi masa depan menjadi nol.
- **Asumsi:** decoder autoregressive. Implementasi memakai $-\infty$ atau bilangan negatif sangat besar.
- **Peran:** menggantikan antrean waktu dengan batasan akses, sehingga training tetap paralel.

### 5.8 Multi-head attention

$$\text{head}_r = \text{Attention}(XW_r^Q, XW_r^K, XW_r^V)$$

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,W^O$$

**Cara baca:** "jalankan $h$ attention, sambungkan hasilnya, lalu proyeksikan."

| Simbol | Arti |
|---|---|
| $h$ | Jumlah head |
| $r$ | Indeks head |
| $W_r^Q, W_r^K, W_r^V$ | Proyeksi khusus head ke-$r$ |
| $W^O$ | Proyeksi output, $h d_v \times d_{\text{model}}$ |

- **Intuisi:** setiap head dapat mempelajari pola hubungan berbeda (tidak dijamin mudah diinterpretasi).
- **Asumsi:** umumnya $d_k = d_v = d_{\text{model}}/h$.
- **Peran:** memperkaya representasi dengan total biaya mendekati single-head berdimensi penuh.[^vaswani2017]

### 5.9 Feed-forward, residual, dan normalization

$$\text{FFN}(x) = \max(0,\, xW_1 + b_1)\,W_2 + b_2$$

$$y = \text{LayerNorm}\left(x + \text{Sublayer}(x)\right)$$

**Cara baca:** "FFN adalah transformasi linear, ReLU, lalu linear lagi; output sub-layer ditambah input lalu dinormalisasi."

| Simbol | Arti |
|---|---|
| $x$ | Vektor satu token |
| $W_1, W_2$ | Bobot, $d_{\text{model}} \times d_{ff}$ dan $d_{ff} \times d_{\text{model}}$ |
| $b_1, b_2$ | Bias |
| $d_{ff}$ | Dimensi tersembunyi FFN |
| $\text{Sublayer}$ | Attention atau FFN |
| $y$ | Output blok |

- **Intuisi:** FFN mengolah informasi tiap token; residual mempertahankan jalur informasi dan gradient.
- **Asumsi:** bentuk post-LN seperti makalah asli. Banyak model modern memakai pre-LN dan activation lain.
- **Peran:** semuanya bekerja per posisi sehingga paralel antar-token.[^vaswani2017]

### 5.10 Sinusoidal positional encoding

$$PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

**Cara baca:** "dimensi genap memakai sinus dan dimensi ganjil memakai cosinus dengan frekuensi yang berbeda-beda."

| Simbol | Arti |
|---|---|
| $pos$ | Indeks posisi, mulai dari 0 |
| $i$ | Indeks pasangan dimensi |
| $d_{\text{model}}$ | Dimensi embedding |

- **Intuisi:** setiap posisi mendapat "sidik jari" numerik.
- **Asumsi:** $PE$ dijumlahkan ke embedding. Ini salah satu pilihan; ada pula learned dan rotary positional embedding.
- **Peran:** memulihkan informasi urutan tanpa recurrence, dan dapat dihitung paralel.[^vaswani2017]

### 5.11 Kompleksitas per layer

| Layer | Komputasi | Langkah sekuensial | Panjang jalur maksimum |
|---|---|---|---|
| Self-attention | $O(n^2 d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n d^2)$ | $O(n)$ | $O(n)$ |
| Convolution | $O(k n d^2)$ | $O(1)$ | $O(\log_k n)$ |

Sumber: Tabel 1 pada Vaswani et al.[^vaswani2017] Di sini $d = d_{\text{model}}$, $k$ = ukuran kernel, dan jalur konvolusi $O(\log_k n)$ mengasumsikan dilated convolution. Angka self-attention tidak memasukkan biaya proyeksi $Q, K, V$ yang bersifat $O(n d^2)$.

> [!note] Arti $O(1)$
> $O(1)$ berarti jumlah **langkah operasi matriks** tidak bergantung pada $n$. Dalam model work-span yang ketat, reduction pada dot product dan softmax masih memiliki depth sekitar $O(\log d + \log n)$. Ini juga bukan berarti waktu nyata konstan, karena prosesor terbatas.

### 5.12 Data-parallel gradient

$$g = \frac{1}{p}\sum_{k=1}^{p} g_k, \qquad \theta \leftarrow \theta - \eta\, g$$

**Cara baca:** "gradient global adalah rata-rata gradient semua device, lalu parameter diperbarui."

| Simbol | Arti |
|---|---|
| $g_k$ | Rata-rata gradient pada device ke-$k$ |
| $g$ | Gradient global |
| $\theta$ | Parameter model |
| $\eta$ | Learning rate |

- **Intuisi:** $p$ device bersama-sama mensimulasikan satu batch besar.
- **Asumsi:** ukuran shard sama dan loss berupa rata-rata per contoh. Jika jumlah token valid berbeda, gunakan rata-rata berbobot. Rumus update yang ditampilkan adalah SGD; Adam memakai aturan lain.
- **Peran:** inti sinkronisasi data parallelism.

### 5.13 Waktu dengan komunikasi

$$T_p \approx \frac{T_{\text{comp}}}{p} + T_{\text{comm}}(p)$$

**Cara baca:** "waktu paralel kira-kira komputasi per device ditambah komunikasi."

| Simbol | Arti |
|---|---|
| $T_{\text{comp}}$ | Waktu komputasi pada satu device |
| $T_{\text{comm}}(p)$ | Overhead komunikasi pada $p$ device |

- **Intuisi:** menambah device mengecilkan suku pertama, tetapi suku kedua tidak selalu mengecil.
- **Asumsi:** komputasi terbagi rata dan tidak tumpang tindih (overlap) dengan komunikasi.
- **Peran:** menjelaskan speedup sublinear.

### 5.14 Pipeline parallelism

$$T_{\text{pipe}} = (m + K - 1)\,\tau, \qquad U = \frac{m}{m+K-1}$$

**Cara baca:** "$m$ micro-batch melewati $K$ stage selesai dalam $m + K - 1$ slot waktu."

| Simbol | Arti |
|---|---|
| $m$ | Jumlah micro-batch |
| $K$ | Jumlah stage (device) |
| $\tau$ | Waktu satu micro-batch pada satu stage |
| $T_{\text{pipe}}$ | Total waktu |
| $U$ | Utilisasi device |

- **Intuisi:** semakin banyak micro-batch, semakin kecil porsi bubble.
- **Asumsi:** forward pass saja, stage seimbang, tanpa komunikasi. Training dengan backward pass memiliki jadwal lebih rumit.
- **Peran:** memodelkan pipeline bubble.[^huang2019]

## 6. Diagram dan Penjelasan Visual

### 6.1 RNN dibandingkan self-attention

```mermaid
flowchart TB
    subgraph RNN["RNN: berantai"]
        direction LR
        h1["h1"] --> h2["h2"] --> h3["h3"] --> h4["h4"]
    end
    subgraph SA["Self-attention: serentak"]
        direction LR
        x1["x1"] & x2["x2"] & x3["x3"] --> att["Attention layer"]
        att --> z1["z1"] & z2["z2"] & z3["z3"]
    end
    RNN ~~~ SA
```

Pada RNN, setiap panah adalah dependensi yang harus ditunggu. Pada self-attention, semua input sudah tersedia dari layer sebelumnya, sehingga $z_1, z_2, z_3$ dihitung bersamaan.

### 6.2 Alur scaled dot-product attention

```mermaid
flowchart LR
    X["Input X"] --> Q["Q"]
    X --> K["K"]
    X --> V["V"]
    Q --> S["Scores QK^T / sqrt dk"]
    K --> S
    S --> M["Mask (opsional)"]
    M --> A["Softmax per baris"]
    A --> Z["Z = AV"]
    V --> Z
```

Cabang $Q, K, V$ dapat berjalan paralel. Jalur dari Scores ke $Z$ berurutan, tetapi tiap kotaknya paralel secara internal.

### 6.3 Satu encoder layer

```mermaid
flowchart TB
    I["Input layer"] --> H1["Head 1"]
    I --> H2["Head 2"]
    I --> Hh["Head h"]
    H1 --> C["Concat dan proyeksi WO"]
    H2 --> C
    Hh --> C
    C --> N1["Add dan LayerNorm"]
    I -. residual .-> N1
    N1 --> F["FFN per posisi"]
    F --> N2["Add dan LayerNorm"]
    N1 -. residual .-> N2
    N2 --> O["Output ke layer berikutnya"]
```

Kotak yang sejajar (head) dapat dihitung serentak. Kotak yang tersusun vertikal membentuk critical path.

### 6.4 Autoregressive generation dengan KV cache

```mermaid
sequenceDiagram
    participant U as Pengguna
    participant M as Model
    participant C as KV Cache
    U->>M: Prompt
    Note over M: Prefill, semua token prompt diproses paralel
    M->>C: Simpan K dan V prompt
    loop Satu token per iterasi
        M->>C: Ambil K dan V lama
        C-->>M: K dan V lama
        M->>C: Tambahkan K dan V token baru
        M-->>U: Token berikutnya
    end
```

Loop tersebut sekuensial antar-token, tetapi komputasi di dalam tiap iterasi tetap paralel.

### 6.5 Taksonomi paralelisme sistem

```mermaid
flowchart TB
    P["Parallelism pada Transformer"]
    P --> D["Data: bagi batch"]
    P --> T["Tensor: bagi matriks bobot"]
    P --> L["Pipeline: bagi layer"]
    P --> S["Sequence: bagi panjang n"]
    P --> E["Expert: bagi expert MoE"]
```

### 6.6 Jadwal pipeline (3 stage, 4 micro-batch)

```mermaid
gantt
    title Forward pipeline (satu slot digambar sebagai satu hari)
    dateFormat YYYY-MM-DD
    axisFormat %d
    section Stage 1
    MB1 :a1, 2026-01-01, 1d
    MB2 :a2, after a1, 1d
    MB3 :a3, after a2, 1d
    MB4 :a4, after a3, 1d
    section Stage 2
    MB1 :b1, after a1, 1d
    MB2 :b2, after b1, 1d
    MB3 :b3, after b2, 1d
    MB4 :b4, after b3, 1d
    section Stage 3
    MB1 :c1, after b1, 1d
    MB2 :c2, after c1, 1d
    MB3 :c3, after c2, 1d
    MB4 :c4, after c3, 1d
```

Tanggal hanya penanda slot waktu. Celah di awal Stage 2 dan 3, serta di akhir Stage 1 dan 2, adalah pipeline bubble. Total $4 + 3 - 1 = 6$ slot.

## 7. Contoh Numerik dan Ilustrasi Praktis

Semua angka di bagian ini adalah **ilustrasi**, bukan hasil benchmark.

### 7.1 Self-attention tiga token

Misalkan $n = 3$, $d_k = 2$, dan untuk penyederhanaan $W^Q = W^K = W^V = I$:

$$X = Q = K = V = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$$

**Langkah 1, dot product** (sembilan nilai, dapat dihitung serentak):

$$QK^\top = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{bmatrix}$$

**Langkah 2, scaling** dengan $\sqrt{2} \approx 1.4142$:

$$S \approx \begin{bmatrix} 0.7071 & 0 & 0.7071 \\ 0 & 0.7071 & 0.7071 \\ 0.7071 & 0.7071 & 1.4142 \end{bmatrix}$$

**Langkah 3, softmax** (tiap baris independen):

| Baris | Eksponensial | Jumlah | Bobot |
|---|---|---|---|
| 1 | 2.0281, 1.0000, 2.0281 | 5.0562 | 0.4011, 0.1978, 0.4011 |
| 2 | 1.0000, 2.0281, 2.0281 | 5.0562 | 0.1978, 0.4011, 0.4011 |
| 3 | 2.0281, 2.0281, 4.1133 | 8.1695 | 0.2483, 0.2483, 0.5035 |

**Langkah 4, weighted sum.** Untuk posisi 1:

$$z_1 = 0.4011\,[1,0] + 0.1978\,[0,1] + 0.4011\,[1,1] = [0.8022,\; 0.5989]$$

$$Z \approx \begin{bmatrix} 0.8022 & 0.5989 \\ 0.5989 & 0.8022 \\ 0.7517 & 0.7517 \end{bmatrix}$$

**Interpretasi:** posisi 3 memberi bobot terbesar pada dirinya sendiri. Ketiga baris $Z$ dapat dihitung tanpa menunggu baris lain.

**Dengan causal mask**, baris 1 hanya melihat posisi 1, sehingga $z_1 = [1, 0]$. Baris 2 melihat posisi 1 dan 2: bobot $1/3.0281 = 0.3302$ dan $0.6698$, sehingga $z_2 = [0.3302, 0.6698]$. Baris 3 sama seperti tanpa mask.

### 7.2 Verifikasi dengan NumPy

```python
import numpy as np

X = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)

def softmax(S):
    E = np.exp(S - S.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)

# Versi loop: satu posisi pada satu waktu
Z_loop = np.stack([softmax(X @ q / np.sqrt(2)) @ X for q in X])

# Versi matriks: semua posisi sekaligus
Z_mat = softmax(X @ X.T / np.sqrt(2)) @ X

assert np.allclose(Z_loop, Z_mat)
print(Z_mat.round(4))
```

Kedua versi menghasilkan nilai sama. Versi matriks memberi library peluang memakai SIMD, multithreading, atau GPU. Untuk ukuran sekecil ini, perbedaan kecepatan tidak bermakna.

### 7.3 Dimensi multi-head dan jumlah parameter FFN

Konfigurasi model dasar Transformer asli: $d_{\text{model}} = 512$, $h = 8$, $d_{ff} = 2048$.[^vaswani2017] Ambil $n = 100$.

1. $d_k = 512 / 8 = 64$.
2. $Q_r, K_r, V_r$ berukuran $100 \times 64$ per head.
3. Skor per head: $100 \times 100 = 10{,}000$; seluruh head: $80{,}000$.
4. Parameter FFN: $(512 \times 2048 + 2048) + (2048 \times 512 + 512) = 1{,}050{,}624 + 1{,}049{,}088 = 2{,}099{,}712$.

Seratus posisi memakai **parameter FFN yang sama**. Paralelisme menambah komputasi serentak, bukan jumlah parameter.

### 7.4 Work dibandingkan span: RNN dan self-attention

Ambil $n = 1000$ dan $d = 512$, abaikan konstanta:

| Metrik | Self-attention | RNN |
|---|---|---|
| Suku dominan | $n^2 d = 5.12 \times 10^8$ | $n d^2 \approx 2.62 \times 10^8$ |
| Langkah berantai sepanjang posisi | 1 tahap attention | 1000 |

**Interpretasi:** self-attention di sini melakukan sekitar 1.95 kali lebih banyak work, tetapi jauh lebih mudah disebar. Angka asimtotik ini tidak boleh dibaca sebagai rasio waktu nyata.

### 7.5 Amdahl's Law

Jika $f = 0.95$ dan $p = 8$:

$$S(8) = \frac{1}{0.05 + 0.95/8} = \frac{1}{0.16875} \approx 5.93, \qquad E(8) \approx 74.1\%$$

Batas teoretis: $1/0.05 = 20$. Walau 95% program paralel, seribu GPU pun tidak melampaui 20 kali.

**Gustafson** dengan $\phi = 0.95$ (diukur pada sistem 8 device): $S_G = 0.05 + 0.95 \times 8 = 7.65$. Nilainya berbeda karena asumsi dan definisi fraksinya berbeda.

### 7.6 Data parallelism dengan komunikasi

$T_{\text{comp}} = 800$ ms, $p = 8$, $T_{\text{comm}} = 25$ ms:

$$T_8 = \frac{800}{8} + 25 = 125 \text{ ms}, \quad S = \frac{800}{125} = 6.4, \quad E = 80\%$$

Jika dua device dengan shard sama besar menghasilkan $g_1 = [0.4, -0.2]$ dan $g_2 = [0.2, 0.6]$, maka $g = [0.3, 0.2]$.

### 7.7 Pipeline bubble

$K = 4$ stage:

| Micro-batch $m$ | Slot waktu | Utilisasi | Speedup terhadap satu device, $mK/(m+K-1)$ |
|---|---|---|---|
| 4 | 7 | 57.1% | 2.29 |
| 32 | 35 | 91.4% | 3.66 |

Micro-batch lebih banyak mengurangi bubble. Dalam praktik, micro-batch yang terlalu kecil membuat overhead meningkat.

### 7.8 Efek KV cache

Hitung skor query-key per head per layer untuk 100 langkah, dengan panjang konteks pada langkah $t$ sama dengan $t$.

- **Tanpa cache**, seluruh matriks $t \times t$ dihitung ulang: $\sum_{t=1}^{100} t^2 = 338{,}350$.
- **Dengan cache**, hanya satu baris baru: $\sum_{t=1}^{100} t = 5{,}050$.

Rasionya $67$ kali. Ini menghitung skor attention saja, bukan speedup total aplikasi. Rasio juga memakai asumsi bahwa versi tanpa cache menghitung matriks penuh.

## 8. Rangkuman dan Poin Penting

- RNN memiliki rantai dependensi sepanjang sequence; self-attention memutus rantai itu **di dalam satu layer**.
- Formulasi matriks menghubungkan struktur model dengan kemampuan accelerator.
- Posisi, head, FFN, dan batch dapat diparalelkan. Layer, forward-backward, dan generation antar-token tetap berurutan.
- Hilangnya recurrence membuat positional encoding diperlukan.
- Causal mask memungkinkan training decoder secara paralel tanpa kebocoran informasi masa depan.
- Harga paralelisme: komputasi kuadratik, memori, dan komunikasi.
- Amdahl dan work-span menjelaskan mengapa speedup memiliki batas.

**Benang merah:** dependensi pendek → formulasi matriks → pemanfaatan accelerator → skala ke banyak device → dibatasi memori, komunikasi, dan bagian sekuensial.

## 9. Quick Reference Card

### Istilah

| Istilah | Definisi singkat |
|---|---|
| Parallel processing | Eksekusi serentak bagian komputasi |
| Self-attention | Attention antar-posisi dalam satu sequence |
| Causal mask | Menutup akses ke posisi masa depan |
| Teacher forcing | Training dengan token sebelumnya yang benar |
| Work / Span | Total operasi / jalur dependensi terpanjang |
| All-reduce | Menggabungkan nilai semua device dan membagikan hasilnya |
| Pipeline bubble | Waktu menganggur stage pipeline |
| KV cache | Simpanan key dan value token lama |
| Prefill / Decode | Proses prompt / hasilkan token satu per satu |

### Rumus

| Nama | Rumus |
|---|---|
| Speedup, efficiency | $S = T_1/T_p$, $E = S/p$ |
| Amdahl | $S = 1/((1-f) + f/p)$ |
| Gustafson | $S_G = (1-\phi) + \phi p$ |
| Work-span | $\max(W/p, D) \le T_p \le W/p + D$ |
| Attention | $\text{softmax}(QK^\top/\sqrt{d_k})V$ |
| Head dimension (umum) | $d_k = d_{\text{model}}/h$ |
| Data parallel | $g = \frac{1}{p}\sum_k g_k$ |
| Pipeline | $T = (m+K-1)\tau$ |

### Simbol dan parameter

| Simbol | Fungsi | Contoh (model dasar asli) |
|---|---|---|
| $n$ | Panjang sequence | Bervariasi |
| $d_{\text{model}}$ | Dimensi representasi | 512 |
| $h$ | Jumlah head | 8 |
| $d_k, d_v$ | Dimensi per head | 64 |
| $d_{ff}$ | Dimensi tersembunyi FFN | 2048 |
| $N$ | Jumlah layer encoder, dan juga decoder | 6 |
| $p$ | Jumlah device | Bergantung sistem |

### Algoritma self-attention

1. Proyeksikan $X$ ke $Q, K, V$.
2. Hitung $QK^\top/\sqrt{d_k}$.
3. Terapkan mask bila perlu.
4. Softmax per baris.
5. Kalikan dengan $V$.
6. Gabungkan head dan proyeksikan dengan $W^O$.

### Prinsip

- Paralel dalam layer, sekuensial antar-layer.
- Paralel saat training, autoregressive saat generation.
- Lebih banyak device tidak otomatis lebih cepat.

## 10. Asesmen Pengetahuan

**Soal 1 (konseptual).** Mengapa RNN tidak dapat memproses seluruh posisi satu sequence secara paralel, sedangkan self-attention dapat? Sebutkan juga satu hal dalam Transformer yang tetap sekuensial.

**Soal 2 (analitis).** Training decoder memproses semua posisi sekaligus, tetapi generation menghasilkan token satu per satu. Mengapa tidak kontradiktif? Apa peran causal mask?

**Soal 3 (numerik).** Diketahui $q_1 = [2, 0]$, $k_1 = [1, 0]$, $k_2 = [0, 1]$, $v_1 = [10, 0]$, $v_2 = [0, 10]$, dan $d_k = 2$. Hitung $z_1$ **tanpa** mask.

**Soal 4 (numerik).** Sebuah training step memiliki 90% bagian yang dapat diparalelkan. (a) Hitung speedup dan efficiency dengan 4 GPU. (b) Hitung speedup maksimum teoretis. (c) Sebutkan satu alasan hasil nyata bisa lebih rendah.

**Soal 5 (analitis).** Sebuah model tidak muat pada satu GPU. Tim mengusulkan menambah GPU dengan data parallelism biasa. Apakah ini menyelesaikan masalah? Berikan alternatif beserta trade-off-nya.

## 11. Jawaban dan Pembahasan

### Jawaban 1

Pada RNN, $h_t$ memerlukan $h_{t-1}$, sehingga terbentuk rantai sepanjang $n$. Pada self-attention, $z_i$ hanya bergantung pada representasi dari layer sebelumnya, bukan pada $z_{i-1}$. Contoh yang tetap sekuensial: urutan antar-layer (atau generation antar-token).

### Jawaban 2

Saat training, token target yang benar sudah tersedia semuanya, sehingga setiap posisi dapat diprediksi serentak. Saat generation, token masa depan **belum ada**; token ke-$t+1$ baru dapat diproses setelah token ke-$t$ dipilih. Causal mask memastikan posisi $i$ hanya melihat posisi $j \le i$ pada input decoder yang sudah digeser, sehingga kondisi training konsisten dengan generation.

### Jawaban 3

1. Dot product: $q_1 \cdot k_1 = 2$ dan $q_1 \cdot k_2 = 0$.
2. Scaling: $2/\sqrt{2} = 1.4142$ dan $0$.
3. Eksponensial: $4.1133$ dan $1$; jumlah $5.1133$.
4. Bobot: $\alpha_{11} = 0.8044$ dan $\alpha_{12} = 0.1956$.
5. Hasil: $z_1 = 0.8044\,[10,0] + 0.1956\,[0,10] \approx [8.044,\; 1.956]$.

Query lebih cocok dengan $k_1$, sehingga output didominasi $v_1$.

### Jawaban 4

(a) $S = 1/(0.1 + 0.9/4) = 1/0.325 \approx 3.08$. Efficiency $E = 3.08/4 \approx 76.9\%$.

(b) $S_{\max} = 1/0.1 = 10$.

(c) Amdahl mengabaikan komunikasi, sinkronisasi, dan beban tidak seimbang. Jawaban lain yang relevan, misalnya keterbatasan data loading, juga benar.

### Jawaban 5

**Tidak.** Data parallelism biasa mereplikasi model penuh di setiap GPU. Alternatif:

- **Pipeline parallelism:** membagi layer; trade-off berupa bubble dan penyeimbangan stage.
- **Tensor parallelism:** membagi matriks dalam layer; trade-off berupa komunikasi yang sering.
- **Parameter partitioning seperti ZeRO:** mengurangi replikasi state; trade-off berupa komunikasi tambahan dan kompleksitas sistem. Untuk kasus ini, partisi **parameter** (tahap ketiga ZeRO) yang diperlukan jika bobot model sendiri tidak muat.

---

## Referensi

Daftar di bawah juga tercatat sebagai `sources` pada frontmatter.

[^vaswani2017]: Vaswani et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
[^sutskever2014]: Sutskever, Vinyals, Le (2014). Sequence to Sequence Learning with Neural Networks. https://arxiv.org/abs/1409.3215
[^bahdanau2015]: Bahdanau, Cho, Bengio (2015). Neural Machine Translation by Jointly Learning to Align and Translate. https://arxiv.org/abs/1409.0473
[^ba2016]: Ba, Kiros, Hinton (2016). Layer Normalization. https://arxiv.org/abs/1607.06450
[^amdahl1967]: Amdahl (1967). Validity of the single processor approach to achieving large scale computing capabilities. https://doi.org/10.1145/1465482.1465560
[^gustafson1988]: Gustafson (1988). Reevaluating Amdahl's law. https://doi.org/10.1145/42411.42415
[^brent1974]: Brent (1974). The parallel evaluation of general arithmetic expressions. https://doi.org/10.1145/321812.321815
[^huang2019]: Huang et al. (2019). GPipe. https://arxiv.org/abs/1811.06965
[^shoeybi2019]: Shoeybi et al. (2019). Megatron-LM. https://arxiv.org/abs/1909.08053
[^rajbhandari2020]: Rajbhandari et al. (2020). ZeRO. https://arxiv.org/abs/1910.02054
[^dao2022]: Dao et al. (2022). FlashAttention. https://arxiv.org/abs/2205.14135
[^pope2022]: Pope et al. (2022). Efficiently Scaling Transformer Inference. https://arxiv.org/abs/2211.05102
[^yu2022]: Yu et al. (2022). Orca. https://www.usenix.org/conference/osdi22/presentation/yu
[^leviathan2023]: Leviathan, Kalman, Matias (2023). Fast Inference from Transformers via Speculative Decoding. https://arxiv.org/abs/2211.17192
[^okf-spec]: Open Knowledge Format, Specification v0.3. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md

## Catatan Kepatuhan Format dan Verifikasi

- Struktur mengikuti OKF v0.3: satu concept document ber-`type`, dan `index.md` di root bundle yang mendeklarasikan `okf_version`.[^okf-spec] Nilai `type: Learning Material` dipilih oleh penulis; OKF tidak menetapkan daftar tipe.
- OKF menyatakan body berupa CommonMark dengan tabel dan footnote GFM, serta menyarankan tidak bergantung pada ekstensi lain. Dokumen ini memakai **LaTeX, Mermaid, dan Obsidian callouts** demi keterbacaan. Di consumer OKF lain, ketiganya mungkin tampil sebagai teks, blok kode, atau blockquote biasa.
- `[[WikiLinks]]` sengaja tidak dipakai karena OKF tidak menganggapnya sebagai link. Link Markdown standar tetap berfungsi di Obsidian.
- `status: draft` dan tidak adanya `verified` berarti dokumen **belum ditinjau manusia**. Setelah meninjau, ubah status dan tambahkan entri `verified` dengan actor `human:<id>`.
- Bundle ini lolos validator referensi OKF (0 error, 0 warning), dan keenam diagram lolos pemeriksaan sintaks Mermaid. Tampilan di Obsidian belum diuji.
- Halaman spesifikasi OKF dan keberadaan makalah Vaswani et al. diperiksa secara daring saat penyusunan. Angka dari makalah serta referensi lainnya ditulis dari pengetahuan model dan **belum dibuka ulang**, sehingga perlu dicek sebelum dikutip dalam karya ilmiah.