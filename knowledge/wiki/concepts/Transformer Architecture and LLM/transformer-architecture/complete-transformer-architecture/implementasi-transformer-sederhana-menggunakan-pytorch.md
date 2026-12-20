---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:implementasi-transformer-sederhana-menggunakan-pytorch
title: "Implementasi Transformer Sederhana Menggunakan PyTorch"
description: "Materi belajar mandiri tentang arsitektur Transformer lengkap (encoder-decoder): prasyarat, motivasi, matematika, diagram, contoh numerik, dan implementasi PyTorch yang telah dijalankan."
type: Tutorial
status: draft
confidence: 0.5
tags: [transformer, pytorch, attention, deep-learning, nlp, sequence-to-sequence]
generated: { by: claude/sonnet-5.5, at: "2026-12-20T06:00:00Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., 2017)"
  - id: bahdanau2014
    resource: https://arxiv.org/abs/1409.0473
    title: "Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., 2014)"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sequence to Sequence Learning with Neural Networks (Sutskever et al., 2014)"
  - id: hochreiter1997
    resource: https://doi.org/10.1162/neco.1997.9.8.1735
    title: "Long Short-Term Memory (Hochreiter & Schmidhuber, 1997)"
  - id: bengio1994
    resource: https://doi.org/10.1109/72.279181
    title: "Learning long-term dependencies with gradient descent is difficult (Bengio et al., 1994)"
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Layer Normalization (Ba et al., 2016)"
  - id: he2016
    resource: https://arxiv.org/abs/1512.03385
    title: "Deep Residual Learning for Image Recognition (He et al., 2016)"
  - id: srivastava2014
    resource: https://jmlr.org/papers/v15/srivastava14a.html
    title: "Dropout: A Simple Way to Prevent Neural Networks from Overfitting (Srivastava et al., 2014)"
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: "On Layer Normalization in the Transformer Architecture (Xiong et al., 2020)"
  - id: kingma2014
    resource: https://arxiv.org/abs/1412.6980
    title: "Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)"
  - id: szegedy2016
    resource: https://arxiv.org/abs/1512.00567
    title: "Rethinking the Inception Architecture for Computer Vision (Szegedy et al., 2016), asal label smoothing"
  - id: glorot2010
    resource: https://proceedings.mlr.press/v9/glorot10a.html
    title: "Understanding the difficulty of training deep feedforward neural networks (Glorot & Bengio, 2010)"
  - id: devlin2018
    resource: https://arxiv.org/abs/1810.04805
    title: "BERT: Pre-training of Deep Bidirectional Transformers (Devlin et al., 2018)"
  - id: annotated
    resource: https://nlp.seas.harvard.edu/annotated-transformer/
    title: "The Annotated Transformer (Harvard NLP)"
  - id: pytorchdocs
    resource: https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html
    title: "PyTorch documentation: torch.nn.Transformer"
  - id: okfspec
    resource: https://github.com/open-knowledge-format/open-knowledge-format
    title: "Open Knowledge Format (OKF) specification, v0.3"
relations: []
---


# Implementasi Transformer Sederhana Menggunakan PyTorch

> [!abstract] Ringkasan dokumen
> Dokumen ini menjelaskan arsitektur **Transformer lengkap (encoder-decoder)** dari konsep dasar hingga implementasi PyTorch yang dapat dijalankan. Kode pendamping ada di [`references/transformer.py`](references/transformer.py) dan juga disertakan utuh pada Bagian 4.12. Kode tersebut **telah dijalankan** untuk memverifikasi bahwa model dapat dilatih dan menghasilkan keluaran yang benar (lihat Bagian 4.12.3).

> [!info] Catatan format dokumen
> Dokumen ini berstatus `draft` dan **belum ditinjau manusia** (tidak ada bidang `verified`). Rincian kepatuhan terhadap OKF v0.3 dan keterbatasannya ada di bagian "Catatan Kepatuhan OKF dan Keterbatasan" menjelang akhir dokumen. Tautan antar-berkas memakai tautan Markdown standar, bukan `[[WikiLinks]]`, karena alasan yang dijelaskan di sana.

Pembagian dokumen:

1. Prasyarat dan fundamental
2. Pernyataan masalah dan motivasi
3. Definisi dan konsep inti
4. Penjelasan teknis terperinci (termasuk kode PyTorch lengkap)
5. Formulasi matematis
6. Diagram dan penjelasan visual
7. Contoh numerik
8. Ringkasan
9. Cheatsheet
10. Asesmen pengetahuan (5 soal)
11. Jawaban dan pembahasan

---

## 1. Prasyarat dan Fundamental

Bagian ini mengasumsikan Anda memiliki dasar pemrograman Python dan aljabar linear tingkat pengantar, tetapi belum tentu pernah mempelajari *deep learning* untuk data sekuensial.

### 1.1 Prasyarat matematika

| Konsep | Mengapa dibutuhkan | Ringkasan |
|---|---|---|
| Vektor dan matriks | Seluruh data dan parameter Transformer berupa tensor | Vektor adalah daftar bilangan berurutan; matriks adalah tabel dua dimensi. Bentuk (*shape*) `(m, n)` berarti m baris dan n kolom. |
| Perkalian matriks | Inti perhitungan atensi dan lapisan linear | $C = AB$ dengan $A \in \mathbb{R}^{m \times k}$, $B \in \mathbb{R}^{k \times n}$ menghasilkan $C \in \mathbb{R}^{m \times n}$. Dimensi dalam ($k$) harus sama. |
| *Dot product* | Ukuran kesesuaian dua vektor | $\mathbf{a}\cdot\mathbf{b} = \sum_i a_i b_i$. Nilainya besar bila kedua vektor searah. |
| Fungsi softmax | Mengubah skor menjadi distribusi probabilitas | $\mathrm{softmax}(z)_i = e^{z_i} / \sum_j e^{z_j}$. Keluaran bernilai positif dan berjumlah 1. |
| Rata-rata dan variansi | Dasar normalisasi dan argumen penskalaan | $\mu = \frac{1}{n}\sum x_i$, $\sigma^2 = \frac{1}{n}\sum (x_i-\mu)^2$. |
| *Cross-entropy* | Fungsi *loss* klasifikasi | $-\log p_{\text{kelas benar}}$. Makin kecil makin baik. |
| Turunan dan *gradient descent* | Cara model belajar | Parameter digeser berlawanan arah gradien *loss*. |

### 1.2 Prasyarat *deep learning*

- **Neural network dan *backpropagation*.** Jaringan berlapis dengan parameter yang dilatih lewat penurunan gradien.
- **Embedding.** Tabel pencarian (*lookup table*) yang memetakan ID token (bilangan bulat) ke vektor padat berdimensi $d_{\text{model}}$. Vektor ini ikut dilatih.
- **Tugas *sequence-to-sequence* (seq2seq).** Memetakan urutan masukan ke urutan keluaran dengan panjang yang bisa berbeda, misalnya terjemahan mesin. Pendekatan encoder-decoder untuk seq2seq dipopulerkan oleh Sutskever dkk.[^sutskever2014]
- **Jaringan rekuren (RNN/LSTM).** Memproses token satu per satu sambil membawa *hidden state*. LSTM dirancang untuk memperbaiki masalah ingatan jangka panjang RNN biasa.[^hochreiter1997]
- **Residual connection.** Jalur pintas $y = x + F(x)$ yang memudahkan pelatihan jaringan dalam.[^he2016]
- **Layer Normalization.** Menormalkan aktivasi pada tiap sampel sehingga pelatihan lebih stabil.[^ba2016]
- **Dropout.** Mematikan sebagian aktivasi secara acak saat pelatihan sebagai regularisasi.[^srivastava2014]

### 1.3 Prasyarat PyTorch

| Elemen | Fungsi |
|---|---|
| `torch.Tensor` | Struktur data utama (array multidimensi dengan dukungan gradien). |
| `nn.Module` | Kelas dasar untuk setiap lapisan/model; parameter terdaftar otomatis. |
| `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout` | Blok bangunan yang dipakai di sini. |
| `register_buffer` | Menyimpan tensor non-parameter (misalnya tabel *positional encoding*) yang ikut berpindah perangkat dan tersimpan di `state_dict`. |
| `view`, `transpose`, `contiguous` | Mengubah bentuk dan urutan dimensi tensor, kunci pada *multi-head attention*. |
| *Broadcasting* | Aturan penyesuaian bentuk otomatis, dipakai pada *mask*. |

### 1.4 Hubungan prasyarat dengan topik utama

```mermaid
flowchart LR
    A["Vektor dan matriks"] --> D["Scaled dot-product attention"]
    B["Softmax"] --> D
    C["Embedding"] --> E["Input Transformer"]
    D --> F["Multi-head attention"]
    F --> G["Encoder dan Decoder"]
    H["Residual dan LayerNorm"] --> G
    E --> G
    I["Cross-entropy dan Adam"] --> J["Pelatihan"]
    G --> J
```

Diagram di atas menunjukkan bahwa atensi dibangun dari aljabar linear dan softmax; atensi jamak, residual, dan normalisasi dirakit menjadi encoder-decoder; dan seluruhnya dilatih dengan *cross-entropy* serta optimizer berbasis gradien.

---

## 2. Pernyataan Masalah dan Motivasi

### 2.1 Masalah yang ingin diselesaikan

Banyak tugas melibatkan data berurutan: kalimat, kode program, deret waktu. Tantangan utamanya adalah **memodelkan ketergantungan antar-elemen**, termasuk elemen yang berjauhan. Pada kalimat "Buku yang kemarin dibeli oleh adik saya di toko itu *sangat menarik*", predikat "menarik" bergantung pada subjek "buku" yang terpisah beberapa kata.

### 2.2 Mengapa masalah ini sulit

- Makna suatu token bergantung pada konteks, sehingga representasi token harus *kontekstual*.
- Panjang urutan bervariasi.
- Urutan kata mengubah makna, jadi informasi posisi tidak boleh hilang.

### 2.3 Keterbatasan pendekatan sebelumnya

| Pendekatan | Keterbatasan |
|---|---|
| RNN/LSTM seq2seq | Pemrosesan **sekuensial**: langkah ke-$t$ menunggu langkah ke-$t-1$, sehingga sulit diparalelkan. Sinyal dan gradien antar-posisi jauh harus melewati banyak langkah, dan kesulitan belajar ketergantungan jangka panjang telah dianalisis sejak lama.[^bengio1994] |
| Encoder-decoder RNN tanpa atensi | Seluruh kalimat sumber dipadatkan menjadi satu vektor berukuran tetap (*bottleneck*), yang menyulitkan kalimat panjang.[^bahdanau2014] |
| RNN dengan atensi | Atensi memperbaiki *bottleneck* dengan membiarkan decoder "melihat" semua posisi sumber, tetapi komputasi dasarnya masih rekuren dan karenanya sekuensial.[^bahdanau2014] |

### 2.4 Mengapa Transformer diperlukan

Vaswani dkk. mengusulkan arsitektur yang **menghapus rekurensi sepenuhnya** dan hanya bertumpu pada mekanisme atensi, dengan dua keuntungan utama:[^vaswani2017]

1. **Paralelisasi.** Semua posisi dalam satu urutan diproses sekaligus, sehingga pelatihan memanfaatkan perangkat keras paralel (GPU/TPU) jauh lebih efisien.
2. **Jalur pendek antar-posisi.** Dua posisi mana pun terhubung langsung dalam satu lapisan atensi, sehingga panjang lintasan maksimum adalah $O(1)$ (pada RNN $O(n)$).

### 2.5 Signifikansi praktis

Arsitektur Transformer menjadi fondasi banyak model modern: terjemahan mesin, ringkasan teks, model bahasa, serta varian *encoder-only* seperti BERT.[^devlin2018] Memahami versi encoder-decoder lengkap memberi dasar untuk memahami seluruh varian tersebut.

> [!note] Fakta, interpretasi, dan ilustrasi
> Dokumen ini membedakan tiga hal. **Fakta ilmiah/teknis** dirujuk ke sumber (catatan kaki). **Pilihan implementasi** (misalnya inisialisasi Xavier) diberi label sebagai pilihan implementasi. **Ilustrasi** (angka pada contoh numerik) dibuat untuk pengajaran, bukan hasil eksperimen penelitian.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi formal

| Istilah | Definisi |
|---|---|
| **Token** | Satuan diskret masukan (kata, subkata, karakter) yang direpresentasikan sebagai ID bilangan bulat. |
| **Embedding** | Pemetaan ID token ke vektor $\in \mathbb{R}^{d_{\text{model}}}$ yang dapat dilatih. |
| **Atensi (*attention*)** | Fungsi yang memetakan sebuah *query* dan himpunan pasangan *key-value* menjadi keluaran berupa jumlah berbobot dari *value*; bobot dihitung dari kesesuaian *query* dengan *key* masing-masing.[^vaswani2017] |
| **Self-attention** | Atensi yang *query*, *key*, dan *value*-nya berasal dari urutan yang sama. |
| **Cross-attention** (*encoder-decoder attention*) | Atensi yang *query* berasal dari decoder, sedangkan *key* dan *value* berasal dari keluaran encoder. |
| **Multi-head attention** | Beberapa atensi paralel pada subruang berbeda, hasilnya digabung dan diproyeksikan. |
| **Position-wise FFN** | Jaringan dua lapisan linear yang diterapkan identik dan independen pada tiap posisi. |
| **Encoder** | Tumpukan $N$ lapisan yang mengubah urutan sumber menjadi representasi kontekstual (*memory*). |
| **Decoder** | Tumpukan $N$ lapisan yang menghasilkan urutan target satu token demi satu secara *auto-regressive*, dengan melihat *memory* encoder. |
| **Mask** | Tensor boolean yang menandai posisi yang boleh diperhatikan (*True*) atau harus diblokir (*False*). |
| **Auto-regressive** | Prediksi token ke-$t$ bergantung pada token ke-1 hingga ke-$(t-1)$ yang sudah dihasilkan. |
| **Teacher forcing** | Saat pelatihan, decoder diberi token target yang benar (digeser satu posisi) alih-alih token hasil prediksinya sendiri. |
| **Logits** | Skor mentah sebelum softmax. |

### 3.2 Hubungan antar-konsep

- *Multi-head attention* adalah $h$ buah *scaled dot-product attention* yang dijalankan paralel.
- Satu **lapisan encoder** = *self-attention* + FFN. Satu **lapisan decoder** = *masked self-attention* + *cross-attention* + FFN. Setiap sub-lapisan dibungkus *residual connection* dan *Layer Normalization*.
- *Encoder* dan *decoder* terhubung hanya lewat *cross-attention*: *memory* encoder menjadi *key* dan *value* bagi setiap lapisan decoder.

### 3.3 Konsep yang sering tertukar

| Sering tertukar | Perbedaan |
|---|---|
| $d_{\text{model}}$ vs $d_k$ | $d_{\text{model}}$ adalah lebar representasi di seluruh model; $d_k = d_{\text{model}}/h$ adalah lebar per *head*. |
| *Padding mask* vs *causal mask* | *Padding mask* menyembunyikan token `<pad>` (berlaku di encoder dan decoder). *Causal mask* menyembunyikan token **masa depan** (hanya di *self-attention* decoder). Pada decoder keduanya digabung dengan operasi AND. |
| *Self-attention* vs *cross-attention* | Berbeda pada asal *key*/*value*: urutan sendiri vs keluaran encoder. |
| *Positional encoding* vs *embedding* | *Embedding* membawa makna token; *positional encoding* membawa posisi. Keduanya **dijumlahkan**, bukan digabung (*concatenate*). |
| *Teacher forcing* vs inferensi | Pelatihan: seluruh target tersedia dan diproses paralel dengan *causal mask*. Inferensi: token dihasilkan satu per satu. |
| *Post-LN* vs *Pre-LN* | *Post-LN* (paper asli): $\mathrm{LN}(x + F(x))$. *Pre-LN*: $x + F(\mathrm{LN}(x))$. Xiong dkk. menunjukkan *Pre-LN* lebih stabil dan dapat mengurangi kebutuhan *warm-up*.[^xiong2020] Dokumen ini mengimplementasikan *Post-LN* sesuai paper asli. |
| Bobot atensi vs "penjelasan" model | Bobot atensi adalah komponen perhitungan. Apakah bobot itu merupakan penjelasan kausal atas keputusan model masih diperdebatkan dalam literatur, sehingga jangan diperlakukan sebagai bukti penalaran model. |
| Implementasi ini vs `nn.Transformer` | PyTorch menyediakan `torch.nn.Transformer`.[^pytorchdocs] Implementasi di sini ditulis dari nol agar setiap komponen dapat dipelajari; versi bawaan PyTorch lebih teroptimasi dan memiliki konvensi *mask* sendiri. |

---
## 4. Penjelasan Teknis Terperinci

### 4.1 Gambaran umum dan alur data

Transformer adalah model encoder-decoder. Encoder membaca seluruh kalimat sumber sekaligus. Decoder menghasilkan kalimat target token demi token, dan pada setiap lapisan "bertanya" kepada encoder lewat *cross-attention*.[^vaswani2017]

Notasi bentuk tensor yang dipakai di seluruh dokumen: $B$ = ukuran *batch*, $S$ = panjang sumber, $T$ = panjang target, $D = d_{\text{model}}$, $H$ = jumlah *head*, $d_k = D/H$.

| Tahap | Operasi | Bentuk keluaran |
|---|---|---|
| 1 | ID token sumber | $(B, S)$ |
| 2 | Embedding $\times \sqrt{D}$ + *positional encoding* + dropout | $(B, S, D)$ |
| 3 | $N$ lapisan encoder | $(B, S, D)$ (*memory*) |
| 4 | ID token target (digeser) | $(B, T)$ |
| 5 | Embedding $\times \sqrt{D}$ + *positional encoding* + dropout | $(B, T, D)$ |
| 6 | $N$ lapisan decoder (melihat *memory*) | $(B, T, D)$ |
| 7 | Proyeksi linear ke kosakata (*generator*) | $(B, T, V_{\text{tgt}})$ (*logits*) |
| 8 | Softmax + *cross-entropy* (latih) atau argmax (inferensi) | skalar / $(B, T)$ |

### 4.2 Embedding dan *positional encoding*

Atensi pada dasarnya tidak peka urutan: bila posisi token diacak, jumlah berbobotnya hanya mengikuti pengacakan itu. Karena tidak ada rekurensi atau konvolusi, informasi posisi harus ditambahkan secara eksplisit. Paper asli memakai *positional encoding* sinusoidal yang dijumlahkan ke embedding; eksperimen paper dengan *positional embedding* yang dilatih memberi hasil hampir sama.[^vaswani2017]

Embedding dikalikan $\sqrt{D}$ sebelum dijumlahkan dengan *positional encoding*, sesuai paper.[^vaswani2017] Alasan yang lazim diberikan adalah agar skala embedding sebanding dengan *positional encoding* yang bernilai di $[-1, 1]$; ini penjelasan pengajaran, bukan klaim eksplisit paper.

### 4.3 *Scaled dot-product attention*

Intuisi: setiap token mengajukan **pertanyaan** (*query*), setiap token juga memajang **label** (*key*) dan **isi** (*value*). Kecocokan *query* dengan *key* menentukan seberapa besar isi sebuah token diambil. Hasilnya adalah campuran berbobot dari isi seluruh token.

Langkah: (1) hitung skor $QK^\top$; (2) bagi dengan $\sqrt{d_k}$; (3) terapkan *mask*; (4) softmax per baris; (5) kalikan dengan $V$.

### 4.4 *Multi-head attention*

Satu atensi hanya menghasilkan satu pola pembobotan. Dengan $h$ *head* pada subruang berdimensi $d_k = D/h$, model dapat memperhatikan beberapa jenis hubungan sekaligus. Karena $d_k = D/h$, biaya komputasi total mendekati satu atensi tunggal berdimensi penuh.[^vaswani2017]

### 4.5 *Position-wise feed-forward network*

Setelah atensi mencampur informasi antar-posisi, FFN memproses tiap posisi secara independen dengan dua transformasi linear dan ReLU di antaranya. Paper memakai $D = 512$ dan $d_{ff} = 2048$.[^vaswani2017]

### 4.6 *Residual connection* dan *Layer Normalization*

Setiap sub-lapisan dibungkus: $\mathrm{LayerNorm}(x + \mathrm{Dropout}(\mathrm{Sublayer}(x)))$. *Residual connection* memudahkan aliran gradien pada tumpukan dalam;[^he2016] *Layer Normalization* menstabilkan skala aktivasi per posisi.[^ba2016] Dropout diterapkan pada keluaran sub-lapisan sebelum penjumlahan dan pada jumlah embedding dengan *positional encoding*.[^vaswani2017]

### 4.7 Lapisan encoder dan decoder

- **Encoder layer:** *self-attention* (dengan *padding mask* sumber) → Add&Norm → FFN → Add&Norm.
- **Decoder layer:** *masked self-attention* (padding + kausal) → Add&Norm → *cross-attention* (*query* dari decoder, *key/value* dari *memory*) → Add&Norm → FFN → Add&Norm.

### 4.8 *Masking*

Ada dua jenis *mask*, keduanya berupa tensor boolean dengan konvensi **True = boleh diperhatikan**:

1. ***Padding mask*.** Batch berisi kalimat berbeda panjang yang diisi token `<pad>` hingga sama panjang. Posisi `<pad>` sebagai *key* harus diblokir agar tidak ikut dibobotkan.
2. ***Causal mask*.** Pada pelatihan dengan *teacher forcing*, seluruh target diproses paralel. Tanpa pembatas, posisi ke-$t$ dapat "mengintip" token ke-$(t+1)$ yang justru harus diprediksi. *Causal mask* (segitiga bawah) menjamin posisi ke-$t$ hanya melihat posisi $\le t$.

Ilustrasi *causal mask* untuk $T=4$ (baris = *query*, kolom = *key*; 1 = boleh, 0 = diblokir):

```text
            key: 0  1  2  3
query 0         [1  0  0  0]
query 1         [1  1  0  0]
query 2         [1  1  1  0]
query 3         [1  1  1  1]
```

Implementasi memakai `masked_fill(~mask, -1e9)` sebelum softmax, sehingga bobot posisi terblokir menjadi $\approx 0$. Nilai $-10^9$ dipilih alih-alih $-\infty$ agar baris yang seluruhnya terblokir tidak menghasilkan `NaN` (pilihan implementasi).

### 4.9 Keluaran dan *loss*

*Generator* (lapisan linear $D \to V_{\text{tgt}}$) menghasilkan *logits* untuk tiap posisi target. Pelatihan meminimalkan *cross-entropy* antara distribusi prediksi dan token target sebenarnya; token `<pad>` diabaikan lewat `ignore_index`. Paper asli juga membagi bobot matriks antara dua *embedding* dan lapisan linear pra-softmax;[^vaswani2017] implementasi sederhana ini **tidak** melakukan pembagian bobot tersebut.

### 4.10 Pelatihan

- **Teacher forcing.** Masukan decoder adalah target digeser kanan (diawali `<bos>`), label adalah target digeser kiri (diakhiri `<eos>`).
- **Optimizer.** Paper memakai Adam[^kingma2014] dengan $\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$ dan jadwal *learning rate* dengan *warm-up* 4000 langkah (Persamaan E10).[^vaswani2017] Demo di bawah memakai *learning rate* konstan $10^{-3}$ untuk kesederhanaan.
- **Regularisasi.** Dropout $P_{\text{drop}} = 0.1$ dan *label smoothing* $\epsilon_{ls} = 0.1$ (asalnya dari Szegedy dkk.[^szegedy2016]) pada paper asli; demo tidak memakai *label smoothing*.[^vaswani2017]
- **Inisialisasi.** Demo memakai Xavier/Glorot uniform[^glorot2010] pada semua parameter berdimensi ≥ 2. Ini pilihan implementasi (mengikuti *The Annotated Transformer*[^annotated]), bukan ketentuan paper.

### 4.11 Inferensi

*Greedy decoding*: mulai dari `<bos>`, ulangi (jalankan decoder pada prefiks, ambil argmax pada posisi terakhir, tambahkan ke prefiks) hingga `<eos>` atau panjang maksimum. Paper memakai *beam search* (ukuran 4, *length penalty* 0.6) untuk terjemahan;[^vaswani2017] implementasi ini sengaja memakai *greedy* agar sederhana. Perhatikan bahwa implementasi ini menghitung ulang seluruh prefiks pada tiap langkah (tanpa *key-value cache*), sehingga tidak efisien untuk urutan panjang.

### 4.12 Implementasi lengkap dengan PyTorch

#### 4.12.1 Struktur modul

```mermaid
flowchart TB
    T["Transformer"] --> PE["PositionalEncoding"]
    T --> EN["Encoder"]
    T --> DE["Decoder"]
    T --> GEN["generator: nn.Linear"]
    EN --> EL["EncoderLayer x N"]
    DE --> DL["DecoderLayer x N"]
    EL --> MHA["MultiHeadAttention"]
    EL --> FFN["PositionwiseFeedForward"]
    EL --> SC["SublayerConnection"]
    DL --> MHA
    DL --> FFN
    DL --> SC
```

#### 4.12.2 Kode sumber

Kode berikut identik dengan [`script/transformer.py`](knowledge/wiki/concepts/Transformer Architecture and LLM/appendices/script/transformer.py). Jalankan dengan `python transformer.py`.

```python
"""
transformer.py — Implementasi Transformer encoder-decoder sederhana dengan PyTorch.

Mengikuti arsitektur Vaswani et al. (2017), "Attention Is All You Need":
  - Sinusoidal positional encoding
  - Scaled dot-product attention & multi-head attention
  - Position-wise feed-forward network
  - Residual connection + Layer Normalization (Post-LN, seperti paper asli)
  - Encoder (N layer), Decoder (N layer), masking (padding & causal)
  - Greedy decoding untuk inferensi

Konvensi mask: tensor boolean, True = posisi BOLEH diperhatikan, False = diblokir.
Bentuk tensor: B = batch, S = panjang sumber, T = panjang target, D = d_model, H = n_heads.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Positional Encoding
# --------------------------------------------------------------------------- #
class PositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/D)),  PE(pos, 2i+1) = cos(pos / 10000^(2i/D))."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)                               # (max_len, D)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)
        # exp(-(2i) * ln(10000) / D) == 1 / 10000^(2i/D)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )                                                                # (D/2,)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))                      # (1, max_len, D); bukan parameter

    def forward(self, x: torch.Tensor) -> torch.Tensor:                  # x: (B, L, D)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# --------------------------------------------------------------------------- #
# 2. Attention
# --------------------------------------------------------------------------- #
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """
    q: (B, H, Lq, dk)   k: (B, H, Lk, dk)   v: (B, H, Lk, dv)
    mask: broadcastable ke (B, H, Lq, Lk); True = boleh, False = diblokir.
    Mengembalikan (output, attn_weights).
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)                    # (B, H, Lq, Lk)
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)                         # blokir -> softmax ~ 0
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights                                          # (B, H, Lq, dv)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model harus habis dibagi n_heads"
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attn = None   # menyimpan bobot atensi terakhir (untuk visualisasi/debug)

    def _split(self, x):                                                 # (B, L, D) -> (B, H, L, dk)
        B, L, _ = x.shape
        return x.view(B, L, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        out, self.attn = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        B, _, L, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.d_k)  # concat head
        return self.w_o(out)


# --------------------------------------------------------------------------- #
# 3. Feed-Forward, sublayer wrapper
# --------------------------------------------------------------------------- #
class PositionwiseFeedForward(nn.Module):
    """FFN(x) = max(0, x W1 + b1) W2 + b2  (diterapkan independen pada tiap posisi)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class SublayerConnection(nn.Module):
    """Post-LN: LayerNorm(x + Dropout(Sublayer(x))) — sesuai paper asli."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


# --------------------------------------------------------------------------- #
# 4. Encoder & Decoder
# --------------------------------------------------------------------------- #
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub1 = SublayerConnection(d_model, dropout)
        self.sub2 = SublayerConnection(d_model, dropout)

    def forward(self, x, src_mask):
        x = self.sub1(x, lambda z: self.self_attn(z, z, z, src_mask))
        return self.sub2(x, self.ffn)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)   # masked self-attention
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)  # encoder-decoder attention
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.sub1 = SublayerConnection(d_model, dropout)
        self.sub2 = SublayerConnection(d_model, dropout)
        self.sub3 = SublayerConnection(d_model, dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.sub1(x, lambda z: self.self_attn(z, z, z, tgt_mask))
        x = self.sub2(x, lambda z: self.cross_attn(z, memory, memory, src_mask))
        return self.sub3(x, self.ffn)


class Encoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


# --------------------------------------------------------------------------- #
# 5. Model lengkap
# --------------------------------------------------------------------------- #
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.d_model, self.pad_idx = d_model, pad_idx
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_idx)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_layers, d_model, n_heads, d_ff, dropout)
        self.generator = nn.Linear(d_model, tgt_vocab)                   # proyeksi ke logits kosakata

        for p in self.parameters():                                      # inisialisasi Xavier (Glorot)
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    # ---- mask ----
    def make_src_mask(self, src):                                        # (B, S) -> (B, 1, 1, S)
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):                                        # (B, T) -> (B, 1, T, T)
        T = tgt.size(1)
        pad = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)            # (B, 1, 1, T)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=tgt.device))  # (T, T)
        return pad & causal                                              # broadcast -> (B, 1, T, T)

    # ---- sub-modul ----
    def encode(self, src, src_mask):
        x = self.src_embed(src) * math.sqrt(self.d_model)
        return self.encoder(self.pos_enc(x), src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        x = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        return self.decoder(self.pos_enc(x), memory, src_mask, tgt_mask)

    def forward(self, src, tgt):
        """Teacher forcing. Mengembalikan logits (B, T, tgt_vocab)."""
        src_mask, tgt_mask = self.make_src_mask(src), self.make_tgt_mask(tgt)
        memory = self.encode(src, src_mask)
        return self.generator(self.decode(tgt, memory, src_mask, tgt_mask))

    @torch.no_grad()
    def greedy_decode(self, src, bos_idx: int, eos_idx: int, max_len: int = 50):
        self.eval()
        src_mask = self.make_src_mask(src)
        memory = self.encode(src, src_mask)
        ys = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
        for _ in range(max_len - 1):
            out = self.decode(ys, memory, src_mask, self.make_tgt_mask(ys))
            next_tok = self.generator(out[:, -1]).argmax(-1, keepdim=True)   # (B, 1)
            ys = torch.cat([ys, next_tok], dim=1)
            if (next_tok == eos_idx).all():
                break
        return ys


# --------------------------------------------------------------------------- #
# 6. Demo: tugas "membalik urutan" (toy sequence-to-sequence)
# --------------------------------------------------------------------------- #
def make_batch(batch_size, seq_len, vocab, pad=0, bos=1, eos=2, device="cpu"):
    """Token data bernilai 3..vocab-1. Target = urutan dibalik."""
    data = torch.randint(3, vocab, (batch_size, seq_len), device=device)
    src = data
    rev = data.flip(1)
    bos_col = torch.full((batch_size, 1), bos, device=device)
    eos_col = torch.full((batch_size, 1), eos, device=device)
    tgt_in = torch.cat([bos_col, rev], dim=1)       # input decoder (digeser kanan)
    tgt_out = torch.cat([rev, eos_col], dim=1)      # label (digeser kiri)
    return src, tgt_in, tgt_out


if __name__ == "__main__":
    torch.manual_seed(0)
    V, SEQ = 12, 6
    model = Transformer(V, V, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1)
    print("Jumlah parameter:", sum(p.numel() for p in model.parameters()))

    optim = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    for step in range(1, 601):
        model.train()
        src, tgt_in, tgt_out = make_batch(64, SEQ, V)
        logits = model(src, tgt_in)                                      # (B, T, V)
        loss = loss_fn(logits.reshape(-1, V), tgt_out.reshape(-1))
        optim.zero_grad()
        loss.backward()
        optim.step()
        if step % 100 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    src, _, tgt_out = make_batch(4, SEQ, V)
    pred = model.greedy_decode(src, bos_idx=1, eos_idx=2, max_len=SEQ + 2)
    for s, p in zip(src, pred):
        print("src :", s.tolist(), "-> pred:", p.tolist()[1:])
```

Penjelasan bagian-bagian penting:

| Bagian | Penjelasan |
|---|---|
| `PositionalEncoding` | Membangun tabel $(1, L_{\max}, D)$ sekali di konstruktor dan menyimpannya sebagai *buffer*. Suku $1/10000^{2i/D}$ dihitung stabil sebagai $\exp(-2i \ln 10000 / D)$. |
| `scaled_dot_product_attention` | Implementasi langsung Persamaan E3, dengan `-1e9` pada posisi terblokir. Mengembalikan juga bobot atensi untuk inspeksi. |
| `MultiHeadAttention` | Empat lapisan linear ($W^Q, W^K, W^V, W^O$). `_split` membentuk ulang $(B, L, D) \to (B, H, L, d_k)$; setelah atensi, `transpose` + `contiguous().view` menggabungkan kembali *head*. |
| `SublayerConnection` | Menerapkan Post-LN: `norm(x + dropout(sublayer(x)))`. Sub-lapisan dioper sebagai fungsi (*lambda*) sehingga satu kelas melayani atensi maupun FFN. |
| `DecoderLayer` | Tiga sub-lapisan; *cross-attention* memanggil `cross_attn(z, memory, memory, src_mask)`: *query* dari decoder, *key/value* dari encoder. |
| `make_tgt_mask` | `pad & causal`: *padding mask* berbentuk $(B,1,1,T)$ di-*broadcast* dengan *causal mask* $(T,T)$ menjadi $(B,1,T,T)$. |
| `forward` | Alur *teacher forcing*: bangun *mask* → encode → decode → generator. |
| `greedy_decode` | Dekode auto-regresif dengan `@torch.no_grad()` dan `eval()` (mematikan dropout). |
| `make_batch` | Membangkitkan data mainan: target adalah urutan sumber yang **dibalik**. Token data dipilih dari 3 hingga $V-1$; ID 0, 1, 2 dicadangkan untuk `<pad>`, `<bos>`, `<eos>`. |

#### 4.12.3 Hasil eksekusi (verifikasi)

Kode di atas dijalankan dengan `torch.manual_seed(0)`, konfigurasi $V=12$, $D=64$, $H=4$, $N=2$, $d_{ff}=128$, dropout 0.1, Adam dengan $\text{lr}=10^{-3}$, 600 langkah, *batch* 64, panjang urutan 6, pada CPU. Keluaran yang diamati:

```text
Jumlah parameter: 169740
step  100 | loss 1.1784
step  200 | loss 0.6632
step  300 | loss 0.3688
step  400 | loss 0.2898
step  500 | loss 0.1966
step  600 | loss 0.1137
src : [7, 10, 11, 9, 3, 11] -> pred: [11, 3, 9, 11, 10, 7, 2]
src : [9, 4, 11, 8, 6, 9]   -> pred: [9, 6, 8, 11, 4, 9, 2]
src : [7, 9, 7, 8, 4, 7]    -> pred: [7, 4, 8, 7, 9, 7, 2]
src : [11, 9, 3, 7, 3, 8]   -> pred: [8, 3, 7, 3, 9, 11, 2]
```

Keempat urutan dibalik dengan benar dan diakhiri token `<eos>` (ID 2). Angka *loss* per langkah dan keluaran pasti dapat berbeda antar versi PyTorch dan perangkat keras; yang dapat diharapkan adalah *loss* yang menurun dan pembalikan yang benar. Pengujian ini hanya memverifikasi bahwa implementasi berfungsi pada tugas mainan, bukan kualitas pada tugas bahasa nyata. Jumlah parameter 169.740 cocok dengan perhitungan manual pada Bagian 7.8.

### 4.13 Asumsi, keterbatasan, kelebihan, dan kekurangan

| Aspek | Penjelasan |
|---|---|
| Asumsi | Informasi posisi cukup ditangkap oleh *positional encoding*; panjang urutan tidak melebihi $L_{\max}$ pada tabel posisi; tokenisasi sudah dilakukan sebelumnya. |
| Kelebihan | Paralelisasi tinggi; lintasan antar-posisi $O(1)$; arsitektur seragam dan mudah diskalakan.[^vaswani2017] |
| Kekurangan | Biaya komputasi dan memori atensi tumbuh **kuadratik** terhadap panjang urutan ($O(n^2 d)$);[^vaswani2017] tidak punya bias induktif urutan bawaan sehingga bergantung pada *positional encoding*. |
| Keterbatasan implementasi ini | Tanpa *key-value cache*, tanpa *beam search*, tanpa *label smoothing*, tanpa jadwal *learning rate*, tanpa pembagian bobot, tanpa tokenizer, dan hanya diuji pada tugas mainan. |

### 4.14 Aplikasi dan kasus penggunaan

- **Terjemahan mesin**: kasus asal arsitektur encoder-decoder ini.[^vaswani2017]
- **Ringkasan teks dan tanya-jawab generatif** (encoder-decoder).
- **Model *encoder-only*** seperti BERT untuk klasifikasi dan pemahaman teks.[^devlin2018]
- **Model *decoder-only*** untuk pembangkitan teks.

---
## 5. Formulasi Matematis dan Persamaan

### 5.1 Tabel simbol

| Simbol | Arti | Bentuk / nilai tipikal |
|---|---|---|
| $B$ | Ukuran *batch* | skalar |
| $S$, $T$ | Panjang urutan sumber, target | skalar |
| $D = d_{\text{model}}$ | Lebar representasi model | 512 (paper), 64 (demo) |
| $h$ (atau $H$) | Jumlah *head* atensi | 8 (paper), 4 (demo) |
| $d_k, d_v$ | Dimensi *key* dan *value* per *head*, $d_k = d_v = D/h$ | 64 (paper), 16 (demo) |
| $d_{ff}$ | Lebar lapisan tersembunyi FFN | 2048 (paper), 128 (demo) |
| $N$ | Jumlah lapisan encoder (dan decoder) | 6 (paper), 2 (demo) |
| $V$ | Ukuran kosakata | bervariasi |
| $Q, K, V$ | Matriks *query*, *key*, *value* | $(L_q, d_k)$, $(L_k, d_k)$, $(L_k, d_v)$ |
| $W^Q_i, W^K_i, W^V_i$ | Proyeksi masukan *head* ke-$i$ | $(D, d_k)$ |
| $W^O$ | Proyeksi keluaran gabungan *head* | $(hd_v, D)$ |
| $\gamma, \beta$ | Parameter skala dan geser LayerNorm | $(D,)$ |
| $\epsilon$ | Konstanta kecil penstabil numerik | sekitar $10^{-5}$ (nilai bawaan PyTorch `LayerNorm`) |

Catatan konsistensi: dalam dokumen ini $V$ dipakai untuk **dua hal berbeda** menurut konteks, yaitu matriks *value* ($V$ tercetak di tengah rumus atensi) dan ukuran kosakata ($V_{\text{src}}, V_{\text{tgt}}$ atau $V$ pada Bagian 4.12). Pada rumus atensi, $V$ selalu matriks *value*.

---

### Persamaan E1: *Positional encoding* sinusoidal

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/D}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/D}}\right)
$$

- **Simbol:** $pos$ = indeks posisi token ($0,1,2,\dots$); $i$ = indeks pasangan dimensi ($0 \le i < D/2$); $D$ = lebar model.
- **Cara membaca:** "Dimensi genap ke-$2i$ pada posisi $pos$ bernilai sinus dari $pos$ dibagi $10000$ pangkat $2i/D$; dimensi ganjil ke-$(2i+1)$ bernilai kosinus dari sudut yang sama."
- **Intuisi:** Setiap pasangan dimensi adalah gelombang dengan panjang gelombang berbeda, dari $2\pi$ (dimensi awal, berubah cepat) hingga sekitar $10000 \cdot 2\pi$ (dimensi akhir, berubah lambat), mirip representasi bilangan dengan "jarum jam" berkecepatan berbeda. Paper mengajukan hipotesis bahwa bentuk ini memudahkan model mempelajari atensi berdasarkan posisi relatif, karena $PE_{pos+k}$ dapat dinyatakan sebagai fungsi linear dari $PE_{pos}$ untuk $k$ tetap.[^vaswani2017]
- **Asumsi dan kondisi:** $D$ genap; $pos < L_{\max}$ (tabel dibangun untuk panjang maksimum tertentu). Fungsi ini deterministik dan tidak dilatih.
- **Peran:** Menyuntikkan informasi urutan ke representasi yang selainnya tidak mengenal urutan.

### Persamaan E2: Skala embedding

$$
\mathbf{x}_{pos} = \sqrt{D}\; E[w_{pos}] + PE_{pos}
$$

- **Simbol:** $E[w_{pos}] \in \mathbb{R}^D$ = baris tabel embedding untuk token $w_{pos}$; $PE_{pos} \in \mathbb{R}^D$ dari E1.
- **Cara membaca:** "Representasi masukan di posisi $pos$ adalah embedding token yang diperbesar $\sqrt{D}$ kali, ditambah *positional encoding* posisi itu."
- **Intuisi:** Paper menyatakan perkalian $\sqrt{D}$ pada bobot embedding;[^vaswani2017] alasan yang lazim dikemukakan adalah menjaga agar sinyal makna tidak tenggelam oleh *positional encoding* (yang bernilai di $[-1,1]$). Ini penjelasan pengajaran, bukan klaim eksplisit paper.
- **Asumsi:** Embedding diinisialisasi dengan skala kecil sehingga perkalian ini bermakna. 
- **Peran:** Menyiapkan masukan encoder dan decoder.

### Persamaan E3: *Scaled dot-product attention*

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}} + M\right) V
$$

dengan $M_{ij} = 0$ bila posisi $j$ boleh diperhatikan oleh posisi $i$, dan $M_{ij} = -\infty$ (dalam kode: $-10^9$) bila diblokir.

- **Simbol:** $Q \in \mathbb{R}^{L_q \times d_k}$, $K \in \mathbb{R}^{L_k \times d_k}$, $V \in \mathbb{R}^{L_k \times d_v}$; $M \in \mathbb{R}^{L_q \times L_k}$ = *mask* aditif; softmax diterapkan **per baris** (atas indeks kunci).
- **Cara membaca:** "Hitung kemiripan tiap *query* dengan tiap *key* (perkalian titik), skalakan dengan $1/\sqrt{d_k}$, blokir posisi terlarang, ubah tiap baris menjadi distribusi probabilitas, lalu ambil rata-rata berbobot dari *value*."
- **Intuisi:** Baris ke-$i$ dari $\mathrm{softmax}(\cdot)$ adalah "peta perhatian" token ke-$i$ terhadap seluruh token; keluaran token ke-$i$ adalah campuran *value* sesuai peta itu.
- **Asumsi dan kondisi:** $Q$ dan $K$ berdimensi sama ($d_k$); setiap baris punya minimal satu posisi yang tidak diblokir (agar softmax terdefinisi bermakna).
- **Peran:** Operasi inti Transformer; dipakai untuk *self-attention* dan *cross-attention*. Paper membandingkan *dot-product* dengan atensi aditif dan memilih *dot-product* karena lebih cepat dan hemat ruang dalam praktik berkat perkalian matriks yang teroptimasi.[^vaswani2017]

### Persamaan E4: Alasan pembagian $\sqrt{d_k}$

Bila komponen $q$ dan $k$ saling bebas dengan rata-rata 0 dan variansi 1, maka

$$
\mathbb{E}[\mathbf{q}\cdot\mathbf{k}] = 0, \qquad \mathrm{Var}[\mathbf{q}\cdot\mathbf{k}] = d_k
$$

sehingga simpangan baku skor adalah $\sqrt{d_k}$, dan pembagian dengan $\sqrt{d_k}$ mengembalikan variansi menjadi 1.

- **Simbol:** $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$; $\mathbb{E}$ = nilai harapan; $\mathrm{Var}$ = variansi.
- **Cara membaca:** "Skor adalah jumlah $d_k$ suku $q_j k_j$ yang masing-masing bervariansi 1 dan saling bebas, sehingga variansi jumlahnya $d_k$."
- **Intuisi:** Skor yang terlalu besar membuat softmax jenuh (*saturated*): satu posisi hampir 1, lainnya hampir 0, dan gradiennya hampir nol. Paper memakai argumen ini sebagai motivasi penskalaan.[^vaswani2017]
- **Asumsi:** Independensi dan kondisi rata-rata 0, variansi 1 hanyalah pendekatan; pada model terlatih komponen tidak persis demikian. Argumen ini bersifat **heuristik**, bukan jaminan.
- **Peran:** Menjelaskan faktor $1/\sqrt{d_k}$ pada E3.

### Persamaan E5: *Multi-head attention*

$$
\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O, \qquad
\mathrm{head}_i = \mathrm{Attention}(Q W^Q_i,\; K W^K_i,\; V W^V_i)
$$

- **Simbol:** lihat tabel simbol; $\mathrm{Concat}$ menyambung hasil $h$ *head* sepanjang dimensi fitur menjadi lebar $hd_v = D$.
- **Cara membaca:** "Proyeksikan $Q,K,V$ ke $h$ subruang, jalankan atensi di tiap subruang, sambungkan hasilnya, lalu proyeksikan kembali dengan $W^O$."
- **Intuisi:** Tiap *head* dapat mengkhususkan diri pada hubungan yang berbeda; paper menyatakan satu *head* tunggal merata-ratakan informasi dari subruang berbeda sehingga menghambat hal tersebut.[^vaswani2017]
- **Asumsi:** $D$ habis dibagi $h$ (dicek dengan `assert` pada kode).
- **Peran:** Menjadi sub-lapisan atensi di encoder dan decoder. Dalam kode, $W^Q_i$ untuk semua *head* digabung menjadi satu `nn.Linear(D, D)` lalu dipecah dengan `view`, yang setara secara matematis.

### Persamaan E6: *Position-wise feed-forward network*

$$
\mathrm{FFN}(\mathbf{x}) = \max(0,\; \mathbf{x} W_1 + \mathbf{b}_1)\, W_2 + \mathbf{b}_2
$$

- **Simbol:** $W_1 \in \mathbb{R}^{D \times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff} \times D}$; $\mathbf{b}_1, \mathbf{b}_2$ bias; $\max(0,\cdot)$ adalah ReLU.
- **Cara membaca:** "Perlebar ke $d_{ff}$ dimensi, potong nilai negatif, lalu persempit kembali ke $D$."
- **Intuisi:** Atensi mencampur informasi antar-posisi; FFN menambah kapasitas transformasi non-linear pada tiap posisi. Paper menyebutnya setara dua konvolusi dengan ukuran kernel 1.[^vaswani2017]
- **Asumsi:** Bobot sama dipakai di semua posisi dalam satu lapisan, tetapi berbeda antar lapisan.
- **Peran:** Sub-lapisan kedua pada setiap lapisan encoder dan decoder.

### Persamaan E7: *Layer Normalization*

$$
\mu = \frac{1}{D}\sum_{j=1}^{D} x_j, \qquad
\sigma^2 = \frac{1}{D}\sum_{j=1}^{D} (x_j - \mu)^2, \qquad
\mathrm{LN}(\mathbf{x}) = \gamma \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

- **Simbol:** $\mu,\sigma^2$ = rata-rata dan variansi **atas dimensi fitur** pada satu posisi; $\odot$ = perkalian elemen demi elemen; $\gamma,\beta \in \mathbb{R}^D$ parameter yang dilatih.
- **Cara membaca:** "Kurangi rata-rata, bagi simpangan baku (dengan $\epsilon$ penstabil), lalu skalakan dan geser dengan parameter yang dipelajari."
- **Intuisi:** Menjaga skala aktivasi tiap token tetap terkendali antar-lapisan, tanpa bergantung pada statistik *batch*.[^ba2016]
- **Asumsi:** Normalisasi dilakukan per sampel dan per posisi; variansi memakai pembagi $D$ (variansi populasi, sesuai `nn.LayerNorm`).
- **Peran:** Dipasang setelah setiap penjumlahan residual (*Post-LN*).

### Persamaan E8: Pembungkus sub-lapisan (*Add & Norm*)

$$
\mathbf{y} = \mathrm{LN}\big(\mathbf{x} + \mathrm{Dropout}(\mathrm{Sublayer}(\mathbf{x}))\big)
$$

- **Simbol:** $\mathrm{Sublayer}$ = atensi atau FFN; $\mathbf{x},\mathbf{y} \in \mathbb{R}^D$.
- **Cara membaca:** "Jalankan sub-lapisan, terapkan dropout, tambahkan masukan asli (residual), lalu normalkan."
- **Intuisi:** Jalur residual memberi gradien jalur langsung sehingga tumpukan dalam dapat dilatih.[^he2016]
- **Asumsi:** Dimensi keluaran sub-lapisan sama dengan masukan ($D$). Ini bentuk *Post-LN*; varian *Pre-LN* mengubah urutannya.[^xiong2020]
- **Peran:** Dipakai 2 kali per lapisan encoder dan 3 kali per lapisan decoder.

### Persamaan E9: *Cross-entropy* dan distribusi keluaran

$$
p(y_t = k \mid y_{<t}, x) = \mathrm{softmax}(\mathbf{z}_t)_k, \qquad
\mathcal{L} = -\frac{1}{|\Omega|}\sum_{t \in \Omega} \log p\big(y_t^{*} \mid y_{<t}, x\big)
$$

- **Simbol:** $\mathbf{z}_t \in \mathbb{R}^{V_{\text{tgt}}}$ = *logits* di posisi $t$; $y_t^*$ = token target benar; $\Omega$ = himpunan posisi bukan-`<pad>`; $x$ = kalimat sumber.
- **Cara membaca:** "Peluang token ke-$t$ adalah softmax dari *logits*; *loss* adalah rata-rata negatif log-peluang token yang benar."
- **Intuisi:** *Loss* kecil bila model memberi peluang tinggi pada token yang benar. Faktorisasi $p(y\mid x)=\prod_t p(y_t \mid y_{<t}, x)$ adalah dasar sifat *auto-regressive*.
- **Asumsi:** *Teacher forcing* (kondisi $y_{<t}$ berasal dari target benar saat pelatihan).
- **Peran:** Tujuan optimisasi; dalam kode `nn.CrossEntropyLoss(ignore_index=0)` menerapkan softmax dan $\Omega$ sekaligus.

### Persamaan E10: Jadwal *learning rate* (paper asli)

$$
\mathrm{lrate} = D^{-0.5}\cdot \min\!\big(\mathrm{step}^{-0.5},\; \mathrm{step}\cdot \mathrm{warmup}^{-1.5}\big)
$$

- **Simbol:** $\mathrm{step}$ = nomor langkah pelatihan; $\mathrm{warmup}$ = jumlah langkah pemanasan (4000 pada paper).
- **Cara membaca:** "Naik linear selama pemanasan, lalu turun sebanding dengan $1/\sqrt{\mathrm{step}}$."
- **Intuisi:** Awal pelatihan memakai langkah kecil karena gradien belum stabil; setelah itu langkah dikecilkan perlahan.[^vaswani2017]
- **Asumsi:** Dipakai bersama Adam dengan $\beta_1=0.9$, $\beta_2=0.98$, $\epsilon=10^{-9}$.[^vaswani2017]
- **Peran:** Tidak dipakai dalam demo (yang memakai *learning rate* konstan); disertakan untuk kelengkapan pelatihan skala nyata.

### Persamaan E11: Kompleksitas per lapisan

| Jenis lapisan | Kompleksitas per lapisan | Operasi sekuensial | Panjang lintasan maksimum |
|---|---|---|---|
| *Self-attention* | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ |
| Rekuren | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ |

Sumber: Tabel 1 paper asli;[^vaswani2017] $n$ = panjang urutan, $d$ = dimensi representasi.

- **Cara membaca:** "Atensi membandingkan setiap pasangan posisi ($n^2$ pasangan, masing-masing biaya $d$); lapisan rekuren melakukan $n$ langkah, masing-masing perkalian matriks $d \times d$."
- **Intuisi:** Atensi lebih murah daripada rekuren bila $n < d$, tetapi menjadi mahal untuk urutan sangat panjang. Perbandingan ini asimtotik dan mengabaikan konstanta.
- **Peran:** Menjelaskan trade-off paralelisasi vs biaya kuadratik.

### Persamaan E12: Jumlah parameter per lapisan

Dengan bias, satu *multi-head attention* memiliki empat lapisan linear $D \to D$:

$$
P_{\mathrm{MHA}} = 4\,(D^2 + D), \qquad
P_{\mathrm{FFN}} = D\,d_{ff} + d_{ff} + d_{ff}\,D + D, \qquad
P_{\mathrm{LN}} = 2D
$$

- **Cara membaca:** "Tiap lapisan linear $D\to D$ punya $D^2$ bobot dan $D$ bias; FFN punya dua lapisan linear; setiap LayerNorm punya $\gamma$ dan $\beta$ sepanjang $D$."
- **Total per lapisan:** encoder $= P_{\mathrm{MHA}} + P_{\mathrm{FFN}} + 2P_{\mathrm{LN}}$; decoder $= 2P_{\mathrm{MHA}} + P_{\mathrm{FFN}} + 3P_{\mathrm{LN}}$.
- **Asumsi:** Implementasi dengan bias pada semua lapisan linear (seperti kode ini).
- **Peran:** Memverifikasi ukuran model (Bagian 7.8).

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur Transformer lengkap

```mermaid
flowchart TB
    subgraph ENC["ENCODER (N lapisan)"]
        S1["Token sumber (B,S)"] --> S2["Embedding x akar D"]
        S2 --> S3["Tambah Positional Encoding + Dropout"]
        S3 --> S4["EncoderLayer 1"]
        S4 --> S5["..."]
        S5 --> S6["EncoderLayer N"]
    end
    subgraph DEC["DECODER (N lapisan)"]
        T1["Token target digeser (B,T)"] --> T2["Embedding x akar D"]
        T2 --> T3["Tambah Positional Encoding + Dropout"]
        T3 --> T4["DecoderLayer 1"]
        T4 --> T5["..."]
        T5 --> T6["DecoderLayer N"]
    end
    S6 -- "memory (B,S,D)" --> T4
    S6 -- "memory (B,S,D)" --> T6
    T6 --> O1["Linear D ke V"]
    O1 --> O2["Softmax"]
    O2 --> O3["Probabilitas token berikutnya"]
```

**Penjelasan.** Jalur kiri (encoder) mengubah token sumber menjadi *memory*. Jalur kanan (decoder) memproses token target dan, di setiap lapisan, melihat *memory* yang sama (panah berlabel). Keluaran lapisan decoder terakhir diproyeksikan ke ukuran kosakata dan di-softmax menjadi distribusi token berikutnya.

### 6.2 Rincian satu lapisan decoder

```mermaid
flowchart TB
    X["Masukan x (B,T,D)"] --> A1["Masked Self-Attention<br/>mask: padding dan kausal"]
    X --> R1(("+"))
    A1 --> R1
    R1 --> N1["LayerNorm"]
    N1 --> A2["Cross-Attention<br/>Q dari decoder, K dan V dari memory<br/>mask: padding sumber"]
    N1 --> R2(("+"))
    A2 --> R2
    R2 --> N2["LayerNorm"]
    N2 --> F["Feed-Forward"]
    N2 --> R3(("+"))
    F --> R3
    R3 --> N3["LayerNorm"]
    N3 --> Y["Keluaran (B,T,D)"]
    M["memory dari encoder"] --> A2
```

**Penjelasan.** Setiap tahap atensi/FFN memiliki jalur residual (panah langsung ke simpul "+") sebelum LayerNorm. *Cross-attention* adalah satu-satunya titik masuk informasi dari encoder.

### 6.3 Alur *multi-head attention*

```mermaid
flowchart LR
    IN["Q, K, V (B,L,D)"] --> P["Proyeksi linear W_Q, W_K, W_V"]
    P --> SP["Pecah menjadi H head<br/>(B,H,L,d_k)"]
    SP --> SC["Skor = Q K^T / akar d_k"]
    SC --> MK["Terapkan mask"]
    MK --> SM["Softmax per baris"]
    SM --> WV["Kalikan dengan V"]
    WV --> CC["Gabung head (B,L,D)"]
    CC --> PO["Proyeksi keluaran W_O"]
```

**Penjelasan.** Proyeksi dilakukan sekali untuk semua *head*, lalu dipecah menjadi dimensi *head*. Skor, *mask*, softmax, dan perkalian dengan $V$ berjalan independen per *head*; hasilnya digabung dan diproyeksikan kembali ke $D$.

### 6.4 Urutan dekode *greedy* saat inferensi

```mermaid
sequenceDiagram
    participant U as Pengguna
    participant E as Encoder
    participant D as Decoder
    participant G as Generator
    U->>E: kalimat sumber
    E-->>D: memory (dihitung sekali)
    Note over D: prefiks awal = bos
    loop sampai eos atau panjang maksimum
        D->>D: jalankan decoder pada seluruh prefiks
        D->>G: keluaran posisi terakhir
        G-->>D: argmax menjadi token baru, ditambahkan ke prefiks
    end
    D-->>U: urutan token hasil
```

**Penjelasan.** Encoder hanya dijalankan sekali. Decoder dijalankan berulang, tiap kali dengan prefiks yang bertambah satu token, dan hanya keluaran posisi terakhir yang dipakai.

### 6.5 Ilustrasi teks: gabungan *padding mask* dan *causal mask*

Misal `tgt_in = [<bos>, a, b, <pad>]`. *Mask* akhir ($T=4$; baris = *query*, kolom = *key*):

```text
                 key: bos  a   b  pad
query bos             [1   0   0   0]
query a               [1   1   0   0]
query b               [1   1   1   0]
query pad             [1   1   1   0]
```

Kolom `pad` selalu 0 karena posisi `<pad>` tidak boleh menjadi *key*. Baris `pad` tetap melihat tiga posisi pertama (baris itu akan diabaikan pada *loss*).

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Seluruh angka di bawah dihitung dan diperiksa dengan program numerik (pembulatan 4 desimal). Angka-angka ini adalah ilustrasi pengajaran dengan nilai kecil yang dipilih agar dapat dihitung manual, bukan hasil eksperimen pada model terlatih.

### 7.1 *Positional encoding* ($D=4$, posisi 0–3)

Untuk $D=4$ ada dua pasangan dimensi: $i=0$ (pembagi $10000^{0}=1$) dan $i=1$ (pembagi $10000^{2/4}=100$).

| $pos$ | $\sin(pos/1)$ | $\cos(pos/1)$ | $\sin(pos/100)$ | $\cos(pos/100)$ | Vektor $PE_{pos}$ |
|---|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 | $[0,\;1,\;0,\;1]$ |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 | $[0.8415,\;0.5403,\;0.0100,\;1.0000]$ |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 | $[0.9093,\;-0.4161,\;0.0200,\;0.9998]$ |
| 3 | 0.1411 | −0.9900 | 0.0300 | 0.9996 | $[0.1411,\;-0.9900,\;0.0300,\;0.9996]$ |

**Interpretasi:** Dimensi 0–1 berosilasi cepat antar-posisi, dimensi 2–3 berubah sangat lambat. Setiap posisi mendapat vektor unik; posisi dibedakan oleh kombinasi laju berbeda.

### 7.2 *Scaled dot-product attention* tanpa *mask* (3 token, $d_k=2$)

Diberikan (untuk *self-attention* sederhana, $K=Q$):

$$
Q=K=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\qquad
V=\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}
$$

**Langkah 1: skor $QK^\top$.** Baris $i$, kolom $j$ = $\mathbf{q}_i\cdot\mathbf{k}_j$:

$$
QK^\top=\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}
$$

**Langkah 2: skala dengan $1/\sqrt{d_k}=1/\sqrt{2}\approx 0.7071$:**

$$
\frac{QK^\top}{\sqrt{2}}=\begin{bmatrix}0.7071&0&0.7071\\0&0.7071&0.7071\\0.7071&0.7071&1.4142\end{bmatrix}
$$

**Langkah 3: softmax per baris.** Nilai yang dibutuhkan: $e^{0.7071}\approx 2.0281$, $e^{0}=1$, $e^{1.4142}\approx 4.1132$.

- Baris 1: jumlah $=2.0281+1+2.0281=5.0562$ → $[0.4011,\;0.1978,\;0.4011]$
- Baris 2: jumlah $=1+2.0281+2.0281=5.0562$ → $[0.1978,\;0.4011,\;0.4011]$
- Baris 3: jumlah $=2.0281+2.0281+4.1132=8.1694$ → $[0.2483,\;0.2483,\;0.5035]$

$$
A=\begin{bmatrix}0.4011&0.1978&0.4011\\0.1978&0.4011&0.4011\\0.2483&0.2483&0.5035\end{bmatrix}
$$

**Langkah 4: keluaran $AV$.** Contoh baris 1:
$0.4011\cdot[1,2]+0.1978\cdot[3,4]+0.4011\cdot[5,6] = [3.0000,\;4.0000]$. Hasil seluruh baris:

$$
AV=\begin{bmatrix}3.0000&4.0000\\3.4067&4.4067\\3.5105&4.5105\end{bmatrix}
$$

**Interpretasi:** Token 3 (*query* $[1,1]$) paling mirip dengan dirinya sendiri (skor 2), sehingga memberi bobot terbesar (0.5035) pada *value*-nya sendiri. Setiap baris bobot berjumlah 1. Perbedaan kecil pada digit terakhir hasil hitung tangan berasal dari pembulatan.

### 7.3 Efek *causal mask* pada contoh yang sama

Terapkan *mask* segitiga bawah $M$ (posisi di atas diagonal diblokir) sebelum softmax:

- Baris 1: hanya posisi 1 → bobot $[1,\;0,\;0]$ → keluaran $=1\cdot[1,2]=[1.0000,\;2.0000]$.
- Baris 2: skor $[0,\;0.7071]$ → $e^0=1$, $e^{0.7071}=2.0281$, jumlah $3.0281$ → bobot $[0.3302,\;0.6698,\;0]$ → keluaran $=0.3302\cdot[1,2]+0.6698\cdot[3,4]=[2.3395,\;3.3395]$.
- Baris 3: seluruh posisi boleh → sama dengan Bagian 7.2: bobot $[0.2483,\;0.2483,\;0.5035]$, keluaran $[3.5105,\;4.5105]$.

$$
A_{\text{masked}}=\begin{bmatrix}1&0&0\\0.3302&0.6698&0\\0.2483&0.2483&0.5035\end{bmatrix},\qquad
A_{\text{masked}}V=\begin{bmatrix}1.0000&2.0000\\2.3395&3.3395\\3.5105&4.5105\end{bmatrix}
$$

**Interpretasi:** Keluaran token 1 kini tidak dipengaruhi token 2 dan 3, yaitu sifat yang dibutuhkan decoder agar tidak "mengintip" masa depan. Bandingkan baris 1: tanpa *mask* $[3.0, 4.0]$, dengan *mask* $[1.0, 2.0]$.

### 7.4 Pelacakan bentuk *multi-head* ($D=4$, $h=2$, $d_k=2$, $B=1$, $L=3$)

| Langkah | Operasi | Bentuk |
|---|---|---|
| 1 | Masukan $x$ | $(1,3,4)$ |
| 2 | $W^Q$ (juga $W^K$, $W^V$): `Linear(4,4)` | $(1,3,4)$ |
| 3 | `view(1,3,2,2)` lalu `transpose(1,2)` | $(1,2,3,2)$ → 2 *head*, 3 token, 2 dimensi |
| 4 | Skor $QK^\top$ per *head* | $(1,2,3,3)$ |
| 5 | Softmax dan kali $V$ | $(1,2,3,2)$ |
| 6 | `transpose(1,2)` lalu `view(1,3,4)` (gabung) | $(1,3,4)$ |
| 7 | $W^O$: `Linear(4,4)` | $(1,3,4)$ |

**Interpretasi:** Bentuk masukan dan keluaran sama, sehingga lapisan dapat ditumpuk dan dibungkus residual.

### 7.5 *Layer Normalization* satu vektor

Misal $\mathbf{x}=[2,4,6,8]$ dengan $\gamma=\mathbf{1},\ \beta=\mathbf{0}$, $\epsilon=10^{-5}$:

- $\mu=(2+4+6+8)/4=5$
- $\sigma^2=\big((-3)^2+(-1)^2+1^2+3^2\big)/4=20/4=5$
- $\sqrt{\sigma^2+\epsilon}=\sqrt{5.00001}\approx 2.2361$
- Hasil: $[-3,-1,1,3]/2.2361=[-1.3416,\;-0.4472,\;0.4472,\;1.3416]$

**Interpretasi:** Rata-rata hasil 0 dan variansinya mendekati 1, tanpa bergantung pada skala asli vektor.

### 7.6 *Cross-entropy* untuk satu posisi

Kosakata 4 token. *Logits* $\mathbf{z}=[2.0,\;1.0,\;0.1,\;-1.0]$, token benar adalah indeks 0.

- $e^{z}=[7.3891,\;2.7183,\;1.1052,\;0.3679]$; jumlah $=11.5805$.
- $p=[0.6381,\;0.2347,\;0.0954,\;0.0318]$.
- $\mathcal{L}=-\ln(0.6381)\approx 0.4493$.

**Interpretasi:** Model memberi peluang 63,8% pada token benar; *loss* 0,449. Bila peluangnya 1, *loss* menjadi 0; bila peluangnya turun, *loss* naik tanpa batas atas.

### 7.7 Membangun *mask* untuk batch nyata

Misal `src = [5, 7, 9, 0]` (ID 0 = `<pad>`).

- `src != 0` → `[T, T, T, F]`; setelah `unsqueeze` bentuknya $(1,1,1,4)$ dan di-*broadcast* ke semua *head* dan semua baris *query*.
- Untuk `tgt_in = [1, 4, 6, 0]`: *padding mask* `[T,T,T,F]` di-AND dengan *causal mask* $4\times4$ menghasilkan matriks pada Bagian 6.5.

### 7.8 Verifikasi jumlah parameter model demo

Konfigurasi demo: $D=64$, $d_{ff}=128$, $N=2$, $V_{\text{src}}=V_{\text{tgt}}=12$.

| Komponen | Perhitungan | Jumlah |
|---|---|---|
| Dua tabel embedding | $2 \times 12 \times 64$ | 1.536 |
| MHA (satu) | $4(64^2+64)=4\times4160$ | 16.640 |
| FFN (satu) | $64\cdot128+128+128\cdot64+64$ | 16.576 |
| Encoder layer | $16.640 + 16.576 + 2\cdot(2\cdot64)$ | 33.472 |
| Decoder layer | $2\cdot16.640 + 16.576 + 3\cdot(2\cdot64)$ | 50.240 |
| Encoder ($N=2$) | $2\times 33.472$ | 66.944 |
| Decoder ($N=2$) | $2\times 50.240$ | 100.480 |
| *Generator* | $64\cdot12+12$ | 780 |
| **Total** | $1.536+66.944+100.480+780$ | **169.740** |

Hasil ini sama dengan keluaran program (`Jumlah parameter: 169740`). *Positional encoding* tidak menambah parameter karena disimpan sebagai *buffer*.

**Interpretasi:** Sebagian besar parameter berada di lapisan atensi dan FFN, bukan di embedding, pada konfigurasi kecil ini.

---
## 8. Ringkasan dan Poin Penting

### 8.1 Ringkasan konsep

1. Transformer mengganti rekurensi dengan **atensi**, sehingga seluruh posisi diproses paralel dan setiap pasangan posisi terhubung langsung.[^vaswani2017]
2. Inti komputasi adalah $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$ (E3). Faktor $1/\sqrt{d_k}$ menjaga skor tidak membuat softmax jenuh (E4).
3. *Multi-head attention* menjalankan beberapa atensi pada subruang berbeda, lalu menggabungkannya (E5).
4. Karena atensi tidak mengenal urutan, informasi posisi ditambahkan lewat *positional encoding* (E1).
5. Setiap sub-lapisan dibungkus *residual connection* dan *Layer Normalization* (E7, E8); FFN menambah transformasi non-linear per posisi (E6).
6. **Encoder** menghasilkan *memory*. **Decoder** memakai *masked self-attention* (tak boleh melihat masa depan) dan *cross-attention* ke *memory*.
7. Pelatihan memakai *teacher forcing* dan *cross-entropy* (E9). Inferensi bersifat *auto-regressive*.
8. Harga yang dibayar adalah biaya atensi kuadratik terhadap panjang urutan (E11).

### 8.2 Keterkaitan antar-konsep

*Mask* menghubungkan masalah **data** (panjang bervariasi → `<pad>`) dan masalah **kausalitas** (target diproses paralel → tak boleh mengintip) dengan satu mekanisme yang sama: menambahkan $-\infty$ sebelum softmax. *Cross-attention* menghubungkan encoder dan decoder. *Residual* dan *LayerNorm* membuat tumpukan $N$ lapisan dapat dilatih.

### 8.3 Hal yang perlu diingat

- $d_k = D/h$; bentuk masukan dan keluaran tiap lapisan sama $(B, L, D)$.
- *Padding mask* dipakai di encoder, *cross-attention*, dan decoder; *causal mask* hanya pada *self-attention* decoder.
- Masukan decoder = target digeser kanan; label = target digeser kiri.
- Implementasi ini adalah *Post-LN*, tanpa *key-value cache*, tanpa *beam search*, dan hanya diuji pada tugas mainan.

---

## 9. Kartu Referensi Cepat (Cheatsheet)

### 9.1 Definisi dan istilah kunci

| Istilah | Singkatnya |
|---|---|
| *Query / Key / Value* | Pertanyaan / label / isi; keluaran = isi berbobot kecocokan |
| *Self-attention* | Q, K, V dari urutan yang sama |
| *Cross-attention* | Q dari decoder; K, V dari *memory* encoder |
| *Memory* | Keluaran encoder $(B,S,D)$ |
| *Padding mask* | Blokir `<pad>` sebagai *key* |
| *Causal mask* | Segitiga bawah; blokir masa depan |
| *Teacher forcing* | Decoder diberi target benar (digeser) saat latih |
| *Auto-regressive* | Token berikutnya bergantung pada token sebelumnya |

### 9.2 Persamaan penting

| Nama | Persamaan |
|---|---|
| Atensi | $\mathrm{softmax}\!\left(QK^\top/\sqrt{d_k} + M\right)V$ |
| Multi-head | $\mathrm{Concat}(\mathrm{head}_1..\mathrm{head}_h)W^O$ |
| FFN | $\max(0, xW_1+b_1)W_2+b_2$ |
| LayerNorm | $\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta$ |
| Add & Norm | $\mathrm{LN}(x+\mathrm{Dropout}(\mathrm{Sublayer}(x)))$ |
| PE | $\sin(pos/10000^{2i/D})$, $\cos(pos/10000^{2i/D})$ |
| Loss | $-\frac{1}{\lvert\Omega\rvert}\sum\log p(y^*_t)$ |
| LR (paper) | $D^{-0.5}\min(\mathrm{step}^{-0.5},\ \mathrm{step}\cdot\mathrm{warmup}^{-1.5})$ |
| Parameter MHA | $4(D^2+D)$ |
| Parameter FFN | $2Dd_{ff}+d_{ff}+D$ |

### 9.3 Simbol

$B$ batch · $S,T$ panjang sumber/target · $D$ lebar model · $h$ jumlah *head* · $d_k=D/h$ · $d_{ff}$ lebar FFN · $N$ jumlah lapisan · $V$ kosakata (atau matriks *value* pada rumus atensi).

### 9.4 Proses penting

1. **Latih:** `src, tgt_in, tgt_out` → `model(src, tgt_in)` → `CrossEntropyLoss(ignore_index=pad)` → `backward` → `step`.
2. **Inferensi:** encode sekali → mulai `<bos>` → ulangi decode + argmax posisi terakhir → berhenti di `<eos>`.
3. **Mask decoder:** `(tgt != pad)[:,None,None,:] & tril(ones(T,T))`.

### 9.5 Hiperparameter umum

| Parameter | Fungsi | Paper (base)[^vaswani2017] | Demo |
|---|---|---|---|
| `d_model` | Lebar representasi | 512 | 64 |
| `n_heads` | Jumlah *head* | 8 | 4 |
| `n_layers` | Lapisan encoder/decoder | 6 | 2 |
| `d_ff` | Lebar FFN | 2048 | 128 |
| `dropout` | Regularisasi | 0.1 | 0.1 |
| Optimizer | Pembaruan parameter | Adam (0.9, 0.98, 1e-9) | Adam (0.9, 0.98, 1e-9) |
| *Warm-up* | Langkah pemanasan LR | 4000 | tidak dipakai |
| *Label smoothing* | Regularisasi target | 0.1 | tidak dipakai |

### 9.6 Prinsip dasar

- Atensi = rata-rata berbobot; bobot berasal dari kecocokan Q dan K.
- Tanpa posisi, atensi buta urutan → tambahkan PE.
- Tanpa *mask* kausal, decoder membocorkan jawaban saat pelatihan.
- Biaya atensi $O(n^2 d)$: mahal untuk urutan panjang.

---

## 10. Asesmen Pengetahuan

Kerjakan tanpa melihat jawaban pada Bagian 11.

**Soal 1 (konseptual).** Jelaskan mengapa skor atensi dibagi dengan $\sqrt{d_k}$. Sertakan argumen mengenai variansi skor dan akibatnya pada softmax serta gradien.

**Soal 2 (numerik).** Pada satu *query* terdapat dua *key*. Diketahui $d_k=4$, $\mathbf{q}=[1,1,1,1]$, $\mathbf{k}_1=[1,1,1,1]$, $\mathbf{k}_2=[0,0,0,0]$, $\mathbf{v}_1=[10,0]$, $\mathbf{v}_2=[0,10]$. (a) Hitung bobot atensi dan keluarannya dengan penskalaan $1/\sqrt{d_k}$. (b) Hitung bobot $\mathbf{k}_1$ bila penskalaan **tidak** dipakai, lalu bandingkan.

**Soal 3 (numerik).** Hitung jumlah parameter satu lapisan **encoder** (dengan bias, termasuk dua LayerNorm) untuk $D=512$, $h=8$, $d_{ff}=2048$.

**Soal 4 (analitis).** Berdasarkan kompleksitas per lapisan $O(n^2 d)$ (atensi) dan $O(n d^2)$ (rekuren), hitung perbandingannya untuk $d=512$ pada $n=100$ dan $n=1000$. Pada kondisi apa atensi lebih murah, dan keuntungan apa yang tetap dimiliki atensi meskipun lebih mahal?

**Soal 5 (analitis).** Anggap seseorang lupa memasang *causal mask* pada *self-attention* decoder saat pelatihan *teacher forcing*. Apa yang terjadi pada kurva *loss* pelatihan dan pada hasil inferensi? Jelaskan mekanismenya.

---

## 11. Jawaban dan Pembahasan

### Jawaban Soal 1

Bila komponen $\mathbf{q}$ dan $\mathbf{k}$ saling bebas dengan rata-rata 0 dan variansi 1, maka $\mathbf{q}\cdot\mathbf{k}=\sum_{j=1}^{d_k}q_jk_j$ memiliki rata-rata 0 dan variansi $d_k$ (variansi jumlah suku bebas = jumlah variansi, dan tiap suku $q_jk_j$ bervariansi 1). Jadi simpangan baku skor tumbuh sebagai $\sqrt{d_k}$. Untuk $d_k$ besar, skor bernilai besar membuat softmax jenuh: satu elemen mendekati 1 dan sisanya mendekati 0, dengan gradien terhadap skor hampir nol, sehingga pembelajaran melambat. Membagi dengan $\sqrt{d_k}$ mengembalikan variansi skor ke 1 dan menjaga softmax di wilayah dengan gradien yang berarti.[^vaswani2017] Catatan: argumen ini bersifat heuristik karena bergantung pada asumsi independensi dan statistik komponen.

### Jawaban Soal 2

Skor mentah: $\mathbf{q}\cdot\mathbf{k}_1=4$ dan $\mathbf{q}\cdot\mathbf{k}_2=0$. Dengan $d_k=4$, $\sqrt{d_k}=2$.

(a) Skor terskala $=[2,\;0]$. Softmax: $e^{2}=7.3891$, $e^{0}=1$, jumlah $8.3891$.
Bobot $=[0.8808,\;0.1192]$.
Keluaran $=0.8808\cdot[10,0]+0.1192\cdot[0,10]=[8.808,\;1.192]$.

(b) Tanpa penskalaan, skor $=[4,\;0]$: $e^{4}=54.598$, jumlah $55.598$, bobot $\mathbf{k}_1=54.598/55.598=0.9820$, sehingga bobot $=[0.9820,\;0.0180]$ dan keluaran $\approx[9.820,\;0.180]$.

Perbandingan: tanpa penskalaan distribusi jauh lebih "tajam" (0,982 vs 0,881). Pada $d_k$ yang lebih besar, skor mentah lebih besar lagi sehingga distribusi makin mendekati *one-hot* dan gradiennya mengecil, sesuai penjelasan Soal 1.

### Jawaban Soal 3

- MHA: empat lapisan linear $512\to512$, masing-masing $512^2+512=262.144+512=262.656$ parameter. Total $4\times262.656=1.050.624$.
- FFN: $512\cdot2048+2048+2048\cdot512+512=1.048.576+2.048+1.048.576+512=2.099.712$.
- Dua LayerNorm: $2\times(2\times512)=2.048$.
- **Total encoder layer** $=1.050.624+2.099.712+2.048=\mathbf{3.152.384}$ parameter.

Jumlah *head* $h$ tidak mengubah total karena $h$ hanya mempartisi $D$ menjadi $h$ subruang. Yang menentukan total adalah $D$ dan $d_{ff}$.

### Jawaban Soal 4

- $n=100$: atensi $n^2d=100^2\times512=5.120.000$; rekuren $nd^2=100\times512^2=26.214.400$. Rasio rekuren/atensi $=5{,}12$, jadi atensi sekitar 5,12 kali lebih murah.
- $n=1000$: atensi $=1000^2\times512=512.000.000$; rekuren $=1000\times262.144=262.144.000$. Rasio rekuren/atensi $\approx0{,}51$, jadi atensi sekitar 1,95 kali **lebih mahal**.
- Atensi lebih murah bila $n^2d<nd^2 \iff n<d$. Titik silang pada $n=d=512$.
- Keuntungan yang tetap dimiliki atensi: operasi sekuensial $O(1)$ lawan $O(n)$ dan panjang lintasan maksimum $O(1)$ lawan $O(n)$, sehingga dapat diparalelkan dan menghubungkan posisi jauh secara langsung.[^vaswani2017] Perhitungan di atas asimtotik dan mengabaikan konstanta serta efisiensi perangkat keras.

### Jawaban Soal 5

Pada *teacher forcing*, seluruh target diproses paralel. Tanpa *causal mask*, *self-attention* di posisi $t$ dapat membaca token posisi $t+1$, yaitu persis token yang menjadi label posisi $t$ (karena label adalah target digeser kiri dari masukan). Model dapat belajar "menyalin" token berikutnya dari masukan, sehingga *loss* pelatihan turun sangat cepat dan tampak sangat baik (kebocoran informasi/*information leakage*). Namun saat inferensi token masa depan belum ada: decoder hanya melihat prefiks yang telah dihasilkan, sehingga kemampuan menyalin tidak bisa dipakai dan keluaran buruk. Jadi gejalanya: *loss* latih sangat rendah, tetapi hasil dekode *greedy* salah. Perbaikan: gabungkan *padding mask* dengan *causal mask* (`pad & tril`) pada *self-attention* decoder.

---

## Catatan Kepatuhan OKF dan Keterbatasan

Bagian ini mengidentifikasi apa yang diverifikasi dan apa yang tidak, sesuai instruksi agar tidak mengarang klaim kepatuhan.

**Sumber verifikasi.** Spesifikasi OKF v0.3 dibaca langsung dari berkas `SPEC.md` pada repositori resmi `open-knowledge-format/open-knowledge-format` (hasil `git clone` saat dokumen ini dibuat).[^okfspec]

**Yang diterapkan dan dapat ditelusuri ke spesifikasi:**

| Ketentuan OKF v0.3 | Penerapan di sini |
|---|---|
| Bundel = direktori berkas Markdown; hanya `type` yang wajib pada konsep (§3.2, §4.1) | `transformer-pytorch.md` memiliki `type: Tutorial`. Nilai `type` bebas (OKF tidak mendaftarkannya secara terpusat), sehingga `Tutorial` adalah pilihan penulis. |
| `index.md` akar boleh berfrontmatter dengan `okf_version`, `title`, `description` (§8.1) | Disertakan; `okf_version: "0.3"` ditulis sebagai string. Bidang `license` **tidak** diisi karena lisensi konten belum ditentukan. |
| `index.md` dan `log.md` bersifat reservasi dan bukan konsep (§3.1); `log.md` tanpa frontmatter dengan judul tanggal ISO (§9) | Disertakan di bundel. |
| Atribusi lewat `sources[].id` dan catatan kaki dengan label yang sama (§5.1) | Setiap rujukan memakai catatan kaki `[^id]`, dan `sources[].resource` terisi. |
| `generated` dengan aktor `<producer>/<version>` dan waktu RFC 3339 (§5.2, §7) | `generated: { by: claude/sonnet-5.5, at: "2026-12-20T06:00:00Z" }`. Waktu jam disetel perkiraan; tanggalnya benar. |
| `status` berisi `draft`/`stable`/`deprecated` (§5.4) | `draft`, karena belum ada tinjauan manusia. |
| Bidang `verified` hanya untuk peristiwa verifikasi nyata (§5.2) | **Sengaja tidak diisi.** Tingkat kepercayaan dokumen ini adalah *unverified* menurut §5.3. |
| `stale_after` dihilangkan bila tidak ada tanggal tinjau (§5.5) | Tidak diisi (tidak mengarang tenggat). |
| Tautan antar-berkas memakai tautan Markdown standar (§6.1) | Dipakai, misalnya ke `references/transformer.py`. |

**Keterbatasan dan ketidaksesuaian yang diketahui:**

1. **`[[WikiLinks]]` tidak dipakai.** Instruksi meminta tautan internal dengan `[[WikiLinks]]` "bila sesuai", tetapi §6.1 OKF menyatakan bahwa sintaks selain `[teks](target)` dan tautan bergaya referensi, misalnya `[[wikilinks]]`, **bukan tautan** dalam OKF. Memakainya akan membuat relasi tidak terbaca sebagai tepi graf bundel. Tautan Markdown relatif tetap berfungsi di Obsidian, sehingga konflik diselesaikan dengan mengutamakan OKF.
2. **Ekstensi di luar OKF.** §4.2 menyatakan badan dokumen adalah CommonMark dengan tabel dan catatan kaki GFM, dan bahwa produsen *sebaiknya tidak* bergantung pada ekstensi lain. Dokumen ini memakai **LaTeX (`$...$`, `$$...$$`)**, **diagram Mermaid**, dan ***callout* Obsidian** (`> [!note]`) karena diwajibkan oleh persyaratan tugas. Ini adalah ekstensi non-OKF: tetap valid sebagai Markdown, tetapi penampil tanpa dukungan ekstensi tersebut akan menampilkannya sebagai teks/blok kode/kutipan biasa. Menurut §11.1, konformansi bundel hanya mensyaratkan frontmatter berupa pemetaan YAML yang valid dan berkas reservasi (`index.md`, `log.md`) yang sesuai dengan §8 dan §9, sehingga ekstensi ini tidak memengaruhi konformansi; namun spesifikasi tidak mendefinisikan bagaimana konsumen OKF menafsirkan ekstensi tersebut.
3. **Penggunaan `references/`.** Penyertaan kode di `references/transformer.py` mengikuti konvensi §6.3 yang bersifat opsional.
4. **Validasi.** Spesifikasi tidak menerbitkan JSON Schema; validator referensi berupa skrip Python di repositori. Hasil menjalankan validator tersebut pada bundel ini dilaporkan di bawah.
5. **Keterbatasan isi.** Kode dijalankan hanya pada tugas mainan, pada satu konfigurasi, satu *seed*, dan satu versi PyTorch. Tautan rujukan akademik pada bidang `sources` tidak dibuka satu per satu pada saat penulisan; judul, penulis, dan nomor arXiv/DOI berasal dari pengetahuan penulis dan perlu diperiksa bila dipakai untuk sitasi formal.

**Hasil validasi.** Validator referensi OKF (`skills/okf-generate/scripts/validate.py`) dijalankan pada direktori bundel ini:

```text
3 files checked: 0 errors, 0 warnings, 0 info. The bundle is conformant.
```

Validator hanya memeriksa struktur dan metadata, bukan kebenaran isi teknis.

---

## Referensi dan Tautan Sumber

Daftar ini juga tercatat di frontmatter `sources`; tiap entri dirujuk oleh catatan kaki berlabel sama.

[^vaswani2017]: Vaswani, A. dkk. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762
[^bahdanau2014]: Bahdanau, D., Cho, K., Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate.* https://arxiv.org/abs/1409.0473
[^sutskever2014]: Sutskever, I., Vinyals, O., Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks.* https://arxiv.org/abs/1409.3215
[^hochreiter1997]: Hochreiter, S., Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation 9(8). https://doi.org/10.1162/neco.1997.9.8.1735
[^bengio1994]: Bengio, Y., Simard, P., Frasconi, P. (1994). *Learning long-term dependencies with gradient descent is difficult.* IEEE Trans. Neural Networks 5(2). https://doi.org/10.1109/72.279181
[^ba2016]: Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). *Layer Normalization.* https://arxiv.org/abs/1607.06450
[^he2016]: He, K. dkk. (2016). *Deep Residual Learning for Image Recognition.* https://arxiv.org/abs/1512.03385
[^srivastava2014]: Srivastava, N. dkk. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* JMLR 15. https://jmlr.org/papers/v15/srivastava14a.html
[^xiong2020]: Xiong, R. dkk. (2020). *On Layer Normalization in the Transformer Architecture.* https://arxiv.org/abs/2002.04745
[^kingma2014]: Kingma, D. P., Ba, J. (2014). *Adam: A Method for Stochastic Optimization.* https://arxiv.org/abs/1412.6980
[^szegedy2016]: Szegedy, C. dkk. (2016). *Rethinking the Inception Architecture for Computer Vision.* https://arxiv.org/abs/1512.00567
[^glorot2010]: Glorot, X., Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks.* AISTATS. https://proceedings.mlr.press/v9/glorot10a.html
[^devlin2018]: Devlin, J. dkk. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* https://arxiv.org/abs/1810.04805
[^annotated]: Rush, A. dkk. *The Annotated Transformer.* Harvard NLP. https://nlp.seas.harvard.edu/annotated-transformer/
[^pytorchdocs]: PyTorch Documentation. *torch.nn.Transformer.* https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html
[^okfspec]: Open Knowledge Format Project. *Open Knowledge Format (OKF) Specification v0.3.* https://github.com/open-knowledge-format/open-knowledge-format