---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:input-sequence-processing
title: "Input Sequence Processing"
description: "Materi pembelajaran akademik tentang bagaimana Transformer mengubah teks mentah menjadi tensor input: tokenisasi subword, embedding, positional encoding, padding, dan masking, lengkap dengan formulasi matematis dan contoh numerik."
type: concept
status: draft
confidence: 0.5
tags: [transformer, nlp, tokenization, embedding, positional-encoding, attention-mask, deep-learning]
generated:
  by: "claude/sonnet-5.5"
  at: "2026-12-20T00:00:00Z"
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need (Vaswani et al., 2017)"
  - id: sennrich2016
    resource: https://arxiv.org/abs/1508.07909
    title: "Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2016)"
  - id: wu2016
    resource: https://arxiv.org/abs/1609.08144
    title: "Google's Neural Machine Translation System (Wu et al., 2016)"
  - id: kudo2018
    resource: https://arxiv.org/abs/1808.06226
    title: "SentencePiece (Kudo & Richardson, 2018)"
  - id: press2017
    resource: https://arxiv.org/abs/1608.05859
    title: "Using the Output Embedding to Improve Language Models (Press & Wolf, 2017)"
  - id: gehring2017
    resource: https://arxiv.org/abs/1705.03122
    title: "Convolutional Sequence to Sequence Learning (Gehring et al., 2017)"
  - id: su2021
    resource: https://arxiv.org/abs/2104.09864
    title: "RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)"
  - id: press2021
    resource: https://arxiv.org/abs/2108.12409
    title: "Train Short, Test Long: ALiBi (Press et al., 2021)"
  - id: jurafsky
    resource: https://web.stanford.edu/~jurafsky/slp3/
    title: "Speech and Language Processing, 3rd ed. draft (Jurafsky & Martin)"
relations: []
---

# Input Sequence Processing pada Arsitektur Transformer Lengkap

> [!abstract] Ringkasan Dokumen
> Dokumen ini menjelaskan **bagaimana sebuah kalimat mentah diubah menjadi matriks bilangan real** yang dapat diproses oleh tumpukan encoder dan decoder Transformer.[^vaswani2017] Pembahasan mencakup tokenisasi subword, *embedding*, penskalaan, *positional encoding*, *padding*, *causal mask*, dan pergeseran input decoder (*shifted right*).

> [!info] Konvensi Dokumen
> - Seluruh teks berbahasa Indonesia; istilah teknis dipertahankan dalam bahasa Inggris.
> - Angka desimal dalam perhitungan ditulis dengan **titik** (0.5) agar konsisten dengan notasi matematis.
> - Label **[Fakta]** = dinyatakan dalam sumber primer; **[Interpretasi]** = penjelasan umum yang tidak dinyatakan tegas oleh sumber primer; **[Ilustrasi]** = contoh buatan untuk pengajaran, bukan data nyata.
> - Hyperlink antar-bagian memakai tautan Markdown standar karena OKF 0.3 menetapkan tautan Markdown standar, bukan WikiLink (lihat [Catatan Kepatuhan OKF](#catatan-kepatuhan-okf-dan-keterbatasan)).

**Daftar isi:** 
- [1. Prasyarat dan Fundamental](#1-prasyarat-dan-fundamental)
- [2. Pernyataan Masalah-dan-motivasi](#2-pernyataan-masalah-dan-motivasi)
- [3. Definisi dan Konsep Inti](#3-definisi-dan-konsep-inti)
- [4. Penjelasan teknis](#4-penjelasan-teknis-terperinci)
- [5. Persamaan Matematika](#5-formulasi-matematis-dan-persamaan)
- [6. diagram-dan-penjelasan-visual](#6-diagram-dan-penjelasan-visual)
- [7. contoh-numerik-dan-ilustrasi-praktis](#7-contoh-numerik-dan-ilustrasi-praktis)
- [8. ringkasan-dan-poin-kunci](#8-ringkasan-dan-poin-kunci)
- [9. quick-reference-card-cheatsheet](#9-quick-reference-card-cheatsheet)
- [10. knowledge-assessment](#10-knowledge-assessment)
- [11. jawaban-dan-penjelasan-asesmen](#11-jawaban-dan-penjelasan-asesmen)
- [Referensi](#referensi)

---

## 1. Prasyarat dan Fundamental

### 1.1 Prasyarat yang Dibutuhkan

| Prasyarat | Mengapa diperlukan | Hubungan dengan topik |
|---|---|---|
| Aljabar linear dasar (vektor, matriks, perkalian matriks) | Embedding adalah pencarian baris dalam matriks; seluruh sekuens direpresentasikan sebagai matriks | Input Transformer berbentuk matriks $T \times d_{model}$ |
| Trigonometri (sinus, cosinus, rumus penjumlahan sudut) | Positional encoding berbasis gelombang sinus/cosinus | Sifat pergeseran relatif posisi |
| Probabilitas dasar (softmax) | Mask bekerja dengan memanipulasi input softmax | Mask diterapkan sebelum softmax pada attention |
| Dasar neural network (lapisan linear, dropout, backpropagation) | Embedding adalah parameter yang dilatih | Matriks embedding diperbarui lewat gradien |
| Konsep sekuens dan model bahasa | Teks adalah data berurutan dengan panjang variabel | Menentukan perlunya padding dan masking |
| Ide dasar *self-attention* | Mengerti mengapa urutan tidak otomatis terkodekan | Motivasi utama positional encoding |

### 1.2 Terminologi Awal

- **Token**: satuan diskrit terkecil yang diproses model (bisa kata, potongan kata, atau karakter).
- **Vocabulary** ($V$): himpunan semua token yang dikenal model; setiap token memiliki indeks bilangan bulat.
- **Embedding**: vektor real berdimensi tetap yang mewakili sebuah token.
- **Sekuens**: deretan token berurutan $x_1, x_2, \dots, x_T$.
- **Batch**: kumpulan beberapa sekuens yang diproses paralel.
- **Dimensi model** ($d_{model}$): lebar vektor representasi di seluruh Transformer (512 pada konfigurasi *base* dalam makalah asli).[^vaswani2017]

### 1.3 Intuisi Awal

Komputer tidak memahami kata; ia hanya mengolah angka. Maka diperlukan tiga langkah:

1. **Memecah** teks menjadi potongan (token).
2. **Memberi angka** pada tiap potongan (indeks, lalu vektor embedding).
3. **Memberi tahu model tentang urutan**, karena arsitektur attention pada dasarnya memperlakukan input sebagai *himpunan*, bukan *urutan*.

Ketiga langkah inilah (ditambah penanganan panjang yang berbeda-beda) yang disebut **input sequence processing**.

---

## 2. Pernyataan Masalah dan Motivasi

### 2.1 Masalah yang Diselesaikan

Model harus menerima teks berpanjang variabel dan menghasilkan representasi numerik yang (a) mempertahankan **identitas** token, (b) mempertahankan **urutan** token, dan (c) dapat diproses **secara paralel** dalam batch.

### 2.2 Mengapa Masalah Ini Ada

- Teks adalah data simbolik; jaringan saraf membutuhkan vektor kontinu.
- Bahasa memiliki kosakata nyaris tak terbatas (nama, kata turunan, istilah baru), tetapi tabel embedding harus berukuran tetap.
- Makna bergantung urutan: "anjing menggigit manusia" ≠ "manusia menggigit anjing".
- Untuk efisiensi GPU, sekuens dalam satu batch harus berukuran seragam, padahal kalimat berbeda panjang.

### 2.3 Keterbatasan Pendekatan Sebelumnya

| Pendekatan | Cara menangani urutan | Keterbatasan |
|---|---|---|
| RNN/LSTM/GRU | Urutan tersirat dari pemrosesan langkah demi langkah | Komputasi sekuensial sehingga sulit diparalelkan; jalur panjang antar-posisi jauh |
| CNN sekuens (mis. ConvS2S) | Urutan tersirat dari struktur konvolusi, ditambah *positional embedding*[^gehring2017] | Jangkauan konteks terbatas oleh ukuran kernel dan kedalaman |
| Vocabulary tingkat kata | Satu ID per kata | Masalah *out-of-vocabulary* (OOV); vocabulary sangat besar |
| Vocabulary tingkat karakter | Satu ID per karakter | Sekuens sangat panjang; pola kata sulit ditangkap |

### 2.4 Mengapa Konsep Ini Diperlukan

Transformer menghapus rekurensi dan konvolusi, sehingga **informasi urutan harus disuntikkan secara eksplisit**.[^vaswani2017] Tokenisasi subword menyelesaikan OOV dengan menyusun kata langka dari potongan yang sering muncul.[^sennrich2016] Padding dan masking memungkinkan batch seragam tanpa membiarkan token palsu memengaruhi hasil.

### 2.5 Signifikansi Praktis

Pipeline input yang sama (dengan variasi) dipakai pada terjemahan mesin, peringkasan, *question answering*, dan model bahasa besar. Kesalahan pada tahap ini (misalnya mask salah) menyebabkan *data leakage* saat pelatihan atau kualitas output yang menurun secara diam-diam.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi Formal

> [!note] Definisi: Input Sequence Processing
> Rangkaian transformasi deterministik dan terparametrisasi yang memetakan string teks $s$ menjadi tensor input $\mathbf{X} \in \mathbb{R}^{T \times d_{model}}$ beserta mask, sehingga setiap baris memuat informasi **identitas token** dan **posisinya**.

| Istilah | Definisi singkat |
|---|---|
| **Tokenizer** | Algoritma pemecah string menjadi token dan pemeta ke ID |
| **Subword tokenization** | Tokenisasi dengan satuan di antara karakter dan kata (BPE, WordPiece, Unigram) |
| **Embedding layer** | Tabel pencarian $\mathbf{E} \in \mathbb{R}^{V \times d_{model}}$ yang dilatih |
| **Positional encoding (PE)** | Vektor berdimensi $d_{model}$ yang bergantung pada posisi, dijumlahkan ke embedding |
| **Padding** | Pengisian token khusus `<pad>` agar panjang sekuens dalam batch sama |
| **Padding mask** | Penanda posisi `<pad>` agar diabaikan oleh attention |
| **Causal (look-ahead) mask** | Penanda yang melarang posisi $i$ melihat posisi $j > i$ |
| **Shifted right** | Input decoder = target digeser satu posisi ke kanan (diawali `<bos>`) |
| **Teacher forcing** | Pelatihan decoder dengan token target sebenarnya sebagai input |

### 3.2 Hubungan Antar-Konsep

Token → ID → embedding (identitas) → ditambah PE (posisi) → dropout → masuk stack. Mask berjalan **paralel** dan baru dipakai di dalam attention.

### 3.3 Kesalahpahaman Umum

> [!warning] Yang sering keliru
> 1. **"Positional encoding dikonkatenasi ke embedding."** Pada Transformer asli, keduanya **dijumlahkan** (dimensi sama).[^vaswani2017]
> 2. **"Positional encoding dilatih."** Versi sinusoidal **tidak memiliki parameter**. Versi *learned* ada sebagai alternatif; makalah asli melaporkan hasil hampir identik.[^vaswani2017]
> 3. **"Padding mask sama dengan causal mask."** Padding mask menyembunyikan token palsu (encoder dan decoder); causal mask menyembunyikan token **masa depan** (hanya decoder self-attention).
> 4. **"Token = kata."** Pada praktiknya token biasanya subword.
> 5. **"Embedding input dan embedding konteks (hasil encoder) itu sama."** Embedding input adalah representasi **statis** per token; keluaran encoder bersifat **kontekstual**.

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Tahap 0: Normalisasi dan Pra-tokenisasi

Teks dinormalisasi (misalnya normalisasi Unicode, penanganan spasi). Detail bergantung pada tokenizer yang dipilih; SentencePiece, misalnya, memperlakukan teks mentah sebagai aliran karakter tanpa pra-tokenisasi bergantung bahasa.[^kudo2018]

### 4.2 Tahap 1: Tokenisasi Subword

**Gagasan (BPE):** mulai dari karakter, lalu berulang kali **menggabungkan pasangan simbol yang paling sering muncul** sampai jumlah operasi gabung (*merge*) tercapai.[^sennrich2016] Hasilnya: kata umum menjadi satu token, kata langka terpecah menjadi potongan-potongan yang dikenal.

- Makalah Transformer memakai **byte-pair encoding** dengan vocabulary bersama sumber-target sekitar 37.000 token untuk English–German, dan **word-piece** dengan 32.000 token untuk English–French.[^vaswani2017] WordPiece dijelaskan pada [^wu2016].
- Token khusus lazim ditambahkan: `<pad>`, `<bos>`, `<eos>`, `<unk>`. **[Interpretasi]** Makalah asli tidak merinci daftar token khusus; ini praktik implementasi umum.

### 4.3 Tahap 2: Embedding Lookup

Setiap ID $x_t$ memilih satu baris dari $\mathbf{E}$. Operasi ini ekuivalen dengan perkalian vektor *one-hot* dengan $\mathbf{E}$, tetapi diimplementasikan sebagai pengindeksan (jauh lebih efisien). Parameter $V \cdot d_{model}$ ikut dilatih lewat backpropagation.

### 4.4 Tahap 3: Penskalaan

Makalah menyatakan bahwa pada lapisan embedding bobot **dikalikan dengan $\sqrt{d_{model}}$**.[^vaswani2017] **[Interpretasi]** Alasan yang lazim dikemukakan: embedding berskala kecil sehingga perlu diperbesar agar sebanding dengan PE yang bernilai di $[-1, 1]$; makalah tidak menguraikan motivasinya secara eksplisit.

### 4.5 Tahap 4: Positional Encoding

Self-attention tanpa informasi posisi bersifat *permutation equivariant*: mengacak urutan input hanya mengacak urutan output yang sama, sehingga model tidak dapat membedakan urutan kata. PE menyuntikkan sinyal posisi.

Makalah memakai fungsi sinus dan cosinus dengan frekuensi berbeda untuk tiap dimensi.[^vaswani2017] Alasan yang dikemukakan penulis: fungsi ini diduga memudahkan model mempelajari atensi berdasarkan **posisi relatif**, karena $PE_{pos+k}$ dapat dinyatakan sebagai fungsi linear dari $PE_{pos}$, dan diduga memungkinkan ekstrapolasi ke sekuens lebih panjang daripada saat pelatihan.

### 4.6 Tahap 5: Penjumlahan dan Dropout

Embedding terskala dijumlahkan dengan PE. Makalah menerapkan *dropout* ($P_{drop}=0.1$ untuk model *base*) pada jumlah embedding dan PE, baik pada stack encoder maupun decoder.[^vaswani2017] Saat inferensi dropout dinonaktifkan.

### 4.7 Batching, Padding, dan Mask

Sekuens dalam batch diisi `<pad>` sampai sama panjang. **Padding mask** memastikan posisi `<pad>` tidak ikut diperhatikan.

### 4.8 Input Encoder vs Input Decoder

| Aspek | Encoder | Decoder |
|---|---|---|
| Masukan | Kalimat sumber lengkap | Kalimat target **digeser satu posisi ke kanan** |
| Mask pada self-attention | Padding mask | Padding mask **+ causal mask** |
| Informasi tambahan | Tidak ada | Menerima keluaran encoder via *cross-attention* (memakai padding mask sumber) |
| Tujuan | Representasi kontekstual sumber | Prediksi token berikutnya secara autoregresif |

Pergeseran ke kanan beserta causal mask memastikan prediksi posisi $i$ hanya bergantung pada keluaran yang sudah diketahui pada posisi kurang dari $i$.[^vaswani2017]

### 4.9 Pembagian Bobot (Weight Sharing)

Makalah membagi **matriks bobot yang sama** antara dua lapisan embedding (sumber dan target) dan transformasi linear pra-softmax.[^vaswani2017] Gagasan *weight tying* antara embedding input dan output dibahas lebih lanjut oleh Press & Wolf.[^press2017] Prasyarat praktis: vocabulary sumber dan target harus sama (inilah sebabnya BPE bersama dipakai).

### 4.10 Kelebihan, Keterbatasan, dan Asumsi

| Komponen | Kelebihan | Keterbatasan / Asumsi |
|---|---|---|
| Subword | Menangani OOV; vocabulary terkendali | Segmentasi bisa tidak selaras dengan morfologi; sekuens lebih panjang daripada tingkat kata |
| Sinusoidal PE | Tanpa parameter; deterministik; dapat dihitung untuk posisi apa pun | Posisi absolut dijumlahkan ke embedding; tidak ada jaminan ekstrapolasi sempurna |
| Learned PE | Fleksibel | Terbatas pada panjang maksimum pelatihan |
| Padding + mask | Batch seragam, paralel | Sebagian komputasi terbuang pada `<pad>` |

> [!tip] Perkembangan Setelah Makalah Asli (konteks, bukan bagian arsitektur asli)
> Varian pengkodean posisi modern, seperti *rotary position embedding* (RoPE)[^su2021] dan *ALiBi*[^press2021], tidak menjumlahkan PE pada input, tetapi memodifikasi cara posisi memengaruhi perhitungan attention. Keduanya di luar cakupan Transformer asli.

### 4.11 Aplikasi dan Kasus Penggunaan

Terjemahan mesin (kasus asli makalah), peringkasan, *question answering*, serta model bahasa yang hanya memakai decoder, yang mewarisi causal mask dan pipeline embedding + PE yang serupa.

---

## 5. Formulasi Matematis dan Persamaan

### 5.1 Tabel Simbol

| Simbol | Makna | Dimensi / Nilai |
|---|---|---|
| $s$ | String teks masukan | - |
| $x_t$ | ID token pada posisi $t$ | bilangan bulat, $1 \dots V$ |
| $T$ | Panjang sekuens | bilangan bulat |
| $V$ | Ukuran vocabulary | mis. ≈ 37.000 |
| $d_{model}$ | Dimensi representasi | 512 (model *base*) |
| $\mathbf{E}$ | Matriks embedding | $V \times d_{model}$ |
| $\mathbf{o}(x_t)$ | Vektor one-hot untuk $x_t$ | $V$ |
| $\mathbf{e}_t$ | Embedding token $t$ | $d_{model}$ |
| $\mathbf{z}_t$ | Embedding terskala | $d_{model}$ |
| $pos$ | Indeks posisi (mulai dari 0) | bilangan bulat |
| $i$ | Indeks pasangan dimensi | $0 \dots d_{model}/2 - 1$ |
| $\mathbf{p}_{pos}$ | Vektor positional encoding | $d_{model}$ |
| $\mathbf{h}^{(0)}_t$ | Input ke lapisan pertama | $d_{model}$ |
| $\mathbf{m}$ | Padding mask | $T$, nilai $\{0,1\}$ |
| $\mathbf{M}$ | Matriks mask aditif | $T \times T$, nilai $\{0, -\infty\}$ |
| $d_k$ | Dimensi key | mis. 64 |
| $P_{drop}$ | Probabilitas dropout | 0.1 (model *base*) |

### 5.2 Persamaan 1: Embedding Lookup

$$
\mathbf{e}_t = \mathbf{E}^{\top}\,\mathbf{o}(x_t) = \mathbf{E}[x_t, :]
$$

- **Cara membaca:** "Embedding token ke-$t$ adalah baris ke-$x_t$ dari matriks $\mathbf{E}$."
- **Hubungan variabel:** $\mathbf{o}(x_t)$ bernilai 1 hanya pada indeks $x_t$; perkalian dengan $\mathbf{E}^\top$ memilih satu baris.
- **Intuisi:** tabel pencarian yang dapat dilatih; token yang bermakna mirip cenderung berdekatan di ruang vektor setelah pelatihan **[Interpretasi]**.
- **Asumsi/validitas:** $x_t \in \{1,\dots,V\}$; kata di luar vocabulary harus dipetakan ke subword atau `<unk>`.
- **Peran:** langkah pertama yang mengubah simbol diskrit menjadi vektor kontinu.

### 5.3 Persamaan 2: Penskalaan Embedding

$$
\mathbf{z}_t = \sqrt{d_{model}}\;\mathbf{e}_t
$$

- **Cara membaca:** "Kalikan embedding dengan akar dimensi model."
- **Intuisi [Interpretasi]:** menyeimbangkan magnitudo embedding dengan PE; faktor ini **[Fakta]** disebutkan dalam makalah.[^vaswani2017]
- **Validitas:** pada model *base*, $\sqrt{512} \approx 22.627$.
- **Peran:** mengatur skala relatif antara sinyal identitas dan sinyal posisi.

### 5.4 Persamaan 3: Positional Encoding Sinusoidal

$$
\mathbf{p}_{pos}[2i] = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad
\mathbf{p}_{pos}[2i+1] = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

(Notasi pada makalah: $PE_{(pos,2i)}$ dan $PE_{(pos,2i+1)}$.)[^vaswani2017]

- **Cara membaca:** "Dimensi genap berisi sinus, dimensi ganjil berisi cosinus, dari sudut yang sama; sudut = posisi dibagi $10000^{2i/d_{model}}$."
- **Hubungan variabel:** $i$ kecil menghasilkan frekuensi tinggi (berubah cepat antar-posisi); $i$ besar menghasilkan frekuensi rendah (berubah lambat).
- **Intuisi:** analog penghitung biner, tetapi kontinu: bit rendah berganti cepat, bit tinggi berganti lambat. Kombinasi seluruh dimensi memberi "sidik jari" unik tiap posisi.
- **Asumsi/validitas:** posisi bilangan bulat tak negatif; $d_{model}$ genap.
- **Peran:** satu-satunya sumber informasi urutan pada Transformer asli.

### 5.5 Persamaan 4: Panjang Gelombang

$$
\lambda_i = 2\pi \cdot 10000^{2i/d_{model}}
$$

- **Makna:** panjang gelombang membentuk deret geometri dari $2\pi$ sampai $10000 \cdot 2\pi$.[^vaswani2017]
- **Cara membaca:** "Pasangan dimensi ke-$i$ berulang setiap $\lambda_i$ posisi."
- **Peran:** menjelaskan cakupan skala posisi (dekat hingga jauh) yang dapat dibedakan model.

### 5.6 Persamaan 5: Sifat Pergeseran Linear

Dengan $\omega_i = 10000^{-2i/d_{model}}$ dan identitas penjumlahan sudut:

$$
\begin{bmatrix} \mathbf{p}_{pos+k}[2i] \\ \mathbf{p}_{pos+k}[2i+1] \end{bmatrix}
=
\begin{bmatrix} \cos(k\omega_i) & \sin(k\omega_i) \\ -\sin(k\omega_i) & \cos(k\omega_i) \end{bmatrix}
\begin{bmatrix} \mathbf{p}_{pos}[2i] \\ \mathbf{p}_{pos}[2i+1] \end{bmatrix}
$$

- **Cara membaca:** "Menggeser posisi sejauh $k$ sama dengan memutar pasangan (sin, cos) sebesar sudut $k\omega_i$."
- **Turunan:** dari $\sin(a+b) = \sin a \cos b + \cos a \sin b$ dan $\cos(a+b) = \cos a \cos b - \sin a \sin b$.
- **Intuisi:** matriks rotasi hanya bergantung pada $k$ (jarak), bukan pada $pos$, sehingga hubungan antarposisi relatif dapat dipelajari secara linear.
- **Peran:** dasar matematis klaim makalah bahwa PE ini memudahkan atensi berbasis posisi relatif.[^vaswani2017]

### 5.7 Persamaan 6: Representasi Input Lapisan Pertama

$$
\mathbf{h}^{(0)}_t = \mathrm{Dropout}\big(\mathbf{z}_t + \mathbf{p}_{t-1}\big), \qquad
\mathbf{H}^{(0)} = \mathrm{Dropout}\big(\sqrt{d_{model}}\,\mathbf{E}[\mathbf{x}] + \mathbf{P}\big)
$$

(Indeks posisi mulai dari 0, sehingga token ke-$t$ yang dihitung dari 1 memakai $\mathbf{p}_{t-1}$.)

- **Cara membaca:** "Input lapisan pertama = dropout dari (embedding terskala + positional encoding)."
- **Dimensi:** $\mathbf{H}^{(0)} \in \mathbb{R}^{T \times d_{model}}$; per batch menjadi $B \times T \times d_{model}$.
- **Validitas:** dropout aktif saat pelatihan, identitas saat inferensi.
- **Peran:** keluaran akhir "input sequence processing" yang masuk ke lapisan encoder/decoder pertama.

### 5.8 Persamaan 7: Padding Mask

$$
m_j = \begin{cases} 1 & x_j \neq \texttt{<pad>} \\ 0 & x_j = \texttt{<pad>} \end{cases}
\qquad
M^{pad}_{ij} = \begin{cases} 0 & m_j = 1 \\ -\infty & m_j = 0 \end{cases}
$$

- **Cara membaca:** "Posisi $j$ boleh diperhatikan bila bukan `<pad>`; jika `<pad>`, skor atensinya dibuat $-\infty$."
- **Peran:** mencegah probabilitas atensi mengalir ke token palsu.

### 5.9 Persamaan 8: Causal Mask dan Masked Attention

$$
M^{causal}_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
\qquad
\mathrm{Attention}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

- **Cara membaca:** "Tambahkan mask ke skor sebelum softmax; entri $-\infty$ menjadi probabilitas 0."
- **Intuisi:** $e^{-\infty}=0$, sehingga posisi terlarang tidak mendapat bobot.
- **Asumsi:** pada decoder self-attention, $\mathbf{M} = \mathbf{M}^{causal}$ digabung (dijumlahkan) dengan $\mathbf{M}^{pad}$. Makalah menyatakan masking diimplementasikan dengan menetapkan nilai input softmax yang terlarang ke $-\infty$.[^vaswani2017]
- **Peran:** menjaga sifat autoregresif dan mencegah kebocoran informasi masa depan.

### 5.10 Persamaan 9: Pergeseran Input Decoder dan Label

$$
\text{input decoder} = (\texttt{<bos>},\, y_1, \dots, y_{n-1}), \qquad
\text{label} = (y_1, \dots, y_{n-1},\, y_n{=}\texttt{<eos>})
$$

- **Cara membaca:** "Pada posisi ke-$i$, input adalah token target ke-$(i-1)$, dan model harus memprediksi token target ke-$i$."
- **Catatan [Interpretasi]:** penggunaan `<bos>`/`<eos>` adalah konvensi implementasi; makalah hanya menyatakan output embedding digeser satu posisi.[^vaswani2017]

### 5.11 Persamaan 10: Jumlah Parameter Embedding

$$
N_{emb} = V \cdot d_{model}
$$

- **Cara membaca:** "Satu baris sepanjang $d_{model}$ untuk setiap token."
- **Peran:** menunjukkan beban memori embedding dan manfaat *weight sharing*; untuk $V=37000$, $d_{model}=512$ diperoleh 18.944.000 parameter.

---

## 6. Diagram dan Visualisasi

### 6.1 Alur Pemrosesan Input

```mermaid
flowchart LR
    A["Teks mentah"] --> B["Normalisasi"]
    B --> C["Tokenisasi subword"]
    C --> D["Token IDs"]
    D --> E["Embedding lookup"]
    E --> F["Skala sqrt d_model"]
    F --> G["Tambah Positional Encoding"]
    G --> H["Dropout"]
    H --> I["Input Encoder Stack"]
    D --> J["Padding mask"]
    J -.-> I
```

**Penjelasan:** jalur utama (padat) mengubah teks menjadi tensor $\mathbf{H}^{(0)}$. Jalur mask (putus-putus) dihitung dari ID token dan baru dipakai di dalam attention, bukan ditambahkan ke tensor input.

### 6.2 Arsitektur Input Encoder dan Decoder

```mermaid
flowchart TD
    subgraph ENC["Sisi Encoder"]
        S1["Kalimat sumber"] --> S2["Token IDs sumber"]
        S2 --> S3["Embedding + PE"]
        S3 --> S4["Encoder Stack"]
        S2 --> S5["Padding mask sumber"]
    end
    subgraph DEC["Sisi Decoder"]
        T1["Kalimat target"] --> T2["Geser kanan, awali bos"]
        T2 --> T3["Embedding + PE"]
        T3 --> T4["Decoder Stack"]
        T2 --> T5["Padding mask + Causal mask"]
    end
    S4 -->|"memori encoder"| T4
    S5 -.-> S4
    S5 -.->|"cross-attention"| T4
    T5 -.-> T4
    T4 --> T6["Linear + Softmax"]
```

**Penjelasan:** encoder dan decoder memiliki pipeline input yang sama (embedding + PE), tetapi decoder menerima target yang digeser dan mask yang lebih ketat. Keluaran encoder mengalir ke decoder melalui cross-attention.

### 6.3 Urutan Interaksi Komponen

```mermaid
sequenceDiagram
    participant U as Teks
    participant TK as Tokenizer
    participant EM as Embedding E
    participant PE as Positional Encoding
    participant ST as Stack Transformer
    U->>TK: string
    TK->>EM: token IDs
    EM->>EM: lookup lalu kali sqrt d_model
    EM->>PE: vektor z
    PE->>PE: z + p lalu dropout
    PE->>ST: H0 (T x d_model)
    TK->>ST: padding mask
```

### 6.4 Ilustrasi Teks: Causal Mask 4 Posisi

Baris = query (posisi $i$), kolom = key (posisi $j$). Tanda ✓ = boleh dilihat; ✗ = diblokir ($-\infty$).

| query \ key | 0 | 1 | 2 | 3 |
|:-:|:-:|:-:|:-:|:-:|
| **0** | ✓ | ✗ | ✗ | ✗ |
| **1** | ✓ | ✓ | ✗ | ✗ |
| **2** | ✓ | ✓ | ✓ | ✗ |
| **3** | ✓ | ✓ | ✓ | ✓ |

Bentuk segitiga bawah menunjukkan bahwa setiap posisi hanya melihat dirinya dan posisi sebelumnya.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

> [!example] Semua data berikut adalah **[Ilustrasi]**: nilai embedding dibuat untuk pengajaran, bukan hasil pelatihan.

### 7.1 Contoh A: Toy BPE (data dari Sennrich et al.)

Korpus berikut dipakai dalam contoh ilustratif pada makalah BPE: `low` ×5, `lower` ×2, `newest` ×6, `widest` ×3.[^sennrich2016] Setiap kata diberi penanda akhir kata `</w>`.

**Kondisi awal:**

| Kata | Frekuensi | Simbol |
|---|---|---|
| low | 5 | l o w </w> |
| lower | 2 | l o w e r </w> |
| newest | 6 | n e w e s t </w> |
| widest | 3 | w i d e s t </w> |

**Iterasi merge:**

| Langkah | Pasangan terpilih | Frekuensi | Simbol baru |
|:-:|---|:-:|---|
| 1 | (e, s) | 6 + 3 = 9 | `es` |
| 2 | (es, t) | 9 | `est` |
| 3 | (est, </w>) | 9 | `est</w>` |
| 4 | (l, o) | 5 + 2 = 7 | `lo` |
| 5 | (lo, w) | 7 | `low` |

> [!note] Catatan tie-break
> Pada langkah 1, tiga pasangan (e,s), (s,t), (t,</w>) sama-sama berfrekuensi 9. Pemilihan di sini mengikuti urutan kemunculan; implementasi lain boleh memilih berbeda. Pada langkah 4, (l,o) dan (o,w) sama-sama berfrekuensi 7.

**Menerapkan merge pada kata baru `lowest`** (urutan merge dipertahankan):

1. `l o w e s t </w>`
2. merge `es`: `l o w es t </w>`
3. merge `est`: `l o w est </w>`
4. merge `est</w>`: `l o w est</w>`
5. merge `lo`: `lo w est</w>`
6. merge `low`: `low est</w>`

**Hasil:** `lowest` → [`low`, `est</w>`]. Kata ini tidak ada di korpus, namun tidak menjadi OOV karena tersusun dari potongan yang dikenal.

### 7.2 Contoh B: Dari ID Token Menjadi Input Lapisan Pertama

Parameter: $d_{model}=4$, kalimat "saya suka kucing", $T=3$, dropout nonaktif (inferensi).

**Langkah 1: Token IDs** (vocabulary ilustratif): saya → 5, suka → 8, kucing → 12.

**Langkah 2: Embedding lookup** (baris matriks $\mathbf{E}$ ilustratif):

| Token | $\mathbf{e}_t$ |
|---|---|
| saya | [0.10, -0.20, 0.30, 0.40] |
| suka | [0.50, 0.10, -0.30, 0.20] |
| kucing | [-0.40, 0.30, 0.20, -0.10] |

**Langkah 3: Penskalaan** dengan $\sqrt{4}=2$:

| Token | $\mathbf{z}_t = 2\,\mathbf{e}_t$ |
|---|---|
| saya | [0.20, -0.40, 0.60, 0.80] |
| suka | [1.00, 0.20, -0.60, 0.40] |
| kucing | [-0.80, 0.60, 0.40, -0.20] |

**Langkah 4: Positional encoding** untuk $d_{model}=4$. Pasangan dimensi $(0,1)$ memakai $i=0$ (penyebut $10000^0 = 1$) dan pasangan $(2,3)$ memakai $i=1$ (penyebut $10000^{2/4} = 100$).

| $pos$ | dim 0: $\sin(pos/1)$ | dim 1: $\cos(pos/1)$ | dim 2: $\sin(pos/100)$ | dim 3: $\cos(pos/100)$ |
|:-:|:-:|:-:|:-:|:-:|
| 0 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | -0.4161 | 0.0200 | 0.9998 |

**Langkah 5: Penjumlahan** $\mathbf{h}^{(0)}_t = \mathbf{z}_t + \mathbf{p}_{pos}$:

| Token | Perhitungan | Hasil |
|---|---|---|
| saya (pos 0) | [0.20+0, -0.40+1, 0.60+0, 0.80+1] | **[0.2000, 0.6000, 0.6000, 1.8000]** |
| suka (pos 1) | [1.00+0.8415, 0.20+0.5403, -0.60+0.0100, 0.40+1.0000] | **[1.8415, 0.7403, -0.5900, 1.4000]** |
| kucing (pos 2) | [-0.80+0.9093, 0.60-0.4161, 0.40+0.0200, -0.20+0.9998] | **[0.1093, 0.1839, 0.4200, 0.7998]** |

**Interpretasi:** matriks $\mathbf{H}^{(0)} \in \mathbb{R}^{3 \times 4}$ inilah yang masuk ke lapisan encoder pertama. Perhatikan bahwa jika token yang sama muncul di dua posisi berbeda, vektor inputnya **berbeda** karena PE, dan itulah yang memberi model informasi urutan. Dimensi 0-1 (frekuensi tinggi) berubah cepat antarposisi; dimensi 2-3 (frekuensi rendah) berubah lambat.

### 7.3 Contoh C: Padding Batch dan Mask

Batch berisi dua kalimat, `<pad>` memiliki ID 0:

| Kalimat | IDs setelah padding ($T=3$) | Padding mask $\mathbf{m}$ |
|---|---|---|
| "saya suka kucing" | [5, 8, 12] | [1, 1, 1] |
| "saya suka" | [5, 8, 0] | [1, 1, 0] |

Tensor ID berbentuk $B \times T = 2 \times 3$; setelah embedding menjadi $2 \times 3 \times d_{model}$.

### 7.4 Contoh D: Masked Softmax pada Decoder

Misalkan skor atensi (sudah dibagi $\sqrt{d_k}$) untuk query pada posisi 1 terhadap tiga key adalah $[2.0,\ 1.0,\ 0.0]$. Causal mask memblokir key posisi 2:

$$
[2.0,\ 1.0,\ 0.0] + [0,\ 0,\ -\infty] = [2.0,\ 1.0,\ -\infty]
$$

$$
\mathrm{softmax} = \left[\frac{e^{2}}{e^{2}+e^{1}},\ \frac{e^{1}}{e^{2}+e^{1}},\ 0\right]
= \left[\frac{7.389}{10.107},\ \frac{2.718}{10.107},\ 0\right]
\approx [0.7311,\ 0.2689,\ 0]
$$

**Interpretasi:** bobot sebesar 0 pada posisi masa depan menjamin tidak ada kebocoran informasi; seluruh massa probabilitas (jumlah = 1) dibagi hanya di antara posisi yang diizinkan.

### 7.5 Contoh E: Pergeseran Input Decoder

Target: "I love cats", ditokenisasi $y = (\text{I},\ \text{love},\ \text{cats})$.

| Posisi | Input decoder | Label yang harus diprediksi |
|:-:|---|---|
| 0 | `<bos>` | I |
| 1 | I | love |
| 2 | love | cats |
| 3 | cats | `<eos>` |

Dengan causal mask, saat memprediksi "love" pada posisi 1 model hanya melihat `<bos>` dan "I", bukan "love" atau "cats".

---

## 8. Ringkasan dan Poin Kunci

- **Tujuan:** mengubah teks → ID → vektor → tensor input yang memuat identitas dan urutan, plus mask.
- **Subword tokenization** (BPE/WordPiece) menyeimbangkan ukuran vocabulary dan cakupan kata.[^sennrich2016]
- **Embedding** adalah tabel parameter $V \times d_{model}$ yang dilatih; hasilnya dikalikan $\sqrt{d_{model}}$.[^vaswani2017]
- **Positional encoding sinusoidal** tanpa parameter, **dijumlahkan** ke embedding; kombinasi frekuensi geometris memberi sidik jari posisi dan sifat pergeseran linear.
- **Dropout** diterapkan pada jumlah embedding + PE saat pelatihan.
- **Padding mask** menyembunyikan `<pad>`; **causal mask** menyembunyikan masa depan di decoder; keduanya diterapkan sebagai $-\infty$ sebelum softmax.
- **Decoder input digeser satu posisi ke kanan** agar prediksi posisi $i$ tidak melihat token target ke-$i$.
- Alur kerja berhubungan: tokenisasi menentukan $V$ → $V$ menentukan ukuran $\mathbf{E}$ → $\mathbf{E}$ dan PE membentuk $\mathbf{H}^{(0)}$ → mask menjaga validitas attention.

---

## 9. Quick Reference Card (Cheatsheet)

**Definisi penting**

| Istilah | Arti |
|---|---|
| Token / ID | Satuan teks / indeks bilangan bulatnya |
| Embedding | Baris $\mathbf{E}[x_t,:]$, vektor $d_{model}$ |
| PE | Vektor posisi sinus-cosinus, dijumlahkan |
| Padding mask | Sembunyikan `<pad>` |
| Causal mask | Sembunyikan posisi $j>i$ |
| Shifted right | Input decoder = `<bos>` + target tanpa token terakhir |

**Persamaan inti**

$$
\mathbf{e}_t=\mathbf{E}[x_t,:] \quad;\quad \mathbf{z}_t=\sqrt{d_{model}}\,\mathbf{e}_t
$$

$$
\mathbf{p}_{pos}[2i]=\sin\!\big(pos/10000^{2i/d_{model}}\big),\quad
\mathbf{p}_{pos}[2i+1]=\cos\!\big(pos/10000^{2i/d_{model}}\big)
$$

$$
\mathbf{h}^{(0)}_t=\mathrm{Dropout}(\mathbf{z}_t+\mathbf{p}_{t-1}),\qquad
\mathrm{softmax}\!\left(\tfrac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}+\mathbf{M}\right)
$$

**Proses singkat:** teks → tokenisasi subword → ID → embedding → ×$\sqrt{d_{model}}$ → +PE → dropout → stack. Paralel: hitung mask dari ID.

**Parameter umum (model *base* pada makalah asli)[^vaswani2017]**

| Parameter | Nilai | Fungsi |
|---|---|---|
| $d_{model}$ | 512 | Lebar representasi |
| $P_{drop}$ | 0.1 | Dropout pada embedding + PE dan sublapisan |
| Konstanta PE | 10000 | Basis panjang gelombang |
| Vocab BPE (EN-DE) | ≈ 37.000 | Ukuran vocabulary bersama |
| Vocab word-piece (EN-FR) | 32.000 | Ukuran vocabulary |
| Jumlah lapisan $N$ | 6 | Encoder dan decoder |

**Prinsip dasar:** (1) attention tidak mengenal urutan, jadi PE wajib; (2) mask = tambah $-\infty$ sebelum softmax; (3) embedding bersama antar-sisi mensyaratkan vocabulary yang sama.

---

## 10. Knowledge Assessment

**Soal 1 (Konseptual).** Jelaskan mengapa Transformer tanpa positional encoding tidak dapat membedakan "anjing menggigit manusia" dari "manusia menggigit anjing" pada level representasi input. Mengapa menjumlahkan PE ke embedding sudah cukup untuk mengatasinya?

**Soal 2 (Numerik).** Hitung vektor positional encoding $\mathbf{p}_3$ untuk $d_{model}=4$ pada $pos=3$ (4 angka desimal). Lalu, jika embedding terskala token itu adalah $\mathbf{z} = [0.50, -0.50, 1.00, 0.00]$, tentukan input lapisan pertama (dropout nonaktif).

**Soal 3 (Numerik/Analitis).** Sebuah model memakai $V=37000$ dan $d_{model}=512$. (a) Hitung jumlah parameter satu matriks embedding. (b) Bandingkan total parameter jika embedding sumber, embedding target, dan matriks pra-softmax **tidak** dibagi vs **dibagi**. (c) Apa prasyarat agar pembagian ini dapat dilakukan?

**Soal 4 (Analitis).** Pada decoder, kalimat target memiliki 4 token. Skor atensi (sudah terskala) untuk query pada posisi ke-2 (indeks 2, mulai dari 0) terhadap 4 key adalah $[1.0,\ 2.0,\ 0.5,\ 3.0]$. Terapkan causal mask, lalu hitung distribusi atensi hasilnya (4 angka desimal). Mengapa posisi 3 mendapat bobot tepat 0 meskipun skornya paling tinggi?

**Soal 5 (Terapan).** Dengan lima aturan merge BPE pada Bagian 7.1 (`es`, `est`, `est</w>`, `lo`, `low`, diterapkan berurutan), segmentasikan kata baru **"slowest"**. Mengapa tokenisasi subword menghindari masalah OOV, dan apa harga yang dibayarkan?

---

## 11. Jawaban dan Penjelasan Asesmen

### Jawaban Soal 1

Self-attention menghitung bobot dari kemiripan pasangan query-key dan menjumlahkan value; operasi ini tidak bergantung pada indeks posisi. Akibatnya, untuk permutasi $\Pi$ apa pun pada input, keluaran hanya ikut dipermutasi (*permutation equivariant*), sehingga susunan kata tidak memengaruhi vektor kontekstual yang dibangun untuk tiap token. Kedua kalimat memuat kata yang sama dalam urutan berbeda, sehingga tanpa informasi posisi model tidak dapat membedakannya.

Menjumlahkan $\mathbf{p}_{pos}$ ke embedding membuat vektor input token yang sama berbeda di posisi berbeda (lihat Contoh B). Karena identitas dan posisi hidup di ruang berdimensi sama, proyeksi linear $\mathbf{W}^Q, \mathbf{W}^K, \mathbf{W}^V$ dapat memanfaatkan keduanya. Dimensi tinggi ($d_{model}=512$) memberi ruang yang cukup agar informasi identitas dan posisi tetap dapat dipisahkan oleh lapisan-lapisan berikutnya **[Interpretasi]**; secara empiris, penjumlahan ini yang dipakai pada makalah asli.[^vaswani2017]

### Jawaban Soal 2

Untuk $pos=3$, $d_{model}=4$:

- Dimensi 0: $\sin(3/1) = \sin 3 = 0.14112 \to 0.1411$
- Dimensi 1: $\cos 3 = -0.98999 \to -0.9900$
- Dimensi 2: $\sin(3/100) = \sin 0.03 = 0.029996 \to 0.0300$
- Dimensi 3: $\cos 0.03 = 0.999550 \to 0.9996$

$$
\mathbf{p}_3 = [0.1411,\ -0.9900,\ 0.0300,\ 0.9996]
$$

Input lapisan pertama:

$$
\mathbf{h}^{(0)} = [0.50+0.1411,\ -0.50-0.9900,\ 1.00+0.0300,\ 0.00+0.9996]
= [0.6411,\ -1.4900,\ 1.0300,\ 0.9996]
$$

Klarifikasi: argumen sinus/cosinus berada dalam radian.

### Jawaban Soal 3

(a) $N_{emb} = V \cdot d_{model} = 37000 \times 512 = 18{,}944{,}000$ parameter.

(b) Tanpa pembagian: tiga matriks → $3 \times 18{,}944{,}000 = 56{,}832{,}000$. Dengan pembagian satu matriks → $18{,}944{,}000$. Penghematan = $37{,}888{,}000$ parameter (dua pertiga).

(c) Vocabulary sumber dan target harus identik (satu himpunan token dengan indeks sama), itulah sebabnya makalah memakai BPE bersama.[^vaswani2017] Hal ini sesuai gagasan *weight tying* yang dianalisis oleh Press & Wolf.[^press2017]

### Jawaban Soal 4

Query di indeks 2 hanya boleh melihat key indeks 0, 1, 2; key indeks 3 diblokir:

$$
[1.0,\ 2.0,\ 0.5,\ -\infty]
$$

$e^{1.0}=2.7183$, $e^{2.0}=7.3891$, $e^{0.5}=1.6487$; jumlah $= 11.7561$.

$$
\left[\frac{2.7183}{11.7561},\ \frac{7.3891}{11.7561},\ \frac{1.6487}{11.7561},\ 0\right]
\approx [0.2312,\ 0.6285,\ 0.1402,\ 0.0000]
$$

(Jumlah = 0.9999 akibat pembulatan, secara eksak 1.) Posisi 3 mendapat bobot 0 karena $e^{-\infty}=0$: token di posisi 3 adalah **masa depan** dari posisi 2, sehingga pada pelatihan paralel (*teacher forcing*) ia tidak boleh memengaruhi prediksi. Skor tinggi tidak relevan karena mask diterapkan **sebelum** softmax dan mengalahkan nilai skor apa pun.

### Jawaban Soal 5

"slowest" → `s l o w e s t </w>`

1. merge `es`: `s l o w es t </w>`
2. merge `est`: `s l o w est </w>`
3. merge `est</w>`: `s l o w est</w>`
4. merge `lo`: `s lo w est</w>`
5. merge `low`: `s low est</w>`

**Hasil:** [`s`, `low`, `est</w>`].

Subword menghindari OOV karena kata baru diuraikan menjadi potongan yang sudah dikenal (di batas terburuk, karakter individual), sehingga tidak perlu `<unk>`.[^sennrich2016] Harganya: sekuens menjadi lebih panjang (lebih banyak token per kata), dan segmentasi tidak selalu selaras dengan batas morfem. Dalam contoh ini, `s` + `low` + `est` kebetulan masuk akal secara morfologis, tetapi hal itu tidak dijamin. Itu adalah hasil statistik frekuensi.

---

## Referensi

[^vaswani2017]: Vaswani, A., et al. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762 (Rujukan utama: Bagian 3.4 embedding dan weight sharing, Bagian 3.5 positional encoding, Bagian 3.1 dan 3.2.3 masking dan shifted output, Bagian 5.4 dropout, Bagian 5.1 tokenisasi.)
[^sennrich2016]: Sennrich, R., Haddow, B., Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units.* https://arxiv.org/abs/1508.07909
[^wu2016]: Wu, Y., et al. (2016). *Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation.* https://arxiv.org/abs/1609.08144
[^kudo2018]: Kudo, T., Richardson, J. (2018). *SentencePiece: A simple and language independent subword tokenizer and detokenizer.* https://arxiv.org/abs/1808.06226
[^press2017]: Press, O., Wolf, L. (2017). *Using the Output Embedding to Improve Language Models.* https://arxiv.org/abs/1608.05859
[^gehring2017]: Gehring, J., et al. (2017). *Convolutional Sequence to Sequence Learning.* https://arxiv.org/abs/1705.03122
[^su2021]: Su, J., et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* https://arxiv.org/abs/2104.09864
[^press2021]: Press, O., Smith, N. A., Lewis, M. (2021). *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation.* https://arxiv.org/abs/2108.12409
[^jurafsky]: Jurafsky, D., Martin, J. H. *Speech and Language Processing* (3rd ed. draft). https://web.stanford.edu/~jurafsky/slp3/ (Bacaan pendamping untuk tokenisasi dan embedding; tidak dikutip untuk klaim spesifik di atas.)

### Catatan Kepatuhan OKF dan Keterbatasan

> [!warning] Transparansi mengenai standar OKF
> - **Versi dan verifikasi:** dokumen ini ditargetkan ke OKF **0.3**. `SPEC.md` (Version 0.3) dibaca langsung dari repositori resmi https://github.com/open-knowledge-format/open-knowledge-format, dan bundle ini dijalankan melalui validator referensi `skills/okf-generate/scripts/validate.py` dengan hasil **0 error, 0 warning** ("The bundle is conformant"). Validator hanya memeriksa struktur dan metadata, bukan kebenaran isi.
> - **Aturan yang dipakai:** hanya `type` yang wajib; `index.md` dan `log.md` adalah nama berkas reservasi; `okf_version` dideklarasikan di `index.md` root; `sources` dengan sitasi catatan kaki yang dicocokkan dengan `id`; `generated`, `status`, `tags` sebagai daftar YAML.
> - **WikiLink:** SPEC OKF 0.3 menyatakan bahwa hanya tautan Markdown `[text](target)` (dan reference-style) yang dianggap tautan; sintaks lain seperti `[[wikilinks]]` bukan tautan dalam OKF. Karena itu dokumen ini **tidak** memakai WikiLink; permintaan penggunaan WikiLink dan kepatuhan OKF bertentangan di titik ini, dan kepatuhan OKF yang diprioritaskan. Tautan internal memakai anchor Markdown standar yang tetap berfungsi di Obsidian.
> - **`verified`:** field ini sengaja **tidak diisi**. Dokumen ini dihasilkan oleh AI dan belum ditinjau manusia, sehingga berstatus `draft` dan tidak boleh diklaim sebagai terverifikasi.
> - **`type`:** bersifat bebas (tidak ada taksonomi tetap); "Learning Material" dipilih penulis.
> - **Ekstensi Obsidian:** callout (`> [!note]`) dan Mermaid adalah fitur Obsidian/GitHub di tubuh dokumen. Spesifikasi OKF tidak mengatur atau melarangnya sejauh yang dapat diverifikasi.
> - **Pembatasan sumber:** konfigurasi ($N=6$, $d_{model}=512$, $P_{drop}=0.1$, ukuran vocabulary) diambil dari makalah Vaswani et al. dan hanya berlaku untuk model *base* pada tugas terjemahan; model lain memakai nilai berbeda.