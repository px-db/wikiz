---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:komponen-utama-transformer
type: Learning Material
title: Komponen Utama Transformer
description: Fungsi, formulasi matematis, dan interaksi setiap komponen dalam arsitektur Transformer.
tags: [artificial-intelligence, deep-learning, nlp, transformer, attention]
status: draft
generated: { by: claude/sonnet-5.6, at: "2026-12-30T00:00:00Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: bahdanau2014
    resource: https://arxiv.org/abs/1409.0473
    title: "Bahdanau et al. (2014), Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: he2015
    resource: https://arxiv.org/abs/1512.03385
    title: "He et al. (2015), Deep Residual Learning for Image Recognition"
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Ba et al. (2016), Layer Normalization"
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: "Xiong et al. (2020), On Layer Normalization in the Transformer Architecture"
  - id: su2021
    resource: https://arxiv.org/abs/2104.09864
    title: "Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding"
  - id: devlin2018
    resource: https://arxiv.org/abs/1810.04805
    title: "Devlin et al. (2018), BERT"
  - id: raffel2019
    resource: https://arxiv.org/abs/1910.10683
    title: "Raffel et al. (2019), Exploring the Limits of Transfer Learning (T5)"
---

# Komponen Utama Transformer

Bab: **Introduction to Transformer** · [Daftar isi bundle](index.md)

> [!abstract] Tujuan Pembelajaran
> Setelah mempelajari materi ini, pembaca diharapkan mampu menjelaskan fungsi setiap komponen Transformer, menelusuri aliran data dan perubahan dimensinya, serta menghitung operasi intinya secara manual.

> [!tip] Navigasi Obsidian
> [[#1. Pengetahuan Prasyarat dan Dasar]] · [[#2. Rumusan Masalah dan Motivasi]] · [[#3. Definisi dan Konsep Inti]] · [[#4. Penjelasan Teknis Detail]] · [[#5. Formulasi Matematis]] · [[#6. Diagram dan Penjelasan Visual]] · [[#7. Contoh Numerik]] · [[#8. Ringkasan dan Poin Penting]] · [[#9. Quick Reference Card]] · [[#10. Asesmen Pengetahuan]] · [[#11. Jawaban dan Pembahasan]]

---

## 1. Pengetahuan Prasyarat dan Dasar

### 1.1 Aljabar linear

| Konsep | Penjelasan singkat | Peran dalam Transformer |
|---|---|---|
| Vektor | Daftar bilangan berurutan | Representasi satu token |
| Matriks | Susunan bilangan baris × kolom | Representasi satu kalimat (satu baris per token) |
| Dot product | $a \cdot b = \sum_i a_i b_i$ | Skor kecocokan antar-token |
| Perkalian matriks | $(n \times m)(m \times p) = (n \times p)$ | Proyeksi linear dan attention |
| Transpose | Menukar baris dan kolom | Membentuk $QK^\top$ |

Dot product bernilai besar jika dua vektor searah dan besar, nol jika tegak lurus, dan negatif jika berlawanan arah. Ia bukan ukuran kemiripan yang ternormalisasi seperti cosine similarity karena dipengaruhi panjang vektor.

### 1.2 Probabilitas dan optimasi

- **Softmax** mengubah vektor skor $z$ menjadi distribusi probabilitas: $\text{softmax}(z)_i = e^{z_i} / \sum_j e^{z_j}$. Semua keluarannya positif dan berjumlah 1.
- **Cross-entropy** mengukur seberapa kecil probabilitas yang diberikan model pada jawaban benar.
- **Gradient descent** dan **backpropagation** memperbarui parameter (bobot) berdasarkan turunan loss.

### 1.3 Neural network dan NLP

- **Linear layer**: $y = xW + b$, dengan $W$ dan $b$ dipelajari saat training.
- **Activation function** seperti $\text{ReLU}(x) = \max(0, x)$ memberi sifat non-linear.
- **Token**: unit teks (kata, potongan kata, atau karakter) hasil **tokenization**.
- **Vocabulary**: himpunan semua token yang dikenal model, masing-masing memiliki ID.

> [!note] Hubungan dengan topik utama
> Transformer pada dasarnya tersusun dari operasi di atas: perkalian matriks, softmax, linear layer, activation, dan normalisasi. Yang baru adalah **cara penyusunannya**.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah: memodelkan hubungan dalam urutan

Perhatikan kalimat: *"Buku yang dipinjam Andi dari perpustakaan minggu lalu itu **hilang**."* Untuk memahami apa yang hilang, model harus menghubungkan *hilang* dengan *Buku*, meskipun jaraknya jauh. Ini disebut **long-range dependency**. Selain itu, makna kata bergantung pada konteks ("bisa" sebagai racun atau kemampuan).

### 2.2 Keterbatasan pendekatan sebelumnya

| Pendekatan | Cara kerja | Keterbatasan |
|---|---|---|
| **RNN** | Membaca token satu per satu sambil membawa hidden state | Komputasi antar-posisi berurutan; vanishing/exploding gradient |
| **LSTM / GRU** | RNN dengan mekanisme gate | Gradien lebih stabil, tetapi tetap berurutan |
| **CNN untuk sekuens** | Filter lokal yang ditumpuk | Posisi yang berjauhan memerlukan banyak layer |
| **RNN encoder-decoder + attention** | Decoder melihat kembali semua state encoder [^bahdanau2014] | Attention membantu, tetapi tulang punggungnya masih rekurensi |

### 2.3 Solusi Transformer

Vaswani dkk. mengusulkan arsitektur yang menghilangkan rekurensi dan konvolusi, lalu bertumpu pada attention.[^vaswani2017] Konsekuensinya:

1. Setiap token dapat berinteraksi **langsung** dengan token lain dalam satu layer.
2. Perhitungan semua posisi dapat diparalelkan saat training.
3. Ada biayanya: self-attention penuh tumbuh **kuadratik** terhadap panjang sekuens, dan informasi urutan harus ditambahkan secara eksplisit.

### 2.4 Aplikasi nyata

Machine translation, chatbot dan large language model, peringkasan teks, pencarian semantik, code generation, Vision Transformer untuk citra, speech recognition, dan pemodelan sekuens protein.

---

## 3. Definisi dan Konsep Inti

> [!info] Definisi: Transformer
> Arsitektur neural network untuk memproses sekuens yang memakai **attention** sebagai mekanisme utama pertukaran informasi antar-posisi, dikombinasikan dengan feed-forward network, residual connection, dan normalization.

### 3.1 Peta komponen

| No. | Komponen | Pertanyaan yang dijawab |
|---|---|---|
| 1 | Token Embedding | Token ini direpresentasikan dengan vektor apa? |
| 2 | Positional Encoding | Di posisi mana token ini berada? |
| 3 | Multi-Head Self-Attention | Token mana yang relevan bagi token ini? |
| 4 | Masking | Token mana yang **tidak boleh** dilihat? |
| 5 | Cross-Attention | Bagian input mana yang relevan bagi output? |
| 6 | Position-wise Feed-Forward Network | Bagaimana mengolah informasi yang sudah terkumpul? |
| 7 | Residual Connection dan Layer Normalization | Bagaimana agar jaringan dalam tetap dapat dilatih? |
| 8 | Linear dan Softmax Output | Token apa yang paling mungkin berikutnya? |

### 3.2 Istilah penting

- **Encoder**: tumpukan layer yang menghasilkan representasi kontekstual dari input.
- **Decoder**: tumpukan layer yang menghasilkan output secara **autoregressive** (satu token demi satu, berdasarkan token sebelumnya).
- **Query, Key, Value**: tiga proyeksi linear berbeda. Query menyatakan "apa yang dicari", key menyatakan "dengan ciri apa saya dicocokkan", dan value adalah "isi yang diteruskan". Ini adalah analogi; secara matematis ketiganya hanya matriks hasil pembelajaran.
- **Head**: satu jalur attention dengan proyeksi sendiri.
- **Logits**: skor mentah sebelum softmax.

### 3.3 Konsep yang sering tertukar

| Pasangan | Perbedaan |
|---|---|
| Attention vs Self-attention | Attention adalah mekanisme umum. Pada self-attention, Q, K, dan V berasal dari sekuens yang sama. |
| Self-attention vs Cross-attention | Pada cross-attention, Q berasal dari decoder, sedangkan K dan V dari output encoder. |
| Padding mask vs Causal mask | Padding mask menyembunyikan token pengisi. Causal mask menyembunyikan posisi masa depan. |
| Layer Norm vs Batch Norm | Layer Norm menormalisasi fitur dalam satu token. Batch Norm memakai statistik lintas sampel dalam batch. |
| Parameter vs Attention weight | Parameter dipelajari dan tetap saat inference. Attention weight dihitung ulang untuk setiap input. |
| Transformer vs LLM | Transformer adalah arsitektur. LLM adalah model bahasa berskala besar, yang umumnya berbasis Transformer. |

---

## 4. Penjelasan Teknis Detail

### 4.1 Gambaran arsitektur asli

Transformer asli berbentuk **encoder-decoder**, masing-masing terdiri atas $N = 6$ layer identik secara struktur (bobotnya berbeda).[^vaswani2017]

- **Encoder layer**: (a) multi-head self-attention, lalu (b) feed-forward network.
- **Decoder layer**: (a) masked multi-head self-attention, (b) cross-attention, lalu (c) feed-forward network.

Setiap sub-layer dibungkus residual connection dan layer normalization.

### 4.2 Token Embedding

Token ID dipakai untuk mengambil satu baris dari **embedding matrix** berukuran $\lvert\mathcal{V}\rvert \times d_{model}$. Token yang dipakai dalam konteks serupa cenderung memperoleh vektor berkaitan setelah training. Embedding awal ini belum bergantung pada konteks; konteks ditambahkan oleh layer attention.

### 4.3 Positional Encoding

Self-attention tanpa informasi posisi bersifat **permutation equivariant**: jika urutan token diacak, keluarannya ikut teracak dengan cara yang sama tanpa berubah isinya. Akibatnya "anjing menggigit orang" dan "orang menggigit anjing" sulit dibedakan. Positional encoding mengatasi hal ini. Versi asli memakai fungsi sinus dan kosinus yang **dijumlahkan** ke embedding.

Alternatifnya meliputi learned positional embedding, relative position bias, dan **Rotary Position Embedding (RoPE)** yang merotasi query dan key.[^su2021]

### 4.4 Scaled Dot-Product Attention

Prosesnya:

1. Hitung skor semua pasangan query-key: $QK^\top$.
2. Bagi dengan $\sqrt{d_k}$.
3. Terapkan mask jika diperlukan.
4. Softmax per baris.
5. Kalikan bobot dengan $V$ (weighted sum).

### 4.5 Multi-Head Attention

Alih-alih satu attention berdimensi penuh, model menjalankan $h$ attention paralel pada subruang berdimensi $d_k = d_{model}/h$. Hasilnya digabung (**concatenate**) lalu diproyeksikan oleh $W^O$. Setiap head **dapat** mempelajari pola hubungan yang berbeda, tetapi tidak ada jaminan setiap head memiliki makna linguistik yang jelas.

### 4.6 Masking

- **Causal mask**: posisi $i$ hanya boleh melihat posisi $j \le i$. Tanpa mask ini, model dapat "mencontek" token yang harus diprediksinya saat training.
- **Padding mask**: mencegah token `<pad>` menerima bobot.

Implementasinya menambahkan $-\infty$ pada skor terlarang sebelum softmax, sehingga bobotnya menjadi 0.

Pada training, input decoder digeser satu posisi (**shifted right**). Contoh: input `<bos> saya makan` dengan target `saya makan nasi`.

### 4.7 Cross-Attention

Q dihitung dari state decoder, sedangkan K dan V dari **output layer encoder terakhir**. Jika sumber memiliki $m$ token dan target $n$ token, matriks bobotnya berukuran $n \times m$. Saat menerjemahkan, mekanisme ini memungkinkan decoder memusatkan perhatian pada kata sumber yang relevan.

### 4.8 Position-wise Feed-Forward Network (FFN)

Dua linear layer dengan activation di antaranya, diterapkan **terpisah dan identik pada setiap posisi**. Pembagian perannya:

- Attention: mencampur informasi **antar-token**.
- FFN: mengolah informasi **di dalam setiap token**.

Versi asli memakai $d_{ff} = 2048$ (empat kali $d_{model} = 512$) dan ReLU.[^vaswani2017] Model lain banyak memakai GELU atau varian gated seperti SwiGLU.

### 4.9 Residual Connection dan Layer Normalization

- **Residual connection** menambahkan input sub-layer ke outputnya, sehingga tersedia jalur langsung bagi informasi dan gradien.[^he2015]
- **Layer Normalization** menstabilkan skala fitur setiap token.[^ba2016]

Dua susunan yang umum:

| Varian | Rumus | Karakteristik |
|---|---|---|
| **Post-LN** (asli) | $\text{LN}(x + F(x))$ | Sering memerlukan learning rate warmup yang hati-hati |
| **Pre-LN** | $x + F(\text{LN}(x))$ | Aliran gradien umumnya lebih stabil pada model dalam [^xiong2020] |

**Dropout** (laju 0.1 pada model dasar asli) digunakan sebagai regularisasi saat training, antara lain pada output sub-layer sebelum penjumlahan residual.

### 4.10 Output Layer

Vektor terakhir decoder diproyeksikan ke ukuran vocabulary menghasilkan logits, lalu softmax. Pada paper asli, embedding input, embedding output, dan matriks sebelum softmax **berbagi bobot** (weight tying).[^vaswani2017]

Pemilihan token saat inference dapat memakai greedy search, beam search, atau sampling (temperature, top-k, top-p).

### 4.11 Training dan inference

| Aspek | Training | Inference |
|---|---|---|
| Input decoder | Target asli digeser (**teacher forcing**) | Token hasil prediksi sebelumnya |
| Paralelisme | Semua posisi sekaligus | Satu token per langkah |
| Bobot | Diperbarui | Tetap |
| Optimisasi umum | Mixed precision, batching | **KV cache** untuk menghindari hitung ulang K dan V |

Paper asli memakai Adam dengan learning rate warmup dan label smoothing 0.1.[^vaswani2017]

### 4.12 Varian arsitektur

| Varian | Contoh | Ciri | Tugas umum |
|---|---|---|---|
| Encoder-only | BERT [^devlin2018] | Attention dua arah | Klasifikasi, pengenalan entitas, retrieval |
| Decoder-only | Keluarga GPT | Causal self-attention, tanpa cross-attention | Text generation |
| Encoder-decoder | T5 [^raffel2019] | Lengkap dengan cross-attention | Translation, summarization |

### 4.13 Asumsi, kelebihan, dan keterbatasan

**Asumsi utama**: data dapat direpresentasikan sebagai token, informasi urutan diberikan secara eksplisit, serta tersedia data dan komputasi yang memadai.

| Kelebihan | Keterbatasan |
|---|---|
| Koneksi langsung antar-posisi | Memori dan waktu attention penuh tumbuh sekitar $n^2$ |
| Paralelisasi tinggi saat training | Generasi tetap berurutan |
| Arsitektur modular dan mudah diskalakan | Sering membutuhkan data besar |
| Fleksibel lintas modalitas | Attention weight bukan penjelasan kausal yang pasti |

| Operasi | Kompleksitas waktu (orde) | Langkah berurutan |
|---|---|---|
| Self-attention | $O(n^2 d)$ | $O(1)$ |
| Recurrent layer | $O(n d^2)$ | $O(n)$ |

Dengan $n$ panjang sekuens dan $d$ dimensi representasi.[^vaswani2017]

---

## 5. Formulasi Matematis

### 5.1 Tabel simbol utama

Konvensi: setiap **baris** matriks mewakili satu token.

| Simbol | Arti |
|---|---|
| $n, m$ | Panjang sekuens target dan sumber |
| $d_{model}$ | Dimensi representasi token |
| $d_k, d_v$ | Dimensi key/query dan value per head |
| $h$ | Jumlah head |
| $d_{ff}$ | Dimensi tersembunyi FFN |
| $\mathcal{V}$ | Vocabulary |
| $X$ | Matriks representasi, $n \times d_{model}$ |
| $E$ | Embedding matrix, $\lvert\mathcal{V}\rvert \times d_{model}$ |
| $Q, K, V$ | Matriks query, key, value |
| $W^{(\cdot)}, b$ | Bobot dan bias yang dipelajari |

### 5.2 Input representation

$$
x_{pos} = \sqrt{d_{model}}\; E[t_{pos}] + PE_{pos}
$$

- **Dibaca**: "x posisi pos sama dengan akar d-model kali embedding token pada posisi pos, ditambah positional encoding posisi pos."
- **Simbol**: $t_{pos}$ adalah ID token, $E[t_{pos}]$ baris embedding, $PE_{pos}$ vektor posisi.
- **Intuisi**: isi token digabung dengan informasi letaknya.
- **Asumsi**: $E[t_{pos}]$ dan $PE_{pos}$ berdimensi sama. Faktor $\sqrt{d_{model}}$ adalah pilihan desain paper asli, tidak selalu dipakai model lain.
- **Peran**: menghasilkan input layer pertama.

### 5.3 Sinusoidal Positional Encoding

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

- **Dibaca**: "komponen genap memakai sinus, komponen ganjil memakai kosinus, dari posisi dibagi sepuluh ribu pangkat dua-i per d-model."
- **Simbol**: $pos$ posisi (mulai 0), $i$ indeks pasangan dimensi ($0 \le i < d_{model}/2$).
- **Intuisi**: tiap pasangan dimensi berosilasi dengan frekuensi berbeda, seperti jarum jam yang berputar dengan kecepatan berbeda. Kombinasinya menandai posisi.
- **Asumsi**: $d_{model}$ genap; sudut dalam radian.
- **Peran**: memberi informasi urutan tanpa parameter tambahan.

### 5.4 Scaled Dot-Product Attention

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

- **Dibaca**: "softmax dari Q kali K-transpose dibagi akar d-k, ditambah mask M, lalu dikalikan V."
- **Simbol**: $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{m \times d_k}$, $V \in \mathbb{R}^{m \times d_v}$. $M_{ij} = 0$ jika diizinkan dan $-\infty$ jika dilarang.
- **Hubungan**: elemen $(i,j)$ dari $QK^\top$ adalah kecocokan query ke-$i$ dengan key ke-$j$. Softmax diterapkan per baris.
- **Intuisi**: setiap token mengambil rata-rata berbobot dari informasi token lain.
- **Mengapa dibagi $\sqrt{d_k}$**: jika komponen $q$ dan $k$ saling independen dengan mean 0 dan variance 1, maka $\text{Var}(q \cdot k) = d_k$. Tanpa penskalaan, skor membesar, softmax menjadi jenuh, dan gradien mengecil.
- **Asumsi**: dimensi query dan key sama; setiap baris memiliki minimal satu posisi yang tidak di-mask. Argumen variance di atas bersifat idealisasi.
- **Peran**: inti pertukaran informasi antar-token.

> [!note] Penulisan mask
> Paper asli menjelaskan masking secara verbal. Suku $M$ adalah notasi ringkas yang setara.

### 5.5 Multi-Head Attention

$$
\text{head}_i = \text{Attention}(X_Q W_i^Q,\; X_{KV} W_i^K,\; X_{KV} W_i^V)
$$

$$
\text{MHA}(X_Q, X_{KV}) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^O
$$

- **Dibaca**: "head ke-i adalah attention pada proyeksi ke-i; multi-head attention adalah gabungan semua head dikali W-O."
- **Simbol**: $X_Q$ sumber query, $X_{KV}$ sumber key dan value; $W_i^Q, W_i^K \in \mathbb{R}^{d_{model} \times d_k}$; $W_i^V \in \mathbb{R}^{d_{model} \times d_v}$; $W^O \in \mathbb{R}^{h d_v \times d_{model}}$.
- **Kasus khusus**: self-attention jika $X_Q = X_{KV}$; cross-attention jika $X_{KV}$ adalah output encoder.
- **Intuisi**: beberapa "sudut pandang" dihitung bersamaan lalu dirangkum.
- **Asumsi**: umumnya $d_k = d_v = d_{model}/h$.
- **Peran**: memperkaya pola hubungan yang dapat dipelajari.

### 5.6 Feed-Forward Network

$$
\text{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2
$$

- **Dibaca**: "maksimum antara nol dan x W-satu tambah b-satu, lalu dikali W-dua tambah b-dua."
- **Simbol**: $W_1 \in \mathbb{R}^{d_{model} \times d_{ff}}$, $W_2 \in \mathbb{R}^{d_{ff} \times d_{model}}$.
- **Intuisi**: ekspansi ke ruang lebih besar, seleksi non-linear, lalu kompresi kembali.
- **Asumsi**: activation ReLU seperti paper asli.
- **Peran**: transformasi fitur per posisi.

### 5.7 Layer Normalization

$$
\mu = \frac{1}{d}\sum_{j=1}^{d} x_j, \quad \sigma^2 = \frac{1}{d}\sum_{j=1}^{d}(x_j-\mu)^2, \quad
\text{LN}(x) = \gamma \odot \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta
$$

- **Dibaca**: "x dikurangi rata-rata, dibagi akar variance tambah epsilon, dikali gamma, lalu ditambah beta."
- **Simbol**: $d = d_{model}$; $\gamma, \beta$ parameter skala dan geser yang dipelajari; $\epsilon$ konstanta kecil; $\odot$ perkalian per elemen.
- **Intuisi**: menyamakan pusat dan skala fitur tiap token.
- **Asumsi**: statistik dihitung per token, tidak bergantung pada ukuran batch.
- **Peran**: stabilisasi training.

### 5.8 Sub-layer connection (Post-LN)

$$
y = \text{LN}\big(x + \text{Dropout}(F(x))\big)
$$

- **Dibaca**: "y sama dengan layer norm dari x ditambah dropout F dari x."
- **Simbol**: $F$ adalah attention atau FFN.
- **Intuisi**: sub-layer cukup mempelajari **perubahan** terhadap representasi yang sudah ada.
- **Asumsi**: dimensi $F(x)$ sama dengan $x$.
- **Peran**: perekat antarkomponen.

### 5.9 Output dan loss

$$
P(y_t = v \mid y_{<t}, \text{source}) = \text{softmax}(z_t W_{out} + b)_v, \qquad
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P(y_t^{*} \mid y_{<t}^{*}, \text{source})
$$

- **Dibaca**: "probabilitas token ke-t adalah v diperoleh dari softmax logits; loss adalah rata-rata negatif log probabilitas token yang benar."
- **Simbol**: $z_t$ output decoder, $W_{out} \in \mathbb{R}^{d_{model} \times \lvert\mathcal{V}\rvert}$, $y_t^*$ token benar, $T$ jumlah token target.
- **Intuisi**: semakin yakin model pada token benar, semakin kecil loss.
- **Asumsi**: rumus ini tanpa label smoothing dan tidak menghitung token padding.
- **Peran**: tujuan optimisasi training.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur encoder-decoder

```mermaid
flowchart TB
    subgraph ENC["Encoder"]
        A["Source tokens"] --> B["Embedding + Positional Encoding"]
        B --> C["Multi-Head Self-Attention"]
        C --> D["Add and Norm"]
        D --> E["Feed-Forward Network"]
        E --> F["Add and Norm"]
    end
    subgraph DEC["Decoder"]
        G["Target tokens (shifted right)"] --> H["Embedding + Positional Encoding"]
        H --> I["Masked Self-Attention"]
        I --> J["Add and Norm"]
        J --> K["Cross-Attention"]
        K --> L["Add and Norm"]
        L --> M["Feed-Forward Network"]
        M --> N["Add and Norm"]
    end
    F -->|"K dan V"| K
    N --> O["Linear + Softmax"]
    O --> P["Probabilitas token berikutnya"]
```

**Penjelasan**: blok di dalam encoder (self-attention sampai Add and Norm kedua) dan di dalam decoder diulang $N$ kali. Output **layer encoder terakhir** menjadi K dan V bagi cross-attention di setiap layer decoder. Jalur residual diringkas dalam blok "Add and Norm" dan digambarkan pada diagram 6.3.

### 6.2 Alur Scaled Dot-Product Attention

```mermaid
flowchart LR
    X["Input X"] --> Q["Q = X WQ"]
    X --> K["K = X WK"]
    X --> V["V = X WV"]
    Q --> S["MatMul Q dan K transpose"]
    K --> S
    S --> SC["Bagi dengan akar dk"]
    SC --> MK["Mask (opsional)"]
    MK --> SM["Softmax per baris"]
    SM --> OUT["MatMul dengan V"]
    V --> OUT
```

**Penjelasan**: Q dan K menentukan **seberapa besar** perhatian; V menentukan **apa** yang diambil.

### 6.3 Residual connection dalam satu encoder layer

```mermaid
flowchart TB
    IN["x"] --> ATT["Multi-Head Attention"]
    ATT --> ADD1(("+"))
    IN -->|"residual"| ADD1
    ADD1 --> N1["LayerNorm: z"]
    N1 --> FF["FFN"]
    FF --> ADD2(("+"))
    N1 -->|"residual"| ADD2
    ADD2 --> N2["LayerNorm: output"]
```

**Penjelasan**: input melewati dua jalur, yaitu transformasi dan jalan pintas, lalu dijumlahkan.

### 6.4 Sequence diagram saat inference

```mermaid
sequenceDiagram
    participant U as Pengguna
    participant E as Encoder
    participant D as Decoder
    participant O as Output Layer
    U->>E: Kalimat sumber
    E->>D: Representasi encoder (sekali hitung)
    loop Sampai token EOS atau batas panjang
        D->>O: State posisi terakhir
        O->>D: Token terpilih
    end
    D->>U: Kalimat hasil
```

**Penjelasan**: encoder cukup dijalankan sekali, sedangkan decoder berulang.

### 6.5 Ilustrasi causal mask

✓ berarti boleh dilihat, ✗ berarti di-mask.

| Query \ Key | `<bos>` | saya | makan | nasi |
|---|---|---|---|---|
| `<bos>` | ✓ | ✗ | ✗ | ✗ |
| saya | ✓ | ✓ | ✗ | ✗ |
| makan | ✓ | ✓ | ✓ | ✗ |
| nasi | ✓ | ✓ | ✓ | ✓ |

---

## 7. Contoh Numerik

> [!warning] Sifat contoh
> Semua nilai embedding dan bobot di bawah adalah **ilustratif**, dibuat kecil agar dapat dihitung manual, bukan hasil training. Angka dibulatkan 4 desimal. Pengaturan: $d_{model}=4$, $h=2$, $d_k=d_v=2$, dropout diabaikan.

### 7.1 Embedding dan Positional Encoding

Tiga token: *saya*, *makan*, *nasi*. Skala embedding $\sqrt{4} = 2$.

| Token | $E[t]$ | $PE_{pos}$ | $x = 2E[t] + PE$ |
|---|---|---|---|
| saya (0) | [0.5, 0.1, 0.3, 0.2] | [0, 1, 0, 1] | [1.0000, 1.2000, 0.6000, 1.4000] |
| makan (1) | [0.2, 0.4, 0.1, 0.3] | [0.8415, 0.5403, 0.0100, 1.0000] | [1.2415, 1.3403, 0.2100, 1.6000] |
| nasi (2) | [0.3, 0.2, 0.5, 0.1] | [0.9093, −0.4161, 0.0200, 0.9998] | [1.5093, −0.0161, 1.0200, 1.1998] |

Contoh untuk posisi 1: $10000^{2/4} = 100$, sehingga $PE = [\sin 1, \cos 1, \sin 0.01, \cos 0.01]$.

### 7.2 Attention head 1

Untuk penyederhanaan, anggap proyeksi linear menghasilkan:

$$
Q = K = \begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}, \qquad V = \begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}
$$

**Langkah 1, skor:**

$$
QK^\top = \begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}
$$

**Langkah 2, bagi $\sqrt{2} \approx 1.4142$:**

$$
\begin{bmatrix}0.7071&0&0.7071\\0&0.7071&0.7071\\0.7071&0.7071&1.4142\end{bmatrix}
$$

**Langkah 3, softmax.** Baris 1: $e^{0.7071}=2.0281$, $e^0=1$, jumlah $=5.0562$. Bobotnya $[0.4011, 0.1978, 0.4011]$. Seluruh baris:

$$
A = \begin{bmatrix}0.4011&0.1978&0.4011\\0.1978&0.4011&0.4011\\0.2483&0.2483&0.5035\end{bmatrix}
$$

**Langkah 4, $O = AV$.** Baris 1, komponen pertama: $0.4011(1) + 0.1978(3) + 0.4011(5) = 3.000$.

$$
\text{head}_1 = \begin{bmatrix}3.0000&4.0000\\3.4067&4.4067\\3.5105&4.5105\end{bmatrix}
$$

**Interpretasi**: token ketiga memberi bobot terbesar (sekitar 50%) pada dirinya sendiri, dan sisanya terbagi rata.

### 7.3 Efek causal mask

Dengan data yang sama, posisi masa depan diisi $-\infty$:

$$
A_{masked} = \begin{bmatrix}1&0&0\\0.3302&0.6698&0\\0.2483&0.2483&0.5035\end{bmatrix}
$$

Output token kedua: $0.3302[1,2] + 0.6698[3,4] \approx [2.3395, 3.3395]$. Baris ketiga tidak berubah karena memang boleh melihat semua posisi.

### 7.4 Head 2 dan penggabungan

Head 2 memakai proyeksi berbeda:

$$
Q_2 = K_2 = \begin{bmatrix}0&1\\1&0\\1&-1\end{bmatrix}, \quad V_2 = \begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}, \quad
\text{head}_2 = \begin{bmatrix}0.7160&0.4240\\0.5989&0.8022\\0.6943&0.9257\end{bmatrix}
$$

Gabungkan kedua head lalu kalikan $W^O = \text{diag}(0.5, 0.25, 1, 1)$. Baris token *saya*:

$$
[3, 4, 0.7160, 0.4240]\, W^O = [1.5, 1.0, 0.7160, 0.4240]
$$

### 7.5 Add and Norm pertama (token saya)

$$
x + \text{MHA} = [1, 1.2, 0.6, 1.4] + [1.5, 1.0, 0.716, 0.424] = [2.5, 2.2, 1.316, 1.824]
$$

Dengan $\gamma=1$, $\beta=0$, $\epsilon=10^{-5}$:

- $\mu = 1.9600$
- $\sigma^2 = 0.1956$, sehingga $\sqrt{\sigma^2+\epsilon} \approx 0.4423$
- $z = [1.2209, 0.5426, -1.4561, -0.3075]$

### 7.6 Feed-Forward Network

Pakai $d_{ff}=8$, bias nol, $W_2 = 0.5\,W_1^\top$, dan:

$$
W_1 = \begin{bmatrix}1&0&0&0&1&-1&0&0\\0&1&0&0&-1&1&0&0\\0&0&1&0&0&0&1&-1\\0&0&0&1&0&0&-1&1\end{bmatrix}
$$

1. $zW_1 = [1.2209, 0.5426, -1.4561, -0.3075, 0.6783, -0.6783, -1.1486, 1.1486]$
2. ReLU: $[1.2209, 0.5426, 0, 0, 0.6783, 0, 0, 1.1486]$
3. Kali $W_2$: $\text{FFN}(z) = [0.9496, -0.0679, -0.5743, 0.5743]$

### 7.7 Add and Norm kedua

$$
z + \text{FFN}(z) = [2.1705, 0.4747, -2.0304, 0.2668]
$$

Dengan $\mu = 0.2204$ dan $\sigma = 1.4946$:

$$
\text{output} = [1.3047, 0.1702, -1.5059, 0.0310]
$$

**Interpretasi**: ini representasi baru token *saya* setelah satu encoder layer. Dimensinya tetap 4, sehingga layer berikutnya dapat ditumpuk.

### 7.8 Softmax output dan loss

Contoh terpisah untuk output decoder. Logits untuk `[nasi, roti, air, lari]` adalah $[2.0, 1.0, 0.5, -1.0]$.

| Token | Probabilitas |
|---|---|
| nasi | 0.6095 |
| roti | 0.2242 |
| air | 0.1360 |
| lari | 0.0303 |

Jika token benar adalah *nasi*, maka $\mathcal{L} = -\ln 0.6095 = 0.4952$. Jika token benar adalah *lari*, loss menjadi $3.4952$, jauh lebih besar.

### 7.9 Mengapa scaling penting

Misalkan $d_k=64$ dan skor mentah $[32, 0, -32]$.

| Kondisi | Input softmax | Bobot |
|---|---|---|
| Tanpa scaling | [32, 0, −32] | praktis [1, 0, 0] |
| Dengan scaling (dibagi 8) | [4, 0, −4] | [0.9817, 0.0180, 0.0003] |

### 7.10 Menghitung parameter model dasar asli

Konfigurasi: $d_{model}=512$, $h=8$, $d_{ff}=2048$, $N=6$. Asumsi: proyeksi attention tanpa bias, FFN dengan bias, LayerNorm memiliki $\gamma$ dan $\beta$.

| Bagian | Perhitungan | Jumlah |
|---|---|---|
| Satu MHA | $4 \times 512^2$ | 1.048.576 |
| Satu FFN | $2(512)(2048) + 2048 + 512$ | 2.099.712 |
| Satu LayerNorm | $2 \times 512$ | 1.024 |
| Encoder layer | MHA + FFN + 2 LN | 3.150.336 |
| Decoder layer | 2 MHA + FFN + 3 LN | 4.199.936 |
| 6 encoder + 6 decoder | $6(3.150.336 + 4.199.936)$ | 44.101.632 |
| Shared embedding, $\lvert\mathcal{V}\rvert \approx 37.000$ | $37.000 \times 512$ | 18.944.000 |
| **Total perkiraan** | | **sekitar 63 juta** |

Paper melaporkan sekitar 65 juta parameter.[^vaswani2017] Selisih kecil dapat timbul dari ukuran vocabulary yang dibulatkan dan detail implementasi.

---

## 8. Ringkasan dan Poin Penting

1. **Embedding** mengubah token menjadi vektor; **positional encoding** menambahkan urutan.
2. **Attention** menghitung relevansi lewat Q dan K, lalu mengambil informasi dari V.
3. **Multi-head** menjalankan beberapa attention paralel.
4. **Mask** mengatur apa yang boleh dilihat.
5. **Cross-attention** menghubungkan decoder dengan encoder.
6. **FFN** mengolah tiap posisi; attention mencampur antar-posisi.
7. **Residual dan LayerNorm** memungkinkan penumpukan banyak layer.
8. **Linear dan softmax** menghasilkan probabilitas token.

```mermaid
flowchart LR
    R["Representasi: embedding dan posisi"] --> C["Komunikasi: attention"]
    C --> P["Komputasi: FFN"]
    P -->|"diulang N kali"| C
    P --> H["Prediksi: linear dan softmax"]
```

Residual dan normalization menopang setiap tahap komunikasi dan komputasi.

---

## 9. Quick Reference Card

### Persamaan

| Nama | Rumus |
|---|---|
| Input | $x = \sqrt{d_{model}}\,E[t] + PE$ |
| PE | $\sin$ dan $\cos$ dari $pos / 10000^{2i/d_{model}}$ |
| Attention | $\text{softmax}(QK^\top/\sqrt{d_k} + M)V$ |
| Multi-head | $\text{Concat}(\text{head}_1,\dots,\text{head}_h)W^O$ |
| FFN | $\max(0, xW_1+b_1)W_2+b_2$ |
| Post-LN | $\text{LN}(x+F(x))$ |
| Pre-LN | $x+F(\text{LN}(x))$ |
| Loss per token | $-\log P(y^*)$ |

### Dimensi

| Objek | Ukuran |
|---|---|
| $X$ | $n \times d_{model}$ |
| $Q$ / $K$ per head | $n \times d_k$ / $m \times d_k$ |
| Attention weight | $n \times m$ |
| Output MHA | $n \times d_{model}$ |
| Logits | $n \times \lvert\mathcal{V}\rvert$ |

### Hyperparameter (model dasar asli)

| Parameter | Nilai | Fungsi |
|---|---|---|
| $N$ | 6 | Jumlah layer encoder dan decoder |
| $d_{model}$ | 512 | Lebar representasi |
| $h$ | 8 | Jumlah head |
| $d_k = d_v$ | 64 | Dimensi per head |
| $d_{ff}$ | 2048 | Lebar FFN |
| $P_{drop}$ | 0.1 | Regularisasi |

### Algoritma satu decoder layer (Post-LN)

1. `a = LN(y + MaskedSelfAttention(y))`
2. `b = LN(a + CrossAttention(a, enc_out))`
3. `c = LN(b + FFN(b))`

### Prinsip kunci

- Attention = komunikasi; FFN = komputasi.
- Tanpa informasi posisi, urutan tidak dikenali.
- Decoder tidak boleh melihat masa depan.
- Panjang sekuens dua kali lipat membuat matriks attention penuh empat kali lebih besar.

---

## 10. Asesmen Pengetahuan

**Soal 1 (Konseptual).** Apa yang terjadi jika positional encoding dihapus dari Transformer encoder, dan mengapa?

**Soal 2 (Analitis).** Sebuah model memakai $d_k = 512$ dalam satu head, tetapi lupa membagi skor dengan $\sqrt{d_k}$. Jelaskan dampaknya pada distribusi attention dan proses training.

**Soal 3 (Numerik).** Diketahui $q=[2,0]$, $k_1=[1,0]$, $k_2=[0,1]$, $v_1=[4,0]$, $v_2=[0,4]$. Hitung attention weight dan output.

**Soal 4 (Numerik).** Hitung jumlah parameter satu FFN dengan $d_{model}=768$ dan $d_{ff}=3072$, termasuk bias. Apa yang terjadi pada jumlah parameternya jika panjang kalimat digandakan?

**Soal 5 (Analitis).** Pada model encoder-decoder, sumber berisi 7 token dan input decoder 5 token. Tentukan ukuran matriks attention weight per head untuk encoder self-attention, decoder self-attention, dan cross-attention. Mana yang memakai causal mask?

---

## 11. Jawaban dan Pembahasan

### Jawaban 1

Encoder kehilangan informasi urutan. Self-attention dan FFN per posisi bersifat permutation equivariant, sehingga mengacak input hanya mengacak output dengan pola yang sama. Representasi setiap kata tidak berubah walaupun susunan kalimatnya berbeda. Catatan: pada model ber-causal mask, urutan masih bocor sebagian melalui pola mask, sehingga kesimpulan ini khusus untuk encoder tanpa mask.

### Jawaban 2

Dengan asumsi komponen independen (mean 0, variance 1), variance skor adalah 512, sehingga standar deviasinya sekitar 22,6. Selisih antar-skor menjadi besar dan softmax cenderung mendekati one-hot. Pada daerah jenuh, gradien softmax sangat kecil, sehingga training lambat atau tidak stabil. Pembagian dengan $\sqrt{512}$ mengembalikan variance ke sekitar 1.

### Jawaban 3

1. Skor: $q\cdot k_1 = 2$, $q\cdot k_2 = 0$.
2. Scaling: $[2/\sqrt2, 0] = [1.4142, 0]$.
3. Softmax: $e^{1.4142}=4.1133$; bobot $= [4.1133/5.1133,\; 1/5.1133] = [0.8044, 0.1956]$.
4. Output: $0.8044[4,0] + 0.1956[0,4] = [3.2177, 0.7823]$.

Output condong ke $v_1$ karena query searah dengan $k_1$.

### Jawaban 4

$$
768 \times 3072 + 3072 + 3072 \times 768 + 768 = 4.722.432
$$

Jika panjang kalimat digandakan, jumlah parameter **tetap**, karena FFN yang sama dipakai di semua posisi. Yang bertambah adalah jumlah komputasi (sekitar dua kali untuk FFN) dan memori activation.

### Jawaban 5

| Attention | Ukuran | Causal mask |
|---|---|---|
| Encoder self-attention | $7 \times 7$ | Tidak |
| Decoder self-attention | $5 \times 5$ | Ya |
| Cross-attention | $5 \times 7$ | Tidak |

Baris mengikuti jumlah query dan kolom mengikuti jumlah key. Cross-attention boleh melihat seluruh sumber karena kalimat sumber memang sudah diketahui. Padding mask tetap dapat diperlukan pada ketiganya.

---

## Referensi

Buku pendukung: Jurafsky, D., & Martin, J. H., *Speech and Language Processing* (draf edisi ke-3), https://web.stanford.edu/~jurafsky/slp3/

Sumber primer tercantum pada catatan kaki berikut. Varian, detail RNN/CNN, dan penjelasan pedagogis lain merupakan sintesis pengetahuan umum bidang ini.

## Catatan Kesesuaian Format

> [!caution] Batasan OKF dan Obsidian
> - Dokumen mengacu pada SPEC.md OKF **v0.3** (repository `open-knowledge-format/open-knowledge-format`).
> - §4.2 menyatakan body memakai CommonMark, tabel GFM, dan footnote, serta producer sebaiknya tidak bergantung pada ekstensi lain. **LaTeX, Mermaid, callout, dan WikiLinks** adalah ekstensi yang diminta untuk Obsidian; consumer OKF lain mungkin menampilkannya sebagai teks biasa.
> - Menurut §6.1, `[[WikiLinks]]` **bukan** link OKF. Karena itu WikiLinks hanya dipakai untuk navigasi internal, sedangkan relasi antarfile memakai link Markdown standar.
> - Bundle lolos validator referensi OKF (`validate.py`) tanpa error, dan kelima diagram Mermaid lolos pemeriksaan sintaks (Mermaid 11). Tampilan di Obsidian belum diuji.
> - `status: draft` dan tanpa field `verified`: materi ini belum ditinjau oleh manusia.
> - Tautan referensi berasal dari pengetahuan penulis dan tidak dibuka ulang satu per satu saat penyusunan. Mohon diperiksa sebelum dikutip secara formal.

[^vaswani2017]: Vaswani, A., et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
[^bahdanau2014]: Bahdanau, D., Cho, K., & Bengio, Y. (2014). Neural Machine Translation by Jointly Learning to Align and Translate. https://arxiv.org/abs/1409.0473
[^he2015]: He, K., et al. (2015). Deep Residual Learning for Image Recognition. https://arxiv.org/abs/1512.03385
[^ba2016]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer Normalization. https://arxiv.org/abs/1607.06450
[^xiong2020]: Xiong, R., et al. (2020). On Layer Normalization in the Transformer Architecture. https://arxiv.org/abs/2002.04745
[^su2021]: Su, J., et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. https://arxiv.org/abs/2104.09864
[^devlin2018]: Devlin, J., et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. https://arxiv.org/abs/1810.04805
[^raffel2019]: Raffel, C., et al. (2019). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. https://arxiv.org/abs/1910.10683