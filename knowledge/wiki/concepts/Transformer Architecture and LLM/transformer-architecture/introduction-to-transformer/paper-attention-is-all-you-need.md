---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:paper-attention-is-all-you-need
title: "Paper Attention Is All You Need"
description: Materi mandiri tentang paper Transformer (Vaswani et al., 2017), dari konsep dasar hingga detail teknis, contoh numerik, dan asesmen.
type: Learning Material
resource: https://arxiv.org/abs/1706.03762
tags: [transformer, attention, deep-learning, nlp, introduction-to-transformer]
status: draft
generated: { by: claude/sonnet-5.6, at: "2026-12-27T00:00:00Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/html/1706.03762v7
    title: "Vaswani et al., Attention Is All You Need (NeurIPS 2017; arXiv v7)"
  - id: bahdanau2015
    resource: https://arxiv.org/abs/1409.0473
    title: "Bahdanau, Cho, Bengio, Neural Machine Translation by Jointly Learning to Align and Translate"
  - id: sutskever2014
    resource: https://arxiv.org/abs/1409.3215
    title: "Sutskever, Vinyals, Le, Sequence to Sequence Learning with Neural Networks"
  - id: he2016
    resource: https://arxiv.org/abs/1512.03385
    title: "He et al., Deep Residual Learning for Image Recognition"
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: "Ba, Kiros, Hinton, Layer Normalization"
  - id: sennrich2016
    resource: https://arxiv.org/abs/1508.07909
    title: "Sennrich, Haddow, Birch, Neural Machine Translation of Rare Words with Subword Units"
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: "Xiong et al., On Layer Normalization in the Transformer Architecture"
  - id: devlin2019
    resource: https://arxiv.org/abs/1810.04805
    title: "Devlin et al., BERT"
  - id: dosovitskiy2021
    resource: https://arxiv.org/abs/2010.11929
    title: "Dosovitskiy et al., An Image is Worth 16x16 Words"
---


# Attention Is All You Need

> [!info] Posisi dalam kurikulum
> **Bab:** Introduction to Transformer. **Topik:** paper *Attention Is All You Need*.[^vaswani2017]

> [!note] Cara membaca
> Angka dan klaim tentang Transformer asli mengacu pada paper. Bagian berlabel **Ilustrasi** memakai angka buatan untuk tujuan belajar. Bagian berlabel **Interpretasi** adalah penjelasan intuitif, bukan temuan eksperimen.

---

## 1. Pengetahuan Prasyarat dan Fundamental

### 1.1 Token, vocabulary, dan embedding

Komputer tidak memproses teks secara langsung. Teks dipecah menjadi **token** (kata atau potongan kata), lalu setiap token diberi indeks dalam sebuah **vocabulary**. Paper menggunakan teknik subword, misalnya **Byte-Pair Encoding (BPE)**, sehingga kata langka dapat disusun dari potongan yang lebih umum.[^sennrich2016]

**Embedding** memetakan indeks token menjadi vektor berdimensi $d_{\text{model}}$. Nilainya dipelajari saat training. Transformer membutuhkan ini karena semua operasinya bekerja pada vektor.

### 1.2 Aljabar linear

- **Vektor** adalah deretan bilangan. Sebuah **matrix** dapat menampung satu vektor token per baris.
- **Dot product** mengukur kesesuaian dua vektor:

$$a \cdot b = \sum_{i=1}^{d} a_i b_i$$

- **Matrix multiplication**: jika $A \in \mathbb{R}^{n \times d}$ dan $B \in \mathbb{R}^{d \times m}$, maka $AB \in \mathbb{R}^{n \times m}$. Perkalian $QK^\top$ pada attention menghitung semua dot product sekaligus.
- **Linear projection** $xW$ mengubah vektor ke ruang representasi lain. Paper memakai konvensi **row vector**, dan materi ini mengikutinya.

### 1.3 Softmax

**Softmax** mengubah skor bebas (*logits*) $z$ menjadi bobot positif yang berjumlah 1:

$$\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}$$

Dibaca: "softmax dari z ke-i sama dengan e pangkat z-i dibagi jumlah e pangkat semua z". Softmax dipakai untuk bobot attention dan probabilitas token.

### 1.4 Dasar neural network

- **ReLU**: $\mathrm{ReLU}(x) = \max(0, x)$, memberi sifat non-linear.
- **Loss function** (umumnya cross-entropy) mengukur kesalahan prediksi.
- **Backpropagation** menghitung gradient, dan **optimizer** (paper memakai Adam) memperbarui parameter.
- **Dropout** menonaktifkan sebagian nilai secara acak saat training untuk mengurangi overfitting.

### 1.5 Sequence-to-sequence, RNN, dan CNN

Tugas **sequence-to-sequence** memetakan satu urutan ke urutan lain, misalnya terjemahan. Model **encoder-decoder** membaca input dengan encoder, lalu menghasilkan output dengan decoder.[^sutskever2014]

- **RNN/LSTM/GRU** memproses token berurutan: $h_t = f(h_{t-1}, x_t)$.
- **CNN** memproses jendela lokal secara paralel dan memperluas jangkauan dengan menumpuk layer.

### 1.6 Hubungan prasyarat dengan topik

| Prasyarat | Dipakai pada |
|---|---|
| Embedding | Representasi input dan output |
| Dot product, matrix multiplication | Perhitungan attention |
| Softmax | Bobot attention dan probabilitas token |
| Linear layer, ReLU | Multi-head attention dan feed-forward network |
| Gradient | Alasan adanya faktor skala $1/\sqrt{d_k}$ |

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah

Bagaimana mengubah satu urutan menjadi urutan lain sambil menangkap ketergantungan antar-token, termasuk yang berjauhan?

> Ilustrasi: pada kalimat "**Buku** yang dibeli kakak saya di toko dekat stasiun minggu lalu ternyata **rusak**", kata *rusak* merujuk pada *buku* yang posisinya jauh.

### 2.2 Keterbatasan pendekatan sebelumnya

1. **Komputasi sekuensial.** Pada RNN, $h_t$ baru dapat dihitung setelah $h_{t-1}$. Paralelisasi di dalam satu contoh training menjadi terhambat.[^vaswani2017]
2. **Jalur informasi panjang.** Sinyal antara dua token berjauhan harus melewati banyak langkah, sehingga dependensi jauh lebih sulit dipelajari.
3. **Information bottleneck.** Encoder-decoder awal memadatkan seluruh input ke satu vektor berukuran tetap. Bahdanau et al. mengatasinya dengan attention yang melihat kembali semua state encoder, tetapi masih bersama RNN.[^bahdanau2015]
4. **CNN** lebih paralel, tetapi jumlah operasi untuk menghubungkan dua posisi tetap bertambah seiring jarak (linear pada ConvS2S, logaritmik pada ByteNet).

> [!warning] Salah kaprah
> Paper ini **bukan** penemu attention. Kontribusinya adalah arsitektur transduksi yang bertumpu pada attention **tanpa recurrence dan tanpa convolution**.

### 2.3 Solusi yang diusulkan

Setiap token dapat "melihat" semua token lain secara langsung melalui **self-attention**. Operasi ini berbentuk perkalian matrix, sehingga sesuai untuk GPU.

```mermaid
flowchart LR
    subgraph R["RNN: berurutan"]
        direction LR
        r1["x1"] --> r2["x2"] --> r3["x3"] --> r4["x4"]
    end
    subgraph T["Self-attention: terhubung langsung"]
        direction LR
        t1["x1"] <--> t4["x4"]
        t2["x2"] <--> t4
        t3["x3"] <--> t4
    end
```

Pada diagram RNN, informasi dari `x1` menuju `x4` melewati tiga langkah. Pada self-attention, hubungan itu terjadi dalam satu operasi (diagram hanya menggambar koneksi ke `x4` agar ringkas).

### 2.4 Signifikansi praktis

- Pada paper: **machine translation** (WMT 2014) dan **constituency parsing** bahasa Inggris.
- Perkembangan sesudahnya: model encoder-only seperti BERT,[^devlin2019] keluarga decoder-only untuk language modeling (misalnya GPT), dan **Vision Transformer** untuk citra.[^dosovitskiy2021]

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi

- **Transformer**: arsitektur encoder-decoder yang tersusun dari multi-head attention, position-wise feed-forward network, residual connection, layer normalization, dan positional encoding.
- **Attention function**: pemetaan sebuah **query** dan sekumpulan pasangan **key-value** menjadi output, yaitu jumlah berbobot dari value. Bobotnya berasal dari kecocokan query dengan key.
- **Self-attention**: attention yang query, key, dan value-nya berasal dari urutan yang sama.
- **Cross-attention** (*encoder-decoder attention*): query dari decoder, sedangkan key dan value dari output encoder.
- **Masked self-attention**: self-attention yang melarang sebuah posisi melihat posisi sesudahnya.
- **Multi-head attention**: beberapa attention paralel dengan proyeksi berbeda, lalu digabungkan.
- **Auto-regressive**: menghasilkan satu token pada satu waktu dengan memakai token yang sudah dihasilkan.

### 3.2 Intuisi Query, Key, Value

**Interpretasi (analogi perpustakaan):** *query* adalah pertanyaan Anda, *key* adalah label pada katalog, dan *value* adalah isi buku. Bedanya, attention tidak memilih satu buku saja. Ia mencampur isi semua buku sesuai tingkat kecocokan.

### 3.3 Konsep yang sering tertukar

| Pasangan | Perbedaan |
|---|---|
| Attention vs self-attention | Attention bisa menghubungkan dua urutan; self-attention hanya satu urutan |
| Bobot attention vs parameter $W$ | Bobot dihitung ulang untuk setiap input; $W$ dipelajari dan tetap saat inference |
| Key vs value | Key menentukan **seberapa** diperhatikan; value menentukan **apa** yang diambil |
| Padding mask vs causal mask | Padding mask menutup token pengisi; causal mask menutup masa depan |
| Positional encoding vs token embedding | Yang pertama membawa posisi; yang kedua membawa identitas token |
| Layer normalization vs batch normalization | Layer norm menormalisasi antar-fitur pada satu contoh; batch norm antar-contoh dalam batch |
| Transformer vs LLM | Transformer adalah arsitektur; LLM adalah model bahasa besar yang umumnya memakai arsitektur tersebut |

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Arsitektur keseluruhan

```mermaid
flowchart TB
    IN["Token sumber"] --> E1["Input Embedding + Positional Encoding"]
    subgraph ENC["Encoder, diulang N = 6"]
        direction TB
        A1["Multi-Head Self-Attention"] --> N1["Add and Norm"]
        N1 --> F1["Feed-Forward"] --> N2["Add and Norm"]
    end
    E1 --> A1
    OUT["Token target, digeser ke kanan"] --> E2["Output Embedding + Positional Encoding"]
    subgraph DEC["Decoder, diulang N = 6"]
        direction TB
        B1["Masked Multi-Head Self-Attention"] --> M1["Add and Norm"]
        M1 --> B2["Multi-Head Cross-Attention"] --> M2["Add and Norm"]
        M2 --> F2["Feed-Forward"] --> M3["Add and Norm"]
    end
    E2 --> B1
    N2 -- "Key dan Value" --> B2
    M3 --> L["Linear"] --> S["Softmax"] --> P["Probabilitas token berikutnya"]
```

**Cara membaca diagram.** Encoder mengubah token sumber $(x_1,\dots,x_n)$ menjadi representasi kontekstual $\mathbf{z}=(z_1,\dots,z_n)$. Decoder memakai $\mathbf{z}$ dan token target sebelumnya untuk memprediksi token berikutnya. Panah *Key dan Value* menuju **setiap** layer decoder, dan sumbernya adalah output layer encoder **terakhir**. Panah residual tidak digambar di sini (lihat 4.6).

### 4.2 Input: embedding dan positional encoding

Bobot embedding dikalikan $\sqrt{d_{\text{model}}}$, lalu dijumlahkan dengan positional encoding. Tanpa informasi posisi, self-attention tidak mengetahui urutan: jika urutan input diacak, outputnya hanya ikut teracak (*permutation equivariant*). Akibatnya "anjing menggigit orang" dan "orang menggigit anjing" sulit dibedakan.

### 4.3 Scaled Dot-Product Attention

Ada empat langkah:

1. Hitung skor $QK^\top$.
2. Bagi dengan $\sqrt{d_k}$.
3. Terapkan mask jika diperlukan, lalu softmax **per baris**.
4. Kalikan bobot dengan $V$.

```mermaid
flowchart LR
    Q["Q"] --> MM["MatMul"]
    K["K"] --> MM
    MM --> SC["Skala 1 / akar dk"] --> MK["Mask (opsional)"] --> SM["Softmax"] --> MV["MatMul"]
    V["V"] --> MV
    MV --> O["Output"]
```

Diagram menunjukkan bahwa $Q$ dan $K$ hanya menentukan bobot, sedangkan $V$ baru masuk pada langkah terakhir.

Paper membandingkannya dengan **additive attention**. Keduanya serupa secara teoretis, tetapi dot-product lebih cepat dan hemat memori dalam praktik karena memakai operasi matrix yang teroptimasi.[^vaswani2017]

### 4.4 Multi-Head Attention

Satu attention cenderung merata-ratakan berbagai jenis hubungan. Multi-head memproyeksikan $Q, K, V$ sebanyak $h$ kali, menjalankan attention secara paralel, menggabungkan hasilnya, lalu memproyeksikannya lagi.

```mermaid
flowchart TB
    X["Q, K, V berdimensi 512"] --> H1["Proyeksi + Attention, head 1 (64)"]
    X --> H2["Proyeksi + Attention, head 2 (64)"]
    X --> H8["... hingga head 8 (64)"]
    H1 --> C["Concat: 8 x 64 = 512"]
    H2 --> C
    H8 --> C
    C --> WO["Proyeksi W_O"] --> Y["Output 512"]
```

Setiap head memiliki parameter sendiri. Karena $d_k = d_{\text{model}}/h$, biaya totalnya mirip dengan single-head berdimensi penuh. Paper menunjukkan visualisasi head yang tampak menangkap struktur sintaksis atau anaphora. **Interpretasi:** pola itu tidak berarti setiap head selalu punya fungsi linguistik yang jelas.

### 4.5 Tiga penggunaan attention

| Lokasi | Sumber Q | Sumber K, V | Mask |
|---|---|---|---|
| Encoder self-attention | Layer encoder sebelumnya | Sama | Padding (praktik implementasi) |
| Decoder self-attention | Layer decoder sebelumnya | Sama | Causal (dan padding) |
| Cross-attention | Decoder | Output encoder | Padding sumber (praktik implementasi) |

### 4.6 Residual connection dan Layer Normalization

Setiap sub-layer menghasilkan:

$$\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$$

- **Residual connection** menyediakan jalur langsung bagi informasi dan gradient.[^he2016]
- **Layer normalization** menstabilkan skala aktivasi.[^ba2016]

```mermaid
flowchart LR
    X["x"] --> SL["Sublayer"] --> D["Dropout"] --> ADD["Penjumlahan"]
    X -- "residual" --> ADD
    ADD --> LN["LayerNorm"] --> Y["output"]
```

Diagram menunjukkan dua jalur: jalur transformasi (atas) dan jalur residual yang membawa $x$ apa adanya.

> [!note] Post-LN vs Pre-LN
> Paper asli memakai **Post-LN** (normalisasi setelah penjumlahan). Banyak implementasi modern memakai **Pre-LN**, $x + \mathrm{Sublayer}(\mathrm{LayerNorm}(x))$, yang umumnya lebih stabil untuk dilatih.[^xiong2020]

### 4.7 Position-wise Feed-Forward Network (FFN)

FFN terdiri dari dua linear layer dengan ReLU di antaranya, diterapkan ke setiap posisi secara terpisah dengan parameter yang sama. Parameter antar-layer berbeda. Dimensinya $512 \rightarrow 2048 \rightarrow 512$.

**Interpretasi:** attention **mencampur informasi antar-token**, sedangkan FFN **mengolah informasi di tiap token**.

### 4.8 Output layer dan weight sharing

Output decoder diubah oleh linear layer dan softmax menjadi probabilitas token. Paper **berbagi satu matrix bobot** antara kedua embedding layer dan linear layer sebelum softmax. Ini dimungkinkan karena dataset terjemahannya memakai vocabulary bersama.

### 4.9 Training dan inference

**Training** memakai *teacher forcing*: decoder menerima token target yang benar (digeser satu posisi), dan semua posisi diprediksi paralel. Causal mask mencegah kecurangan.

**Inference** tetap berurutan, token demi token:

```mermaid
sequenceDiagram
    participant U as Input
    participant E as Encoder
    participant D as Decoder
    U->>E: kalimat sumber
    E-->>D: representasi z (dihitung sekali)
    loop sampai token EOS atau batas panjang
        D->>D: masked self-attention atas token yang sudah ada
        D->>D: cross-attention ke z
        D-->>D: pilih token berikutnya
    end
    D-->>U: kalimat hasil
```

Diagram menegaskan bahwa paralelisasi Transformer terutama berlaku pada encoder dan training, bukan pada pembangkitan token. Paper memakai **beam search** (beam size 4, length penalty $\alpha = 0{,}6$) untuk terjemahan.

### 4.10 Konfigurasi training

| Aspek | Nilai pada paper |
|---|---|
| Data EN-DE | sekitar 4,5 juta pasangan kalimat; vocabulary BPE bersama sekitar 37.000 |
| Data EN-FR | 36 juta kalimat; vocabulary 32.000 |
| Batch | sekitar 25.000 token sumber dan 25.000 token target |
| Hardware | 8 GPU NVIDIA P100 |
| Base model | 100.000 step, sekitar 12 jam |
| Big model | 300.000 step, 3,5 hari |
| Optimizer | Adam, $\beta_1=0{,}9$, $\beta_2=0{,}98$, $\epsilon=10^{-9}$ |
| Regularisasi | Residual dropout $0{,}1$ (base); label smoothing $0{,}1$ |

Dropout diterapkan pada output setiap sub-layer dan pada jumlah embedding dengan positional encoding.

### 4.11 Hasil eksperimen

| Model | BLEU EN-DE | BLEU EN-FR |
|---|---|---|
| GNMT + RL Ensemble | 26,30 | 41,16 |
| ConvS2S Ensemble | 26,36 | 41,29 |
| Transformer base | 27,3 | 38,1 |
| Transformer big | 28,4 | 41,8 |

**BLEU** mengukur kemiripan hasil terjemahan dengan referensi; semakin tinggi semakin baik. Pada EN-FR, base model **tidak** melampaui ensemble terdahulu.

> [!warning] Inkonsistensi dalam sumber
> Abstract dan Table 2 arXiv v7 menyebut BLEU EN-FR **41,8**, tetapi teks Section 6.1 menulis 41,0. Materi ini mengikuti Abstract dan Table 2.

**Ablation** pada development set EN-DE (base: 25,8 BLEU, 65 juta parameter):

| Variasi | BLEU dev | Pelajaran |
|---|---|---|
| 1 head | 24,9 | Satu head kurang ekspresif |
| 16 head | 25,8 | Setara base |
| 32 head | 25,4 | Head terlalu banyak tidak selalu membantu |
| Tanpa dropout | 24,6 | Regularisasi penting |
| Learned positional embedding | 25,7 | Hampir setara sinusoidal |
| Big model (213 juta parameter) | 26,4 | Kapasitas lebih besar membantu |

Untuk constituency parsing, Transformer 4 layer mencapai F1 91,3 (hanya data WSJ) dan 92,7 (semi-supervised).

### 4.12 Asumsi, kelebihan, dan keterbatasan

**Asumsi desain:** hubungan antar-token dapat ditangkap lewat kecocokan vektor yang dipelajari, urutan dapat disuntikkan lewat positional encoding, dan memori cukup untuk matrix attention.

| Kelebihan | Keterbatasan |
|---|---|
| Paralel saat training | Biaya dan memori attention tumbuh kuadratik terhadap panjang urutan |
| Jalur dependensi pendek | Urutan harus diberikan secara eksplisit |
| Fleksibel untuk berbagai tugas | Inference decoder tetap berurutan |
| Bobot attention dapat divisualisasikan | Bobot attention bukan penjelasan kausal yang pasti |
| Kualitas tinggi pada eksperimen paper | Inductive bias lokal yang lemah, umumnya membutuhkan banyak data |

| Layer | Kompleksitas per layer | Operasi sekuensial | Panjang jalur maksimum |
|---|---|---|---|
| Self-attention | $O(n^2 d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k n d^2)$ | $O(1)$ | $O(\log_k n)$ |
| Restricted self-attention | $O(r n d)$ | $O(1)$ | $O(n/r)$ |

Di sini $n$ adalah panjang urutan, $d$ dimensi representasi, $k$ ukuran kernel, dan $r$ ukuran lingkungan.

### 4.13 Use case

Terjemahan, peringkasan teks, question answering, pembuatan kode, pengenalan suara, dan klasifikasi citra. Selain terjemahan dan parsing, contoh tersebut adalah penerapan keluarga Transformer setelah paper, bukan hasil eksperimen paper.

---

## 5. Formulasi Matematis

### 5.1 Tabel simbol

| Simbol | Arti | Nilai base |
|---|---|---|
| $n, m$ | Panjang urutan sumber, target | bervariasi |
| $N$ | Jumlah layer encoder dan decoder | 6 |
| $d_{\text{model}}$ | Dimensi representasi | 512 |
| $h$ | Jumlah head | 8 |
| $d_k, d_v$ | Dimensi key/query, value | 64 |
| $d_{ff}$ | Dimensi dalam FFN | 2048 |
| $Q, K, V$ | Matrix query, key, value | |
| $W^Q_i, W^K_i, W^V_i, W^O$ | Matrix proyeksi | dipelajari |
| $pos, i$ | Posisi token, indeks pasangan dimensi | |
| $P_{drop}$ | Probabilitas dropout | 0,1 |
| $\epsilon_{ls}$ | Koefisien label smoothing | 0,1 |

### 5.2 Scaled Dot-Product Attention

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- **Simbol:** $Q \in \mathbb{R}^{n_q \times d_k}$, $K \in \mathbb{R}^{n_k \times d_k}$, $V \in \mathbb{R}^{n_k \times d_v}$; $\top$ berarti transpose.
- **Dibaca:** "Attention dari Q, K, V sama dengan softmax dari Q kali K transpose dibagi akar d-k, lalu dikalikan V."
- **Hubungan variabel:** skor $s_{ij} = q_i \cdot k_j / \sqrt{d_k}$; bobot $\alpha_{ij}$ adalah softmax atas $j$; output $o_i = \sum_j \alpha_{ij} v_j$.
- **Intuisi:** setiap output adalah rata-rata berbobot dari value.
- **Syarat:** dimensi query dan key sama; jumlah key dan value sama.
- **Peran:** operasi inti seluruh attention dalam Transformer.

### 5.3 Mengapa dibagi akar d-k

**Asumsi:** komponen $q_i$ dan $k_i$ saling independen dengan mean 0 dan variance 1.

$$\mathbb{E}[q\cdot k]=0,\qquad \mathrm{Var}(q\cdot k)=\sum_{i=1}^{d_k}\mathrm{Var}(q_i k_i)=d_k,\qquad \mathrm{Var}\!\left(\frac{q\cdot k}{\sqrt{d_k}}\right)=1$$

- **Simbol:** $\mathbb{E}$ adalah nilai harapan, $\mathrm{Var}$ adalah variance.
- **Dibaca:** "variance dot product sama dengan d-k; setelah dibagi akar d-k menjadi satu."
- **Intuisi:** untuk $d_k = 64$, simpangan baku skor mentah adalah 8. Skor besar membuat softmax hampir one-hot.
- **Mengapa bermasalah:** turunan softmax adalah $\dfrac{\partial s_i}{\partial z_j} = s_i(\delta_{ij} - s_j)$, dengan $\delta_{ij}=1$ jika $i=j$ dan 0 jika tidak. Saat $s$ mendekati one-hot, turunannya mendekati nol.
- **Catatan akademik:** paper menyatakan penjelasan ini sebagai dugaan (*we suspect*). Asumsi independensi tidak harus persis berlaku setelah training.

### 5.4 Multi-Head Attention

$$\mathrm{head}_i = \mathrm{Attention}(QW^Q_i,\; KW^K_i,\; VW^V_i)$$

$$\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O$$

- **Simbol:** $W^Q_i, W^K_i \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W^V_i \in \mathbb{R}^{d_{\text{model}}\times d_v}$, $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$.
- **Dibaca:** "head ke-i adalah attention atas Q, K, V yang sudah diproyeksikan; semua head disambung lalu dikalikan W-O."
- **Intuisi:** beberapa "sudut pandang" hubungan antar-token.
- **Syarat:** paper memilih $d_k=d_v=d_{\text{model}}/h$. Ini pilihan desain, bukan keharusan matematis.
- **Peran:** memungkinkan model memperhatikan subruang representasi yang berbeda sekaligus.

### 5.5 Position-wise FFN

$$\mathrm{FFN}(x)=\max(0,\,xW_1+b_1)\,W_2+b_2$$

- **Simbol:** $W_1\in\mathbb{R}^{512\times2048}$, $W_2\in\mathbb{R}^{2048\times512}$, $b_1, b_2$ adalah bias.
- **Dibaca:** "x dikali W-satu tambah b-satu, diambil maksimum dengan nol, dikali W-dua, tambah b-dua."
- **Intuisi:** ekspansi ke ruang lebih lebar, penyaringan non-linear, lalu kompresi.
- **Syarat:** input dan output berdimensi $d_{\text{model}}$ agar residual dapat dijumlahkan.
- **Peran:** menambah kapasitas pemrosesan per posisi.

### 5.6 Residual + Layer Normalization

$$y=\mathrm{LayerNorm}(x+F(x)),\qquad \mathrm{LayerNorm}(a)_j=\gamma_j\,\frac{a_j-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta_j$$

$$\mu=\frac{1}{d}\sum_{j=1}^{d}a_j,\qquad \sigma^2=\frac{1}{d}\sum_{j=1}^{d}(a_j-\mu)^2$$

- **Simbol:** $F$ adalah sub-layer; $\mu, \sigma^2$ adalah mean dan variance antar-fitur; $\gamma_j, \beta_j$ parameter skala dan geser; $\varepsilon$ konstanta stabilitas; $d$ jumlah fitur.
- **Dibaca:** "kurangi mean, bagi simpangan baku, lalu skalakan dan geser."
- **Syarat:** $x$ dan $F(x)$ berdimensi sama.
- **Peran:** menstabilkan training tumpukan layer yang dalam.

### 5.7 Positional Encoding

$$PE_{(pos,2i)}=\sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),\qquad PE_{(pos,2i+1)}=\cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

- **Simbol:** $pos$ posisi mulai dari 0 (konvensi umum implementasi); $i \in \{0,\dots,d_{\text{model}}/2-1\}$.
- **Dibaca:** "dimensi genap memakai sinus, dimensi ganjil memakai cosinus, dengan frekuensi yang makin rendah."
- **Intuisi:** seperti jarum jam dengan kecepatan berbeda. Panjang gelombang membentuk deret geometri dari $2\pi$ hingga $10000\cdot2\pi$.
- **Sifat penting:** dengan $\omega_i = 10000^{-2i/d_{\text{model}}}$, posisi $pos+k$ adalah fungsi linear (rotasi) dari posisi $pos$:

$$\begin{bmatrix}\sin\omega_i(pos+k)\\ \cos\omega_i(pos+k)\end{bmatrix}=\begin{bmatrix}\cos\omega_i k&\sin\omega_i k\\ -\sin\omega_i k&\cos\omega_i k\end{bmatrix}\begin{bmatrix}\sin\omega_i pos\\ \cos\omega_i pos\end{bmatrix}$$

- **Syarat:** $d_{\text{model}}$ genap; dimensi sama dengan embedding agar bisa dijumlahkan.
- **Peran:** memberi informasi urutan tanpa parameter tambahan. Kemampuan ekstrapolasi ke urutan lebih panjang merupakan **hipotesis** penulis, bukan jaminan.

### 5.8 Probabilitas output

$$P(y_t\mid y_{<t},x)=\mathrm{softmax}(o_t E^\top)$$

- **Simbol:** $o_t$ output decoder pada posisi $t$; $E\in\mathbb{R}^{\lvert\mathcal{V}\rvert\times d_{\text{model}}}$ matrix embedding bersama; $\lvert\mathcal{V}\rvert$ ukuran vocabulary; $y_{<t}$ token sebelum $t$.
- **Dibaca:** "probabilitas token ke-t, jika diketahui token sebelumnya dan input x."
- **Syarat:** berlaku dengan weight sharing seperti pada paper. Bias, jika dipakai, bergantung pada implementasi.

### 5.9 Learning rate schedule

$$lrate=d_{\text{model}}^{-0.5}\cdot\min\!\left(step^{-0.5},\; step\cdot warmup^{-1.5}\right)$$

- **Simbol:** $step$ nomor langkah training (mulai 1); $warmup$ = 4000.
- **Dibaca:** "d-model pangkat minus setengah, dikali nilai terkecil dari dua suku."
- **Intuisi:** naik linear selama warmup, lalu turun sebanding $1/\sqrt{step}$. Kedua suku bertemu pada $step=warmup$.
- **Peran:** menghindari update terlalu agresif di awal. Konstanta ini spesifik untuk setup paper.

### 5.10 Label smoothing

$$q'_c=(1-\epsilon_{ls})\,\delta_{c,y}+\frac{\epsilon_{ls}}{\lvert\mathcal{V}\rvert},\qquad L=-\sum_{c=1}^{\lvert\mathcal{V}\rvert}q'_c\log p_c$$

- **Simbol:** $c$ indeks kelas; $y$ kelas benar; $\delta_{c,y}$ bernilai 1 jika $c=y$; $p_c$ probabilitas prediksi; $L$ loss.
- **Dibaca:** "target benar diberi bobot sedikit di bawah satu, sisanya disebar merata."
- **Catatan:** ini formulasi standar dengan distribusi uniform (Szegedy et al.) yang dirujuk paper; detail implementasi dapat berbeda. Paper melaporkan perplexity memburuk, tetapi accuracy dan BLEU membaik.

---

## 6. Diagram dan Penjelasan Visual Tambahan

### 6.1 Causal mask

Matrix berikut menunjukkan posisi yang boleh dilihat (1) pada decoder. Baris adalah query, kolom adalah key.

| Query \ Key | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 1 | 1 | 0 | 0 | 0 |
| 2 | 1 | 1 | 0 | 0 |
| 3 | 1 | 1 | 1 | 0 |
| 4 | 1 | 1 | 1 | 1 |

Posisi bernilai 0 diberi skor $-\infty$ **sebelum** softmax, sehingga bobotnya menjadi 0.

### 6.2 Right shift

```mermaid
flowchart LR
    subgraph I["Input decoder"]
        direction LR
        a["BOS"] --- b["I"] --- c["eat"] --- d["rice"]
    end
    subgraph T["Target prediksi"]
        direction LR
        e["I"] --- f["eat"] --- g["rice"] --- h["EOS"]
    end
    a -.-> e
    b -.-> f
    c -.-> g
    d -.-> h
```

Setiap panah putus-putus berarti: "dengan token sampai posisi ini, prediksi token berikutnya".

---

## 7. Contoh Numerik dan Ilustrasi

> [!note] Semua angka masukan pada bagian 7.1 sampai 7.4 adalah **ilustrasi** berdimensi kecil. Pembulatan 4 desimal.

### 7.1 Self-attention untuk "saya makan nasi"

Anggap proyeksi sudah dilakukan, $d_k=4$, $d_v=2$:

$$Q=\begin{bmatrix}1&0&1&0\\0&2&0&2\\1&1&1&1\end{bmatrix},\quad K=\begin{bmatrix}1&0&1&0\\0&1&0&1\\1&1&1&1\end{bmatrix},\quad V=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}$$

**Langkah 1: skor mentah.** Contoh baris 1: $q_1\cdot k_1=2$, $q_1\cdot k_2=0$, $q_1\cdot k_3=2$.

$$QK^\top=\begin{bmatrix}2&0&2\\0&4&4\\2&2&4\end{bmatrix}$$

**Langkah 2: bagi dengan $\sqrt{4}=2$.**

$$S=\begin{bmatrix}1&0&1\\0&2&2\\1&1&2\end{bmatrix}$$

**Langkah 3: softmax per baris.** Dengan $e^0=1$, $e^1=2{,}7183$, $e^2=7{,}3891$:

| Baris | Penyebut | Bobot (saya, makan, nasi) |
|---|---|---|
| saya | 6,4366 | 0,4223; 0,1554; 0,4223 |
| makan | 15,7781 | 0,0634; 0,4683; 0,4683 |
| nasi | 12,8256 | 0,2119; 0,2119; 0,5761 |

**Langkah 4: kalikan dengan $V$.** Untuk "saya": $0{,}4223[1,0]+0{,}1554[0,1]+0{,}4223[1,1]=[0{,}8446;\ 0{,}5777]$.

$$\text{Output}\approx\begin{bmatrix}0{,}8446&0{,}5777\\0{,}5317&0{,}9366\\0{,}7881&0{,}7881\end{bmatrix}$$

**Interpretasi:** representasi baru "makan" menggabungkan terutama informasi "makan" dan "nasi". Karena angkanya buatan, ini tidak membuktikan hubungan linguistik.

**Perbandingan tanpa scaling:** baris "makan" menjadi $\mathrm{softmax}(0,4,4)\approx[0{,}0091;\ 0{,}4955;\ 0{,}4955]$, lebih tajam.

### 7.2 Dengan causal mask

$$S_{\text{mask}}=\begin{bmatrix}1&-\infty&-\infty\\0&2&-\infty\\1&1&2\end{bmatrix}\ \Rightarrow\ A=\begin{bmatrix}1&0&0\\0{,}1192&0{,}8808&0\\0{,}2119&0{,}2119&0{,}5761\end{bmatrix}$$

$$AV\approx\begin{bmatrix}1&0\\0{,}1192&0{,}8808\\0{,}7881&0{,}7881\end{bmatrix}$$

Token pertama kini hanya melihat dirinya. Baris ketiga tidak berubah karena ia boleh melihat semua posisi.

### 7.3 Positional encoding, d-model = 4

Frekuensinya: $\omega_0=1$ dan $\omega_1=10000^{-2/4}=0{,}01$.

| pos | dim 0: sin(pos) | dim 1: cos(pos) | dim 2: sin(0,01 pos) | dim 3: cos(0,01 pos) |
|---|---|---|---|---|
| 0 | 0,0000 | 1,0000 | 0,0000 | 1,0000 |
| 1 | 0,8415 | 0,5403 | 0,0100 | 1,0000 |
| 2 | 0,9093 | -0,4161 | 0,0200 | 0,9998 |

Dimensi 0 dan 1 berubah cepat (membedakan posisi berdekatan), sedangkan dimensi 2 dan 3 berubah lambat (menandai skala jarak besar).

### 7.4 Residual dan LayerNorm

Misalkan $x=[0{,}5;\ 1;\ -0{,}5;\ 2]$ dan $F(x)=[0{,}5;\ -1;\ 0{,}5;\ 1]$, dengan $\gamma=1$, $\beta=0$, $\varepsilon\approx0$.

1. $a=x+F(x)=[1,0,0,3]$
2. $\mu=4/4=1$
3. $\sigma^2=(0+1+1+4)/4=1{,}5$, sehingga $\sigma=1{,}2247$
4. $y=[0;\ -0{,}8165;\ -0{,}8165;\ 1{,}6330]$

Hasilnya bermean 0 dan bervariance 1.

### 7.5 Learning rate (konfigurasi paper)

$512^{-0.5}=0{,}044194$.

| step | Suku yang aktif | lrate |
|---|---|---|
| 1.000 | $1000\times4000^{-1.5}=0{,}003953$ | $1{,}75\times10^{-4}$ |
| 4.000 | $4000^{-0.5}=0{,}015811$ | $6{,}99\times10^{-4}$ (puncak) |
| 16.000 | $16000^{-0.5}=0{,}007906$ | $3{,}49\times10^{-4}$ |

Langkah empat kali lipat setelah puncak membuat learning rate menjadi setengahnya.

### 7.6 Label smoothing

$\lvert\mathcal{V}\rvert=5$, $\epsilon_{ls}=0{,}1$, kelas benar pertama, $p=[0{,}7;\ 0{,}1;\ 0{,}1;\ 0{,}05;\ 0{,}05]$.

1. $q'=[0{,}92;\ 0{,}02;\ 0{,}02;\ 0{,}02;\ 0{,}02]$
2. Suku benar: $-0{,}92\ln0{,}7=0{,}3281$
3. Suku lain: $-0{,}02(2\ln0{,}1+2\ln0{,}05)=0{,}2119$
4. $L=0{,}5401$, dibanding $-\ln 0{,}7=0{,}3567$ tanpa smoothing

Nilai loss keduanya memakai target berbeda, jadi tidak untuk dibandingkan sebagai "lebih buruk". Smoothing menghukum keyakinan berlebihan.

### 7.7 Estimasi jumlah parameter base model

Asumsi: attention tanpa bias, vocabulary 37.000, bobot embedding dibagi bersama.

| Komponen | Perhitungan | Parameter |
|---|---|---|
| Satu multi-head attention | $4\times512^2$ | 1.048.576 |
| Satu FFN | $2\times512\times2048+2048+512$ | 2.099.712 |
| Satu LayerNorm | $2\times512$ | 1.024 |
| Satu encoder layer | MHA + FFN + 2 LN | 3.150.336 |
| Satu decoder layer | 2 MHA + FFN + 3 LN | 4.199.936 |
| 6 encoder + 6 decoder | | 44.101.632 |
| Embedding bersama | $37000\times512$ | 18.944.000 |
| **Total** | | **63.045.632** |

Paper melaporkan 65 juta. Selisihnya wajar karena vocabulary hanya "sekitar 37.000" dan detail implementasi (misalnya bias) tidak dirinci penuh.

### 7.8 Verifikasi estimasi FLOPs big model

Paper mengalikan waktu, jumlah GPU, dan kapasitas per GPU (9,5 TFLOPS untuk P100):

$$3{,}5\times86400\times8\times9{,}5\times10^{12}\approx2{,}3\times10^{19}$$

### 7.9 Kode referensi (NumPy)

```python
import numpy as np

def attention(Q, K, V, causal=False):
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    if causal:
        future = np.triu(np.ones(scores.shape, dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)  # stabil numerik
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ V, weights

Q = np.array([[1,0,1,0],[0,2,0,2],[1,1,1,1]], float)
K = np.array([[1,0,1,0],[0,1,0,1],[1,1,1,1]], float)
V = np.array([[1,0],[0,1],[1,1]], float)
print(attention(Q, K, V)[0].round(4))
print(attention(Q, K, V, causal=True)[0].round(4))
```

---

## 8. Ringkasan dan Poin Kunci

1. Transformer menggantikan recurrence dan convolution dengan attention dalam kerangka encoder-decoder.
2. Attention adalah jumlah berbobot value; bobotnya berasal dari kecocokan query-key.
3. Faktor $1/\sqrt{d_k}$ menjaga skala skor agar softmax tidak jenuh.
4. Multi-head memberi beberapa subruang representasi dengan biaya yang sebanding.
5. Positional encoding menyuntikkan urutan.
6. Causal mask dan right shift menjaga sifat auto-regressive.
7. Residual, LayerNorm, FFN, dan regularisasi membuat tumpukan layer dapat dilatih dengan baik.
8. Paralel saat training, tetapi pembangkitan token tetap berurutan dan attention berbiaya kuadratik.

```mermaid
flowchart LR
    EM["Embedding + Posisi"] --> AT["Attention: campur antar-token"]
    AT --> FF["FFN: olah tiap token"]
    FF --> ST["Ulangi N layer dengan residual dan norm"]
    ST --> PR["Linear + Softmax: prediksi"]
```

Diagram ini merangkum alur konsep: representasi, pertukaran konteks, pemrosesan, pendalaman, lalu prediksi.

---

## 9. Quick Reference Card

> [!abstract] Rumus utama
> **Attention:** $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$
>
> **Multi-head:** $\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O$
>
> **FFN:** $\max(0,xW_1+b_1)W_2+b_2$
>
> **Sub-layer:** $\mathrm{LayerNorm}(x+\mathrm{Dropout}(\mathrm{Sublayer}(x)))$
>
> **PE:** $\sin(pos\,\omega_i)$ untuk dimensi $2i$, $\cos(pos\,\omega_i)$ untuk $2i+1$, $\omega_i=10000^{-2i/d_{\text{model}}}$
>
> **LR:** $d_{\text{model}}^{-0.5}\min(step^{-0.5},\,step\cdot warmup^{-1.5})$

| Istilah | Inti |
|---|---|
| Query / Key / Value | Yang mencari / label pencocokan / isi yang diambil |
| Self-attention | Q, K, V dari urutan yang sama |
| Cross-attention | Q dari decoder; K, V dari encoder |
| Causal mask | Menutup posisi masa depan |
| Teacher forcing | Decoder dilatih dengan token target benar |
| Weight tying | Embedding dan pre-softmax berbagi bobot |

| Parameter (base / big) | Nilai | Fungsi |
|---|---|---|
| $N$ | 6 / 6 | Kedalaman |
| $d_{\text{model}}$ | 512 / 1024 | Lebar representasi |
| $d_{ff}$ | 2048 / 4096 | Lebar FFN |
| $h$ | 8 / 16 | Jumlah head |
| $d_k=d_v$ | 64 / 64 | Dimensi per head |
| $P_{drop}$ (EN-DE) | 0,1 / 0,3 | Regularisasi |
| $\epsilon_{ls}$ | 0,1 / 0,1 | Melunakkan target |
| $warmup$ | 4000 | Lama kenaikan learning rate |

**Algoritma attention:** skor, skala, mask, softmax, jumlah berbobot.

**Simbol:** $n$ panjang urutan; $\alpha_{ij}$ bobot dari posisi $i$ ke $j$; $\mathcal{V}$ vocabulary.

**Prinsip:** attention mencampur antar-posisi, FFN mengolah per posisi, posisi harus disuntikkan, decoder tidak boleh melihat masa depan.

---

## 10. Asesmen Pengetahuan

**Soal 1 (konseptual).** Mengapa skor dibagi $\sqrt{d_k}$, dan mengapa bukan sekadar memakai satu head berdimensi 512 sebagai pengganti 8 head berdimensi 64?

**Soal 2 (analitis).** Saat training, decoder memproses semua posisi target secara paralel. Mengapa ini tidak membocorkan jawaban? Apa yang terjadi jika causal mask dihapus, dan mengapa saat inference tetap berurutan?

**Soal 3 (numerik).** Diketahui $d_k=4$, $q=[1,1,1,1]$, $k_1=[1,1,0,0]$, $k_2=[1,1,1,1]$, $k_3=[0,0,0,0]$, $v_1=[2,0]$, $v_2=[0,4]$, $v_3=[4,4]$. Hitung bobot dan output attention.

**Soal 4 (numerik).** Untuk $d_{\text{model}}=256$, $h=8$, $d_{ff}=1024$: berapa $d_k$, jumlah parameter satu multi-head attention (tanpa bias), dan satu FFN (dengan bias)?

**Soal 5 (analitis).** Untuk $n=10.000$ dan $d=512$, bandingkan suku dominan kompleksitas self-attention dan recurrent layer. Apakah self-attention selalu lebih murah? Apa kelebihannya yang tetap berlaku?

---

## 11. Jawaban dan Pembahasan

### Jawaban 1
Jika komponen query dan key independen, bermean 0 dan bervariance 1, variance dot product adalah $d_k$. Skor besar membuat softmax jenuh dan gradient mengecil; pembagian $\sqrt{d_k}$ mengembalikan variance menjadi 1. Delapan head memiliki proyeksi berbeda sehingga dapat memperhatikan hubungan yang berbeda, dengan biaya total yang mirip. Pada ablation, 1 head (dimensi 512) menghasilkan 24,9 BLEU, sedangkan base 8 head 25,8.

### Jawaban 2
Input decoder digeser ke kanan, dan causal mask membuat posisi $i$ hanya melihat input sampai posisi $i$. Input pada posisi itu adalah token target sebelum token yang diprediksi. Tanpa mask, posisi $i$ dapat melihat input posisi $i+1$, yang tepat berisi jawabannya. Loss training akan tampak sangat baik, tetapi model gagal saat inference karena token masa depan belum ada. Inference berurutan karena setiap token baru bergantung pada token yang dibangkitkan sebelumnya.

### Jawaban 3
1. Dot product: $q\cdot k = [2, 4, 0]$
2. Dibagi 2: $[1, 2, 0]$
3. Penyebut: $2{,}7183+7{,}3891+1=11{,}1073$
4. Bobot: $[0{,}2447;\ 0{,}6652;\ 0{,}0900]$
5. Output: $0{,}2447[2,0]+0{,}6652[0,4]+0{,}0900[4,4]\approx[0{,}850;\ 3{,}021]$

Value kedua dominan karena key-nya paling cocok. Key nol tetap mendapat bobot positif karena softmax tidak menghasilkan nol untuk skor berhingga.

### Jawaban 4
- $d_k=256/8=32$
- MHA: $3\times8\times(256\times32)+256\times256=4\times256^2=262.144$
- FFN: $2\times256\times1024+1024+256=525.568$

FFN memiliki sekitar dua kali parameter MHA.

### Jawaban 5
- Self-attention: $n^2d=10^8\times512=5{,}12\times10^{10}$
- Recurrent: $nd^2=10^4\times262.144\approx2{,}62\times10^9$

Self-attention sekitar 19,5 kali lebih besar pada suku dominan, jadi **tidak selalu** lebih murah; ia lebih murah secara asimtotik kasar ketika $n<d$. Kelebihan yang tetap: operasi sekuensial $O(1)$ (bukan $O(n)$) dan jalur dependensi $O(1)$. Notasi Big-O mengabaikan konstanta, sehingga ini bukan perbandingan waktu nyata.

---

## Referensi

Paper utama (arXiv v7) dan spesifikasi OKF diperiksa saat penyusunan. Referensi pendukung lain dicantumkan sebagai bacaan lanjutan dari pengetahuan penyusun dan belum dibuka ulang; periksa tautannya sebelum dikutip secara formal. Materi ini berstatus `draft` dan belum ditinjau manusia.

[^vaswani2017]: Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
[^bahdanau2015]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473). ICLR.
[^sutskever2014]: Sutskever, I., Vinyals, O., & Le, Q. V. (2014). [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215). NeurIPS.
[^he2016]: He, K., et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR.
[^ba2016]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450).
[^sennrich2016]: Sennrich, R., Haddow, B., & Birch, A. (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). ACL.
[^xiong2020]: Xiong, R., et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). ICML.
[^devlin2019]: Devlin, J., et al. (2019). [BERT](https://arxiv.org/abs/1810.04805). NAACL.
[^dosovitskiy2021]: Dosovitskiy, A., et al. (2021). [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929). ICLR.

Spesifikasi format: [Open Knowledge Format v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md).