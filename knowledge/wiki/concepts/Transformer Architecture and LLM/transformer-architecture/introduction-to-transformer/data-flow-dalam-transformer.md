---
id: okf:concept:transformer-llm:transformer-architecture:introduction-to-transformer:data-flow-dalam-transformer
type: Learning Material
title: Data Flow dalam Transformer
description: Alur data dari teks masukan sampai token keluaran pada arsitektur Transformer, saat training dan inference.
tags: [transformer, deep-learning, attention, nlp]
status: draft
generated: { by: "claude/sonnet-5.6", at: "2026-12-30" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: Attention Is All You Need
  - id: bahdanau2014
    resource: https://arxiv.org/abs/1409.0473
    title: Neural Machine Translation by Jointly Learning to Align and Translate
  - id: sennrich2015
    resource: https://arxiv.org/abs/1508.07909
    title: Neural Machine Translation of Rare Words with Subword Units
  - id: he2015
    resource: https://arxiv.org/abs/1512.03385
    title: Deep Residual Learning for Image Recognition
  - id: ba2016
    resource: https://arxiv.org/abs/1607.06450
    title: Layer Normalization
  - id: xiong2020
    resource: https://arxiv.org/abs/2002.04745
    title: On Layer Normalization in the Transformer Architecture
  - id: press2016
    resource: https://arxiv.org/abs/1608.05859
    title: Using the Output Embedding to Improve Language Models
  - id: su2021
    resource: https://arxiv.org/abs/2104.09864
    title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
---

# Data Flow dalam Transformer

> [!info] Posisi materi
> Bab: **Introduction to Transformer**. Arsitektur acuan adalah encoder–decoder asli.[^vaswani2017] Contoh tugasnya *machine translation*.

> [!note] Catatan kepatuhan format
> Dokumen ini disusun mengikuti OKF v0.3 (frontmatter dengan `type`, `sources`, `generated`, `status`, serta sitasi footnote). Body OKF didefinisikan sebagai CommonMark ditambah tabel GFM dan footnote. **LaTeX, Mermaid, callout, dan WikiLinks adalah ekstensi di luar dialek tersebut.** Semuanya dipakai demi kompatibilitas Obsidian, sehingga konsumen OKF lain mungkin menampilkannya sebagai teks biasa. WikiLinks di sini hanya untuk navigasi internal karena OKF tidak menganggapnya sebagai link.
>
> Status `draft` berarti isi belum ditinjau manusia. Data bibliografi ditulis dari pengetahuan penulis dan belum dicocokkan ulang dengan halaman sumbernya.

**Navigasi:** [[#1. Prasyarat dan Fundamental]] · [[#4. Penjelasan Teknis]] · [[#7. Contoh Numerik]] · [[#9. Cheatsheet]] · [[#10. Asesmen]]

**Tujuan belajar.** Setelah mempelajari materi ini, pembaca mampu menelusuri setiap transformasi data dari teks sampai token keluaran, menyebutkan bentuk (*shape*) tensor di tiap tahap, serta membedakan alur *training* dan *inference*.

---

## 1. Prasyarat dan Fundamental

### 1.1 Vektor, matriks, dan tensor

- **Vektor** $x \in \mathbb{R}^{d}$ adalah deretan $d$ bilangan. Dalam Transformer, satu token diwakili satu vektor.
- **Matriks** $X \in \mathbb{R}^{n \times d}$ menampung $n$ token, satu token per baris.
- **Tensor** adalah array berdimensi banyak. Data dalam satu *batch* lazimnya berbentuk $(B, n, d_{\text{model}})$.

### 1.2 Perkalian matriks dan dot product

Jika $A \in \mathbb{R}^{m \times k}$ dan $B \in \mathbb{R}^{k \times p}$, maka $AB \in \mathbb{R}^{m \times p}$. *Dot product* $a \cdot b = \sum_i a_i b_i$ makin besar bila dua vektor makin searah **dan** makin panjang. Attention memakainya sebagai skor kecocokan.

### 1.3 Softmax

$$\operatorname{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Dibaca: "softmax elemen ke-$i$ sama dengan eksponensial $z_i$ dibagi jumlah eksponensial semua elemen". $z$ adalah vektor skor, $K$ panjangnya, $i,j$ indeks. Hasilnya positif dan berjumlah 1, sehingga dapat dipakai sebagai bobot.

### 1.4 Konsep neural network

| Konsep | Penjelasan singkat | Kaitan dengan data flow |
|---|---|---|
| *Linear layer* | $y = xW + b$ | Membentuk Q, K, V, FFN, dan logits |
| *Activation* (ReLU) | $\max(0, x)$ | Nonlinearitas di FFN |
| *Forward pass* | Data mengalir dari input ke output | Pokok bahasan materi ini |
| *Backpropagation* | Gradien mengalir balik | Memperbarui bobot saat training |
| *Loss* (cross-entropy) | Ukuran salahnya prediksi | Ujung alur training |

> [!tip] Konvensi notasi
> Materi ini memakai konvensi **vektor baris**: satu baris matriks adalah satu token.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah

Model *sequence-to-sequence* harus mengubah satu urutan menjadi urutan lain yang panjangnya bisa berbeda. Makna tiap token bergantung pada konteks, dan ketergantungan itu bisa berjarak jauh.

### 2.2 Keterbatasan pendekatan sebelumnya

| Pendekatan | Cara kerja | Keterbatasan |
|---|---|---|
| RNN / LSTM | Memproses token satu per satu | Sulit diparalelkan antarposisi; dependensi jauh harus melewati banyak langkah |
| Encoder–decoder dengan satu *context vector* | Seluruh kalimat diringkas jadi satu vektor | *Information bottleneck* pada kalimat panjang |
| RNN + attention[^bahdanau2014] | Decoder melihat semua state encoder | Bottleneck berkurang, tetapi komputasi tetap sekuensial |
| CNN untuk sequence | Konvolusi lokal bertumpuk | Jangkauan konteks tumbuh seiring kedalaman |

### 2.3 Gagasan Transformer

Transformer membuang rekurensi dan konvolusi, lalu mengandalkan attention.[^vaswani2017] Setiap posisi dapat mengakses posisi lain dalam satu layer, dan seluruh posisi dihitung paralel saat training. Harganya: biaya attention tumbuh kuadratik terhadap panjang sequence, dan informasi urutan harus disuntikkan secara eksplisit.

**Aplikasi:** penerjemahan, peringkasan, tanya-jawab, model bahasa, pembuatan kode, *speech recognition*, dan *computer vision*.

---

## 3. Definisi dan Konsep Inti

> [!abstract] Definisi
> **Data flow dalam Transformer** adalah urutan transformasi representasi data, dari token diskret menjadi vektor kontinu, lalu diperkaya konteksnya lapis demi lapis, sampai menjadi distribusi probabilitas atas *vocabulary*.

| Istilah | Definisi |
|---|---|
| *Token* | Unit teks yang diproses model (kata, *subword*, atau karakter) |
| *Vocabulary* ($V$) | Himpunan seluruh token yang dikenal model |
| *Embedding* | Vektor yang dipelajari untuk mewakili token |
| *Positional encoding* (PE) | Informasi posisi yang digabungkan ke embedding |
| *Hidden state* | Representasi token di dalam model |
| *Self-attention* | Q, K, V berasal dari sequence yang sama |
| *Cross-attention* | Q dari decoder; K dan V dari keluaran encoder |
| *Causal mask* | Melarang posisi melihat posisi sesudahnya |
| FFN | Dua linear layer yang diterapkan per posisi |
| *Logits* | Skor mentah sebelum softmax |

### Konsep yang sering tertukar

- **Token vs kata.** Satu kata bisa terpecah menjadi beberapa token, misalnya dengan BPE.[^sennrich2015]
- **Token ID vs embedding.** ID hanya indeks; besar angkanya tidak bermakna. Embedding adalah vektor yang dipelajari.
- **Attention weight vs parameter.** Bobot attention dihitung ulang untuk setiap input. $W^Q, W^K, W^V$ adalah parameter yang tetap saat inference.
- **LayerNorm vs BatchNorm.** LayerNorm menormalkan fitur *di dalam satu token*, tidak antarsampel.[^ba2016]
- **Encoder output vs output model.** Keluaran encoder adalah representasi (*memory*), belum berupa token.

---

## 4. Penjelasan Teknis

### 4.1 Gambaran besar

```mermaid
flowchart TB
    subgraph ENC["Encoder"]
        A["Source text"] --> B["Tokenizer"]
        B --> C["Embedding + PE"]
        C --> D["Self-attention"]
        D --> E["Add and Norm"]
        E --> F["FFN"]
        F --> G["Add and Norm"]
    end
    subgraph DEC["Decoder"]
        H["Target, shifted right"] --> I["Embedding + PE"]
        I --> J["Masked self-attention"]
        J --> K["Add and Norm"]
        K --> L["Cross-attention"]
        L --> M["Add and Norm"]
        M --> N["FFN"]
        N --> O["Add and Norm"]
    end
    G -->|"memory: K dan V"| L
    O --> P["Linear"]
    P --> Q["Softmax"]
    Q --> R["Probabilitas token"]
```

**Cara membaca diagram.** Jalur encoder mengolah kalimat sumber menjadi *memory*. Jalur decoder mengolah token target yang sudah ada, lalu "bertanya" ke memory lewat cross-attention. Blok encoder (self-attention sampai Add and Norm kedua) diulang $N$ kali, begitu juga blok decoder. Cross-attention di **setiap** layer decoder memakai keluaran layer encoder **terakhir**. *Residual connection* diringkas dalam kotak "Add and Norm".

### 4.2 Tahap 1: Tokenisasi

Teks dipecah menjadi token, lalu dipetakan ke ID. Token khusus seperti `<bos>` (awal), `<eos>` (akhir), dan `<pad>` ditambahkan sesuai kebutuhan.

`"saya makan"` → `["saya", "makan"]` → `[17, 42]` (ID ilustratif)

Bentuk data: $(B, n)$ berisi bilangan bulat.

### 4.3 Tahap 2: Embedding

Token ID dipakai untuk mengambil baris dari matriks $E \in \mathbb{R}^{\lvert V\rvert \times d_{\text{model}}}$. Pada paper asli, hasilnya dikalikan $\sqrt{d_{\text{model}}}$.[^vaswani2017] Bentuk menjadi $(B, n, d_{\text{model}})$.

### 4.4 Tahap 3: Positional encoding

Self-attention tanpa informasi posisi bersifat *permutation-equivariant*: jika urutan token diacak, keluarannya ikut teracak dengan cara yang sama, tanpa mengetahui urutan asli. PE sinusoidal dijumlahkan ke embedding. Paper asli lalu menerapkan *dropout* pada hasil penjumlahan.[^vaswani2017] Banyak model memakai *learned positional embedding* atau RoPE, yang merotasi Q dan K di dalam attention.[^su2021]

### 4.5 Tahap 4: Multi-head self-attention

1. Input $X$ diproyeksikan menjadi **Query** (apa yang dicari), **Key** (label untuk dicocokkan), dan **Value** (isi yang diambil). Analogi ini hanya intuisi.
2. Tiap *head* menghitung skor $QK^\top / \sqrt{d_k}$.
3. Mask diterapkan bila perlu.
4. Softmax per **baris** menghasilkan bobot.
5. Bobot dipakai untuk rata-rata tertimbang $V$.
6. Keluaran semua head digabung (*concatenate*) lalu diproyeksikan dengan $W^O$.

```mermaid
flowchart LR
    X["X: n x d_model"] --> Q["Q = X W_Q"]
    X --> K["K = X W_K"]
    X --> V["V = X W_V"]
    Q --> S["Q K^T / sqrt d_k"]
    K --> S
    S --> M["Mask"]
    M --> P["Softmax per baris"]
    P --> O["Bobot x V"]
    V --> O
    O --> C["Concat semua head"]
    C --> W["x W_O"]
```

**Hubungan komponen.** Q dan K menentukan *seberapa banyak* tiap token diperhatikan. V menentukan *informasi apa* yang dialirkan.

### 4.6 Tahap 5: Residual connection dan LayerNorm

Keluaran sub-layer dijumlahkan dengan inputnya,[^he2015] lalu dinormalkan.[^ba2016] Residual menjaga jalur informasi dan gradien. LayerNorm menstabilkan skala aktivasi.

| Varian | Rumus per sub-layer | Ciri |
|---|---|---|
| **Post-LN** (paper asli) | $\text{LN}(x + f(x))$ | Umumnya lebih sensitif terhadap *learning rate warmup* |
| **Pre-LN** | $x + f(\text{LN}(x))$ | Gradien lebih stabil saat training;[^xiong2020] memerlukan LN tambahan di akhir stack |

### 4.7 Tahap 6: Position-wise FFN

FFN memproses tiap posisi **secara terpisah** dengan bobot yang sama. Attention mencampur informasi *antartoken*; FFN mengolah fitur *di dalam token*. Dimensinya $d_{\text{model}} \to d_{ff} \to d_{\text{model}}$. Antar-layer encoder memiliki bobot yang berbeda.

### 4.8 Alur di decoder

1. **Masked self-attention**: posisi $t$ hanya melihat posisi $\le t$ dari input decoder.
2. **Cross-attention**: $Q$ dari decoder, $K, V$ dari memory. Matriks skornya $m \times n$ ($m$ panjang target, $n$ panjang sumber).
3. **FFN**, masing-masing sub-layer disertai residual dan LayerNorm.

Selain causal mask, ada **padding mask** agar token `<pad>` tidak diperhatikan.

### 4.9 Tahap output

Linear layer memetakan $d_{\text{model}}$ ke $\lvert V\rvert$, lalu softmax menghasilkan probabilitas token berikutnya. Bobot embedding dan output layer dapat dibagi (*weight tying*).[^press2016][^vaswani2017]

### 4.10 Peta bentuk tensor

Berlaku untuk satu batch, panjang sumber $n$, panjang target $m$, dan $d_k = d_v = d_{\text{model}}/h$.

| Tahap | Bentuk |
|---|---|
| Source token ID | $(B, n)$ |
| Embedding + PE | $(B, n, d_{\text{model}})$ |
| Q, K, V per head (encoder) | $(B, h, n, d_k)$ |
| Skor self-attention encoder | $(B, h, n, n)$ |
| Setelah concat | $(B, n, d_{\text{model}})$ |
| Di dalam FFN | $(B, n, d_{ff})$ |
| Memory | $(B, n, d_{\text{model}})$ |
| Skor masked self-attention | $(B, h, m, m)$ |
| Skor cross-attention | $(B, h, m, n)$ |
| Logits | $(B, m, \lvert V\rvert)$ |

### 4.11 Training vs inference

**Training** memakai *teacher forcing*: input decoder adalah target asli yang digeser ke kanan. Semua posisi dihitung paralel, dan causal mask mencegah kebocoran jawaban.

| Posisi | 1 | 2 | 3 |
|---|---|---|---|
| Input decoder | `<bos>` | I | eat |
| Label | I | eat | `<eos>` |

**Inference** bersifat *autoregressive*: token dihasilkan satu per satu dan diumpankan kembali.

```mermaid
sequenceDiagram
    participant U as Pengguna
    participant E as Encoder
    participant D as Decoder
    participant O as Output layer
    U->>E: saya makan
    E->>D: memory (dihitung sekali)
    loop sampai eos atau batas panjang
        D->>O: hidden state posisi terakhir
        O->>D: token terpilih
    end
    D->>U: I eat
```

**Cara membaca diagram.** Encoder berjalan sekali. Decoder dan output layer berulang. Token dipilih dengan *greedy decoding*, *beam search*, atau *sampling*.

**KV cache** menyimpan K dan V lama agar tidak dihitung ulang. Ini menghemat komputasi dengan tambahan memori. Pada cross-attention, K dan V dari memory juga cukup dihitung sekali.

### 4.12 Varian arsitektur

| Varian | Contoh | Alur | Penggunaan umum |
|---|---|---|---|
| Encoder–decoder | Transformer asli, T5 | Sumber → memory → target | Penerjemahan, peringkasan |
| Encoder-only | BERT | Self-attention dua arah | Klasifikasi, *embedding* teks |
| Decoder-only | Keluarga GPT | Causal self-attention, tanpa cross-attention | Model bahasa generatif |

### 4.13 Asumsi, kelebihan, dan keterbatasan

- **Asumsi:** urutan dapat direpresentasikan lewat informasi posisi, dan data latih mewakili penggunaan nyata.
- **Kelebihan:** training paralel, akses konteks jarak jauh langsung, serta arsitektur modular.
- **Keterbatasan:** attention penuh berbiaya $O(n^2 d_{\text{model}})$ per layer dengan memori bobot $O(n^2)$ per head. Generasi tetap sekuensial.
- **Catatan interpretasi:** bobot attention tidak otomatis merupakan penjelasan kausal atas keputusan model.

---

## 5. Formulasi Matematis

### 5.1 Daftar simbol

| Simbol | Arti |
|---|---|
| $B$ | Ukuran batch |
| $n, m$ | Panjang sequence sumber, target |
| $d_{\text{model}}$ | Dimensi representasi |
| $h$ | Jumlah head |
| $d_k, d_v$ | Dimensi Key/Query, Value |
| $d_{ff}$ | Dimensi tersembunyi FFN |
| $N$ | Jumlah layer |
| $pos$ | Indeks posisi, mulai 0 |
| $i$ | Indeks pasangan dimensi PE, $0 \le i < d_{\text{model}}/2$ |

### 5.2 Input representation

$$x_{pos} = \sqrt{d_{\text{model}}}\; E[t_{pos}] + PE_{pos}$$

- **Simbol:** $t_{pos}$ token ID di posisi $pos$; $E[t]$ baris ke-$t$ matriks embedding; $PE_{pos}$ vektor posisi; $x_{pos}$ input layer pertama.
- **Dibaca:** "x posisi sama dengan akar d-model kali embedding token, ditambah positional encoding."
- **Intuisi:** satu vektor membawa identitas token dan posisinya.
- **Hubungan dan syarat:** kedua suku harus berdimensi $d_{\text{model}}$. Penskalaan adalah pilihan desain paper asli, tidak dipakai semua model.
- **Peran:** pintu masuk data ke jaringan.

### 5.3 Sinusoidal positional encoding

$$PE_{(pos,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad PE_{(pos,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

- **Simbol:** $2i$ dan $2i+1$ dimensi genap dan ganjil; 10000 konstanta basis.
- **Dibaca:** "PE pada posisi pos dimensi genap adalah sinus dari pos dibagi sepuluh ribu pangkat dua-i per d-model; dimensi ganjil memakai cosinus."
- **Intuisi:** tiap pasangan dimensi adalah "jarum jam" dengan kecepatan berbeda.
- **Hubungan dan syarat:** $i$ makin besar berarti frekuensi makin rendah. Rumus mengandaikan $d_{\text{model}}$ genap.
- **Peran:** memberi informasi urutan tanpa parameter tambahan.

### 5.4 Scaled dot-product attention

$$\text{Attention}(Q,K,V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

- **Simbol:** $Q \in \mathbb{R}^{m\times d_k}$, $K \in \mathbb{R}^{n\times d_k}$, $V \in \mathbb{R}^{n\times d_v}$; $K^\top$ transpose $K$; $M \in \mathbb{R}^{m\times n}$ mask.
- **Mask:** $M_{ij}=0$ bila boleh dilihat, $-\infty$ bila dilarang. Untuk causal mask, $M_{ij}=-\infty$ jika $j>i$.
- **Dibaca:** "softmax dari Q kali K-transpose dibagi akar d-k, ditambah mask, lalu dikalikan V."
- **Intuisi:** setiap token mengambil campuran informasi sesuai tingkat kecocokan.
- **Mengapa $\sqrt{d_k}$:** jika komponen $q$ dan $k$ independen dengan rata-rata 0 dan varians 1, maka $q\cdot k$ bervarians $d_k$. Pembagian ini mengembalikan varians ke 1 agar softmax tidak jenuh.[^vaswani2017] Asumsi tersebut adalah motivasi, tidak dijamin selama training.
- **Syarat:** softmax diterapkan sepanjang dimensi key, dan tiap baris harus punya minimal satu posisi yang tidak dimask.
- **Peran:** satu-satunya mekanisme pertukaran informasi antarposisi.

### 5.5 Multi-head attention

$$\text{head}_r = \text{Attention}(X_qW_r^Q,\; X_{kv}W_r^K,\; X_{kv}W_r^V)$$

$$\text{MHA}(X_q, X_{kv}) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O$$

- **Simbol:** $X_q$ sumber query; $X_{kv}$ sumber key dan value; $W_r^Q, W_r^K \in \mathbb{R}^{d_{\text{model}}\times d_k}$; $W_r^V \in \mathbb{R}^{d_{\text{model}}\times d_v}$; $W^O \in \mathbb{R}^{hd_v\times d_{\text{model}}}$; $r$ indeks head.
- **Dibaca:** "MHA adalah gabungan semua head, dikalikan W-O."
- **Intuisi:** beberapa head dapat mempelajari jenis hubungan berbeda secara paralel, walau tidak dijamin tiap head punya fungsi yang mudah ditafsirkan.
- **Syarat:** self-attention jika $X_q = X_{kv}$; cross-attention jika $X_{kv}$ adalah memory.
- **Peran:** memperkaya kapasitas representasi attention.

### 5.6 Layer normalization

$$\text{LN}(x) = \gamma \odot \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta, \quad \mu=\frac{1}{d}\sum_{j=1}^{d}x_j, \quad \sigma^2=\frac1d\sum_{j=1}^{d}(x_j-\mu)^2$$

- **Simbol:** $x$ satu vektor token; $d=d_{\text{model}}$; $\mu,\sigma^2$ rata-rata dan varians fitur; $\epsilon$ konstanta kecil; $\gamma,\beta$ parameter yang dipelajari; $\odot$ perkalian per elemen.
- **Dibaca:** "kurangi rata-rata, bagi simpangan baku, lalu skala dan geser."
- **Intuisi dan syarat:** menyamakan skala fitur tiap token; tidak bergantung pada ukuran batch.
- **Peran:** menstabilkan training pada tiap sub-layer.

### 5.7 Feed-forward network

$$\text{FFN}(x) = \max(0,\, xW_1+b_1)\,W_2+b_2$$

- **Simbol:** $W_1\in\mathbb{R}^{d_{\text{model}}\times d_{ff}}$, $W_2\in\mathbb{R}^{d_{ff}\times d_{\text{model}}}$, $b_1, b_2$ bias.
- **Dibaca:** "linear, ReLU, lalu linear."
- **Intuisi:** mengolah fitur yang sudah diperkaya konteks.
- **Syarat:** ReLU mengikuti paper asli; model lain dapat memakai GELU atau SwiGLU.
- **Peran:** sumber nonlinearitas utama per posisi.

### 5.8 Output dan loss

$$p_t = \operatorname{softmax}(z_tW_{\text{out}}+b), \qquad \mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T}\log p_t[y_t]$$

- **Simbol:** $z_t$ keluaran decoder posisi $t$; $W_{\text{out}}\in\mathbb{R}^{d_{\text{model}}\times\lvert V\rvert}$; $p_t$ distribusi token; $y_t$ token benar; $T$ jumlah posisi bukan padding; $\log$ logaritma natural.
- **Dibaca:** "loss adalah rata-rata negatif log probabilitas token yang benar."
- **Intuisi:** makin kecil probabilitas jawaban benar, makin besar penalti.
- **Syarat:** posisi padding diabaikan. Paper asli juga memakai *label smoothing*, yang tidak dimasukkan dalam rumus dasar ini.
- **Peran:** sumber gradien untuk seluruh parameter.

---

## 6. Diagram: Perjalanan Satu Layer

```mermaid
flowchart TB
    X["X (n x d_model)"] --> A["Multi-head attention"]
    X --> P["Add"]
    A --> P
    P --> N1["LayerNorm: Z"]
    N1 --> F["FFN"]
    N1 --> R["Add"]
    F --> R
    R --> N2["LayerNorm: H"]
```

**Penjelasan.** Panah yang melompati attention dan FFN adalah residual connection. Bentuk $X$, $Z$, dan $H$ sama, yaitu $n \times d_{\text{model}}$. Karena itu layer dapat ditumpuk $N$ kali.

Ilustrasi causal mask untuk tiga token (✓ boleh dilihat, ✗ dilarang):

| Query \ Key | `<bos>` | I | eat |
|---|---|---|---|
| `<bos>` | ✓ | ✗ | ✗ |
| I | ✓ | ✓ | ✗ |
| eat | ✓ | ✓ | ✓ |

---

## 7. Contoh Numerik

Kita menelusuri `saya makan` → `I eat` dengan model mini. **Semua bobot di sini rekaan** agar mudah dihitung, bukan hasil training.

### 7.1 Pengaturan

- $d_{\text{model}}=4$, $h=2$, $d_k=d_v=2$, $N=1$, tanpa dropout.
- Head 1 mengambil dimensi 1–2 dan head 2 mengambil dimensi 3–4 untuk Q, K, dan V. $W^O=I$. Pada model nyata, proyeksi adalah matriks padat yang dipelajari.
- FFN: $d_{ff}=4$, $W_1=I$, $W_2=0.5I$, $b=0$.
- LayerNorm: $\gamma=1$, $\beta=0$, $\epsilon\approx 0$.
- Perhitungan memakai presisi penuh lalu dibulatkan, sehingga digit terakhir bisa berbeda bila dihitung manual.

### 7.2 Input encoder

| Token | $E[t]$ | $2E[t]$ | $PE$ | $x = 2E[t]+PE$ |
|---|---|---|---|---|
| saya | [0.5, 0, 0.5, 0] | [1, 0, 1, 0] | [0, 1, 0, 1] | [1, 1, 1, 1] |
| makan | [0, 0.5, 0, 0.5] | [0, 1, 0, 1] | [0.8415, 0.5403, 0.0100, 1.0000] | [0.8415, 1.5403, 0.0100, 2.0000] |

### 7.3 Self-attention encoder

**Head 1** memakai $Q=K=V=\begin{bmatrix}1&1\\0.8415&1.5403\end{bmatrix}$.

Contoh skor pertama: $(1\cdot1+1\cdot1)/\sqrt2 = 1.4142$.

$$S_1=\begin{bmatrix}1.4142&1.6842\\1.6842&2.1783\end{bmatrix},\quad A_1=\begin{bmatrix}0.4329&0.5671\\0.3789&0.6211\end{bmatrix}$$

Baris pertama keluaran: $0.4329\,[1,1]+0.5671\,[0.8415,1.5403]=[0.9101, 1.3064]$. Baris kedua: $[0.9015, 1.3356]$.

**Head 2** memakai baris $[1,1]$ dan $[0.0100, 2.0000]$.

$$S_2=\begin{bmatrix}1.4142&1.4212\\1.4212&2.8284\end{bmatrix},\quad A_2=\begin{bmatrix}0.4982&0.5018\\0.1967&0.8033\end{bmatrix}$$

Keluarannya $[0.5033, 1.5017]$ dan $[0.2047, 1.8033]$.

**Concat:**

$$M=\begin{bmatrix}0.9101&1.3064&0.5033&1.5017\\0.9015&1.3356&0.2047&1.8033\end{bmatrix}$$

**Interpretasi:** token `makan` memberi bobot 0.80 pada dirinya sendiri di head 2, tetapi hanya 0.62 di head 1. Head berbeda dapat memberi pola perhatian berbeda.

### 7.4 Add & Norm, FFN, Add & Norm

Untuk token `saya`:

1. $r = x+M = [1.9101, 2.3064, 1.5033, 2.5017]$
2. $\mu = 2.0554$, $\sigma=0.3835$
3. $z=(r-\mu)/\sigma = [-0.3788, 0.6546, -1.4398, 1.1640]$
4. ReLU: $[0, 0.6546, 0, 1.1640]$; dikali 0.5: $[0, 0.3273, 0, 0.5820]$
5. $z+\text{FFN}(z) = [-0.3788, 0.9819, -1.4398, 1.7460]$
6. LayerNorm ($\mu=0.2273$, $\sigma=1.2271$): $[-0.4940, 0.6150, -1.3586, 1.2377]$

Dengan cara yang sama untuk `makan`, diperoleh memory:

$$H=\begin{bmatrix}-0.4940&0.6150&-1.3586&1.2377\\-0.4320&0.4737&-1.3603&1.3186\end{bmatrix}$$

### 7.5 Decoder: masked self-attention

Input (teacher forcing): `<bos>`, `I`, dengan embedding rekaan $[0,0,0.5,0.5]$ dan $[0.5,0.5,0,0]$.

$$Y=\begin{bmatrix}0&1&1&2\\1.8415&1.5403&0.0100&1.0000\end{bmatrix}$$

Sebelum softmax, skor `<bos>` terhadap `I` diganti $-\infty$ di kedua head. Akibatnya:

$$A_1=\begin{bmatrix}1&0\\0.0480&0.9520\end{bmatrix},\quad A_2=\begin{bmatrix}1&0\\0.6713&0.3287\end{bmatrix}$$

Keluaran gabungan:

$$M_{\text{self}}=\begin{bmatrix}0&1&1&2\\1.7530&1.5143&0.6746&1.6713\end{bmatrix}$$

Setelah Add & Norm:

$$D_1=\begin{bmatrix}-1.4142&0&0&1.4142\\0.9948&0.5036&-1.6531&0.1547\end{bmatrix}$$

### 7.6 Cross-attention

$Q$ berasal dari $D_1$, sedangkan $K$ dan $V$ dari $H$.

$$A_1=\begin{bmatrix}0.5155&0.4845\\0.5017&0.4983\end{bmatrix},\quad A_2=\begin{bmatrix}0.4798&0.5202\\0.4973&0.5027\end{bmatrix}$$

$$C=\begin{bmatrix}-0.4640&0.5465&-1.3595&1.2798\\-0.4631&0.5446&-1.3595&1.2783\end{bmatrix}$$

Baris menunjukkan token target, kolom menunjukkan token sumber. Bobot yang hampir rata wajar karena bobot model belum dilatih.

Setelah Add & Norm:

$$D_2=\begin{bmatrix}-1.0450&0.3036&-0.7565&1.4979\\0.3006&0.5926&-1.7035&0.8103\end{bmatrix}$$

### 7.7 FFN decoder

Dengan FFN dan Add & Norm yang sama:

$$D_3=\begin{bmatrix}-0.9802&0.1776&-0.7575&1.5601\\0.2089&0.5934&-1.6822&0.8800\end{bmatrix}$$

### 7.8 Logits, probabilitas, dan loss

Urutan vocabulary: `[<bos>, I, eat, <eos>]`. Untuk ilustrasi, dipilih:

$$W_{\text{out}}^\top=\begin{bmatrix}0&0&1&0\\0&0&0&1\\1&2&0&0\\1&0&0&0\end{bmatrix}\quad(\text{satu baris per token})$$

| Posisi | Logits | Probabilitas | Prediksi (benar) |
|---|---|---|---|
| 1 (`<bos>`) | [-0.7575, 1.5601, -0.6249, -0.9802] | [0.0764, **0.7753**, 0.0872, 0.0611] | I |
| 2 (`I`) | [-1.6822, 0.8800, 1.3957, 0.2089] | [0.0236, 0.3065, **0.5133**, 0.1566] | eat |

$$\mathcal{L}=-\tfrac12(\ln 0.7753+\ln 0.5133)=\tfrac12(0.2545+0.6670)\approx 0.4607$$

**Interpretasi:** kedua prediksi benar, tetapi posisi 2 kurang yakin sehingga menyumbang loss lebih besar. Contoh ini hanya memakai dua posisi; dalam training lengkap, posisi ketiga dengan label `<eos>` juga dihitung.

---

## 8. Ringkasan dan Key Takeaways

1. Alurnya: **teks → token ID → embedding + posisi → layer Transformer → logits → probabilitas → token**.
2. **Attention** mencampur informasi antarposisi; **FFN** mengolah tiap posisi.
3. **Residual + LayerNorm** memungkinkan penumpukan banyak layer.
4. Encoder menghasilkan **memory**; decoder membacanya lewat **cross-attention**.
5. **Causal mask** menjaga sifat autoregressive.
6. Training paralel dengan teacher forcing; inference menghasilkan token berurutan.
7. Melacak **shape** adalah cara terbaik memahami dan men-debug data flow.

---

## 9. Cheatsheet

**Pipeline**

`Tokenize → Embed → +PE → [MHA → Add&Norm → FFN → Add&Norm] × N → memory`

`Shift target → Embed+PE → [Masked MHA → Cross MHA → FFN] × N → Linear → Softmax`

(Setiap sub-layer decoder juga memakai Add&Norm.)

**Persamaan**

| Nama | Rumus |
|---|---|
| Input | $x=\sqrt{d_{\text{model}}}E[t]+PE$ |
| PE | $\sin$ (genap), $\cos$ (ganjil) dari $pos/10000^{2i/d_{\text{model}}}$ |
| Attention | $\text{softmax}(QK^\top/\sqrt{d_k}+M)V$ |
| MHA | $\text{Concat}(\text{head}_r)W^O$ |
| FFN | $\max(0,xW_1+b_1)W_2+b_2$ |
| Post-LN | $\text{LN}(x+f(x))$ |
| Pre-LN | $x+f(\text{LN}(x))$ |
| Loss | $-\frac1T\sum_t\log p_t[y_t]$ |

**Sumber Q, K, V**

| Attention | Q | K, V | Mask |
|---|---|---|---|
| Encoder self | Encoder | Encoder | Padding |
| Decoder self | Decoder | Decoder | Causal + padding |
| Cross | Decoder | Memory | Padding sumber |

**Hyperparameter model dasar paper asli**[^vaswani2017]

| Parameter | Nilai | Fungsi |
|---|---|---|
| $N$ | 6 | Kedalaman encoder dan decoder |
| $d_{\text{model}}$ | 512 | Lebar representasi |
| $h$ | 8 | Jumlah head |
| $d_k=d_v$ | 64 | Dimensi per head |
| $d_{ff}$ | 2048 | Lebar FFN |
| $P_{drop}$ | 0.1 | Regularisasi |

**Istilah kunci:** *memory* = keluaran encoder; *logits* = skor sebelum softmax; *teacher forcing* = input decoder dari target asli; *KV cache* = penyimpanan K dan V saat inference.

---

## 10. Asesmen

**Soal 1 (numerik, shape).** Diketahui $B=32$, panjang sumber 20, panjang input decoder 15, $d_{\text{model}}=512$, $h=8$, $\lvert V\rvert=37000$. Tentukan bentuk (a) Q per head pada encoder, (b) skor cross-attention, dan (c) logits.

**Soal 2 (konseptual).** Saat training, decoder sudah menerima seluruh target sekaligus. Mengapa model tidak dapat "menyontek"? Apa yang terjadi jika causal mask dihapus?

**Soal 3 (numerik).** Hitung keluaran attention untuk $q=[1,0]$, $k_1=[1,0]$, $k_2=[0,1]$, $v_1=[2,0]$, $v_2=[0,4]$, dan $d_k=2$.

**Soal 4 (analitis).** Sebuah implementasi cross-attention mengambil Q dari encoder serta K dan V dari decoder. Jika panjang sumber $n$ dan target $m$, bentuk apa yang dihasilkan, dan mengapa rancangan ini salah untuk penerjemahan?

**Soal 5 (analitis dan numerik).** Decoder membangkitkan 100 token mulai dari `<bos>` (100 *forward step*). Berapa total posisi token yang diproses decoder tanpa dan dengan KV cache? Mengapa angka ini tidak sama dengan percepatan waktu nyata?

---

## 11. Jawaban dan Pembahasan

**Jawaban 1.** $d_k = 512/8 = 64$.
(a) $(32, 8, 20, 64)$.
(b) $(32, 8, 15, 20)$: baris mengikuti query decoder, kolom mengikuti key dari sumber.
(c) $(32, 15, 37000)$: satu skor per token vocabulary untuk tiap posisi.

**Jawaban 2.** Causal mask memberi $-\infty$ pada skor posisi masa depan sehingga bobotnya nol setelah softmax. Target juga digeser ke kanan, sehingga posisi yang memprediksi $y_t$ hanya menerima token sebelum $y_t$. Tanpa mask, posisi itu dapat melihat $y_t$ pada input posisi berikutnya. Training loss bisa turun secara menipu, sedangkan saat inference token masa depan tidak tersedia.

**Jawaban 3.**

1. Skor: $[1/\sqrt2,\ 0] = [0.7071, 0]$.
2. Bobot: $e^{0.7071}=2.0281$, $e^0=1$, sehingga $[2.0281/3.0281,\ 1/3.0281]=[0.6698, 0.3302]$.
3. Keluaran: $0.6698[2,0]+0.3302[0,4]\approx[1.340, 1.321]$.

Walau bobot $v_1$ lebih besar, komponen kedua hampir sama besar karena nilai $v_2$ lebih besar.

**Jawaban 4.** Matriks skor menjadi $n\times m$ dan keluarannya memiliki $n$ baris, padahal decoder memerlukan $m$ posisi. Residual connection tidak dapat dijumlahkan bila $n\ne m$. Bila kebetulan $n=m$, kode mungkin berjalan tetapi arah informasinya terbalik: yang seharusnya "bertanya" adalah posisi target. Selain itu, K dan V dari decoder tidak membawa informasi kalimat sumber ke dalam nilai yang diambil.

**Jawaban 5.** Tanpa cache, step ke-$t$ memproses $t$ posisi:

$$\sum_{t=1}^{100} t = \frac{100\cdot101}{2}=5050$$

Dengan cache, tiap step hanya memproses 1 posisi baru, totalnya 100. Rasio jumlah posisi adalah 50.5. Waktu nyata tidak turun sebesar itu karena attention token baru tetap membaca seluruh cache yang terus memanjang, cross-attention tetap membaca memory, dan ada biaya akses memori serta overhead perangkat keras.

---

## Referensi

Tautan lengkap tiap sumber juga tercatat pada frontmatter `sources`.

[^vaswani2017]: Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
[^bahdanau2014]: Bahdanau, D., Cho, K., & Bengio, Y. (2015). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473). ICLR.
[^sennrich2015]: Sennrich, R., Haddow, B., & Birch, A. (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). ACL.
[^he2015]: He, K. et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR.
[^ba2016]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450). arXiv.
[^xiong2020]: Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). ICML.
[^press2016]: Press, O., & Wolf, L. (2017). [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859). EACL.
[^su2021]: Su, J. et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). arXiv.