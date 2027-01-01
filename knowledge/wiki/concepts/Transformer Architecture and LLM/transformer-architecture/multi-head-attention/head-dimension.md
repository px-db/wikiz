---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:head-dimension
type: Learning Material
title: Head Dimension
description: Materi belajar tentang dimensi per attention head, dari fundamental hingga desain model modern.
tags: [artificial-intelligence, deep-learning, transformer, attention, multi-head-attention, head-dimension]
status: draft
generated: { by: "claude/claude-sonnet-5-6", at: "2027-01-01" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: michel2019
    resource: https://arxiv.org/abs/1905.10650
    title: "Michel, Levy, Neubig (2019), Are Sixteen Heads Really Better than One?"
  - id: voita2019
    resource: https://arxiv.org/abs/1905.09418
    title: "Voita et al. (2019), Analyzing Multi-Head Self-Attention"
  - id: shazeer2019
    resource: https://arxiv.org/abs/1911.02150
    title: "Shazeer (2019), Fast Transformer Decoding: One Write-Head is All You Need"
  - id: ainslie2023
    resource: https://arxiv.org/abs/2305.13245
    title: "Ainslie et al. (2023), GQA: Training Generalized Multi-Query Transformer Models"
  - id: su2021
    resource: https://arxiv.org/abs/2104.09864
    title: "Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding"
  - id: llama3
    resource: https://arxiv.org/abs/2407.21783
    title: "Grattafiori et al. (2024), The Llama 3 Herd of Models"
  - id: hf-gemma
    resource: https://huggingface.co/docs/transformers/model_doc/gemma
    title: "Hugging Face Transformers: Gemma"
  - id: pytorch-mha
    resource: https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html
    title: "PyTorch: torch.nn.MultiheadAttention"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format Specification v0.3"
---

# Head Dimension dalam Multi-Head Attention

Bab induk: [Multi-Head Attention](./multi-head-attention.md)

> [!info] Catatan format
> Dokumen ini mengikuti OKF v0.3: YAML frontmatter dengan `type`, atribusi `sources` melalui footnote, dan standard Markdown link.[^okf-spec]
> LaTeX, Mermaid, dan callout dipakai agar nyaman di Obsidian. Ketiganya berada **di luar** dialek body OKF (CommonMark, GFM tables, footnotes). Spesifikasi menyatakan producer *SHOULD NOT* bergantung pada extension lain, sehingga ini penyimpangan yang disengaja dari sebuah rekomendasi, bukan pelanggaran syarat conformance.
> `[[WikiLinks]]` **tidak dianggap link** oleh OKF. Karena itu relasi antar-konsep ditulis dengan standard Markdown link. Link ke bab induk boleh belum memiliki file (broken link diizinkan).
> Pengguna Obsidian dapat memakai [[multi-head-attention]] sebagai pintasan tambahan.

> [!abstract] Capaian pembelajaran
> Setelah mempelajari materi ini, pembaca mampu mendefinisikan head dimension, menelusuri bentuk tensor, menjelaskan faktor $1/\sqrt{d_k}$, menghitung parameter, komputasi, dan memori, serta memilih nilai head dimension secara beralasan.

---

## 1. Pengetahuan Prasyarat dan Fundamental

### 1.1 Vector, dimensi, dan dot product

Sebuah **vector** adalah daftar bilangan terurut. **Dimension** adalah banyaknya komponen. Vector $a = [2, 1, 0]$ berdimensi 3.

**Dot product** dua vector berdimensi sama menghasilkan satu skalar:

$$
a \cdot b = \sum_{i=1}^{d} a_i b_i
$$

Nilainya bergantung pada arah **dan** panjang kedua vector. Dalam attention, dot product dipakai sebagai skor kecocokan.

### 1.2 Matrix dan linear projection

**Linear projection** memetakan vector ke ruang lain melalui perkalian matrix yang bobotnya dipelajari (learnable):

$$
q = x W, \quad x \in \mathbb{R}^{1 \times d_{\text{model}}}, \; W \in \mathbb{R}^{d_{\text{model}} \times d_k}
$$

Projection **bukan sekadar memotong** vector. Setiap komponen $q$ dapat merupakan kombinasi semua komponen $x$.

### 1.3 Softmax

$$
\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Softmax mengubah skor menjadi bobot positif yang berjumlah 1.

### 1.4 Token, embedding, dan model dimension

Teks dipecah menjadi **token**. Tiap token direpresentasikan sebagai vector berukuran $d_{\text{model}}$ (disebut juga `hidden_size` atau `embed_dim`).

### 1.5 Query, Key, Value

| Komponen | Analogi perpustakaan | Fungsi |
|---|---|---|
| Query ($Q$) | Pertanyaan pencari | Informasi apa yang dibutuhkan |
| Key ($K$) | Label katalog | Apa yang ditawarkan token untuk dicocokkan |
| Value ($V$) | Isi buku | Informasi yang diambil |

### 1.6 Kaitan dengan topik utama

Head dimension menentukan **panjang vector Query, Key, dan Value di dalam satu head**. Dot product menjelaskan cara vector itu dibandingkan, projection menjelaskan cara ia dibentuk, dan softmax menjelaskan mengapa ukurannya memengaruhi pelatihan.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah

Satu token dapat memiliki beberapa hubungan sekaligus. Dalam kalimat *"Kucing itu tidak mau makan ikannya karena ia kenyang"*, model perlu menangkap rujukan kata *ia*, hubungan sebab-akibat, dan negasi.

Single-head attention menghasilkan **satu** distribusi bobot per token. Berbagai hubungan harus dirata-ratakan ke dalam satu distribusi tersebut.

### 2.2 Solusi dan masalah turunannya

**Multi-head attention** menjalankan $h$ attention secara paralel, masing-masing pada projection yang berbeda, sehingga model dapat memperhatikan representation subspace yang berbeda.[^vaswani2017]

Jika setiap head memakai dimensi penuh $d_{\text{model}}$, biaya attention naik sekitar $h$ kali. Pertanyaannya menjadi: **berapa dimensi yang diberikan kepada setiap head?** Itulah head dimension.

Pilihan standar pada Transformer asli adalah $d_k = d_v = d_{\text{model}}/h$, yaitu $512/8 = 64$, sehingga total biaya mirip dengan single-head berdimensi penuh.[^vaswani2017]

### 2.3 Keterbatasan pendekatan sebelumnya

| Pendekatan | Keterbatasan |
|---|---|
| RNN encoder-decoder dengan attention | Komputasi berurutan menurut posisi, sulit diparalelkan |
| Additive attention | Memakai feed-forward network untuk skor, kurang efisien dibanding operasi matrix |
| Single-head dot-product attention | Hanya satu pola bobot per query |
| Multi-head dengan dimensi penuh per head | Parameter dan komputasi tumbuh sebanding $h$ |

### 2.4 Signifikansi praktis

Head dimension memengaruhi kualitas model, jumlah parameter, memori KV cache saat inference, kompatibilitas checkpoint, dan efisiensi kernel di GPU. Aplikasinya mencakup LLM, machine translation, Vision Transformer, speech recognition, dan model multimodal.

---

## 3. Definisi dan Konsep Inti

> [!quote] Definisi
> **Head dimension** ($d_{\text{head}}$) adalah jumlah komponen vector yang diproses oleh satu attention head. Untuk Query dan Key disebut $d_k$, untuk Value disebut $d_v$. Pada umumnya $d_k = d_v = d_{\text{head}}$.

### 3.1 Terminologi

| Istilah | Simbol | Arti |
|---|---|---|
| Model dimension | $d_{\text{model}}$ | Lebar representasi token antar-layer |
| Number of heads | $h$ | Banyaknya head paralel |
| Key dimension | $d_k$ | Panjang vector Query dan Key per head |
| Value dimension | $d_v$ | Panjang vector Value per head |
| Inner dimension | $d_{\text{inner}} = h \cdot d_{\text{head}}$ | Total lebar seluruh head |
| Sequence length | $n$ | Jumlah token |

### 3.2 Hubungan antar-konsep

Konvensi klasik:

$$
d_{\text{head}} = \frac{d_{\text{model}}}{h}
$$

Ini adalah **pilihan desain**, bukan hukum matematis. Gemma 7B memakai $d_{\text{model}} = 3072$, $h = 16$, dan `head_dim` $= 256$, sehingga $d_{\text{inner}} = 4096 \neq d_{\text{model}}$.[^hf-gemma] Output projection $W^O$ mengembalikan lebar tersebut ke $d_{\text{model}}$.

### 3.3 Konsep yang sering tertukar

| Sering dianggap sama | Perbedaannya |
|---|---|
| $d_{\text{head}}$ dan $d_{\text{model}}$ | Yang pertama per head, yang kedua untuk seluruh representasi token |
| $d_{\text{head}}$ dan $h$ | Yang pertama **lebar** head, yang kedua **jumlah** head |
| $d_k$ dan $n$ | $d_k$ panjang vector fitur, $n$ panjang sequence. Attention matrix berukuran $n \times n$, tidak bergantung pada $d_k$ |
| Head dimension dan head sebagai "potongan embedding" | Setiap head melihat seluruh $x$ melalui projection sendiri. Yang dibelah adalah **hasil projection** |
| $d_k$ dan rank efektif | Rank matrix $QK^\top$ dalam satu head paling besar $\min(n, d_k)$ |

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Arsitektur

```mermaid
flowchart TB
    X["Input X: n x d_model"] --> WQ["Projection W_Q"]
    X --> WK["Projection W_K"]
    X --> WV["Projection W_V"]
    WQ --> SQ["Reshape: h x n x d_k"]
    WK --> SK["Reshape: h x n x d_k"]
    WV --> SV["Reshape: h x n x d_v"]
    SQ --> A["Scaled dot-product attention<br/>dijalankan per head"]
    SK --> A
    SV --> A
    A --> C["Concat: n x (h * d_v)"]
    C --> WO["Output projection W_O"]
    WO --> Y["Output: n x d_model"]
```

**Cara membaca diagram:** input yang sama diproyeksikan tiga kali. Hasilnya diberi sumbu head melalui reshape. Setiap head bekerja independen, lalu keluarannya digabung (concatenation) dan dicampur oleh $W^O$.

### 4.2 Alur bentuk tensor

Untuk satu batch berukuran $B$:

| Tahap | Shape |
|---|---|
| Input $X$ | $(B, n, d_{\text{model}})$ |
| $XW^Q$ | $(B, n, h \cdot d_k)$ |
| `view` | $(B, n, h, d_k)$ |
| `transpose` | $(B, h, n, d_k)$ |
| $QK^\top$ | $(B, h, n, n)$ |
| Kali $V$ | $(B, h, n, d_v)$ |
| `transpose` dan gabung | $(B, n, h \cdot d_v)$ |
| Kali $W^O$ | $(B, n, d_{\text{model}})$ |

Dalam implementasi, $h$ matrix kecil $W_i^Q$ biasanya disimpan sebagai **satu** matrix besar $W^Q \in \mathbb{R}^{d_{\text{model}} \times h d_k}$. Secara matematis keduanya ekuivalen.

### 4.3 Interaksi antar-komponen

```mermaid
sequenceDiagram
    participant X as Input
    participant P as Projection
    participant H as Head i
    participant O as Output projection
    X->>P: representasi token (d_model)
    P->>H: q_i, k_i (d_k) dan v_i (d_v)
    H->>H: skor, scaling, mask, softmax
    H->>O: weighted sum (d_v)
    O-->>X: gabungan semua head (d_model)
```

Selama forward pass di dalam satu attention layer, antar-head tidak bertukar informasi. Pencampuran terjadi pada $W^O$ dan layer berikutnya.

### 4.4 Algoritma

1. Pastikan $h$ dan $d_{\text{head}}$ bilangan bulat positif.
2. Proyeksikan $X$ menjadi $Q$, $K$, $V$.
3. Reshape menjadi $h$ head.
4. Hitung $S_i = Q_i K_i^\top / \sqrt{d_k}$.
5. Terapkan mask bila ada (misalnya causal mask).
6. Hitung $A_i = \text{softmax}(S_i)$ per baris.
7. Hitung $\text{head}_i = A_i V_i$.
8. Gabungkan semua head, lalu kalikan $W^O$.

### 4.5 Implementasi referensi (NumPy)

Kode berikut sengaja memisahkan `head_dim` dari `d_model`.

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def multi_head_attention(X, Wq, Wk, Wv, Wo, num_heads, head_dim):
    n = X.shape[0]
    def split(M):                      # (n, h*d) -> (h, n, d)
        return M.reshape(n, num_heads, head_dim).transpose(1, 0, 2)

    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)
    A = softmax(Q @ K.transpose(0, 2, 1) / np.sqrt(head_dim))   # (h, n, n)
    Z = (A @ V).transpose(1, 0, 2).reshape(n, num_heads * head_dim)
    return Z @ Wo, A
```

Pada PyTorch `nn.MultiheadAttention`, `embed_dim` harus habis dibagi `num_heads`, dan dimensi per head adalah `embed_dim // num_heads`.[^pytorch-mha] Untuk `head_dim` yang terpisah diperlukan implementasi sendiri atau library yang mendukungnya.

### 4.6 Trade-off: head sempit dan head lebar

Untuk $d_{\text{inner}}$ yang **tetap**:

| Aspek | Banyak head, $d_{\text{head}}$ kecil | Sedikit head, $d_{\text{head}}$ besar |
|---|---|---|
| Pola attention | Lebih banyak distribusi berbeda | Lebih sedikit |
| Kapasitas tiap skor | Terbatas | Lebih ekspresif |
| Parameter QKVO | Sama | Sama |
| Memori attention weights | Lebih besar (sebanding $h$) | Lebih kecil |
| Risiko | Skor kecocokan terlalu kasar | Keragaman subspace berkurang |

Eksperimen Transformer asli pada English-to-German (development set), dengan $d_{\text{model}} = 512$ dan komputasi dijaga setara:[^vaswani2017]

| $h$ | $d_k = d_v$ | Perplexity (lebih rendah lebih baik) | BLEU (lebih tinggi lebih baik) |
|---|---|---|---|
| 1 | 512 | 5.29 | 24.9 |
| 4 | 128 | 5.00 | 25.5 |
| 8 | 64 | 4.92 | 25.8 |
| 16 | 32 | 4.91 | 25.8 |
| 32 | 16 | 5.01 | 25.4 |

**Interpretasi:** nilai terbaik berada di tengah. Hasil ini berlaku untuk task, ukuran model, dan setup tersebut, sehingga **bukan** bukti bahwa 64 optimal secara universal. Pada paper yang sama, menurunkan $d_k$ saja ($h = 8$ tetap) ikut menurunkan kualitas.

### 4.7 Apakah semua head diperlukan?

Penelitian pruning menunjukkan banyak head dapat dihapus setelah training dengan penurunan performa kecil pada model yang diuji.[^michel2019] Studi lain menemukan sebagian head memiliki peran yang dapat dikenali (posisional, sintaktik, rare words), sementara banyak head lain dapat dipangkas.[^voita2019]

> [!warning] Hati-hati menafsirkan
> "Setiap head mempelajari satu jenis hubungan linguistik" adalah **intuisi**, bukan jaminan. Arsitektur tidak memaksa head untuk berbeda atau mudah ditafsirkan.

### 4.8 Head dimension pada arsitektur modern

- **MQA (Multi-Query Attention):** banyak query head berbagi satu key head dan satu value head.[^shazeer2019]
- **GQA (Grouped-Query Attention):** query head dibagi ke dalam kelompok yang berbagi key/value head.[^ainslie2023] Keduanya mengurangi **jumlah** KV head, bukan harus mengubah $d_{\text{head}}$.
- **RoPE (Rotary Position Embedding):** merotasi pasangan komponen, sehingga dimensi yang dirotasi harus genap.[^su2021]

```mermaid
flowchart LR
    subgraph MHA
        Q1["Q1"] --> KV1["KV1"]
        Q2["Q2"] --> KV2["KV2"]
        Q3["Q3"] --> KV3["KV3"]
        Q4["Q4"] --> KV4["KV4"]
    end
    subgraph GQA
        G1["Q1"] --> GA["KV_A"]
        G2["Q2"] --> GA
        G3["Q3"] --> GB["KV_B"]
        G4["Q4"] --> GB
    end
    subgraph MQA
        M1["Q1"] --> MS["KV tunggal"]
        M2["Q2"] --> MS
        M3["Q3"] --> MS
        M4["Q4"] --> MS
    end
```

Panah berarti "query head ini membaca key/value head tersebut".

### 4.9 Asumsi, kelebihan, dan keterbatasan

**Asumsi:** Query dan Key memiliki dimensi sama agar dot product terdefinisi. Semua head dalam satu layer berukuran sama (konvensi demi efisiensi tensor, bukan keharusan matematis).

**Kelebihan:** paralel, biaya terkendali, dan fleksibel.

**Keterbatasan:** $d_{\text{head}}$ adalah hyperparameter yang ditetapkan sebelum training. Mengubahnya mengubah shape bobot, sehingga checkpoint tidak bisa dimuat langsung. Memperbesar $d_{\text{head}}$ tidak mengatasi kompleksitas $O(n^2)$ terhadap panjang sequence.

---

## 5. Formulasi Matematis

### 5.1 Tabel simbol

| Simbol | Ukuran | Arti |
|---|---|---|
| $X$ | $n \times d_{\text{model}}$ | Input sequence |
| $W_i^Q, W_i^K$ | $d_{\text{model}} \times d_k$ | Projection Query dan Key untuk head $i$ |
| $W_i^V$ | $d_{\text{model}} \times d_v$ | Projection Value untuk head $i$ |
| $W^O$ | $h d_v \times d_{\text{model}}$ | Output projection |
| $Q_i, K_i$ | $n \times d_k$ | Query dan Key head $i$ |
| $V_i$ | $n \times d_v$ | Value head $i$ |
| $h$ | skalar | Jumlah head |
| $h_{kv}$ | skalar | Jumlah key/value head |
| $L$ | skalar | Jumlah layer |
| $b$ | skalar | Byte per elemen |

### 5.2 Head dimension standar

$$
d_k = d_v = \frac{d_{\text{model}}}{h}
$$

- **Cara membaca:** "d-k sama dengan d-v sama dengan d-model dibagi h."
- **Intuisi:** lebar representasi dibagi rata ke semua head.
- **Syarat:** konvensi standar; $d_{\text{model}}$ harus habis dibagi $h$. Tidak berlaku bila `head_dim` ditetapkan terpisah.
- **Peran:** menjaga biaya tetap setara saat $h$ diubah.

### 5.3 Multi-head attention

$$
Q_i = X W_i^Q, \quad K_i = X W_i^K, \quad V_i = X W_i^V
$$

$$
\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i
$$

$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\, W^O
$$

- **Cara membaca:** "head ke-i adalah softmax dari Q-i kali K-i transpose dibagi akar d-k, lalu dikalikan V-i. Semua head digabung dan dikalikan W-O."
- **Intuisi:** cocokkan pertanyaan dengan label, ubah skor menjadi bobot, ambil rata-rata berbobot dari isi.
- **Syarat:** ditulis untuk self-attention. Pada cross-attention, $Q$ berasal dari satu sequence sedangkan $K$ dan $V$ dari sequence lain.
- **Peran:** $d_k$ menentukan ukuran ruang pencocokan, $d_v$ ukuran informasi yang dibawa.

### 5.4 Mengapa dibagi $\sqrt{d_k}$

Asumsikan komponen $q_j$ dan $k_j$ saling independen, bermean 0 dan bervariansi 1.[^vaswani2017]

$$
s = \sum_{j=1}^{d_k} q_j k_j
$$

Untuk tiap suku, $\mathbb{E}[q_j k_j] = 0$ dan $\text{Var}(q_j k_j) = \mathbb{E}[q_j^2]\,\mathbb{E}[k_j^2] = 1$. Karena suku-sukunya independen:

$$
\text{Var}(s) = d_k, \qquad \text{Var}\!\left(\frac{s}{\sqrt{d_k}}\right) = 1
$$

- **Cara membaca:** "variansi skor sama dengan d-k; setelah dibagi akar d-k, variansinya satu."
- **Simbol:** $s$ skor mentah, $\mathbb{E}$ expected value, $\text{Var}$ variance.
- **Intuisi:** makin panjang vector, makin banyak suku yang dijumlahkan, makin lebar sebaran skor. Softmax menjadi sangat tajam dan gradient mengecil.
- **Syarat:** asumsi independensi adalah idealisasi (kira-kira pada initialization), tidak dijamin pada model terlatih.
- **Peran:** membuat skala logit relatif stabil untuk berbagai $d_k$.

### 5.5 Jumlah parameter (tanpa bias)

$$
P = \underbrace{d_{\text{model}} h d_k}_{W^Q} + \underbrace{d_{\text{model}} h d_k}_{W^K} + \underbrace{d_{\text{model}} h d_v}_{W^V} + \underbrace{h d_v d_{\text{model}}}_{W^O} = 2\, d_{\text{model}}\, h\,(d_k + d_v)
$$

- **Cara membaca:** "P sama dengan dua kali d-model kali h kali jumlah d-k dan d-v."
- **Kasus standar** ($h d_k = h d_v = d_{\text{model}}$): $P = 4 d_{\text{model}}^2$, tidak bergantung pada $h$.
- **Syarat:** MHA penuh tanpa bias. Dengan bias, tambahkan panjang output tiap projection.
- **Peran:** menunjukkan biaya memisahkan `head_dim` dari $d_{\text{model}}/h$.

### 5.6 Komputasi (multiply-accumulate, MAC)

$$
C \approx \underbrace{2 n\, d_{\text{model}} h d_k + 2 n\, d_{\text{model}} h d_v}_{\text{empat projection}} + \underbrace{n^2 h d_k}_{QK^\top} + \underbrace{n^2 h d_v}_{AV}
$$

- **Cara membaca:** "biaya kira-kira sama dengan biaya projection yang linear terhadap n, ditambah biaya attention yang kuadratik terhadap n."
- **Syarat:** dense attention, training atau pemrosesan penuh sequence; softmax, scaling, dan normalisasi diabaikan.
- **Peran:** pada $h d_k$ tetap, mengubah $h$ tidak mengubah suku utama.

### 5.7 Memori KV cache

$$
M_{KV} = 2 \cdot L \cdot h_{kv} \cdot d_{\text{head}} \cdot n \cdot b
$$

- **Cara membaca:** "memori cache sama dengan dua kali L kali h-k-v kali d-head kali n kali b."
- **Intuisi:** angka 2 untuk Key dan Value, yang disimpan agar tidak dihitung ulang saat generasi autoregressive.
- **Syarat:** satu sequence ($B = 1$), $d_k = d_v$, seluruh token disimpan, tanpa kompresi atau sliding window. Untuk batch, kalikan $B$.
- **Peran:** menjelaskan mengapa GQA menghemat memori.

---

## 6. Diagram dan Penjelasan Visual

Diagram arsitektur, sequence, dan MHA/GQA/MQA sudah disajikan pada bagian 4. Dua diagram berikut merangkum aspek desain.

### 6.1 Pembagian dimensi standar

```mermaid
flowchart TB
    D["Hasil projection: 512 komponen"] --> H1["Head 1: 64"]
    D --> H2["Head 2: 64"]
    D --> H3["Head 3 sampai 7: masing-masing 64"]
    D --> H8["Head 8: 64"]
```

Yang dibagi adalah 512 komponen **hasil projection**, bukan 512 komponen embedding mentah.

### 6.2 Alur pengambilan keputusan desain

```mermaid
flowchart TD
    S["Tentukan d_model"] --> C{"Memakai pretrained checkpoint?"}
    C -->|Ya| F["Ikuti head_dim pada config"]
    C -->|Tidak| T["Mulai dari kandidat 64 atau 128"]
    T --> V{"h = d_model / head_dim bulat?"}
    V -->|Ya| R{"Memakai RoPE?"}
    V -->|Tidak| D["Ubah kandidat atau<br/>tetapkan head_dim terpisah"]
    D --> R
    R -->|Ya| E["Pastikan dimensi rotasi genap"]
    R -->|Tidak| B["Benchmark kualitas, memori, latency"]
    E --> B
```

Angka 64 dan 128 adalah titik awal yang umum dipakai, bukan aturan teoretis.

### 6.3 Ilustrasi teks: efek scaling

```text
Tanpa scaling, d_k besar :  bobot = [0.999 | 0.000 | 0.000]  -> hampir one-hot
Dengan scaling           :  bobot = [0.58  | 0.21  | 0.21 ]  -> masih dapat belajar
```

Angka di atas hanya ilustrasi.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

### 7.1 Contoh 1: forward pass kecil

**Pengaturan:** $n = 3$, $d_{\text{model}} = 4$, $h = 2$, sehingga $d_k = d_v = 2$.

$$
X = \begin{bmatrix} 1 & 0 & 1 & 1 \\ 0 & 1 & 1 & 0 \\ 1 & 1 & 0 & 1 \end{bmatrix}
$$

Agar mudah dihitung manual, projection dipilih sederhana: head 1 mengambil komponen 1–2, head 2 mengambil komponen 3–4, dan $W^O = I$. Pada model nyata, semua bobot dipelajari. Perhitungan dilakukan untuk query token 1.

**Head 1:** $q = [1, 0]$; keys dan values: $[1,0], [0,1], [1,1]$.

| Langkah | Token 1 | Token 2 | Token 3 |
|---|---|---|---|
| Dot product | 1 | 0 | 1 |
| Dibagi $\sqrt{2}$ | 0.7071 | 0 | 0.7071 |
| Exponential | 2.0281 | 1.0000 | 2.0281 |
| Softmax (jumlah 5.0562) | 0.4011 | 0.1978 | 0.4011 |

$$
\text{head}_1 = 0.4011[1,0] + 0.1978[0,1] + 0.4011[1,1] = [0.8022,\; 0.5989]
$$

**Head 2:** $q = [1, 1]$; keys dan values: $[1,1], [1,0], [0,1]$.

| Langkah | Token 1 | Token 2 | Token 3 |
|---|---|---|---|
| Dot product | 2 | 1 | 1 |
| Dibagi $\sqrt{2}$ | 1.4142 | 0.7071 | 0.7071 |
| Exponential | 4.1133 | 2.0281 | 2.0281 |
| Softmax (jumlah 8.1695) | 0.5035 | 0.2483 | 0.2483 |

$$
\text{head}_2 = [0.5035 + 0.2483,\; 0.5035 + 0.2483] \approx [0.7517,\; 0.7517]
$$

**Hasil:**

$$
\text{output}_1 \approx [0.8022,\; 0.5989,\; 0.7517,\; 0.7517]
$$

**Interpretasi:** head 1 memberi bobot sama pada token 1 dan 3, sedangkan head 2 paling memperhatikan token 1. Satu token yang sama menghasilkan dua pola attention berbeda.

### 7.2 Contoh 2: efek $d_k$ pada softmax

Ambil $d_k = 64$, sehingga standard deviation skor mentah $\sqrt{64} = 8$. Bandingkan dua logit yang berselisih satu standard deviation.

| Kondisi | Logit | Probabilitas terbesar $p$ | $p(1-p)$ |
|---|---|---|---|
| Tanpa scaling | $[8, 0]$ | 0.99966 | 0.000335 |
| Dengan scaling | $[1, 0]$ | 0.7311 | 0.1966 |

Turunan softmax dua kelas terhadap logit sebanding dengan $p(1-p)$. Pada contoh ini, gradient dengan scaling sekitar 587 kali lebih besar.

### 7.3 Contoh 3: parameter

| Konfigurasi | $d_{\text{model}}$ | $h$ | $d_{\text{head}}$ | Parameter QKVO |
|---|---|---|---|---|
| Transformer base | 512 | 8 | 64 | $2 \cdot 512 \cdot 8 \cdot 128 = 1{,}048{,}576$ |
| Bergaya Gemma 7B | 3072 | 16 | 256 | $2 \cdot 3072 \cdot 16 \cdot 512 = 50{,}331{,}648$ |
| Hipotetis, $d_{\text{model}}/h$ | 3072 | 16 | 192 | $2 \cdot 3072 \cdot 16 \cdot 384 = 37{,}748{,}736$ |

Angka per layer attention. `head_dim` 256 memerlukan $4/3$ kali parameter dibanding 192.

### 7.4 Contoh 4: komputasi

Untuk $n = 1024$, $d_{\text{model}} = 512$, $h d_k = h d_v = 512$:

| Komponen | Perhitungan | MAC |
|---|---|---|
| Empat projection | $4 \cdot 1024 \cdot 512^2$ | 1,073,741,824 |
| $QK^\top$ | $1024^2 \cdot 512$ | 536,870,912 |
| $AV$ | $1024^2 \cdot 512$ | 536,870,912 |
| **Total** | | **2,147,483,648** |

Total ini sama untuk $h = 1, 8,$ atau $16$. Namun jumlah elemen attention weights adalah $h n^2$: sekitar 1 juta untuk $h=1$ dan 8,4 juta untuk $h=8$.

### 7.5 Contoh 5: KV cache

Konfigurasi bergaya Llama 3 8B:[^llama3] $L = 32$, $d_{\text{head}} = 128$, $n = 8192$, FP16 ($b = 2$).

$$
M_{GQA} = 2 \cdot 32 \cdot 8 \cdot 128 \cdot 8192 \cdot 2 = 1{,}073{,}741{,}824 \text{ byte} = 1 \text{ GiB}
$$

Dengan MHA penuh ($h_{kv} = 32$), memorinya **4 GiB**. Penghematan 4 kali berasal dari berkurangnya KV head, sementara $d_{\text{head}}$ tetap.

### 7.6 Ilustrasi konseptual

Bayangkan tim penelaah dokumen dengan anggaran kerja tetap. Delapan orang dengan catatan pendek dapat menyoroti delapan hal. Satu orang dengan catatan panjang lebih mendalam, tetapi hanya punya satu fokus. Analogi ini terbatas: head tidak diberi tugas secara eksplisit.

---

## 8. Ringkasan dan Poin Utama

```mermaid
flowchart LR
    HD["Head dimension"] --> Q["Kapasitas pencocokan"]
    HD --> SC["Scaling 1 / akar d_k"]
    HD --> P["Parameter bersama h"]
    HD --> M["KV cache bersama h_kv"]
    P --> T["Trade-off desain"]
    Q --> T
    M --> T
    SC --> TR["Stabilitas training"]
```

1. Head dimension adalah **lebar** vector di dalam satu head.
2. $d_{\text{head}} = d_{\text{model}}/h$ adalah konvensi, bukan keharusan.
3. Pada konvensi tersebut, parameter dan MAC utama tidak bergantung pada $h$.
4. Faktor $1/\sqrt{d_k}$ menormalkan variansi skor di bawah asumsi idealisasi.
5. Terlalu banyak head sempit atau terlalu sedikit head lebar sama-sama dapat merugikan.
6. Memori KV cache sebanding dengan $h_{kv} \cdot d_{\text{head}}$.

---

## 9. Quick Reference Card

> [!tip] Definisi inti
> **Head dimension** = panjang vector Q/K ($d_k$) dan V ($d_v$) pada satu head.

| Kebutuhan | Rumus |
|---|---|
| Dimensi standar | $d_{\text{head}} = d_{\text{model}}/h$ |
| Inner dimension | $d_{\text{inner}} = h\, d_{\text{head}}$ |
| Attention | $\text{softmax}(QK^\top/\sqrt{d_k})\,V$ |
| Variansi skor | $\text{Var}(q \cdot k) = d_k$ (asumsi i.i.d., mean 0, variansi 1) |
| Parameter | $2\, d_{\text{model}}\, h\,(d_k + d_v)$ |
| Kasus standar | $4\, d_{\text{model}}^2$ |
| MAC attention | $n^2 h (d_k + d_v)$ |
| KV cache | $2 L\, h_{kv}\, d_{\text{head}}\, n\, b$ |

| Parameter | Nama di kode | Fungsi |
|---|---|---|
| $d_{\text{model}}$ | `hidden_size`, `embed_dim` | Lebar representasi |
| $h$ | `num_attention_heads`, `num_heads` | Jumlah query head |
| $h_{kv}$ | `num_key_value_heads` | Jumlah KV head |
| $d_{\text{head}}$ | `head_dim` | Lebar per head |

**Proses:** project, split, score, scale, mask, softmax, weighted sum, concat, output projection.

**Varian:** MHA ($h_{kv} = h$), GQA ($1 < h_{kv} < h$), MQA ($h_{kv} = 1$).

**Prinsip:** baca `head_dim` dari config model; jangan selalu menghitungnya dari `hidden_size // num_heads`.

---

## 10. Asesmen Pengetahuan

**Soal 1 (konseptual).** Mengapa menambah $h$ dari 1 menjadi 8 dengan $d_{\text{head}} = d_{\text{model}}/h$ tidak menaikkan parameter Q, K, V, O? Apakah seluruh biaya benar-benar tetap sama?

**Soal 2 (numerik).** Untuk $d_{\text{model}} = 768$ dan $h = 12$: (a) hitung $d_{\text{head}}$ standar; (b) hitung parameter tanpa bias; (c) hitung parameter bila `head_dim` $= 96$ dan bandingkan.

**Soal 3 (analitis dan numerik).** Dengan $d_k = 256$, berapa standard deviation skor mentah di bawah asumsi bagian 5.4? Bandingkan probabilitas softmax untuk logit yang berselisih satu standard deviation, dengan dan tanpa scaling.

**Soal 4 (numerik).** Model memiliki $L = 32$, $h = 32$, $h_{kv} = 8$, $d_{\text{head}} = 128$. Hitung KV cache FP16 untuk satu sequence 4096 token. Apa yang terjadi bila $d_{\text{head}}$ menjadi 64 dengan parameter lain tetap?

**Soal 5 (desain).** Seorang engineer membuat `nn.MultiheadAttention(embed_dim=512, num_heads=10)`. Apa masalahnya, dan berikan dua solusi beserta konsekuensinya.

---

## 11. Jawaban dan Pembahasan

### Jawaban 1

Total lebar $h \cdot d_{\text{head}}$ tetap $d_{\text{model}}$, sehingga $P = 4 d_{\text{model}}^2$ untuk kedua kasus. Suku MAC utama juga sama. Namun **tidak semua biaya** identik: attention weights berjumlah $h n^2$ sehingga memori dan operasi softmax naik, dan performa kernel aktual dapat berbeda.

### Jawaban 2

- (a) $d_{\text{head}} = 768 / 12 = 64$.
- (b) $P = 2 \cdot 768 \cdot 12 \cdot (64 + 64) = 2{,}359{,}296$.
- (c) $P = 2 \cdot 768 \cdot 12 \cdot (96 + 96) = 3{,}538{,}944$, yaitu 1,5 kali (b). Inner dimension menjadi 1152, lalu $W^O$ mengembalikannya ke 768.

### Jawaban 3

Standard deviation adalah $\sqrt{256} = 16$.

- Tanpa scaling, logit $[16, 0]$: $p = 1/(1 + e^{-16}) \approx 0.9999999$ dan $p(1-p) \approx 1.1 \times 10^{-7}$.
- Dengan scaling, logit $[1, 0]$: $p \approx 0.7311$ dan $p(1-p) \approx 0.1966$.

Tanpa scaling, softmax jenuh dan gradient melalui skor hampir hilang.

### Jawaban 4

$$
M = 2 \cdot 32 \cdot 8 \cdot 128 \cdot 4096 \cdot 2 = 536{,}870{,}912 \text{ byte} = 0.5 \text{ GiB}
$$

Dengan $d_{\text{head}} = 64$, memori menjadi 0,25 GiB. Ini bukan penghematan gratis: inner dimension dan shape bobot berubah, kualitas bisa turun, dan model perlu dilatih atau diadaptasi.

### Jawaban 5

$512 / 10 = 51.2$ bukan bilangan bulat, sedangkan modul ini mensyaratkan `embed_dim` habis dibagi `num_heads`.[^pytorch-mha]

- **Solusi A:** pakai `num_heads=8`, sehingga `head_dim` 64. Sederhana, tetapi jumlah head berubah.
- **Solusi B:** tulis attention sendiri dengan 10 head dan `head_dim` 52. Inner dimension 520, perlu $W^O$ berukuran $520 \times 512$, dan parameter sedikit bertambah. Nilai 52 genap sehingga cocok bila RoPE diterapkan pada seluruh head.

---

## Referensi

Sumber yang dicantumkan pada `sources` di frontmatter:

- Transformer asli, termasuk Table 3.[^vaswani2017]
- Head pruning dan analisis peran head.[^michel2019][^voita2019]
- MQA, GQA, dan RoPE.[^shazeer2019][^ainslie2023][^su2021]
- Konfigurasi model dan API.[^llama3][^hf-gemma][^pytorch-mha]
- Format dokumen.[^okf-spec]

[^vaswani2017]: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
[^michel2019]: [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650)
[^voita2019]: [Analyzing Multi-Head Self-Attention](https://arxiv.org/abs/1905.09418)
[^shazeer2019]: [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
[^ainslie2023]: [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
[^su2021]: [RoFormer](https://arxiv.org/abs/2104.09864)
[^llama3]: [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)
[^hf-gemma]: [Hugging Face Transformers: Gemma](https://huggingface.co/docs/transformers/model_doc/gemma)
[^pytorch-mha]: [PyTorch MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html)
[^okf-spec]: [Open Knowledge Format Specification v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md)