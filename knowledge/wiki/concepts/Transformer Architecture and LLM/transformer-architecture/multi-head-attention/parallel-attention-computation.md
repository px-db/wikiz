---
id: okf:concept:transformer-llm:transformer-architecture:multi-head-attention:parallel-attention-computation
type: Learning Material
title: Parallel Attention Computation
description: Cara menghitung banyak attention head secara paralel dengan operasi tensor, beserta biaya komputasi dan memorinya.
tags: [artificial-intelligence, transformer, multi-head-attention, parallel-computing]
status: draft
generated: { by: "claude/claude-sonnet-5-6", at: "2027-01-01T00:18:15Z" }
sources:
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: Vaswani et al., Attention Is All You Need (2017)
  - id: shoeybi2019
    resource: https://arxiv.org/abs/1909.08053
    title: Shoeybi et al., Megatron-LM (2019)
  - id: shazeer2019
    resource: https://arxiv.org/abs/1911.02150
    title: Shazeer, Fast Transformer Decoding - One Write-Head is All You Need (2019)
  - id: ainslie2023
    resource: https://arxiv.org/abs/2305.13245
    title: Ainslie et al., GQA (2023)
  - id: dao2022
    resource: https://arxiv.org/abs/2205.14135
    title: Dao et al., FlashAttention (2022)
  - id: michel2019
    resource: https://arxiv.org/abs/1905.10650
    title: Michel et al., Are Sixteen Heads Really Better than One? (2019)
  - id: pytorch-sdpa
    resource: https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html
    title: PyTorch documentation, scaled_dot_product_attention
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: Open Knowledge Format v0.3 Specification
---

# Parallel Attention Computation

**Bab:** Multi-Head Attention

> [!info] Navigasi
> [[#1. Pengetahuan Prasyarat dan Dasar|Prasyarat]] · [[#2. Problem Statement dan Motivasi|Motivasi]] · [[#3. Definisi dan Konsep Inti|Definisi]] · [[#4. Penjelasan Teknis|Teknis]] · [[#5. Formulasi Matematis|Matematika]] · [[#6. Diagram|Diagram]] · [[#7. Contoh Numerik dan Praktik|Contoh]] · [[#8. Ringkasan|Ringkasan]] · [[#9. Cheatsheet|Cheatsheet]] · [[#10. Asesmen|Asesmen]] · [[#11. Jawaban Asesmen|Jawaban]]

## 1. Pengetahuan Prasyarat dan Dasar

### 1.1 Konsep yang diperlukan

| Konsep | Penjelasan singkat | Peran dalam topik ini |
|---|---|---|
| Vector, matrix, tensor | Array berdimensi 1, 2, dan n | Seluruh representasi token disimpan sebagai tensor |
| Dot product | Jumlah hasil kali elemen dua vector | Mengukur kecocokan query dan key |
| Matrix multiplication | Bentuk $(m \times k)(k \times n) \to (m \times n)$ | Menghitung banyak dot product sekaligus |
| Batched matrix multiplication | Banyak matrix multiplication independen dalam satu operasi | Dasar paralelisme antar-head |
| Softmax | Mengubah skor menjadi bobot positif berjumlah 1 | Normalisasi attention score |
| Broadcasting | Perluasan dimensi berukuran 1 secara logis | Menerapkan satu mask ke semua head |
| Reshape dan transpose | Mengubah pengelompokan atau urutan dimensi | Memisahkan dan menggabungkan head |
| GPU (SIMD/SIMT) | Banyak unit hitung menjalankan instruksi sama pada data berbeda | Perangkat yang mengeksekusi paralelisme |
| MAC | *Multiply-accumulate*, satu perkalian dan satu penjumlahan (sekitar 2 FLOP) | Satuan biaya komputasi |

### 1.2 Pengulangan singkat: scaled dot-product attention

Setiap token memiliki tiga vector: **query** (apa yang dicari), **key** (ciri yang ditawarkan), dan **value** (informasi yang diambil). Skor query terhadap semua key dinormalisasi dengan softmax, lalu dipakai untuk merata-ratakan value.[^vaswani2017] Satu perhitungan semacam ini disebut satu **head**.

**Multi-head attention (MHA)** menjalankan $h$ head dengan projection berbeda, sehingga setiap head dapat mempelajari pola hubungan yang berbeda. Topik ini membahas cara menjalankan $h$ perhitungan tersebut secara efisien.

## 2. Problem Statement dan Motivasi

### 2.1 Masalah

Implementasi paling langsung adalah loop:

```text
untuk setiap head i = 1..h:
    proyeksikan X menjadi Q_i, K_i, V_i
    hitung attention_i
gabungkan semua hasil
```

Hasilnya benar, tetapi tidak efisien:

- Framework mengirim banyak operasi kecil ke GPU, sehingga muncul *dispatch overhead* berulang.
- Matrix kecil cenderung tidak mengisi unit komputasi GPU secara penuh.
- Head yang sebenarnya independen dijalankan berurutan.

### 2.2 Keterbatasan pendekatan sebelumnya

Pada Recurrent Neural Network (RNN), state langkah $t$ bergantung pada state langkah $t-1$, sehingga perhitungan sepanjang $N$ token memerlukan $O(N)$ langkah berurutan. Self-attention menghitung semua posisi dari input yang sudah tersedia dan hanya memerlukan $O(1)$ langkah berurutan pada tingkat layer, dengan biaya $O(N^2 d)$.[^vaswani2017]

### 2.3 Solusi dan signifikansi

Semua head digabung ke dalam satu tensor dengan dimensi tambahan untuk indeks head. Satu operasi batched kemudian menghitung semuanya. Teknik ini dipakai pada Transformer untuk penerjemahan mesin, Large Language Model (LLM), Vision Transformer, dan pemrosesan suara.

## 3. Definisi dan Konsep Inti

**Parallel attention computation** adalah evaluasi operasi attention dengan mengeksekusi bagian-bagian yang tidak saling bergantung secara bersamaan, tanpa mengubah fungsi matematis yang dihitung (di luar perbedaan pembulatan floating point).

### 3.1 Sumbu paralelisme

| Sumbu | Yang dikerjakan bersamaan | Batasan |
|---|---|---|
| Batch | Sequence yang berbeda | Memori |
| Head | Head yang berbeda dalam satu layer | Semua head selesai sebelum output projection |
| Posisi query | Baris attention matrix | Saat autoregressive generation, token baru belum diketahui |
| Elemen | Perkalian dalam dot product | Lebar hardware |

Layer Transformer yang ditumpuk **tetap berurutan** dalam satu forward pass, karena layer $\ell+1$ memerlukan output layer $\ell$.

### 3.2 Konsep yang sering tertukar

- **Paralel bukan berarti lebih sedikit FLOP.** Vektorisasi mengurangi waktu eksekusi (*wall-clock time*), bukan jumlah operasi aritmetika.
- **Multi-head bukan berarti multi-GPU.** Semua head lazimnya berjalan paralel di dalam satu GPU.
- **Tensor parallelism** membagi satu model (misalnya head) ke beberapa device, sedangkan **data parallelism** membagi batch dan mereplikasi model.
- **Causal mask tidak menghalangi paralelisme saat training.** Seluruh token target sudah tersedia, dan mask hanya mencegah aliran informasi dari masa depan.
- **MHA, MQA, GQA.** Pada MHA setiap head memiliki key dan value sendiri. Pada Multi-Query Attention (MQA) semua query head berbagi satu key/value head.[^shazeer2019] Pada Grouped-Query Attention (GQA) sekelompok query head berbagi satu key/value head.[^ainslie2023]

## 4. Penjelasan Teknis

### 4.1 Intuisi

Bayangkan delapan pemeriksa membaca dokumen yang sama, masing-masing mencari pola berbeda. Mereka tidak perlu saling menunggu. Hanya pada akhir, temuan mereka digabung.

### 4.2 Tahapan dan bentuk tensor

Gunakan $B$ = batch size, $N$ = panjang sequence, $d$ = $d_{model}$, $h$ = jumlah head, dan $d_k = d/h$.

| Tahap | Operasi | Bentuk hasil |
|---|---|---|
| 1. Input | $X$ | $(B, N, d)$ |
| 2. Fused projection | $Q = XW^Q$, serupa untuk $K$ dan $V$ | $(B, N, d)$ |
| 3. Split | reshape | $(B, N, h, d_k)$ |
| 4. Pindahkan sumbu head | transpose | $(B, h, N, d_k)$ |
| 5. Score | $QK^\top / \sqrt{d_k}$, lalu mask | $(B, h, N, N)$ |
| 6. Softmax | pada sumbu key (terakhir) | $(B, h, N, N)$ |
| 7. Weighted sum | bobot dikali $V$ | $(B, h, N, d_k)$ |
| 8. Merge | transpose, lalu reshape | $(B, N, d)$ |
| 9. Output projection | dikali $W^O$ | $(B, N, d)$ |

**Mengapa transpose perlu?** Batched matmul memperlakukan dua dimensi terakhir sebagai matrix dan dimensi sebelumnya sebagai batch. Dengan bentuk $(B,h,N,d_k)$, library melihat $B \times h$ masalah independen.

**Fused projection.** Alih-alih $h$ matrix kecil $W_i^Q \in \mathbb{R}^{d \times d_k}$, dipakai satu matrix $W^Q \in \mathbb{R}^{d \times d}$. Potongan kolom ke-$i$ dari hasilnya sama persis dengan projection head $i$.

**Merge.** Setelah transpose, tensor pada PyTorch umumnya tidak *contiguous*. Gunakan `.transpose(1, 2).contiguous().view(B, N, d)` atau `.reshape(B, N, d)`.

### 4.3 Bagaimana hardware memanfaatkannya

Matrix multiplication dipecah menjadi blok-blok yang dikerjakan banyak unit hitung sekaligus. Scheduler GPU menentukan pembagian nyatanya, sehingga "satu head satu core" **bukan** model yang benar. Operasi juga dapat dibatasi oleh kecepatan memindahkan data (*memory-bound*), bukan hanya oleh kemampuan berhitung.

**FlashAttention** menghitung attention yang eksak secara blok demi blok (*tiling*) dengan *online softmax*, sehingga matrix $N \times N$ tidak perlu ditulis utuh ke memori utama GPU. Memori tambahannya tumbuh linear terhadap $N$, tetapi FLOP tetap kuadratik.[^dao2022] PyTorch menyediakan `scaled_dot_product_attention` yang dapat memilih kernel teroptimasi seperti ini.[^pytorch-sdpa]

### 4.4 Paralelisme antar-device

Pada tensor parallelism gaya Megatron-LM, $p$ device masing-masing menyimpan $h/p$ head. Projection $Q,K,V$ dipartisi per kolom, output projection per baris, lalu hasil parsial dijumlahkan dengan **all-reduce**.[^shoeybi2019] Komunikasi ini membuat speedup tidak sempurna linear.

### 4.5 Inference autoregressive

Saat generation, token dibuat satu per satu. Untuk satu token baru, semua head tetap paralel, tetapi token berikutnya menunggu token saat ini. **KV cache** menyimpan key dan value lama agar tidak dihitung ulang. Setiap langkah hanya menghitung satu baris attention, dengan biaya attention $O(Nd)$ per layer. MQA dan GQA memperkecil cache tersebut.[^shazeer2019][^ainslie2023]

### 4.6 Asumsi, kelebihan, dan keterbatasan

**Asumsi** implementasi dasar: semua head berukuran sama, $d$ habis dibagi $h$, dan tensor muat di memori.

**Kelebihan:**

- Memanfaatkan kernel matrix multiplication yang sangat teroptimasi.
- Kode ringkas, dan satu mask dapat di-broadcast ke semua head.

**Keterbatasan:**

- Implementasi naif membutuhkan memori $O(BhN^2)$.
- Biaya komputasi tetap $O(N^2 d)$.
- Pembagian antar-device menambah komunikasi.
- Menambah head tidak otomatis menaikkan kualitas. Penelitian pruning menemukan banyak head dapat dibuang pada model yang diuji dengan dampak kecil.[^michel2019]

## 5. Formulasi Matematis

### 5.1 Fused projection

$$
XW^Q = X\,[\,W_1^Q \mid W_2^Q \mid \cdots \mid W_h^Q\,] = [\,XW_1^Q \mid XW_2^Q \mid \cdots \mid XW_h^Q\,]
$$

- **Cara baca:** "X dikali W-Q sama dengan gabungan kolom dari X dikali W-Q tiap head."
- **Intuisi:** satu perkalian besar sudah berisi semua projection kecil.
- **Syarat:** $W^Q$ disusun dari $W_i^Q$ secara horizontal, dan bias (jika ada) disusun dengan cara sama.
- **Peran:** membenarkan penggantian loop projection dengan satu operasi. Berlaku serupa untuk $K$ dan $V$.

### 5.2 Attention per head dan penggabungan

$$
H_i = \operatorname{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}} + M\right) V_i
$$

$$
\operatorname{MHA}(X) = \operatorname{Concat}(H_1, \ldots, H_h)\, W^O
$$

- **Cara baca:** "H-i adalah softmax dari Q-i kali K-i transpose dibagi akar d-k ditambah mask, lalu dikali V-i. Output MHA adalah gabungan semua H dikali W-O."
- **Intuisi:** setiap token mengambil rata-rata berbobot dari value, lalu $W^O$ mencampur temuan antar-head.
- **Syarat:** $M_{ts}=0$ jika posisi $s$ boleh dilihat oleh $t$, dan $-\infty$ jika tidak. Setiap baris harus punya minimal satu posisi yang boleh dilihat agar softmax terdefinisi.
- **Peran:** $H_i$ tidak bergantung pada $H_j$ untuk $i \neq j$. Inilah dasar matematis paralelisme antar-head.[^vaswani2017]

**Mengapa $\sqrt{d_k}$?** Jika komponen $q$ dan $k$ independen, ber-mean 0 dan bervarians 1, maka $\operatorname{Var}(q^\top k) = d_k$. Pembagian dengan $\sqrt{d_k}$ mengembalikan varians ke 1 dan mencegah softmax terlalu jenuh. Asumsi tersebut adalah idealisasi, bukan sifat yang dijamin selama training.

### 5.3 Bentuk tensor per elemen

$$
S_{b,i,t,s} = \frac{1}{\sqrt{d_k}} \sum_{m=1}^{d_k} Q_{b,i,t,m}\, K_{b,i,s,m}
$$

- **Cara baca:** "Skor pada batch b, head i, query t, key s adalah jumlah hasil kali komponen query dan key, dibagi akar d-k."
- **Intuisi:** indeks $b,i,t,s$ bebas, sehingga setiap elemen dapat dihitung independen.
- **Peran:** dalam notasi einsum ditulis `bhtm,bhsm->bhts`.

### 5.4 Biaya komputasi

Dengan $d_v = d_k = d/h$, tanpa bias, dan $B=1$:

$$
C_{MAC} = \underbrace{4Nd^2}_{\text{4 projection}} + \underbrace{N^2 d}_{QK^\top} + \underbrace{N^2 d}_{\text{bobot} \times V} = 4Nd^2 + 2N^2 d
$$

- **Cara baca:** "Jumlah MAC adalah empat N d kuadrat ditambah dua N kuadrat d."
- **Intuisi:** score semua head bernilai $h \cdot N^2 d_k = N^2 d$, sehingga $h$ saling menghapus.
- **Syarat:** softmax, scaling, dan mask diabaikan karena ordenya $O(hN^2)$.
- **Peran:** menunjukkan bahwa suku projection dominan untuk $N$ kecil, sedangkan suku attention dominan untuk $N > 2d$.

### 5.5 Kebutuhan memori

$$
M_{attn} = B\,h\,N^2\,b \qquad M_{KV} = 2\,L\,B\,N\,h_{kv}\,d_k\,b
$$

- **Cara baca:** "Memori bobot attention sama dengan B h N kuadrat b. Memori KV cache sama dengan dua L B N h-kv d-k b."
- **Intuisi:** bobot tumbuh kuadratik terhadap panjang sequence, cache tumbuh linear.
- **Syarat:** $M_{attn}$ berlaku untuk satu layer yang membentuk matrix bobot secara utuh. Angka 2 mewakili key dan value.

### 5.6 Work, depth, dan speedup

$$
T_p \le \frac{W}{p} + D \qquad S(p) = \frac{1}{(1-f) + f/p}
$$

- **Cara baca:** "Waktu dengan p prosesor paling besar W dibagi p ditambah D. Speedup sama dengan satu dibagi bagian serial ditambah bagian paralel dibagi p."
- **Intuisi:** $D$ (rantai dependensi terpanjang) membatasi percepatan walaupun prosesor tak terbatas.
- **Syarat:** batas pertama (Brent) memakai model ideal dengan greedy scheduling tanpa biaya komunikasi. Amdahl mengasumsikan ukuran masalah tetap.
- **Peran:** pada model ideal, depth satu attention layer adalah $O(\log N + \log d)$ karena penjumlahan dapat disusun sebagai pohon. RNN memerlukan depth yang tumbuh linear terhadap $N$.

### 5.7 Tabel simbol

| Simbol | Arti |
|---|---|
| $X$ | Input layer |
| $B, N, L$ | Batch size, panjang sequence, jumlah layer |
| $d$ atau $d_{model}$ | Dimensi representasi token |
| $h, h_{kv}$ | Jumlah query head dan key/value head |
| $d_k, d_v$ | Dimensi key/query dan value per head |
| $W_i^Q, W_i^K, W_i^V, W^O$ | Parameter projection yang dipelajari |
| $Q_i, K_i, V_i, H_i$ | Query, key, value, dan output head ke-$i$ |
| $M$ | Attention mask |
| $i, j$ | Indeks head |
| $t, s, m$ | Indeks query, key, dan komponen vector |
| $b$ | Byte per elemen; sebagai indeks, nomor batch |
| $S_{b,i,t,s}$ | Attention score sebelum softmax |
| $S(p)$ | Speedup dengan $p$ prosesor atau device |
| $f$ | Fraksi pekerjaan yang dapat diparalelkan |
| $W, D, T_p$ | Total work, depth, dan waktu paralel |

## 6. Diagram

### 6.1 Arsitektur paralel

```mermaid
flowchart TD
    X["Input X (B, N, d)"] --> QKV["Fused projection Q, K, V"]
    QKV --> SP["Split dan transpose (B, h, N, dk)"]
    SP --> H1["Head 1"]
    SP --> H2["Head 2"]
    SP --> Hh["Head h"]
    H1 --> C["Merge (B, N, d)"]
    H2 --> C
    Hh --> C
    C --> O["Output projection WO"]
```

Cabang head tidak memiliki panah satu sama lain, artinya tidak ada dependensi. Node **Merge** adalah titik sinkronisasi. Secara implementasi, cabang ini adalah satu dimensi tensor, bukan thread terpisah yang dibuat programmer.

### 6.2 Perbandingan MHA, GQA, dan MQA

```mermaid
flowchart LR
    subgraph MHA
        q1["Q1"] --> k1["KV1"]
        q2["Q2"] --> k2["KV2"]
        q3["Q3"] --> k3["KV3"]
        q4["Q4"] --> k4["KV4"]
    end
    subgraph GQA
        g1["Q1"] --> gA["KV A"]
        g2["Q2"] --> gA
        g3["Q3"] --> gB["KV B"]
        g4["Q4"] --> gB
    end
    subgraph MQA
        m1["Q1"] --> mk["KV tunggal"]
        m2["Q2"] --> mk
        m3["Q3"] --> mk
        m4["Q4"] --> mk
    end
```

Panah menunjukkan key/value yang dibaca setiap query head. Semakin banyak berbagi, semakin kecil KV cache.

### 6.3 Tensor parallelism pada dua device

```mermaid
sequenceDiagram
    participant A as GPU 0
    participant B as GPU 1
    Note over A,B: Input X tersedia di kedua GPU
    par Paralel
        A->>A: Hitung head 1 sampai h/2
    and
        B->>B: Hitung head h/2+1 sampai h
    end
    A->>A: Output projection parsial
    B->>B: Output projection parsial
    A->>B: All-reduce (kirim parsial)
    B->>A: All-reduce (kirim parsial)
    Note over A,B: Keduanya memiliki jumlah akhir
```

Dua panah all-reduce adalah representasi logis. Algoritma komunikasi sebenarnya bergantung pada library.

## 7. Contoh Numerik dan Praktik

### 7.1 Dua head, tiga token

Gunakan $N=3$, $d=4$, $h=2$, $d_k=2$. Sebagai **ilustrasi**, $W^Q=W^K=W^V=I$ (pada model nyata nilainya dipelajari).

$$
X=\begin{bmatrix}1&0&1&1\\0&1&1&0\\1&1&0&1\end{bmatrix},\qquad
W^O=\begin{bmatrix}1&0&0&0\\0&1&0&0\\1&0&1&0\\0&1&0&1\end{bmatrix}
$$

**Langkah 1, split.** Head 1 mengambil kolom 1-2, head 2 mengambil kolom 3-4. Di sini $Q_i=K_i=V_i$.

$$
Q_1=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\qquad Q_2=\begin{bmatrix}1&1\\1&0\\0&1\end{bmatrix}
$$

**Langkah 2, score** $Q_iK_i^\top$ (dua head dihitung bersamaan):

$$
Q_1K_1^\top=\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix},\qquad Q_2K_2^\top=\begin{bmatrix}2&1&1\\1&1&0\\1&0&1\end{bmatrix}
$$

**Langkah 3, scaling dan softmax.** Bagi dengan $\sqrt2\approx1.4142$. Untuk baris pertama head 1:

- Skor terskala: $[0.7071,\ 0,\ 0.7071]$
- Eksponensial: $[2.0281,\ 1,\ 2.0281]$, jumlah $5.0562$
- Bobot: $[0.4011,\ 0.1978,\ 0.4011]$

Seluruh bobot:

$$
A_1\approx\begin{bmatrix}.4011&.1978&.4011\\.1978&.4011&.4011\\.2483&.2483&.5035\end{bmatrix},\quad
A_2\approx\begin{bmatrix}.5035&.2483&.2483\\.4011&.4011&.1978\\.4011&.1978&.4011\end{bmatrix}
$$

**Langkah 4, weighted sum** $H_i=A_iV_i$. Contoh baris pertama head 1:

$$
.4011[1,0]+.1978[0,1]+.4011[1,1]=[.8022,\ .5989]
$$

$$
H_1\approx\begin{bmatrix}.8022&.5989\\.5989&.8022\\.7517&.7517\end{bmatrix},\quad
H_2\approx\begin{bmatrix}.7517&.7517\\.8022&.5989\\.5989&.8022\end{bmatrix}
$$

**Langkah 5, concat dan output projection.** Dengan $W^O$ ini, setiap baris menjadi $[c_1+c_3,\ c_2+c_4,\ c_3,\ c_4]$, dengan $c$ adalah baris hasil concat.

$$
Y\approx\begin{bmatrix}1.5540&1.3506&.7517&.7517\\1.4011&1.4011&.8022&.5989\\1.3506&1.5540&.5989&.8022\end{bmatrix}
$$

**Interpretasi:** dua kolom pertama memadukan informasi kedua head. Concat hanya menempelkan hasil, sedangkan pencampuran terjadi di $W^O$.

**Variasi causal mask.** Pada head 1, baris pertama menjadi $[1,0,0]$ dan baris kedua $\approx[.3302,.6698,0]$. Baris ketiga tidak berubah. Semua baris tetap dapat dihitung paralel.

### 7.2 Biaya komputasi

Untuk $d=512$, $h=8$, $N=100$:

- Projection: $4 \times 100 \times 512^2 = 104{,}857{,}600$ MAC
- Attention: $2 \times 100^2 \times 512 = 10{,}240{,}000$ MAC
- Total: $115{,}097{,}600$ MAC

Mengubah $h$ menjadi 16 (dengan $d_k=32$) menghasilkan total MAC yang sama.

### 7.3 Memori

**Bobot attention**, $B=8$, $h=32$, $N=4096$, FP16 ($b=2$):

$$
8\times32\times4096^2\times2 = 8{,}589{,}934{,}592 \text{ byte} = 8\text{ GiB per layer}
$$

**KV cache**, $L=32$, $B=1$, $N=8192$, $d_k=128$, FP16:

| Skema | Jumlah KV head | Memori |
|---|---|---|
| MHA | 32 | 4 GiB |
| GQA | 8 | 1 GiB |
| MQA | 1 | 128 MiB |

### 7.4 Speedup

Jika $f=0.95$ dan $p=8$:

$$
S(8)=\frac{1}{0.05+0.95/8}=\frac{1}{0.16875}\approx5.93
$$

Delapan device hanya memberi percepatan sekitar 5.93 kali. Nilai $f$ ini ilustratif, bukan hasil pengukuran.

### 7.5 Implementasi NumPy

NumPy memakai CPU. Kode ini menunjukkan struktur vektorisasi yang juga dipakai pada framework GPU.

```python
import numpy as np

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)   # stabilitas numerik
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def mha(X, Wq, Wk, Wv, Wo, h, causal=False):
    B, N, d = X.shape
    assert d % h == 0
    dk = d // h

    def split(T):                           # (B,N,d) -> (B,h,N,dk)
        return T.reshape(B, N, h, dk).transpose(0, 2, 1, 3)

    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)
    S = Q @ K.swapaxes(-1, -2) / np.sqrt(dk)   # (B,h,N,N)
    if causal:
        S = np.where(np.tril(np.ones((N, N), bool)), S, -np.inf)
    H = softmax(S) @ V                      # (B,h,N,dk)
    return H.transpose(0, 2, 1, 3).reshape(B, N, d) @ Wo

def mha_loop(X, Wq, Wk, Wv, Wo, h, causal=False):
    B, N, d = X.shape
    dk = d // h
    heads = []
    for i in range(h):
        c = slice(i * dk, (i + 1) * dk)
        Q, K, V = X @ Wq[:, c], X @ Wk[:, c], X @ Wv[:, c]
        S = Q @ K.swapaxes(-1, -2) / np.sqrt(dk)
        if causal:
            S = np.where(np.tril(np.ones((N, N), bool)), S, -np.inf)
        heads.append(softmax(S) @ V)
    return np.concatenate(heads, axis=-1) @ Wo

rng = np.random.default_rng(0)
X = rng.standard_normal((2, 5, 8))
W = [rng.standard_normal((8, 8)) for _ in range(4)]
for causal in (False, True):
    assert np.allclose(mha(X, *W, h=2, causal=causal),
                       mha_loop(X, *W, h=2, causal=causal))
print("Hasil vektorisasi sama dengan loop")
```

## 8. Ringkasan

1. Head dalam satu layer independen sampai tahap penggabungan.
2. Fused projection, reshape, dan transpose mengubah $h$ masalah kecil menjadi satu operasi batched.
3. Paralelisme menurunkan waktu, tidak menurunkan FLOP.
4. Attention penuh berbiaya kuadratik terhadap $N$. FlashAttention memperbaiki penggunaan memori, bukan orde FLOP.
5. Training memparalelkan posisi, sedangkan autoregressive generation berurutan antar-token.
6. MQA dan GQA memperkecil KV cache dengan berbagi key/value.
7. Pada multi-device, komunikasi membatasi speedup.

**Hubungan konsep:** independensi matematis memungkinkan batching, batching memungkinkan hardware bekerja paralel, lalu memori dan komunikasi menjadi batas praktisnya.

## 9. Cheatsheet

> [!summary] Rumus inti
> $$H_i=\operatorname{softmax}\!\left(\tfrac{Q_iK_i^\top}{\sqrt{d_k}}+M\right)V_i,\quad \operatorname{MHA}=\operatorname{Concat}(H_1,\ldots,H_h)W^O$$
> $$C_{MAC}=4Nd^2+2N^2d,\quad M_{attn}=BhN^2b,\quad M_{KV}=2LBNh_{kv}d_kb$$
> $$T_p\le W/p+D,\quad S(p)=\frac{1}{(1-f)+f/p}$$

**Alur:** project → split `(B,N,h,dk)` → transpose `(B,h,N,dk)` → score → mask → softmax → kali V → transpose → reshape → $W^O$.

| Istilah atau parameter | Fungsi |
|---|---|
| Head | Satu perhitungan attention dengan projection sendiri |
| $h$ | Jumlah head |
| $d_k=d/h$ | Dimensi per head |
| $h_{kv}$ | Jumlah KV head; $h$ = MHA, 1 = MQA, di antaranya = GQA |
| $N$ | Panjang sequence, penentu biaya kuadratik |
| $b$ | Byte per elemen (FP32 = 4, FP16/BF16 = 2) |
| $M$ | Mask untuk causal atau padding |
| KV cache | Simpanan key dan value saat generation |
| Tensor parallelism | Membagi komputasi model antar-device |

Simbol lain: lihat [[#5.7 Tabel simbol|tabel simbol]].

**Prinsip:** softmax pada sumbu key; transpose sebelum matmul; kembalikan urutan sumbu sebelum merge; periksa konvensi boolean mask dari library yang dipakai.[^pytorch-sdpa]

## 10. Asesmen

**1. (Konseptual)** Mengapa menjalankan 8 head secara paralel tidak membuat FLOP menjadi seperdelapan? Apa yang sebenarnya berkurang?

**2. (Analitis)** Seorang programmer menulis `Q.reshape(B, h, N, dk)` langsung dari tensor `(B, N, d)`. Bentuknya benar. Mengapa hasilnya salah?

**3. (Numerik)** Untuk $B=4$, $N=2048$, $d=1024$, $h=16$, FP32: tentukan $d_k$, bentuk $Q$, bentuk score, dan memori matrix bobot attention satu layer.

**4. (Analitis)** Mengapa semua posisi dapat diproses paralel saat training dengan causal mask, tetapi token tidak dapat dibangkitkan sekaligus pada autoregressive generation standar?

**5. (Numerik)** Model memiliki $L=24$, $h=16$, $d_k=64$, $N=4096$, $B=1$, FP16. Hitung KV cache untuk MHA dan GQA dengan $h_{kv}=4$.

## 11. Jawaban Asesmen

**1.** Setiap head bekerja pada dimensi $d/h$, dan total pekerjaan tetap $h\cdot N^2(d/h)=N^2d$. Paralelisme membagi pekerjaan ke lebih banyak unit pada waktu yang sama. Yang dapat berkurang adalah waktu eksekusi dan overhead, bukan jumlah operasi aritmetika. Besarnya percepatan bergantung pada hardware dan tidak harus 8 kali.

**2.** `reshape` hanya mengelompokkan ulang elemen menurut urutan memori logisnya, tanpa menukar sumbu. Akibatnya elemen dari token berbeda tercampur ke dalam "head" yang salah. Urutan yang benar: `reshape(B, N, h, dk)` lalu `transpose(1, 2)`. Error ini berbahaya karena tidak memunculkan exception.

**3.**
- $d_k = 1024/16 = 64$
- $Q$: $(4, 16, 2048, 64)$
- Score: $(4, 16, 2048, 2048)$
- Memori: $4\times16\times2048^2\times4 = 1{,}073{,}741{,}824$ byte $= 1$ GiB

**4.** Saat training, seluruh sequence sudah diketahui (pada teacher forcing), dan mask membatasi informasi yang boleh dilihat setiap posisi. Saat generation, input untuk langkah $t+1$ adalah token yang baru dipilih pada langkah $t$. Terdapat dependensi data, walaupun head di dalam tiap langkah tetap paralel.

**5.**
- MHA: $2\times24\times1\times4096\times16\times64\times2 = 402{,}653{,}184$ byte $= 384$ MiB
- GQA: $2\times24\times1\times4096\times4\times64\times2 = 100{,}663{,}296$ byte $= 96$ MiB

GQA menghemat cache 4 kali. Angka ini tidak mencakup bobot model atau aktivasi lain, dan tidak menjamin kualitas model sama.

## Catatan Kepatuhan Format

> [!warning] Batasan
> - Struktur bundle mengikuti OKF v0.3: frontmatter dengan `type`, `index.md` di root, link Markdown standar, dan footnote yang labelnya cocok dengan `sources[].id`.[^okf-spec]
> - LaTeX, Mermaid, callout, dan WikiLink adalah ekstensi di luar CommonMark/GFM. OKF menyarankan (SHOULD NOT) agar producer tidak bergantung padanya. Di sini ekstensi dipakai untuk memenuhi kebutuhan Obsidian, sehingga consumer OKF lain mungkin menampilkannya sebagai teks biasa.
> - WikiLink hanya dipakai untuk navigasi internal. OKF tidak menghitungnya sebagai link.
> - `status: draft` dan tidak adanya field `verified` menandakan materi ini belum ditinjau manusia.
> - Spesifikasi OKF dan dokumentasi PyTorch diperiksa saat penyusunan. Paper arXiv dikutip dari pengetahuan model dan tidak dibuka ulang, jadi periksa sebelum dipakai untuk sitasi akademik.

## Referensi

Buku pendamping untuk dasar paralelisme: T. H. Cormen dkk., *Introduction to Algorithms*, bab tentang parallel algorithms (tidak dibuka ulang saat penyusunan).

[^vaswani2017]: Vaswani, A. et al. (2017). *Attention Is All You Need*. https://arxiv.org/abs/1706.03762
[^shoeybi2019]: Shoeybi, M. et al. (2019). *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. https://arxiv.org/abs/1909.08053
[^shazeer2019]: Shazeer, N. (2019). *Fast Transformer Decoding: One Write-Head is All You Need*. https://arxiv.org/abs/1911.02150
[^ainslie2023]: Ainslie, J. et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. https://arxiv.org/abs/2305.13245
[^dao2022]: Dao, T. et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. https://arxiv.org/abs/2205.14135
[^michel2019]: Michel, P., Levy, O., & Neubig, G. (2019). *Are Sixteen Heads Really Better than One?* https://arxiv.org/abs/1905.10650
[^pytorch-sdpa]: PyTorch. *torch.nn.functional.scaled_dot_product_attention*. https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html
[^okf-spec]: Open Knowledge Format. *Specification v0.3*. https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md