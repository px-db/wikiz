---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:swiglu
title: "SwiGLU"
description: Materi belajar SwiGLU dari fundamental hingga detail matematis, lengkap dengan contoh numerik, diagram, cheatsheet, dan asesmen.
type: Learning Material
tags: [deep-learning, feed-forward-network, transformer, activation-function, swiglu]
status: draft
generated: { by: claude/claude-sonnet-5-6, at: "2026-12-26" }
sources:
  - id: shazeer2020
    resource: https://arxiv.org/abs/2002.05202
    title: "Shazeer (2020), GLU Variants Improve Transformer"
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017), Attention Is All You Need"
  - id: dauphin2017
    resource: https://arxiv.org/abs/1612.08083
    title: "Dauphin et al. (2017), Language Modeling with Gated Convolutional Networks"
  - id: ramachandran2017
    resource: https://arxiv.org/abs/1710.05941
    title: "Ramachandran et al. (2017), Searching for Activation Functions"
  - id: elfwing2018
    resource: https://arxiv.org/abs/1702.03118
    title: "Elfwing et al. (2018), Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning"
  - id: hendrycks2016
    resource: https://arxiv.org/abs/1606.08415
    title: "Hendrycks and Gimpel (2016), Gaussian Error Linear Units"
  - id: chowdhery2022
    resource: https://arxiv.org/abs/2204.02311
    title: "Chowdhery et al. (2022), PaLM, Scaling Language Modeling with Pathways"
  - id: touvron2023
    resource: https://arxiv.org/abs/2302.13971
    title: "Touvron et al. (2023), LLaMA, Open and Efficient Foundation Language Models"
  - id: okfspec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format Specification v0.3"
---


# SwiGLU pada Feed Forward Neural Network

Bab: [Feed Forward Neural Network](./feed-forward-neural-network.md)

> [!abstract] Inti materi
> **SwiGLU** adalah lapisan *gated* untuk **Feed-Forward Network (FFN)**: satu proyeksi linear dilewatkan ke fungsi **Swish**, lalu dikalikan elemen demi elemen dengan proyeksi linear kedua.[^shazeer2020]

**Daftar isi**

1. [[#1. Prasyarat dan Fundamental]]
2. [[#2. Rumusan Masalah dan Motivasi]]
3. [[#3. Definisi dan Konsep Inti]]
4. [[#4. Penjelasan Teknis]]
5. [[#5. Formulasi Matematis]]
6. [[#6. Diagram dan Penjelasan Visual]]
7. [[#7. Contoh Numerik dan Praktis]]
8. [[#8. Ringkasan dan Poin Kunci]]
9. [[#9. Cheatsheet]]
10. [[#10. Asesmen]]
11. [[#11. Jawaban dan Pembahasan]]
12. [[#12. Referensi]]

---

## 1. Prasyarat dan Fundamental

### 1.1 Vektor, matriks, dan transformasi linear

Sebuah token di dalam model bahasa direpresentasikan sebagai vektor $x \in \mathbb{R}^{1 \times d}$. **Transformasi linear** mengubah vektor itu dengan matriks bobot:

$$z = xW + b$$

Materi ini memakai konvensi **row vector** seperti paper asli SwiGLU. Setiap kolom $W$ menghasilkan satu neuron, yaitu *dot product* antara $x$ dan kolom tersebut.

### 1.2 Mengapa butuh non-linearitas

Dua lapisan linear berurutan tetap linear:

$$(xW_1)W_2 = x(W_1W_2)$$

Tanpa non-linearitas, menambah kedalaman di dalam FFN tidak menambah jenis fungsi yang dapat direpresentasikan. Karena itu FFN menyisipkan **activation function** di antara dua proyeksi.

### 1.3 Fungsi aktivasi prasyarat

| Fungsi | Definisi | Rentang | Sifat penting |
|---|---|---|---|
| **Sigmoid** | $\sigma(z) = 1/(1+e^{-z})$ | $(0, 1)$ | Mulus, saturasi di kedua ujung |
| **ReLU** | $\max(0, z)$ | $[0, \infty)$ | Gradien nol untuk $z<0$ |
| **GELU** | $z\,\Phi(z)$ | sekitar $[-0.17, \infty)$ | $\Phi$ adalah CDF normal standar[^hendrycks2016] |
| **SiLU / Swish-1** | $z\,\sigma(z)$ | sekitar $[-0.278, \infty)$ | Mulus dan non-monoton[^elfwing2018] [^ramachandran2017] |

### 1.4 Position-wise FFN pada Transformer

Satu blok Transformer berisi **self-attention** (mencampur informasi antar token) dan **FFN** (memproses setiap token secara independen dengan bobot yang sama).[^vaswani2017] FFN klasik memperlebar dimensi dari $d$ ke $d_{ff}$ (umumnya $4d$), menerapkan ReLU, lalu mengecilkannya kembali.

### 1.5 Operasi Hadamard dan gating

**Hadamard product** $\odot$ mengalikan dua vektor per elemen:

$$[a_1, a_2] \odot [b_1, b_2] = [a_1 b_1,\; a_2 b_2]$$

**Gating** berarti satu sinyal mengatur seberapa besar sinyal lain diteruskan. SwiGLU dibangun tepat di atas operasi ini.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah

FFN harus melakukan transformasi fitur yang ekspresif dengan anggaran parameter dan komputasi terbatas. Pada FFN dengan $d_{ff}=4d$, bobot FFN berjumlah $8d^2$ per layer, sehingga merupakan bagian besar dari parameter sebuah Transformer.

### 2.2 Keterbatasan pendekatan konvensional

1. **Satu jalur untuk dua tugas.** Pada FFN biasa, pre-activation yang sama menentukan *apakah* sebuah neuron aktif sekaligus *nilai* yang diteruskan.
2. **Interaksi fitur bersifat tidak langsung.** Setiap hidden unit adalah fungsi satu kombinasi linear dari input. Perkalian antar dua fitur hanya bisa dihampiri.
3. **Dying ReLU.** Unit ReLU dengan pre-activation negatif untuk semua data tidak menerima gradien, sehingga bisa berhenti belajar.
4. **Titik tidak terdiferensialkan.** Turunan ReLU melompat di $z=0$.

### 2.3 Gagasan solusi

Pisahkan menjadi dua jalur: jalur **gate** yang non-linear dan jalur **value** yang linear, lalu kalikan keduanya. Gagasan gating berasal dari **Gated Linear Unit (GLU)**.[^dauphin2017] Shazeer mengganti sigmoid pada GLU dengan fungsi lain, salah satunya Swish, dan mengujinya pada FFN Transformer.[^shazeer2020]

> [!warning] Status ilmiah
> Keunggulan SwiGLU terutama merupakan **temuan empiris**. Shazeer secara eksplisit tidak menawarkan penjelasan mengapa arsitektur ini bekerja.[^shazeer2020] Penjelasan intuitif pada materi ini adalah interpretasi, bukan teorema.

### 2.4 Signifikansi praktis

SwiGLU dipakai pada keluarga model seperti PaLM[^chowdhery2022] dan LLaMA.[^touvron2023] Aplikasinya meliputi model bahasa untuk percakapan, penerjemahan, peringkasan, dan pembuatan kode.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi

**Swish** dengan parameter $\beta$:

$$\text{Swish}_\beta(z) = z\,\sigma(\beta z)$$

**SwiGLU** (*Swish-Gated Linear Unit*):

$$\text{SwiGLU}(x) = \text{Swish}_\beta(xW + b) \odot (xV + c)$$

**FFN SwiGLU** (tanpa bias, $\beta = 1$):

$$\text{FFN}_{\text{SwiGLU}}(x) = \big(\text{Swish}_1(xW) \odot xV\big)\,W_2$$

Ketiga definisi mengikuti Shazeer.[^shazeer2020]

### 3.2 Terminologi

| Istilah | Arti |
|---|---|
| **Gate branch** | Jalur $xW$ yang dilewatkan ke Swish |
| **Value branch** (*up projection*) | Jalur linear $xV$ |
| **Down projection** | Matriks $W_2$ yang mengembalikan dimensi ke $d$ |
| **Hidden dimension** $h$ | Lebar kedua jalur di tengah FFN |
| **Pre-activation** | Hasil proyeksi linear sebelum fungsi aktivasi |

### 3.3 Konsep yang sering tertukar

| Konsep | Bentuk | Fungsi aktivasi atau lapisan? |
|---|---|---|
| **SiLU / Swish-1** | $z\,\sigma(z)$ | Fungsi aktivasi per elemen, tanpa parameter |
| **Swish-$\beta$** | $z\,\sigma(\beta z)$ | Fungsi aktivasi, $\beta$ tetap atau dipelajari |
| **GLU** | $\sigma(xW) \odot xV$ | Lapisan berparameter |
| **GEGLU** | $\text{GELU}(xW) \odot xV$ | Lapisan berparameter |
| **ReGLU** | $\max(0, xW) \odot xV$ | Lapisan berparameter |
| **Bilinear** | $xW \odot xV$ | Lapisan tanpa aktivasi |
| **SwiGLU** | $\text{Swish}_\beta(xW) \odot xV$ | Lapisan berparameter |

> [!important] Tiga hal yang perlu diluruskan
> 1. SwiGLU **bukan** sekadar fungsi aktivasi skalar. Ia memiliki matriks bobot sendiri.
> 2. Nilai gate Swish **tidak** terbatas di $(0,1)$. Ia bisa negatif atau lebih dari 1, sehingga dapat membalik tanda atau memperkuat value.
> 3. SwiGLU **bukan** mekanisme attention. Ia tidak mencampur informasi antar token.

---

## 4. Penjelasan Teknis

### 4.1 Alur forward pass

1. **Gate projection:** $g = xW$, dari $d$ ke $h$.
2. **Value projection:** $v = xV$, dari $d$ ke $h$.
3. **Aktivasi gate:** $s = \text{SiLU}(g)$.
4. **Modulasi:** $m = s \odot v$.
5. **Down projection:** $y = mW_2$, dari $h$ ke $d$.

Langkah 1 dan 2 independen sehingga dapat dihitung paralel.

### 4.2 Peran tiap komponen

- **$W$** mempelajari kondisi kontekstual: kapan sebuah kanal perlu diperkuat, dilemahkan, atau dibalik.
- **$V$** mempelajari kandidat isi informasi.
- **$\odot$** menggabungkan keduanya menjadi interaksi multiplikatif.
- **$W_2$** menggabungkan $h$ kanal termodulasi menjadi output berdimensi $d$.

Pembagian "kondisi" dan "isi" ini adalah **interpretasi**. Secara matematis, model bebas memakai kedua jalur dengan cara apa pun yang menurunkan loss.

### 4.3 Perilaku gate

| Kondisi $g$ | $\text{SiLU}(g)$ | Efek pada value |
|---|---|---|
| $g \ll 0$ | mendekati $0$ dari sisi negatif | Hampir tertutup |
| $g \approx -1.278$ | sekitar $-0.278$ (minimum) | Diredam dan dibalik tanda |
| $g = 0$ | $0$ | Tertutup |
| $g \gg 0$ | mendekati $g$ | Mendekati perkalian bilinear $g \cdot v$ |

### 4.4 Pengaruh parameter beta

- $\beta = 0$: $\text{Swish}_0(z) = z/2$, sehingga SwiGLU menjadi Bilinear berskala $1/2$.
- $\beta = 1$: SiLU, pilihan yang lazim.
- $\beta \to \infty$: mendekati ReLU, sehingga SwiGLU mendekati ReGLU.

### 4.5 Penyesuaian hidden dimension

SwiGLU memakai tiga matriks, sedangkan FFN biasa dua. Agar jumlah parameter dan komputasi setara, hidden dimension dikalikan $2/3$.[^shazeer2020] Jadi $4d$ menjadi $\tfrac{8}{3}d$.

Implementasi bergaya LLaMA juga membulatkan $h$ ke atas menjadi kelipatan tertentu (misalnya 256) demi efisiensi hardware.[^touvron2023]

### 4.6 Implementasi PyTorch

```python
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, multiple_of: int = 256):
        super().__init__()
        h = int(2 * (4 * d_model) / 3)
        h = multiple_of * ((h + multiple_of - 1) // multiple_of)
        self.gate = nn.Linear(d_model, h, bias=False)   # W
        self.value = nn.Linear(d_model, h, bias=False)  # V
        self.down = nn.Linear(h, d_model, bias=False)   # W2

    def forward(self, x):  # x: (batch, seq_len, d_model)
        return self.down(F.silu(self.gate(x)) * self.value(x))
```

`nn.Linear` menyimpan bobot berbentuk `(out, in)`, yaitu transpose dari notasi $W$ di materi ini. Hasil komputasinya sama.

### 4.7 Asumsi, kelebihan, dan keterbatasan

**Asumsi perbandingan yang adil:** FFN pembanding disetarakan parameter dan FLOPs-nya, serta protokol training sama.

**Kelebihan**

- Interaksi multiplikatif eksplisit antar fitur.
- Mulus, karena SiLU terdiferensialkan tak hingga kali.
- Gradien dapat mengalir pada pre-activation negatif.
- Pada eksperimen T5, perplexity lebih baik daripada ReLU, GELU, dan Swish tanpa gating.[^shazeer2020]

**Keterbatasan**

- Tiga matriks bobot, dan perlu aktivasi antara berukuran $h$ untuk dua jalur.
- Sigmoid di dalam SiLU sedikit lebih mahal daripada ReLU, meski biaya FFN umumnya didominasi perkalian matriks.
- Untuk $h$ yang dikecilkan, jumlah kanal gating lebih sedikit daripada jumlah neuron FFN biasa.
- Keunggulannya tidak dijamin untuk semua data, arsitektur, atau skala.
- Dasar teoretisnya belum mapan.

### 4.8 Bukti empiris

Eksperimen Shazeer memakai T5 dengan $d_{model}=768$. Baseline memakai $d_{ff}=3072$, varian GLU memakai $d_{ff}=2048$. Metriknya *heldout log-perplexity* setelah 524.288 steps (lebih rendah lebih baik).[^shazeer2020]

| Varian FFN | Log-perplexity |
|---|---|
| ReLU (baseline) | 1.677 |
| GELU | 1.679 |
| Swish | 1.683 |
| GLU | 1.663 |
| Bilinear | 1.648 |
| ReGLU | 1.645 |
| **SwiGLU** | **1.636** |
| GEGLU | 1.633 |

GEGLU sedikit lebih baik daripada SwiGLU pada metrik ini, dan peringkat pada benchmark fine-tuning berbeda-beda antar tugas. Jadi SwiGLU adalah pilihan yang sangat baik, bukan pemenang mutlak.

---

## 5. Formulasi Matematis

### 5.1 Daftar simbol

| Simbol | Ukuran | Arti |
|---|---|---|
| $x$ | $1 \times d$ | Vektor input satu token |
| $d$ | skalar | Dimensi model |
| $h$ | skalar | Hidden dimension FFN |
| $W$ | $d \times h$ | Bobot gate |
| $V$ | $d \times h$ | Bobot value |
| $W_2$ | $h \times d$ | Bobot down projection |
| $b, c$ | $1 \times h$ | Bias (sering dihilangkan) |
| $g, v, s, m$ | $1 \times h$ | Pre-gate, value, gate, hasil modulasi |
| $y$ | $1 \times d$ | Output FFN |
| $\sigma$ | fungsi | Sigmoid |
| $\beta$ | skalar | Parameter ketajaman Swish |
| $\odot$ | operasi | Hadamard product |
| $L$ | skalar | Loss |
| $\delta_a$ | seukuran $a$ | Gradien $\partial L / \partial a$ |

### 5.2 Swish

$$\text{Swish}_\beta(z) = \frac{z}{1 + e^{-\beta z}}$$

- **Cara membaca:** "Swish beta dari z sama dengan z dibagi satu tambah e pangkat minus beta z."
- **Intuisi:** input dikalikan "tingkat keterbukaannya sendiri".
- **Syarat:** berlaku untuk semua $z$ real. Sifat mendekati ReLU berlaku pada limit $\beta \to \infty$.
- **Peran:** menghasilkan sinyal gate.

### 5.3 Turunan SiLU

Dengan $\sigma'(z) = \sigma(z)(1-\sigma(z))$ dan aturan perkalian:

$$\text{SiLU}'(z) = \sigma(z) + z\,\sigma(z)\big(1-\sigma(z)\big)$$

- **Cara membaca:** "Turunan SiLU sama dengan sigmoid z ditambah z kali sigmoid z kali satu minus sigmoid z."
- **Intuisi:** suku pertama adalah efek input langsung, suku kedua adalah efek perubahan bukaan gate.
- **Syarat:** $\beta = 1$.
- **Peran:** menentukan gradien yang sampai ke $W$. Di $z=0$ nilainya $0.5$. Untuk $z<-1.278$ nilainya negatif, konsekuensi sifat non-monoton.

### 5.4 SwiGLU per komponen

$$m_j = \text{SiLU}\Big(\sum_{i=1}^{d} x_i W_{ij}\Big) \cdot \Big(\sum_{k=1}^{d} x_k V_{kj}\Big), \qquad j = 1, \dots, h$$

- **Cara membaca:** "m ke-j sama dengan SiLU dari jumlah x-i kali W-ij, dikali jumlah x-k kali V-kj."
- **Simbol:** $i, k$ adalah indeks dimensi input, $j$ indeks kanal hidden.
- **Intuisi:** setiap kanal adalah hasil kali dua "pandangan" berbeda terhadap input yang sama.
- **Syarat:** tanpa bias, $\beta=1$.
- **Peran:** inti komputasi SwiGLU.

### 5.5 Forward pass lengkap

$$y = \big(\text{SiLU}(xW) \odot (xV)\big)\,W_2$$

- **Cara membaca:** "y sama dengan SiLU x W, Hadamard x V, lalu dikali W dua."
- **Hubungan variabel:** $W$ dan $V$ menentukan interaksi, $W_2$ menentukan campuran akhir.
- **Intuisi:** perluas, saring, lalu padatkan.
- **Syarat:** dimensi harus sesuai tabel simbol.

Untuk $g$ di sekitar nol, ekspansi Taylor memberikan $\text{SiLU}(g) \approx \tfrac{g}{2} + \tfrac{g^2}{4}$, sehingga $m \approx \tfrac{1}{2}\,g \odot v$. Ini menunjukkan SwiGLU mengandung interaksi orde dua antar fitur input. Aproksimasi hanya valid untuk $\lvert g \rvert$ kecil.

### 5.6 Backward pass

$$\delta_m = \delta_y W_2^{\top}$$
$$\delta_v = \delta_m \odot \text{SiLU}(g)$$
$$\delta_g = \delta_m \odot v \odot \text{SiLU}'(g)$$
$$\nabla_W L = x^{\top}\delta_g, \quad \nabla_V L = x^{\top}\delta_v, \quad \nabla_{W_2} L = m^{\top}\delta_y$$

- **Cara membaca:** "Gradien value dikendalikan oleh gate, sedangkan gradien gate dikendalikan oleh value."
- **Simbol:** $\delta_a$ adalah gradien loss terhadap $a$, $\top$ berarti transpose.
- **Intuisi:** kedua jalur saling mengatur proses belajar satu sama lain.
- **Syarat:** satu contoh token. Untuk batch, gradien dijumlahkan atau dirata-ratakan sesuai definisi loss.
- **Peran:** dasar training $W$, $V$, dan $W_2$.

### 5.7 Jumlah parameter

$$P_{\text{ReLU}} = 2\,d\,d_{ff}, \qquad P_{\text{SwiGLU}} = 3\,d\,h$$

Menyamakan keduanya:

$$3dh = 2d\,d_{ff} \;\Rightarrow\; h = \tfrac{2}{3}\,d_{ff}$$

- **Cara membaca:** "h sama dengan dua per tiga d-ff."
- **Intuisi:** tiga matriks yang lebih ramping setara dengan dua matriks yang lebih lebar.
- **Syarat:** tanpa bias. Pembulatan $h$ menimbulkan selisih kecil.
- **Peran:** menjaga perbandingan tetap adil. Jumlah *multiply-accumulate* perkalian matriks per token juga sama dengan $P$.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Posisi SwiGLU dalam blok Transformer

```mermaid
flowchart TD
    A["Input token"] --> N1["Normalization"]
    N1 --> B["Self-Attention"]
    B --> C(("+"))
    A -->|residual| C
    C --> N2["Normalization"]
    N2 --> D["SwiGLU FFN"]
    D --> E(("+"))
    C -->|residual| E
    E --> F["Output blok"]
```

Diagram menunjukkan susunan *pre-norm*. SwiGLU hanya menggantikan isi FFN, sedangkan attention, normalization, dan residual connection tidak berubah.

### 6.2 Arsitektur internal

```mermaid
flowchart LR
    X["x (d)"] --> W["Gate: xW (h)"]
    X --> V["Value: xV (h)"]
    W --> S["SiLU (h)"]
    S --> M(("⊙"))
    V --> M
    M --> D["Down: mW2"]
    D --> Y["y (d)"]
```

Input bercabang menjadi dua jalur berdimensi $h$. Keduanya bertemu pada $\odot$, lalu dipadatkan kembali ke dimensi $d$.

### 6.3 Perbandingan dengan FFN ReLU

```mermaid
flowchart TB
    subgraph R["FFN ReLU, dua matriks"]
        direction LR
        r1["x"] --> r2["W1"] --> r3["ReLU"] --> r4["W2"] --> r5["y"]
    end
    subgraph S["FFN SwiGLU, tiga matriks"]
        direction LR
        s1["x"] --> s2["W"] --> s3["SiLU"] --> s4(("⊙"))
        s1 --> s6["V"] --> s4
        s4 --> s5["W2"] --> s7["y"]
    end
```

Perbedaan utamanya adalah jalur $V$ yang linear.

### 6.4 Silsilah konsep

```mermaid
flowchart LR
    A["GLU (gate sigmoid)"] --> C["SwiGLU"]
    B["Swish / SiLU"] --> C
    T["Transformer FFN"] --> C
    A --> G["GEGLU"]
    A --> R["ReGLU"]
```

SwiGLU adalah pertemuan struktur GLU, fungsi Swish, dan posisi FFN pada Transformer.

### 6.5 Aliran gradien

```mermaid
flowchart RL
    L["Loss"] --> Y["delta y"]
    Y --> M["delta m"]
    M -->|"dikali SiLU(g)"| V["delta v"]
    M -->|"dikali v dan SiLU'(g)"| G["delta g"]
    V --> WV["Gradien V"]
    G --> WG["Gradien W"]
    Y --> W2["Gradien W2"]
```

Pada $\odot$, gradien untuk satu jalur diskalakan oleh nilai dari jalur lainnya.

---

## 7. Contoh Numerik dan Praktis

### 7.1 Forward pass lengkap

Ambil $d=2$, $h=3$, tanpa bias. Angka dipilih kecil untuk ilustrasi.

$$x = [1,\; 2], \quad W = \begin{bmatrix}1 & -1 & 0.5\\ 0.5 & 0 & -1\end{bmatrix}, \quad V = \begin{bmatrix}0.5 & 1 & 2\\ 0.25 & 0.5 & -0.5\end{bmatrix}, \quad W_2 = \begin{bmatrix}1 & 0\\ 0 & 1\\ 1 & -1\end{bmatrix}$$

**Langkah 1, gate projection**

$$g = xW = [1(1)+2(0.5),\; 1(-1)+2(0),\; 1(0.5)+2(-1)] = [2,\; -1,\; -1.5]$$

**Langkah 2, value projection**

$$v = xV = [1(0.5)+2(0.25),\; 1(1)+2(0.5),\; 1(2)+2(-0.5)] = [1,\; 2,\; 1]$$

**Langkah 3, SiLU**

| $g_j$ | $\sigma(g_j)$ | $s_j = g_j\,\sigma(g_j)$ |
|---|---|---|
| $2$ | $0.880797$ | $1.761594$ |
| $-1$ | $0.268941$ | $-0.268941$ |
| $-1.5$ | $0.182426$ | $-0.273638$ |

**Langkah 4, modulasi**

$$m = s \odot v = [1.761594,\; -0.537883,\; -0.273638]$$

**Langkah 5, down projection**

$$y_1 = 1.761594 + (-0.273638) = 1.487956$$
$$y_2 = -0.537883 - (-0.273638) = -0.264244$$
$$y \approx [1.4880,\; -0.2642]$$

**Interpretasi:** kanal 1 terbuka kuat dan memperbesar value. Kanal 2 dan 3 memiliki gate negatif kecil, sehingga value diredam dan dibalik tandanya.

### 7.2 Pembanding dengan ReLU

Dengan $W_1 = W$ dan $W_2$ yang sama:

$$\text{ReLU}(g) = [2,\; 0,\; 0] \;\Rightarrow\; y_{\text{ReLU}} = [2,\; 0]$$

Dua kanal negatif hilang sepenuhnya pada ReLU, sedangkan SwiGLU masih membawa informasi dari keduanya. Contoh ini menggambarkan mekanisme, bukan membuktikan keunggulan akurasi.

### 7.3 Gradien pada kanal kedua

Kanal kedua memiliki $g=-1$, $v=2$. Misalkan $\delta_{m,2} = 1$.

$$\text{SiLU}'(-1) = 0.268941 + (-1)(0.268941)(0.731059) \approx 0.072329$$

$$\delta_{v,2} = 1 \times (-0.268941) = -0.268941$$
$$\delta_{g,2} = 1 \times 2 \times 0.072329 = 0.144659$$

Walaupun $g$ negatif, kedua jalur tetap menerima gradien. Pada ReLU, gradien pre-activation untuk kasus ini nol.

### 7.4 Jumlah parameter pada d = 4096

1. FFN ReLU dengan $d_{ff} = 16384$: $P = 2 \times 4096 \times 16384 = 134{,}217{,}728$.
2. $h$ awal: $\lfloor 2 \times 16384 / 3 \rfloor = 10922$.
3. Dibulatkan ke kelipatan 256: $43 \times 256 = 11008$.
4. FFN SwiGLU: $P = 3 \times 4096 \times 11008 = 135{,}266{,}304$.
5. Selisih: $1{,}048{,}576$ parameter, sekitar $+0.78\%$.

Pada setup Shazeer ($d=768$), $2 \times 768 \times 3072 = 3 \times 768 \times 2048 = 4{,}718{,}592$, tepat sama.[^shazeer2020]

### 7.5 Analogi

Bayangkan meja mixing audio. Jalur value adalah sumber suara di setiap kanal, sedangkan jalur gate adalah operator yang mengatur fader berdasarkan isi lagu. Bedanya dengan fader biasa, gate SwiGLU juga bisa bernilai negatif (membalik fase) atau lebih dari 1 (menguatkan).

### 7.6 Skenario praktis

Saat model memproses kata "bank", representasi token sesudah attention sudah memuat konteks. Di dalam FFN, gate dapat memperkuat kanal yang relevan dengan "keuangan" dan meredam kanal "tepi sungai". Ini ilustrasi konseptual, karena kanal pada model nyata tidak selalu punya makna yang bisa ditafsirkan.

---

## 8. Ringkasan dan Poin Kunci

1. FFN memproses tiap token dan membutuhkan non-linearitas.
2. SwiGLU memisahkan komputasi menjadi jalur gate dan jalur value.
3. Perkalian kedua jalur menghasilkan interaksi multiplikatif antar fitur.
4. SiLU memberi kurva mulus dan gradien pada daerah negatif.
5. Tiga matriks diimbangi dengan $h \approx \tfrac{2}{3} d_{ff}$.
6. Keunggulannya terbukti secara empiris pada setup tertentu, sedangkan teorinya masih diteliti.

**Keterkaitan konsep:** GLU menyediakan struktur, Swish menyediakan fungsi gate, penyesuaian $h$ menjaga anggaran, dan FFN Transformer menjadi tempat penerapannya.

---

## 9. Cheatsheet

> [!tip] Rumus utama
> $$\text{SiLU}(z) = z\,\sigma(z)$$
> $$\text{SiLU}'(z) = \sigma(z) + z\,\sigma(z)(1-\sigma(z))$$
> $$y = \big(\text{SiLU}(xW) \odot xV\big)W_2$$
> $$h = \tfrac{2}{3}\,d_{ff} \approx \tfrac{8}{3}\,d, \qquad P = 3dh$$

| Item | Ringkasan |
|---|---|
| **SwiGLU** | GLU dengan gate Swish |
| **Gate** | $\text{SiLU}(xW)$, tidak terbatas di $(0,1)$ |
| **Value** | $xV$, linear |
| **Output** | $mW_2$, dimensi $d$ |
| $x, d$ | Input dan dimensinya |
| $h$ | Hidden dimension |
| $W, V, W_2$ | Gate, value, down projection |
| $\beta$ | 0 linear, 1 SiLU, tak hingga ReLU |
| $\odot$ | Perkalian per elemen |
| `multiple_of` | Pembulatan $h$ untuk hardware |
| Nilai khas SiLU | $\text{SiLU}(0)=0$, $\text{SiLU}'(0)=0.5$, minimum $\approx -0.278$ |

**Algoritma:** proyeksikan dua kali, aktifkan gate, kalikan per elemen, proyeksikan turun.

**Prinsip:** bandingkan arsitektur pada anggaran parameter dan komputasi yang setara.

---

## 10. Asesmen

**Soal 1 (konseptual).** Jelaskan perbedaan antara SiLU dan SwiGLU. Mengapa keduanya tidak boleh disamakan?

**Soal 2 (numerik).** Diketahui $g = xW = [0,\; 3]$ dan $v = xV = [5,\; -2]$. Hitung $m = \text{SiLU}(g) \odot v$.

**Soal 3 (numerik).** Untuk $d = 2048$, $d_{ff}$ awal $= 4d$, dan `multiple_of` $= 256$, tentukan $h$, jumlah parameter SwiGLU FFN, dan selisih persentasenya terhadap FFN ReLU.

**Soal 4 (analitis).** Pada satu kanal, $g=0$, $v=4$, dan $\delta_m = 1$. Hitung $\delta_g$ dan $\delta_v$. Apa artinya bila output kanal tersebut nol?

**Soal 5 (analitis).** Sebuah eksperimen mengganti FFN ReLU ($d_{ff}=4d$) dengan SwiGLU ($h=4d$), memperoleh loss lebih rendah, lalu menyimpulkan "fungsi gating pasti lebih unggul". Evaluasi kesimpulan ini.

---

## 11. Jawaban dan Pembahasan

### Jawaban 1

SiLU adalah fungsi skalar $z\,\sigma(z)$ tanpa parameter yang dipelajari. SwiGLU adalah lapisan dengan dua proyeksi berbeda, $W$ dan $V$, yang hasilnya digabung: $\text{SiLU}(xW) \odot xV$. Pada SiLU, pengali gate dan nilai berasal dari $z$ yang sama. Pada SwiGLU, keduanya dapat dipelajari secara terpisah.

### Jawaban 2

- $\text{SiLU}(0) = 0 \times 0.5 = 0$, sehingga $m_1 = 0 \times 5 = 0$.
- $\text{SiLU}(3) = 3 \times 0.952574 = 2.857722$, sehingga $m_2 = 2.857722 \times (-2) = -5.715445$.

Hasil: $m \approx [0,\; -5.7154]$. Kanal kedua menunjukkan gate yang lebih dari 1 memperkuat value.

### Jawaban 3

- $d_{ff} = 8192$ dan $\lfloor 2 \times 8192 / 3 \rfloor = 5461$.
- Kelipatan 256 di atasnya: $22 \times 256 = 5632$.
- $P_{\text{SwiGLU}} = 3 \times 2048 \times 5632 = 34{,}603{,}008$.
- $P_{\text{ReLU}} = 2 \times 2048 \times 8192 = 33{,}554{,}432$.
- Selisih $= 1{,}048{,}576$, yaitu $+3.125\%$.

Selisih muncul karena pembulatan ke atas.

### Jawaban 4

- $\delta_g = \delta_m \cdot v \cdot \text{SiLU}'(0) = 1 \times 4 \times 0.5 = 2$.
- $\delta_v = \delta_m \cdot \text{SiLU}(0) = 0$.

Output kanal nol, tetapi gate tetap menerima gradien dan bisa membuka kembali. Jalur value tidak mendapat gradien dari kanal ini pada contoh tersebut.

### Jawaban 5

Kesimpulan tidak sah. Dengan $h=4d$, SwiGLU memiliki $12d^2$ parameter, $50\%$ lebih banyak daripada $8d^2$. Perbaikan bisa berasal dari kapasitas tambahan. Perbandingan yang adil memakai $h \approx \tfrac{8}{3}d$, protokol training sama, dan beberapa *random seed*. Sekalipun demikian, hasilnya hanya berlaku untuk kondisi yang diuji, sehingga kata "pasti" tidak tepat.

---

## 12. Referensi

Daftar sumber beserta tautannya juga tercatat pada `sources` di frontmatter.

1. Shazeer, N. (2020). *GLU Variants Improve Transformer*. <https://arxiv.org/abs/2002.05202>
2. Vaswani, A. et al. (2017). *Attention Is All You Need*. <https://arxiv.org/abs/1706.03762>
3. Dauphin, Y. N. et al. (2017). *Language Modeling with Gated Convolutional Networks*. <https://arxiv.org/abs/1612.08083>
4. Ramachandran, P., Zoph, B., Le, Q. V. (2017). *Searching for Activation Functions*. <https://arxiv.org/abs/1710.05941>
5. Elfwing, S., Uchibe, E., Doya, K. (2018). *Sigmoid-Weighted Linear Units*. <https://arxiv.org/abs/1702.03118>
6. Hendrycks, D., Gimpel, K. (2016). *Gaussian Error Linear Units (GELUs)*. <https://arxiv.org/abs/1606.08415>
7. Chowdhery, A. et al. (2022). *PaLM*. <https://arxiv.org/abs/2204.02311>
8. Touvron, H. et al. (2023). *LLaMA*. <https://arxiv.org/abs/2302.13971>
9. *Open Knowledge Format Specification v0.3*. <https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md>

### Catatan kepatuhan format

> [!note] Batasan OKF dan Obsidian
> - Dokumen ini mengikuti OKF v0.3: frontmatter YAML dengan `type`, `sources`, dan atribusi klaim melalui footnote.[^okfspec]
> - OKF menetapkan body berupa CommonMark dengan tabel dan footnote GFM, serta menyarankan tidak bergantung pada ekstensi lain. LaTeX, Mermaid, callout, dan WikiLinks dipakai demi Obsidian, sehingga tampilannya tidak dijamin pada consumer OKF lain.
> - `[[WikiLinks]]` bukan link dalam graph OKF. Hubungan antar concept memakai link Markdown standar. Link ke bab Feed Forward Neural Network boleh belum ada targetnya.
> - `status: draft` dipakai karena materi belum diverifikasi manusia.

[^shazeer2020]: Shazeer (2020), GLU Variants Improve Transformer
[^vaswani2017]: Vaswani et al. (2017), Attention Is All You Need
[^dauphin2017]: Dauphin et al. (2017), Gated Convolutional Networks
[^ramachandran2017]: Ramachandran et al. (2017), Searching for Activation Functions
[^elfwing2018]: Elfwing et al. (2018), Sigmoid-Weighted Linear Units
[^hendrycks2016]: Hendrycks and Gimpel (2016), GELU
[^chowdhery2022]: Chowdhery et al. (2022), PaLM
[^touvron2023]: Touvron et al. (2023), LLaMA
[^okfspec]: Open Knowledge Format Specification v0.3