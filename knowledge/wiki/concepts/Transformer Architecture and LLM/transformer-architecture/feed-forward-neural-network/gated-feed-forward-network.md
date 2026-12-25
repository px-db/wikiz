---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:gated-feed-forward-network
title: "Gated Feed Forward Network"
description: Materi akademik tentang FFN dengan mekanisme gating (GLU, GEGLU, SwiGLU, GDFN), dari prasyarat hingga asesmen.
type: concept
status: draft
confidence: 0.5
tags: [feed-forward-neural-network, gated-linear-unit, swiglu, transformer, deep-learning]
status: draft
generated: { by: anthropic/claude-sonnet-5-6, at: "2026-12-25T12:18:26Z" }
sources:
  - id: dauphin2017
    resource: https://proceedings.mlr.press/v70/dauphin17a.html
    title: Language Modeling with Gated Convolutional Networks
  - id: shazeer2020
    resource: https://arxiv.org/abs/2002.05202
    title: GLU Variants Improve Transformer
  - id: zamir2022
    resource: https://arxiv.org/abs/2111.09881
    title: "Restormer: Efficient Transformer for High-Resolution Image Restoration"
  - id: touvron2023
    resource: https://arxiv.org/abs/2302.13971
    title: "LLaMA: Open and Efficient Foundation Language Models"
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: Attention Is All You Need
  - id: hendrycks2016
    resource: https://arxiv.org/abs/1606.08415
    title: Gaussian Error Linear Units (GELUs)
  - id: ramachandran2017
    resource: https://arxiv.org/abs/1710.05941
    title: Searching for Activation Functions
  - id: liu2021
    resource: https://arxiv.org/abs/2105.08050
    title: Pay Attention to MLPs
  - id: srivastava2015
    resource: https://arxiv.org/abs/1505.00387
    title: Highway Networks
  - id: okfspec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: Open Knowledge Format (OKF) Specification v0.3
---


# Gated Feed Forward Network

Bab: [Feed Forward Neural Network](./feed-forward-neural-network.md)

> [!note] Cakupan istilah
> **Gated Feed Forward Network (Gated FFN)** bukan satu arsitektur tunggal. Istilah ini merujuk pada keluarga FFN yang mengalikan dua cabang representasi secara elemen demi elemen (*element-wise*). Fokus utama materi ini adalah FFN berbasis GLU pada Transformer[^shazeer2020], ditambah varian konvolusional GDFN[^zamir2022].

**Peta materi:** [[#1. Prasyarat dan Fundamental]] · [[#2. Masalah dan Motivasi]] · [[#3. Definisi dan Konsep Inti]] · [[#4. Penjelasan Teknis]] · [[#5. Formulasi Matematis]] · [[#6. Diagram]] · [[#7. Contoh Numerik]] · [[#8. Ringkasan]] · [[#9. Cheatsheet]] · [[#10. Asesmen]] · [[#11. Jawaban Asesmen]]

---

## 1. Prasyarat dan Fundamental

### 1.1 Vektor, matriks, dan proyeksi linear

Sebuah token, piksel, atau sampel direpresentasikan sebagai vektor $x \in \mathbb{R}^{d}$. **Proyeksi linear** (*linear projection*) $xW$, dengan $W \in \mathbb{R}^{d \times m}$, mengubah vektor berdimensi $d$ menjadi vektor berdimensi $m$. Setiap elemen keluarannya adalah kombinasi berbobot dari elemen masukan.

Materi ini memakai konvensi **vektor baris**: $x$ berukuran $1 \times d$ dan berada di kiri matriks bobot.

### 1.2 Hadamard product

Operasi $\odot$ mengalikan dua vektor berukuran sama elemen demi elemen:

$$[2,\;3] \odot [0.5,\;-1] = [1,\;-3]$$

Inilah operasi inti *gating*. Ia berbeda dari *dot product*, yang menghasilkan satu skalar.

### 1.3 Activation function

Tanpa fungsi non-linear, tumpukan lapisan linear tetap setara dengan satu lapisan linear, karena $(xW_1)W_2 = x(W_1W_2)$.

| Fungsi | Definisi | Rentang dan sifat |
|---|---|---|
| Sigmoid | $\sigma(a) = 1/(1+e^{-a})$ | $(0,1)$, halus |
| ReLU | $\max(0,a)$ | $[0,\infty)$, gradien nol untuk $a<0$ |
| GELU[^hendrycks2016] | $a\,\Phi(a)$ | Halus, dapat bernilai negatif kecil |
| Swish[^ramachandran2017] | $a\,\sigma(\beta a)$ | Halus, disebut SiLU bila $\beta = 1$ |

$\Phi$ adalah *cumulative distribution function* distribusi normal standar.

### 1.4 Feed Forward Network standar

*Feed Forward Network* (FFN) mengalirkan informasi satu arah tanpa koneksi berulang. Pada Transformer, *position-wise* FFN terdiri dari dua transformasi linear yang diselingi satu aktivasi, diterapkan dengan bobot yang sama pada setiap posisi[^vaswani2017]:

$$\mathrm{FFN}(x) = \phi(xW_1 + b_1)\,W_2 + b_2$$

Biasanya dimensi tersembunyi $d_{ff} = 4d$. Pola ini disebut *expand, activate, project*.

### 1.5 Gradient dan backpropagation

Jaringan dilatih dengan menghitung turunan *loss* terhadap setiap parameter memakai *chain rule*. Jika turunan lokal sering bernilai sangat kecil, sinyal belajar melemah di lapisan awal (*vanishing gradient*).

### 1.6 Kaitan dengan topik utama

| Prasyarat | Perannya pada Gated FFN |
|---|---|
| Proyeksi linear | Membentuk cabang *gate* dan cabang *value* |
| Hadamard product | Menggabungkan kedua cabang |
| Activation function | Membentuk sinyal *gate* |
| Gradient | Menjelaskan bagaimana kedua cabang saling memengaruhi saat belajar |

---

## 2. Masalah dan Motivasi

### 2.1 Masalah dasar

Pada FFN standar, setiap *hidden unit* dihitung sebagai $\phi(a_k)$, dengan $a_k$ satu kombinasi linear dari masukan. Besar kecilnya sinyal yang lolos ditentukan oleh **nilai itu sendiri**. Tidak ada jalur terpisah yang secara eksplisit belajar mengatur *seberapa banyak* suatu fitur diteruskan.

### 2.2 Mengapa keterbatasan itu ada

- Satu proyeksi harus merangkap dua tugas: menentukan isi fitur dan menentukan apakah fitur tersebut aktif.
- ReLU mematikan seluruh nilai negatif beserta gradiennya, sehingga sebagian unit dapat berhenti belajar (*dying ReLU*).
- Interaksi perkalian antarfitur hanya dapat didekati secara tidak langsung melalui penjumlahan dan aktivasi.

### 2.3 Jejak sejarah gagasan gating

1. **LSTM** memakai *gate* untuk mengatur aliran informasi antar *time step*.
2. **Highway Networks** membawa gagasan *gate* ke jaringan feed forward yang dalam[^srivastava2015].
3. **Gated Linear Unit (GLU)** diperkenalkan dalam model bahasa konvolusional. Penulisnya berargumen bahwa GLU mengurangi *vanishing gradient* karena menyediakan jalur linear bagi gradien, sambil tetap non-linear[^dauphin2017].
4. **Varian GLU pada FFN Transformer** (GEGLU, SwiGLU, dan lainnya) diuji oleh Shazeer[^shazeer2020].

### 2.4 Signifikansi praktis

Pada eksperimen T5 dengan jumlah parameter dan komputasi yang disamakan, GEGLU dan SwiGLU menghasilkan *log-perplexity* terbaik[^shazeer2020] (lebih rendah lebih baik):

| Varian | Log-perplexity (524.288 step) |
|---|---|
| ReLU (baseline) | 1.677 |
| GELU | 1.679 |
| GLU | 1.663 |
| Bilinear | 1.648 |
| ReGLU | 1.645 |
| SwiGLU | 1.636 |
| GEGLU | 1.633 |

Hasil *downstream task* pada studi yang sama lebih bercampur, sehingga keunggulan ini tidak boleh dianggap berlaku universal. Shazeer juga secara terbuka menyatakan tidak menawarkan penjelasan mengapa arsitektur tersebut bekerja.

Contoh penerapan: SwiGLU dipakai pada *large language model* LLaMA[^touvron2023], dan GDFN dipakai untuk *image restoration* pada Restormer[^zamir2022].

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi

> [!abstract] Gated Feed Forward Network
> Sublapisan feed forward yang membentuk dua proyeksi dari masukan yang sama, yaitu cabang **gate** (melewati fungsi aktivasi) dan cabang **value** (linear), mengalikan keduanya secara *element-wise*, lalu memproyeksikan hasilnya kembali ke dimensi keluaran.

### 3.2 Terminologi

| Istilah | Arti |
|---|---|
| *Gate branch* | Cabang yang menghasilkan sinyal pemodulasi |
| *Value branch* | Cabang linear yang membawa isi fitur |
| *Up projection* | Proyeksi dari $d$ ke dimensi tersembunyi |
| *Down projection* | Proyeksi kembali ke $d$ |
| *Expansion factor* | Rasio dimensi tersembunyi terhadap $d$ |
| GLU | Gate memakai sigmoid |
| GEGLU | Gate memakai GELU |
| SwiGLU | Gate memakai Swish atau SiLU |
| ReGLU | Gate memakai ReLU |
| Bilinear | Tanpa aktivasi pada kedua cabang |

### 3.3 Hal yang sering tertukar

| Konsep | Perbedaan utama |
|---|---|
| SwiGLU vs Swish | Swish adalah fungsi satu masukan. SwiGLU adalah lapisan dengan dua proyeksi yang dikalikan. |
| GLU vs Gated FFN | GLU adalah unit gating. Gated FFN berbasis GLU adalah unit tersebut ditambah *down projection*. |
| Gate GLU vs gate LSTM | LSTM mengatur *state* lintas waktu. GLU memodulasi fitur dalam satu lintasan *forward*. |
| Gated FFN vs Mixture of Experts | MoE memilih atau membobot beberapa sub-jaringan (*expert*). Gated FFN memodulasi kanal di dalam satu jaringan. |
| Gated FFN vs gMLP | *Spatial Gating Unit* pada gMLP mencampur informasi **antarposisi**[^liu2021]. SwiGLU FFN bekerja per posisi. |
| Gate vs probabilitas | Hanya gate sigmoid yang berada di $(0,1)$. Gate GELU, SiLU, atau ReLU dapat lebih dari 1, dan GELU serta SiLU dapat negatif. |

---

## 4. Penjelasan Teknis

### 4.1 Tingkat intuitif

Bayangkan sebuah *mixing console*. Cabang *value* adalah sinyal audio pada setiap kanal. Cabang *gate* adalah posisi *fader* setiap kanal. Bedanya, posisi *fader* di sini dihitung dari masukan itu sendiri, sehingga berubah untuk setiap token. Analogi ini terbatas, karena pada SwiGLU "fader" dapat bernilai negatif.

### 4.2 Komponen dan alur

1. **Gate projection:** $a = xW$. Menentukan bagaimana setiap kanal akan dimodulasi.
2. **Value projection:** $b = xV$. Membentuk isi fitur.
3. **Aktivasi gate:** $g = \phi(a)$.
4. **Modulasi:** $h = g \odot b$.
5. **Down projection:** $y = hW_2$. Mencampur kanal dan mengembalikan dimensi ke $d$.

Dalam blok Transformer modern, alur ini biasanya diapit normalisasi dan *residual connection*:

$$z_{out} = z + \mathrm{GatedFFN}(\mathrm{Norm}(z))$$

### 4.3 Interaksi multiplikatif

Pada varian Bilinear, $h_k = (x\cdot w_k)(x \cdot v_k)$, dengan $w_k$ dan $v_k$ kolom ke-$k$ dari $W$ dan $V$. Hasilnya adalah polinomial derajat dua terhadap $x$, sehingga memuat suku seperti $x_1x_2$. FFN ReLU satu lapisan bersifat *piecewise linear* dan hanya dapat **mengaproksimasi** suku tersebut.

> [!warning] Interpretasi
> Kemampuan interaksi multiplikatif sering dipakai untuk menjelaskan keberhasilan Gated FFN. Ini penjelasan yang masuk akal secara teoretis, bukan bukti bahwa itulah penyebab peningkatan performa empiris.

### 4.4 Aliran gradient

Karena $h_k = \phi(a_k)\,b_k$, turunan terhadap *value* adalah $\phi(a_k)$, dan turunan terhadap *gate* adalah $\phi'(a_k)\,b_k$. Jalur *value* bersifat linear, sehingga bila gate terbuka, gradien melewatinya tanpa turunan aktivasi tambahan. Inilah argumen Dauphin dkk.[^dauphin2017]

Jika $\phi(a_k) \approx 0$, gradien jalur *value* juga mengecil. Jadi gating **tidak** menghapus semua masalah gradien.

### 4.5 Kesetaraan jumlah parameter

FFN standar memiliki dua matriks bobot, sedangkan Gated FFN memiliki tiga. Agar adil, dimensi tersembunyi gated diperkecil menjadi $2/3$ kalinya[^shazeer2020]. Untuk $d_{ff}=4d$, diperoleh $d_g = 8d/3$. LLaMA memakai $\frac{2}{3}\cdot 4d$[^touvron2023].

Dalam praktik, $d_g$ sering dibulatkan ke kelipatan tertentu demi efisiensi perangkat keras. Ini keputusan implementasi, bukan bagian dari definisi matematis.

### 4.6 Implementasi ringkas (PyTorch)

```python
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_value = nn.Linear(d_model, d_hidden, bias=False)
        self.w_out = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x):  # x: (..., d_model)
        return self.w_out(F.silu(self.w_gate(x)) * self.w_value(x))
```

Banyak implementasi menghitung kedua cabang dengan satu `nn.Linear(d_model, 2 * d_hidden)` lalu membaginya dengan `chunk(2, dim=-1)`. Secara matematis keduanya setara.

### 4.7 Lanjutan: Gated-Dconv Feed-Forward Network (GDFN)

Restormer memproses *feature map* citra $X \in \mathbb{R}^{H \times W \times C}$. GDFN menambahkan *depth-wise convolution* $3 \times 3$ pada kedua cabang, sehingga setiap posisi memperoleh konteks spasial lokal[^zamir2022]:

$$\mathrm{Gating}(X) = \phi\big(W_d^{1}W_p^{1}(\mathrm{LN}(X))\big) \odot W_d^{2}W_p^{2}(\mathrm{LN}(X))$$

$$\hat{X} = W_p^{0}\,\mathrm{Gating}(X) + X$$

Di sini $W_p$ adalah konvolusi $1\times1$, $W_d$ adalah *depth-wise convolution*, $\phi$ adalah GELU, dan $\mathrm{LN}$ adalah *Layer Normalization*. Konfigurasi yang umum dirujuk memakai *expansion factor* $2.66$.

### 4.8 Asumsi, kelebihan, dan kekurangan

**Asumsi:** dimensi kedua cabang identik; pada *position-wise* FFN, pencampuran antarposisi ditangani komponen lain seperti *self-attention*.

| Kelebihan | Kekurangan |
|---|---|
| Modulasi fitur bergantung pada masukan | Tiga matriks bobot, bukan dua |
| Interaksi multiplikatif | Pada jumlah parameter sama, dimensi tersembunyi lebih kecil |
| Kualitas lebih baik pada eksperimen tertentu | Keunggulan bergantung tugas dan konfigurasi |
| Mudah diimplementasikan | Penjelasan teoretis keberhasilannya belum tuntas |

Jumlah parameter dan operasi yang sama **tidak menjamin** waktu eksekusi yang sama, karena akses memori dan kernel perangkat keras juga berpengaruh.

### 4.9 Kapan digunakan

- Blok FFN pada *decoder-only* atau *encoder-decoder* Transformer.
- *Vision Transformer* untuk restorasi citra, bila konteks lokal penting (GDFN).
- Sebagai kandidat dalam *ablation study*. Bandingkan dengan FFN standar pada anggaran parameter yang sama.

---

## 5. Formulasi Matematis

### 5.1 Persamaan umum

$$\mathrm{GatedFFN}(x) = \big(\phi(xW + b_W) \odot (xV + b_V)\big)W_2 + b_2$$

**Cara membaca:** "Gated FFN dari $x$ sama dengan phi dari $x$ kali $W$ ditambah bias, dikalikan secara Hadamard dengan $x$ kali $V$ ditambah bias, lalu hasilnya dikalikan $W_2$ dan ditambah bias keluaran."

| Simbol | Arti | Ukuran |
|---|---|---|
| $x$ | Vektor masukan | $1 \times d$ |
| $W$ | Bobot gate | $d \times d_g$ |
| $V$ | Bobot value | $d \times d_g$ |
| $W_2$ | Bobot keluaran | $d_g \times d$ |
| $b_W, b_V$ | Bias cabang | $1 \times d_g$ |
| $b_2$ | Bias keluaran | $1 \times d$ |
| $\phi$ | Fungsi aktivasi *element-wise* | skalar ke skalar |
| $\odot$ | Hadamard product | dua vektor $1\times d_g$ |

- **Hubungan antarvariabel:** setiap keluaran $y_j = \sum_{k=1}^{d_g} \phi(a_k)\,b_k\,(W_2)_{kj} + (b_2)_j$, dengan $a = xW+b_W$ dan $b = xV+b_V$.
- **Intuisi:** setiap kanal tersembunyi adalah isi ($b_k$) yang diskalakan oleh pengatur ($\phi(a_k)$).
- **Syarat berlaku:** ukuran matriks harus kompatibel. Persamaan ini adalah definisi, bukan teorema. Untuk pelatihan berbasis gradien, $\phi$ harus terdiferensialkan hampir di mana-mana.
- **Peran:** inti komputasi sublapisan. Bias sering dihilangkan pada model modern.

> [!note] Konvensi posisi gate
> Dauphin dkk. menulis cabang linear terlebih dahulu, lalu cabang sigmoid. Shazeer menulis cabang teraktivasi terlebih dahulu. Karena $\odot$ komutatif, keduanya setara.

### 5.2 Varian aktivasi

$$\mathrm{GLU}: \phi(a)=\sigma(a) \qquad \mathrm{ReGLU}: \phi(a)=\max(0,a)$$

$$\mathrm{GEGLU}: \phi(a)=a\,\Phi(a) \qquad \mathrm{SwiGLU}: \phi(a)=a\,\sigma(\beta a)$$

**Cara membaca SwiGLU:** "a dikali sigmoid dari beta a". Simbol $a$ adalah pra-aktivasi gate, dan $\beta$ adalah parameter kelandaian (umumnya $1$). Bila $\beta \to \infty$, Swish mendekati ReLU. Bila $\beta = 0$, Swish menjadi $a/2$, sehingga SwiGLU setara dengan setengah kali Bilinear.

Persamaan ini berlaku untuk setiap elemen $a \in \mathbb{R}$. Perannya adalah menentukan bentuk sinyal gate.

### 5.3 Turunan

Untuk satu kanal $h = \phi(a)\,b$:

$$\frac{\partial h}{\partial a} = \phi'(a)\,b, \qquad \frac{\partial h}{\partial b} = \phi(a)$$

Untuk SiLU ($\beta=1$):

$$\phi'(a) = \sigma(a)\big(1 + a\,(1-\sigma(a))\big)$$

**Cara membaca:** "turunan $h$ terhadap $a$ sama dengan phi aksen $a$ dikali $b$; turunan $h$ terhadap $b$ sama dengan phi $a$". $\phi'$ adalah turunan aktivasi. Intuisinya, kedua cabang saling menentukan besar sinyal belajar satu sama lain. Rumus ini berlaku di titik tempat $\phi$ terdiferensialkan, dan dipakai dalam *backpropagation*.

### 5.4 Jumlah parameter (tanpa bias)

$$N_{std} = 2\,d\,d_{ff}, \qquad N_{gated} = 3\,d\,d_g$$

$$N_{std} = N_{gated} \iff d_g = \tfrac{2}{3}d_{ff}$$

**Cara membaca:** "jumlah parameter standar sama dengan dua d d-ff; gated sama dengan tiga d d-g; keduanya sama jika dan hanya jika d-g adalah dua per tiga d-ff".

| Simbol | Arti |
|---|---|
| $N_{std}, N_{gated}$ | Jumlah bobot |
| $d$ | Dimensi model |
| $d_{ff}$ | Dimensi tersembunyi FFN standar |
| $d_g$ | Dimensi tersembunyi Gated FFN |

Berlaku untuk lapisan *dense* tanpa bias. Konvolusi pada GDFN menambah parameter tersendiri. Perannya adalah menjaga perbandingan antararsitektur tetap adil.

---

## 6. Diagram

### 6.1 FFN standar dan Gated FFN

```mermaid
flowchart TB
    subgraph S["FFN standar"]
        direction TB
        X1["x (d)"] --> U1["Linear W1: d ke d_ff"] --> A1["Aktivasi"] --> D1["Linear W2: d_ff ke d"] --> Y1["y (d)"]
    end
    subgraph G["Gated FFN"]
        direction TB
        X2["x (d)"] --> GW["Gate: xW"]
        X2 --> VV["Value: xV"]
        GW --> PHI["Aktivasi phi"]
        PHI --> M(("⊙"))
        VV --> M
        M --> D2["Linear W2: d_g ke d"] --> Y2["y (d)"]
    end
```

**Penjelasan:** FFN standar memiliki satu jalur. Gated FFN bercabang dua, lalu menyatu pada operasi $\odot$. Kedua cabang menerima masukan yang sama tetapi memiliki bobot berbeda.

### 6.2 Forward dan backward pass

```mermaid
sequenceDiagram
    participant X as Input
    participant G as Gate branch
    participant V as Value branch
    participant M as Hadamard
    participant O as Output projection
    X->>G: x
    X->>V: x
    G->>M: phi(a)
    V->>M: b
    M->>O: h
    O-->>M: gradien terhadap h
    M-->>G: gradien h dikali b dikali phi aksen
    M-->>V: gradien h dikali phi(a)
```

**Penjelasan:** garis penuh adalah *forward pass*. Garis putus-putus adalah *backward pass*. Gradien tiap cabang diskalakan oleh nilai dari cabang lainnya.

### 6.3 Posisi dalam blok Transformer (pre-norm)

```mermaid
flowchart TB
    IN["Input z"] --> N1["Norm"] --> ATT["Self-Attention"] --> P1(("+"))
    IN --> P1
    P1 --> N2["Norm"] --> FFN["Gated FFN"] --> P2(("+"))
    P1 --> P2
    P2 --> OUT["Output blok"]
```

**Penjelasan:** *self-attention* mencampur informasi antarposisi. Gated FFN mengolah setiap posisi secara independen. Simbol $+$ adalah *residual connection*.

### 6.4 Struktur GDFN

```mermaid
flowchart TB
    X["X (H x W x C)"] --> LN["LayerNorm"]
    LN --> P1["Conv 1x1"] --> D1["DWConv 3x3"] --> GE["GELU"] --> M(("⊙"))
    LN --> P2["Conv 1x1"] --> D2["DWConv 3x3"] --> M
    M --> PO["Conv 1x1 proyeksi keluar"] --> ADD(("+"))
    X --> ADD
    ADD --> Y["Output"]
```

**Penjelasan:** konvolusi $1\times1$ mencampur kanal, *depth-wise convolution* mengambil konteks spasial per kanal, lalu GELU pada salah satu cabang membentuk gate.

---

## 7. Contoh Numerik

Seluruh angka berikut adalah ilustrasi buatan agar mudah dihitung, bukan bobot model nyata. Bias diabaikan.

### 7.1 Data

$d=3$, $d_g=2$, $x = [1,\;2,\;-1]$

$$W=\begin{bmatrix}1&-0.5\\0.5&0\\0&1\end{bmatrix},\quad V=\begin{bmatrix}0.5&1\\1&0.5\\0.5&-1\end{bmatrix},\quad W_2=\begin{bmatrix}1&0&0.5\\0&1&-1\end{bmatrix}$$

### 7.2 Forward pass SwiGLU

**Langkah 1, gate projection:**

- $a_1 = (1)(1) + (2)(0.5) + (-1)(0) = 2$
- $a_2 = (1)(-0.5) + (2)(0) + (-1)(1) = -1.5$

**Langkah 2, value projection:**

- $b_1 = (1)(0.5) + (2)(1) + (-1)(0.5) = 2$
- $b_2 = (1)(1) + (2)(0.5) + (-1)(-1) = 3$

**Langkah 3, aktivasi SiLU:**

- $\sigma(2)=0.880797$, sehingga $g_1 = 2(0.880797) = 1.761594$
- $\sigma(-1.5)=0.182426$, sehingga $g_2 = -1.5(0.182426) = -0.273638$

**Langkah 4, modulasi:**

- $h_1 = 1.761594 \times 2 = 3.523188$
- $h_2 = -0.273638 \times 3 = -0.820915$

**Langkah 5, proyeksi keluar:**

- $y_1 = h_1 = 3.523188$
- $y_2 = h_2 = -0.820915$
- $y_3 = 0.5h_1 - h_2 = 1.761594 + 0.820915 = 2.582509$

**Hasil:** $y \approx [3.5232,\;-0.8209,\;2.5825]$

**Interpretasi:** kanal 1 diperkuat karena gate positif dan besar. Pada kanal 2, *value* bernilai $3$, tetapi gate kecil dan negatif, sehingga kontribusinya teredam sekaligus berbalik tanda.

### 7.3 Perbandingan varian pada bobot yang sama

| Varian | $g$ | $h$ | $y$ |
|---|---|---|---|
| GLU | $[0.8808,\;0.1824]$ | $[1.7616,\;0.5473]$ | $[1.7616,\;0.5473,\;0.3335]$ |
| ReGLU | $[2,\;0]$ | $[4,\;0]$ | $[4,\;0,\;2]$ |
| GEGLU | $[1.9545,\;-0.1002]$ | $[3.9090,\;-0.3006]$ | $[3.9090,\;-0.3006,\;2.2551]$ |
| SwiGLU | $[1.7616,\;-0.2736]$ | $[3.5232,\;-0.8209]$ | $[3.5232,\;-0.8209,\;2.5825]$ |

Perbedaan keluaran ini tidak menunjukkan varian mana yang lebih baik. Kualitas hanya dapat dinilai setelah pelatihan.

### 7.4 Gradient pada SwiGLU

Kanal 1 ($a=2$, $b=2$):

- $\phi'(2) = 0.880797\,(1 + 2 \times 0.119203) = 1.090784$
- $\partial h_1/\partial a_1 = 1.090784 \times 2 = 2.181569$
- $\partial h_1/\partial b_1 = 1.761594$

Kanal 2 ($a=-1.5$, $b=3$):

- $\phi'(-1.5) = 0.182426\,(1 - 1.5 \times 0.817574) = -0.041294$
- $\partial h_2/\partial a_2 = -0.041294 \times 3 = -0.123883$
- $\partial h_2/\partial b_2 = -0.273638$

Kanal yang gate-nya hampir tertutup menerima sinyal gradien jauh lebih kecil.

### 7.5 Menghitung parameter

Untuk $d=768$:

- FFN standar, $d_{ff}=3072$: $2 \times 768 \times 3072 = 4{,}718{,}592$
- Gated FFN, $d_g=2048$: $3 \times 768 \times 2048 = 4{,}718{,}592$

Jika $d_g$ tetap $3072$, jumlahnya menjadi $7{,}077{,}888$, atau $50\%$ lebih besar.

### 7.6 Skenario praktis

Pada restorasi foto yang terkena *noise*, sebagian kanal fitur dapat merepresentasikan tepi objek dan sebagian lain merepresentasikan bintik acak. GDFN dapat belajar meneruskan yang pertama dan meredam yang kedua berdasarkan lingkungan lokalnya. Ini ilustrasi konseptual. Kanal pada model nyata tidak selalu memiliki makna yang mudah diberi label.

---

## 8. Ringkasan

1. Gated FFN memisahkan **isi fitur** (*value*) dari **pengatur fitur** (*gate*), lalu mengalikannya.
2. GLU memakai sigmoid. GEGLU, SwiGLU, dan ReGLU mengganti fungsi aktivasi gate.
3. Perkalian dua cabang menghasilkan interaksi multiplikatif dan membuat gradien kedua cabang saling bergantung.
4. Untuk perbandingan adil, gunakan $d_g = \frac{2}{3}d_{ff}$.
5. SwiGLU FFN bekerja per posisi, sedangkan GDFN menambahkan konteks spasial lokal.
6. Keunggulannya bersifat empiris dan bergantung konteks, bukan jaminan teoretis.

```mermaid
flowchart LR
    A["Keterbatasan satu jalur"] --> B["Gating dua cabang"]
    B --> C["GLU"]
    C --> D["GEGLU, SwiGLU, ReGLU"]
    D --> E["FFN Transformer"]
    B --> F["GDFN: gating + konvolusi"]
```

**Hubungan konsep:** satu prinsip gating menurunkan beberapa varian aktivasi untuk FFN Transformer dan dapat digabung dengan konvolusi pada model citra.

---

## 9. Cheatsheet

### Definisi inti

| Istilah | Ringkasan |
|---|---|
| Gated FFN | $\phi(\text{gate}) \odot \text{value}$, lalu proyeksi keluar |
| Gate | Pengatur modulasi, bergantung pada masukan |
| Value | Jalur linear pembawa isi |
| Expansion factor | Rasio dimensi tersembunyi terhadap $d$ |

### Persamaan

$$y = \big(\phi(xW)\odot xV\big)W_2$$

$$d_g = \tfrac{2}{3}d_{ff}, \qquad d_{ff}=4d \Rightarrow d_g = \tfrac{8}{3}d$$

$$\frac{\partial h}{\partial a}=\phi'(a)\,b, \qquad \frac{\partial h}{\partial b}=\phi(a)$$

### Simbol

$x$: masukan · $W$: bobot gate · $V$: bobot value · $W_2$: bobot keluaran · $d$: dimensi model · $d_g$: dimensi tersembunyi · $\phi$: aktivasi · $\sigma$: sigmoid · $\odot$: Hadamard product

### Varian

| Varian | Aktivasi gate |
|---|---|
| GLU | $\sigma(a)$ |
| Bilinear | $a$ |
| ReGLU | $\max(0,a)$ |
| GEGLU | $\mathrm{GELU}(a)$ |
| SwiGLU | $a\,\sigma(\beta a)$ |
| GDFN | GELU, ditambah *depth-wise convolution* |

### Algoritme

1. Hitung gate $a=xW$ dan value $b=xV$.
2. Terapkan $g=\phi(a)$.
3. Hitung $h=g\odot b$.
4. Proyeksikan $y=hW_2$.
5. Tambahkan *residual* di tingkat blok.

### Parameter umum

| Parameter | Fungsi | Contoh nilai |
|---|---|---|
| `d_model` | Lebar representasi | 768, 4096 |
| `d_hidden` | Kapasitas FFN | sekitar $8d/3$ |
| $\beta$ | Kelandaian Swish | 1 |
| `bias` | Suku bias | sering `False` |
| `ffn_expansion_factor` | Ekspansi GDFN | 2.66 |

---

## 10. Asesmen

**Soal 1 (konseptual).** Apa perbedaan mendasar antara Swish dan SwiGLU? Mengapa gate SwiGLU tidak tepat disebut probabilitas?

**Soal 2 (numerik).** Gunakan GLU dengan $a = [0,\;\ln 3]$, $b=[4,\;-8]$, dan $W_2$ berupa matriks identitas $2\times2$. Hitung $g$, $h$, dan $y$.

**Soal 3 (numerik).** Sebuah FFN standar memiliki $d=512$ dan $d_{ff}=2048$. Tentukan $d_g$ agar Gated FFN memiliki anggaran parameter yang hampir sama, dengan $d_g$ dibulatkan ke atas menjadi kelipatan 64. Hitung selisih parameternya (tanpa bias).

**Soal 4 (analitis).** Pada satu kanal ReGLU, pra-aktivasi gate $a=-2$ dan value $b=5$. Tentukan $h$, $\partial h/\partial a$, dan $\partial h/\partial b$. Apa implikasinya, dan bagaimana SwiGLU berbeda?

**Soal 5 (analitis dan desain).** Seorang peneliti mengganti FFN GELU dengan SwiGLU tanpa mengubah $d_{ff}$, lalu memperoleh *validation loss* lebih rendah. Dapatkah ia menyimpulkan bahwa gating penyebabnya? Rancang perbandingan yang lebih adil.

---

## 11. Jawaban Asesmen

### Jawaban 1

Swish adalah fungsi aktivasi satu masukan, $a\,\sigma(\beta a)$. SwiGLU adalah lapisan yang memakai **dua proyeksi**: satu dilewatkan ke Swish, lalu dikalikan dengan proyeksi linear lainnya. Gate SwiGLU memiliki rentang yang mencakup nilai negatif dan nilai lebih dari 1, sehingga tidak memenuhi sifat probabilitas.

### Jawaban 2

- $\sigma(0) = 0.5$
- $\sigma(\ln 3) = 1/(1+1/3) = 0.75$
- $g = [0.5,\;0.75]$
- $h = [0.5 \times 4,\; 0.75 \times (-8)] = [2,\;-6]$
- Karena $W_2 = I$, maka $y = [2,\;-6]$.

### Jawaban 3

- Ideal: $d_g = \frac{2}{3}\times 2048 = 1365.33$
- Dibulatkan ke atas ke kelipatan 64: $22 \times 64 = 1408$
- Standar: $2 \times 512 \times 2048 = 2{,}097{,}152$
- Gated: $3 \times 512 \times 1408 = 2{,}162{,}688$
- Selisih: $65{,}536$ parameter, atau $3.125\%$ lebih banyak.

### Jawaban 4

- $\phi(-2)=0$, sehingga $h = 0$.
- $\partial h/\partial a = \phi'(-2)\times 5 = 0$
- $\partial h/\partial b = \phi(-2) = 0$

Untuk contoh ini, kedua cabang pada kanal tersebut tidak menerima gradien. Pada SiLU, $\phi(-2) \approx -0.238$ dan $\phi'(-2)\approx -0.091$, sehingga gradien kedua cabang tidak nol. Ini tidak berarti SwiGLU selalu unggul.

### Jawaban 5

Belum dapat. Dengan $d_{ff}$ tetap, SwiGLU memiliki sekitar $50\%$ parameter FFN lebih banyak, sehingga efek gating tercampur dengan efek kapasitas. Rancangan yang lebih adil:

1. Gunakan $d_g \approx \frac{2}{3}d_{ff}$.
2. Samakan data, *optimizer*, jadwal *learning rate*, dan jumlah *step*. Lakukan *tuning* dengan anggaran setara.
3. Jalankan beberapa *random seed*, lalu laporkan rata-rata dan variasinya.
4. Laporkan juga waktu eksekusi dan memori.
5. Tambahkan pembanding Bilinear untuk memisahkan efek perkalian dari efek aktivasi.

---

## Catatan Format dan Keterbatasan

- **OKF:** dokumen ini mengikuti OKF v0.3[^okfspec]: frontmatter YAML dengan `type`, sumber pada field `sources`, atribusi klaim dengan footnote, dan `index.md` di *bundle root* dengan `okf_version`.
- **Ekstensi di luar body dasar OKF:** OKF menetapkan CommonMark ditambah tabel GFM dan footnote, serta menyarankan producer tidak bergantung pada ekstensi lain. LaTeX, Mermaid, callout, dan WikiLinks dipakai demi Obsidian. Consumer lain mungkin menampilkannya sebagai teks biasa.
- **WikiLinks:** dalam OKF, `[[...]]` tidak dihitung sebagai link. Karena itu WikiLinks hanya dipakai untuk navigasi internal, sedangkan relasi antarkonsep memakai link Markdown.
- **Link bab:** file `feed-forward-neural-network.md` belum dibuat. OKF memperbolehkan *broken link*.
- **Verifikasi:** `status` adalah `draft` dan belum ada field `verified`, karena belum direviu manusia. Validator OKF otomatis belum dijalankan. Render di Obsidian juga belum diuji.
- **Sumber:** klaim utama dari Shazeer, Dauphin, Restormer, LLaMA, dan spesifikasi OKF diperiksa melalui pencarian web saat penyusunan. Vaswani, GELU, Swish, gMLP, dan Highway Networks dirujuk dari pengetahuan umum penyusun tanpa diperiksa ulang.

## Referensi dan Tautan Sumber

[^dauphin2017]: Dauphin, Fan, Auli, Grangier (2017). *Language Modeling with Gated Convolutional Networks*. ICML, PMLR 70. <https://proceedings.mlr.press/v70/dauphin17a.html>
[^shazeer2020]: Shazeer (2020). *GLU Variants Improve Transformer*. <https://arxiv.org/abs/2002.05202>
[^zamir2022]: Zamir dkk. (2022). *Restormer: Efficient Transformer for High-Resolution Image Restoration*. CVPR. <https://arxiv.org/abs/2111.09881>
[^touvron2023]: Touvron dkk. (2023). *LLaMA: Open and Efficient Foundation Language Models*. <https://arxiv.org/abs/2302.13971>
[^vaswani2017]: Vaswani dkk. (2017). *Attention Is All You Need*. <https://arxiv.org/abs/1706.03762>
[^hendrycks2016]: Hendrycks, Gimpel (2016). *Gaussian Error Linear Units (GELUs)*. <https://arxiv.org/abs/1606.08415>
[^ramachandran2017]: Ramachandran, Zoph, Le (2017). *Searching for Activation Functions*. <https://arxiv.org/abs/1710.05941>
[^liu2021]: Liu dkk. (2021). *Pay Attention to MLPs*. <https://arxiv.org/abs/2105.08050>
[^srivastava2015]: Srivastava, Greff, Schmidhuber (2015). *Highway Networks*. <https://arxiv.org/abs/1505.00387>
[^okfspec]: *Open Knowledge Format (OKF) Specification*, v0.3. <https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md>