---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:gelu
title: GELU
description: Materi akademik tentang activation function GELU dalam Feed Forward Neural Network, dari dasar hingga detail teknis.
type: Learning Material
status: draft
confidence: 0.5
tags: [artificial-intelligence, deep-learning, feed-forward-neural-network, activation-function, gelu]
status: draft
generated: { by: "claude/sonnet-5.6", at: "2026-12-25T12:24:21Z" }
sources:
  - id: hendrycks-gimpel
    resource: https://arxiv.org/abs/1606.08415
    title: "Hendrycks & Gimpel, Gaussian Error Linear Units (GELUs), arXiv:1606.08415"
  - id: pytorch-gelu
    resource: https://docs.pytorch.org/docs/main/generated/torch.nn.GELU.html
    title: "PyTorch documentation, torch.nn.GELU"
  - id: vaswani
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al., Attention Is All You Need"
  - id: bert
    resource: https://arxiv.org/abs/1810.04805
    title: "Devlin et al., BERT: Pre-training of Deep Bidirectional Transformers"
  - id: shazeer
    resource: https://arxiv.org/abs/2002.05202
    title: "Shazeer, GLU Variants Improve Transformer"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/527e81aff55992be21507e97004286789126f88c/SPEC.md
    title: "Open Knowledge Format specification, version 0.3"
---


# GELU (Gaussian Error Linear Unit)

**Bab:** Feed Forward Neural Network (FFN)

> [!info] Kompatibilitas format
> Dokumen ini mengikuti OKF v0.3: frontmatter YAML dengan `type`, atribusi `sources` melalui footnote, serta bundle dengan `index.md` dan `log.md`.[^okf-spec] Ada dua batasan yang perlu diketahui:
> - LaTeX, Mermaid, dan callout **bukan** bagian dari body standar OKF (CommonMark dengan tabel dan footnote GFM). Spesifikasi menyatakan producer sebaiknya tidak bergantung pada extension lain. Ketiganya dipakai di sini karena kebutuhan Obsidian; consumer OKF lain mungkin menampilkannya sebagai teks mentah.
> - `[[WikiLinks]]` tidak dianggap link oleh OKF. Karena itu dipakai Markdown link standar, yang juga didukung Obsidian.
>
> Status dokumen adalah `draft` dan belum diverifikasi oleh manusia.

**Daftar isi:** [1](#1.%20Prasyarat%20dan%20Fundamental) · [2](#2.%20Problem%20Statement%20dan%20Motivasi) · [3](#3.%20Definisi%20dan%20Konsep%20Inti) · [4](#4.%20Penjelasan%20Teknis) · [5](#5.%20Formulasi%20Matematis) · [6](#6.%20Diagram%20dan%20Penjelasan%20Visual) · [7](#7.%20Contoh%20Numerik) · [8](#8.%20Ringkasan%20dan%20Key%20Takeaways) · [9](#9.%20Cheatsheet) · [10](#10.%20Asesmen) · [11](#11.%20Jawaban%20dan%20Pembahasan) · [Referensi](#Referensi)

---

## 1. Prasyarat dan Fundamental

### 1.1 Neuron dan pre-activation

Sebuah neuron buatan bekerja dalam dua tahap. Tahap pertama adalah transformasi affine:

$$z = \mathbf{w}^\top \mathbf{x} + b$$

Tahap kedua menerapkan **activation function** $f$, yaitu $h = f(z)$. Di sini $\mathbf{x}$ adalah vektor input, $\mathbf{w}$ vektor bobot (*weight*), $b$ *bias*, $z$ disebut **pre-activation**, dan $h$ **activation**. GELU adalah salah satu pilihan untuk $f$.

### 1.2 Feed Forward Neural Network

**Feed Forward Neural Network** adalah jaringan yang informasinya mengalir satu arah, dari input ke output, tanpa *recurrent connection*. Bentuk dua layer:

$$\hat{\mathbf{y}} = \mathbf{W}_2\, f(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$$

Tanpa $f$ yang nonlinear, dua layer tersebut runtuh menjadi satu transformasi affine:

$$\mathbf{W}_2(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1+\mathbf{b}_2)$$

Jadi **nonlinearity** adalah syarat agar kedalaman jaringan menambah kemampuan representasi.

### 1.3 Turunan, backpropagation, dan gradient descent

Training meminimalkan *loss function* $L$. **Backpropagation** menghitung gradient dengan *chain rule*, lalu **gradient descent** memperbarui parameter $\theta \leftarrow \theta - \eta\,\partial L/\partial\theta$, dengan $\eta$ sebagai *learning rate*. Karena gradient melewati $f'(z)$, bentuk turunan activation function memengaruhi proses belajar.

### 1.4 Distribusi normal standar

Variabel acak $X \sim \mathcal{N}(0,1)$ memiliki mean 0 dan variance 1. Dua fungsi pentingnya:

| Fungsi | Rumus | Arti |
|---|---|---|
| PDF (*probability density function*) | $\varphi(x)=\dfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ | Kerapatan probabilitas di titik $x$ |
| CDF (*cumulative distribution function*) | $\Phi(x)=P(X\le x)$ | Probabilitas $X$ tidak lebih besar dari $x$ |

$\Phi(x)$ naik mulus dari 0 ke 1, dengan $\Phi(0)=0.5$. Sifat simetri: $\Phi(-x)=1-\Phi(x)$. Hubungan PDF dan CDF: $\Phi'(x)=\varphi(x)$.

### 1.5 Bernoulli, expectation, dan dropout

- $m\sim\text{Bernoulli}(p)$ bernilai 1 dengan probabilitas $p$ dan 0 dengan probabilitas $1-p$. **Expectation**-nya $\mathbb{E}[m]=p$.
- **Dropout** adalah *stochastic regularizer* yang mengalikan sebagian activation dengan 0 secara acak saat training.

Keempat prasyarat ini bertemu pada GELU: neuron (tempatnya bekerja), turunan (cara ia dilatih), CDF Gaussian (bentuknya), dan Bernoulli (intuisinya).

---

## 2. Problem Statement dan Motivasi

### 2.1 Masalah

Activation function harus memberi nonlinearity sekaligus membiarkan gradient mengalir dengan baik pada jaringan dalam.

| Activation | Rumus | Kelebihan | Keterbatasan |
|---|---|---|---|
| Sigmoid | $\sigma(x)=1/(1+e^{-x})$ | Mulus, output 0 sampai 1 | Saturasi di dua sisi, turunan maksimum hanya 0.25, rawan *vanishing gradient* |
| Tanh | $\tanh(x)$ | Zero-centered | Tetap mengalami saturasi |
| ReLU | $\max(0,x)$ | Murah, tidak saturasi di sisi positif | Gradient 0 untuk $x<0$ (risiko *dying ReLU*), tidak diferensiabel di 0 |
| ELU | $x$ jika $x>0$, selainnya $\alpha(e^{x}-1)$ | Dapat bernilai negatif | Memakai exponential, saturasi di sisi negatif |

### 2.2 Motivasi GELU

ReLU melakukan **hard gating** berdasarkan tanda: input positif diteruskan penuh, input negatif dibuang. Keputusan itu mendadak. Input $0.001$ dan $-0.001$ hampir sama, tetapi diperlakukan sebagai "lolos" dan "tolak".

Di sisi lain, dropout membuang activation secara acak **tanpa melihat nilainya**. Hendrycks dan Gimpel menggabungkan kedua ide tersebut: mask acak 0 atau 1 yang probabilitasnya bergantung pada nilai input. Versi deterministiknya adalah GELU, yang membobot input berdasarkan besarnya, bukan hanya tandanya.[^hendrycks-gimpel]

> [!warning] Batas klaim
> Keunggulan GELU bersifat **empiris**. Paper aslinya melaporkan hasil lebih baik daripada ReLU dan ELU pada eksperimen yang diuji.[^hendrycks-gimpel] Ini bukan teorema bahwa GELU selalu lebih baik.

Contoh hasil dari paper tersebut (median error, makin kecil makin baik):[^hendrycks-gimpel]

| Tugas | GELU | ReLU | ELU |
|---|---|---|---|
| CIFAR-10 | 7.89% | 8.16% | 8.41% |
| CIFAR-100 | 20.74% | 21.77% | 22.98% |
| Twitter POS tagging | 12.57% | 12.67% | 12.91% |

### 2.3 Aplikasi nyata

- **Transformer encoder BERT** memakai GELU pada jaringannya.[^bert]
- Banyak model bahasa dan Vision Transformer memakai GELU di *position-wise FFN*.
- Sebagai catatan sejarah, Transformer asli memakai **ReLU**, bukan GELU.[^vaswani]

---

## 3. Definisi dan Konsep Inti

> [!abstract] Definisi
> **GELU** adalah activation function elementwise yang mengalikan input dengan probabilitas bahwa variabel normal standar tidak melebihi input tersebut: $\text{GELU}(x)=x\,\Phi(x)$.[^hendrycks-gimpel]

| Istilah | Arti |
|---|---|
| *Elementwise* | Diterapkan pada setiap komponen secara terpisah |
| *Smooth* | Turunannya ada dan kontinu (GELU bahkan dapat diturunkan tak hingga kali) |
| *Non-monotonic* | Tidak selalu naik: GELU turun dulu, lalu naik |
| *Non-convex* | Bentuk kurvanya tidak cembung secara keseluruhan |
| *Soft gating* | Faktor pengali bernilai kontinu antara 0 dan 1 |
| *Stochastic regularizer* | Gangguan acak saat training untuk mengurangi overfitting |

### Konsep yang sering tertukar

| Pasangan | Perbedaan |
|---|---|
| GELU dan dropout | GELU deterministik; dropout acak. GELU **tidak menggantikan** dropout, dan keduanya dapat dipakai bersama |
| GELU dan "Gaussian noise" | GELU tidak menambahkan noise; Gaussian hanya muncul lewat CDF |
| GELU dan Gaussian activation | Gaussian activation berbentuk $e^{-x^2}$, fungsi yang berbeda |
| GELU dan SiLU/Swish | SiLU adalah $x\,\sigma(x)$, memakai CDF logistic, bukan CDF Gaussian |
| GELU dan GLU | GLU adalah struktur gating dengan dua proyeksi linear; **GEGLU** memakai GELU sebagai gate[^shazeer] |

---

## 4. Penjelasan Teknis

### 4.1 Dari stochastic gate ke GELU

1. Ambil input neuron $x$.
2. Buat mask $m\sim\text{Bernoulli}(\Phi(x))$.
3. Keluarkan $x\cdot m$. Makin kecil $x$, makin besar peluang ia di-drop.
4. Ambil expectation agar deterministik:

$$\mathbb{E}[xm] = (x\cdot 1)\,\Phi(x) + (x\cdot 0)\,(1-\Phi(x)) = x\,\Phi(x)$$

Paper aslinya memilih CDF Gaussian dengan alasan input neuron cenderung berdistribusi normal, terutama dengan Batch Normalization.[^hendrycks-gimpel] Ini adalah **asumsi motivasi**. Rumus GELU tetap terdefinisi walaupun input tidak Gaussian.

### 4.2 Perilaku menurut daerah input

| Daerah | $\Phi(x)$ | Perilaku GELU |
|---|---|---|
| $x \ll 0$ | mendekati 0 | Output mendekati 0 dari sisi negatif |
| $x\approx -0.75$ | sekitar 0.23 | Titik minimum, sekitar $-0.170$ |
| $x = 0$ | 0.5 | Output 0, turunan 0.5 |
| $x \gg 0$ | mendekati 1 | Mendekati fungsi identitas $x$ |

### 4.3 Posisi dalam FFN

Pada Transformer, FFN diterapkan pada setiap posisi token dengan bobot yang sama:

1. **Expansion:** proyeksi dari dimensi $d_{model}$ ke $d_{ff}$ (lazimnya $4\times d_{model}$).[^vaswani]
2. **Activation:** GELU diterapkan elementwise. Tidak ada parameter yang dipelajari.
3. **Projection:** kembali ke $d_{model}$.

Komponen lain seperti *residual connection*, *layer normalization*, dan dropout berada di sekitar FFN. Urutannya bergantung pada arsitektur.

### 4.4 Forward pass dan backward pass

**Forward:** $\mathbf{z}=\mathbf{W}_1\mathbf{x}+\mathbf{b}_1$, lalu $\mathbf{h}=\text{GELU}(\mathbf{z})$, lalu $\hat{\mathbf{y}}=\mathbf{W}_2\mathbf{h}+\mathbf{b}_2$.

**Backward:** gradient terhadap $\mathbf{h}$ dikalikan elementwise dengan $\text{GELU}'(\mathbf{z})$ untuk memperoleh gradient terhadap $\mathbf{z}$.

### 4.5 Implementasi

Ada tiga cara umum menghitung GELU: **exact** memakai `erf`, **aproksimasi tanh**, dan **aproksimasi sigmoid**.[^hendrycks-gimpel] PyTorch menyediakan `approximate='none'` (default) dan `approximate='tanh'`.[^pytorch-gelu]

```python
import torch.nn as nn

ffn = nn.Sequential(
    nn.Linear(768, 3072),
    nn.GELU(),              # exact; GELU(approximate="tanh") untuk aproksimasi
    nn.Linear(3072, 768),
)
```

> [!tip] Konsistensi model
> Saat memindahkan *pretrained weights* antar-framework, gunakan varian GELU yang sama dengan yang dipakai saat training. Selisihnya kecil, tetapi output tidak akan identik.

### 4.6 Asumsi, kelebihan, dan kekurangan

**Kelebihan**
- Mulus di seluruh domain, termasuk di 0.
- Input negatif di sekitar 0 masih menghasilkan output dan gradient.
- Tidak menambah parameter maupun hyperparameter pada bentuk standar.

**Kekurangan**
- Komputasinya lebih mahal daripada ReLU.
- Untuk $x$ yang sangat negatif, output dan gradient mendekati 0, sehingga saturasi tetap ada.
- Turunannya nol di sekitar $x\approx-0.752$ dan negatif di sebelah kirinya.
- Tidak menghasilkan *sparsity* eksak seperti ReLU.
- Pada perangkat terbatas atau *quantized inference*, `erf` atau `tanh` bisa kurang efisien.

Penulis asli juga menyarankan optimizer dengan momentum saat training dengan GELU.[^hendrycks-gimpel]

### 4.7 Use case

GELU layak dicoba pada Transformer (NLP, vision, speech) dan MLP dalam. Jika latency atau perangkat edge menjadi kendala utama, ReLU sering lebih praktis. Keputusan akhir sebaiknya berdasarkan eksperimen pada data validasi.

---

## 5. Formulasi Matematis

### 5.1 Definisi

$$\boxed{\text{GELU}(x)=x\,\Phi(x)=\frac{x}{2}\left[1+\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]}$$

- **Cara baca:** "GELU dari $x$ sama dengan $x$ dikali CDF normal standar pada $x$."
- **Hubungan:** $x$ menentukan sekaligus nilai yang diteruskan dan seberapa terbuka gate-nya.
- **Intuisi:** "teruskan $x$ sebanding dengan seberapa besar ia relatif terhadap distribusi normal standar".
- **Berlaku jika:** $x\in\mathbb{R}$, dengan $\mu=0$ dan $\sigma=1$.
- **Peran:** definisi utama.

| Simbol | Arti |
|---|---|
| $x$ | Input skalar (pre-activation) |
| $\Phi(x)$ | CDF normal standar |
| $\operatorname{erf}(u)$ | *Error function*, $\dfrac{2}{\sqrt{\pi}}\int_0^u e^{-t^2}dt$ |
| $\mu,\sigma$ | Mean dan standard deviation |

### 5.2 Bentuk umum

$$\text{GELU}_{\mu,\sigma}(x)=x\,\Phi\!\left(\frac{x-\mu}{\sigma}\right)$$

- **Cara baca:** "$x$ dikali CDF normal standar dari $x$ yang sudah distandardisasi."
- **Simbol:** $\mu$ menggeser letak gate; $\sigma>0$ mengatur kelandaiannya.
- **Intuisi:** untuk $\mu=0$ dan $\sigma\to0^+$, gate menjadi tegas sehingga fungsi mendekati ReLU.[^hendrycks-gimpel]
- **Peran:** menunjukkan ReLU sebagai kasus limit. Praktik standar memakai $\mu=0,\sigma=1$.

### 5.3 Turunan pertama

$$\text{GELU}'(x)=\Phi(x)+x\,\varphi(x)$$

- **Cara baca:** "turunan GELU adalah CDF di $x$ ditambah $x$ kali PDF di $x$."
- **Simbol:** $\varphi$ adalah PDF normal standar.
- **Asal:** *product rule* pada $x\cdot\Phi(x)$.
- **Intuisi:** suku pertama adalah efek "seberapa terbuka gate"; suku kedua adalah efek "gate ikut berubah ketika $x$ berubah".
- **Berlaku:** semua $x\in\mathbb{R}$.
- **Peran:** dipakai pada backpropagation. Nilainya berada di sekitar $[-0.129,\ 1.129]$.

### 5.4 Turunan kedua

$$\text{GELU}''(x)=\varphi(x)\,(2-x^2)$$

- **Cara baca:** "PDF di $x$ dikali dua minus $x$ kuadrat."
- **Asal:** turunkan 5.3 dengan $\varphi'(x)=-x\varphi(x)$.
- **Intuisi:** cembung untuk $\lvert x\rvert<\sqrt{2}$, cekung di luarnya. *Inflection point* di $x=\pm\sqrt2$.
- **Berlaku:** semua $x\in\mathbb{R}$.
- **Peran:** menjelaskan kurvatur dan sifat non-convex.

### 5.5 Aproksimasi

$$\text{GELU}(x)\approx 0.5x\left(1+\tanh\!\left[\sqrt{2/\pi}\,\left(x+0.044715x^3\right)\right]\right)$$

$$\text{GELU}(x)\approx x\,\sigma(1.702x)$$

- **Cara baca:** yang pertama "setengah $x$ dikali satu plus tanh dari suatu polinom"; yang kedua "$x$ dikali sigmoid dari 1.702 $x$".
- **Simbol:** $\sigma(\cdot)$ pada rumus kedua adalah **fungsi sigmoid**, bukan standard deviation. Konstanta 0.044715 dan 1.702 adalah konstanta hasil *fitting*.
- **Intuisi:** keduanya mendekati kurva $\Phi(x)$ dengan fungsi yang mudah dihitung.
- **Berlaku:** pendekatan, bukan kesamaan. Pada pemeriksaan numerik saya di interval $[-8,8]$, galat absolut maksimum sekitar $0.0005$ (tanh) dan $0.020$ (sigmoid).
- **Peran:** alternatif implementasi.[^hendrycks-gimpel]

### 5.6 Identitas berguna

$$\text{GELU}(x)-\text{GELU}(-x)=x$$

$$\text{ReLU}(x)-\text{GELU}(x)=\lvert x\rvert\,\Phi(-\lvert x\rvert)\ \ge 0$$

- **Cara baca:** "selisih GELU pada $x$ dan $-x$ adalah $x$"; "selisih ReLU dan GELU adalah nilai mutlak $x$ dikali CDF pada minus nilai mutlak $x$".
- **Asal:** simetri $\Phi(-x)=1-\Phi(x)$.
- **Intuisi:** GELU selalu berada pada atau di bawah ReLU, dan keduanya makin berimpit ketika $\lvert x\rvert$ besar.
- **Berlaku:** semua $x\in\mathbb{R}$, untuk GELU exact standar.
- **Peran:** pemeriksaan kebenaran perhitungan dan pemahaman hubungan dengan ReLU. Selisih maksimum sekitar 0.170.

### 5.7 Variance dari stochastic gate

$$\text{Var}(xm)=x^2\,\Phi(x)\,\bigl(1-\Phi(x)\bigr)$$

- **Cara baca:** "variance dari $x$ kali $m$ adalah $x$ kuadrat kali $\Phi$ kali satu minus $\Phi$."
- **Simbol:** $m$ adalah mask Bernoulli; $x$ dianggap tetap.
- **Intuisi:** mengukur keacakan yang dihilangkan ketika diambil expectation.
- **Berlaku:** $m\sim\text{Bernoulli}(\Phi(x))$.
- **Peran:** menegaskan bahwa GELU hanyalah mean dari proses stochastic, bukan proses itu sendiri.

### 5.8 FFN dengan GELU

$$\text{FFN}(\mathbf{x})=\mathbf{W}_2\,\text{GELU}(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2$$

- **Cara baca:** "proyeksi pertama, lalu GELU, lalu proyeksi kedua."
- **Simbol:** $\mathbf{x}\in\mathbb{R}^{d}$, $\mathbf{W}_1\in\mathbb{R}^{d_{ff}\times d}$, $\mathbf{b}_1\in\mathbb{R}^{d_{ff}}$, $\mathbf{W}_2\in\mathbb{R}^{d\times d_{ff}}$, $\mathbf{b}_2\in\mathbb{R}^{d}$, dengan $d=d_{model}$.
- **Intuisi:** ekspansi fitur, seleksi halus, kompresi kembali.
- **Berlaku:** dimensi matriks harus sesuai.
- **Peran:** tempat GELU digunakan dalam bab ini. Jumlah parameternya $2\,d\,d_{ff}+d_{ff}+d$.

### 5.9 Gradient melalui GELU

$$\frac{\partial L}{\partial \mathbf{z}}=\left(\mathbf{W}_2^\top\frac{\partial L}{\partial\hat{\mathbf{y}}}\right)\odot\text{GELU}'(\mathbf{z}),\qquad \frac{\partial L}{\partial\mathbf{W}_1}=\frac{\partial L}{\partial\mathbf{z}}\,\mathbf{x}^\top$$

- **Cara baca:** "gradient terhadap $\mathbf{z}$ adalah gradient terhadap $\mathbf{h}$ dikali elementwise dengan turunan GELU."
- **Simbol:** $L$ loss, $\odot$ perkalian elementwise, $\mathbf{z}$ pre-activation, $\hat{\mathbf{y}}$ prediksi.
- **Intuisi:** $\text{GELU}'$ bertindak sebagai pengatur besar dan arah gradient.
- **Berlaku:** satu sampel, FFN dua layer seperti 5.8.
- **Peran:** dasar training.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur FFN

```mermaid
flowchart LR
    X["Input x (d)"] --> L1["Linear 1: W1, b1"]
    L1 --> Z["Pre-activation z (d_ff)"]
    Z --> G["GELU elementwise"]
    G --> L2["Linear 2: W2, b2"]
    L2 --> Y["Output (d)"]
```

Dimensi membesar pada Linear 1, tetap sama pada GELU, lalu kembali mengecil pada Linear 2.

### 6.2 Dari stochastic ke deterministik

```mermaid
flowchart TD
    A["Input x"] --> B["Hitung p = CDF normal pada x"]
    B --> C["Sampel m dari Bernoulli p"]
    C --> D["Output acak: x kali m"]
    D --> E["Ambil expectation"]
    E --> F["GELU: x kali p"]
```

Langkah sampling hanya konseptual. Implementasi GELU langsung menghitung $x\,\Phi(x)$.

### 6.3 Forward dan backward pass

```mermaid
sequenceDiagram
    participant In as Input
    participant L1 as Linear 1
    participant G as GELU
    participant L2 as Linear 2
    participant Loss as Loss
    In->>L1: x
    L1->>G: z
    G->>L2: h
    L2->>Loss: prediksi
    Loss-->>L2: gradient prediksi
    L2-->>G: gradient h
    G-->>L1: gradient h kali turunan GELU
```

Panah penuh adalah forward pass; panah putus-putus adalah backward pass.

### 6.4 Bentuk kurva dalam angka

| $x$ | $-3$ | $-2$ | $-1$ | $-0.5$ | $0$ | $0.5$ | $1$ | $2$ | $3$ |
|---|---|---|---|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 0 | 0 | 0.5 | 1 | 2 | 3 |
| GELU | $-0.004$ | $-0.046$ | $-0.159$ | $-0.154$ | 0 | 0.346 | 0.841 | 1.955 | 2.996 |
| GELU' | $-0.012$ | $-0.085$ | $-0.083$ | 0.133 | 0.5 | 0.867 | 1.083 | 1.085 | 1.012 |

---

## 7. Contoh Numerik

Semua angka dibulatkan.

### 7.1 Menghitung GELU exact

| $x$ | $\Phi(x)$ | $\text{GELU}=x\Phi(x)$ | ReLU |
|---|---|---|---|
| $-1$ | 0.158655 | $(-1)(0.158655)=-0.158655$ | 0 |
| $0.5$ | 0.691462 | $(0.5)(0.691462)=0.345731$ | 0.5 |
| $2$ | 0.977250 | $(2)(0.977250)=1.954500$ | 2 |

Interpretasi: pada $x=2$, sekitar 97.7% input diteruskan. Pada $x=-1$, masih ada sinyal kecil negatif.

### 7.2 Membandingkan aproksimasi untuk $x=-1$

**Tanh:**
1. $x+0.044715x^3=-1.044715$
2. Dikali $\sqrt{2/\pi}\approx0.797885$: $-0.833562$
3. $\tanh(-0.833562)=-0.682384$
4. $0.5(-1)(1-0.682384)=-0.158808$

**Sigmoid:**
1. $1.702\times(-1)=-1.702$
2. $\sigma(-1.702)=0.154204$
3. $(-1)(0.154204)=-0.154204$

| $x$ | Exact | Tanh | Sigmoid |
|---|---|---|---|
| $-1$ | $-0.158655$ | $-0.158808$ | $-0.154204$ |
| $0.5$ | 0.345731 | 0.345714 | 0.350388 |
| $2$ | 1.954500 | 1.954598 | 1.935659 |

### 7.3 Satu langkah training FFN

**Data** ($d=2$, $d_{ff}=3$, output skalar, target $t=1$):

$$\mathbf{x}=\begin{bmatrix}1\\2\end{bmatrix},\;\mathbf{W}_1=\begin{bmatrix}0.5&-0.5\\1&0.5\\-1&0.25\end{bmatrix},\;\mathbf{b}_1=\begin{bmatrix}0\\-1\\0\end{bmatrix},\;\mathbf{W}_2=\begin{bmatrix}1&0.5&-1\end{bmatrix},\;b_2=0.1$$

Loss: $L=\tfrac12(\hat y-t)^2$.

**Langkah 1: pre-activation**

$$\mathbf{z}=\begin{bmatrix}0.5-1+0\\1+1-1\\-1+0.5+0\end{bmatrix}=\begin{bmatrix}-0.5\\1\\-0.5\end{bmatrix}$$

**Langkah 2: GELU**

$$\mathbf{h}=\begin{bmatrix}-0.154269\\0.841345\\-0.154269\end{bmatrix}$$

**Langkah 3: output dan loss**

$$\hat y=(1)(-0.154269)+(0.5)(0.841345)+(-1)(-0.154269)+0.1=0.520672$$

$$L=\tfrac12(0.520672-1)^2=0.114877$$

**Langkah 4: backward**

- $\partial L/\partial\hat y=\hat y-t=-0.479328$
- $\partial L/\partial\mathbf{h}=[-0.479328,\,-0.239664,\,0.479328]^\top$
- $\text{GELU}'(\mathbf{z})=[0.132505,\,1.083315,\,0.132505]^\top$
- $\partial L/\partial\mathbf{z}=[-0.063513,\,-0.259632,\,0.063513]^\top$

$$\frac{\partial L}{\partial\mathbf{W}_1}=\begin{bmatrix}-0.063513&-0.127026\\-0.259632&-0.519263\\0.063513&0.127026\end{bmatrix},\qquad\frac{\partial L}{\partial\mathbf{W}_2}=\begin{bmatrix}0.073945&-0.403280&0.073945\end{bmatrix}$$

Selain itu $\partial L/\partial\mathbf{b}_1=\partial L/\partial\mathbf{z}$ dan $\partial L/\partial b_2=\partial L/\partial\hat y$.

**Langkah 5: update** semua parameter dengan $\eta=0.1$, lalu ulangi forward pass:

$$\hat y_{baru}\approx0.707452,\qquad L_{baru}\approx0.042792$$

Loss turun dari 0.1149 menjadi 0.0428.

**Perbandingan dengan ReLU** pada parameter awal: $\mathbf{h}=[0,1,0]^\top$ dan $\hat y=0.6$. Neuron 1 dan 3 mendapat gradient **nol** untuk sampel ini. Dengan GELU, keduanya tetap menerima gradient. Contoh ini hanya ilustrasi mekanisme, bukan bukti bahwa GELU lebih akurat (prediksi awal ReLU di sini justru lebih dekat ke target).

---

## 8. Ringkasan dan Key Takeaways

1. FFN membutuhkan nonlinearity; GELU adalah salah satu pilihannya.
2. $\text{GELU}(x)=x\,\Phi(x)$: input dibobot oleh probabilitas Gaussian (*soft gating*).
3. GELU adalah expectation dari gate Bernoulli yang bergantung pada input. GELU sendiri deterministik.
4. Turunannya $\Phi(x)+x\varphi(x)$, mulus, dan dapat bernilai negatif.
5. GELU mendekati ReLU pada $\lvert x\rvert$ besar; bedanya paling terasa di sekitar 0.
6. Keunggulan performanya bersifat empiris dan perlu divalidasi per kasus.

Alur konsepnya: CDF Gaussian → soft gate → kurva mulus → gradient berbeda dari ReLU → perilaku training FFN.

---

## 9. Cheatsheet

| Item | Isi |
|---|---|
| Definisi | $x\,\Phi(x)$ |
| Bentuk erf | $\frac{x}{2}\left[1+\operatorname{erf}(x/\sqrt2)\right]$ |
| Turunan | $\Phi(x)+x\varphi(x)$ |
| Turunan kedua | $\varphi(x)(2-x^2)$ |
| Aproksimasi tanh | $0.5x\left(1+\tanh[\sqrt{2/\pi}(x+0.044715x^3)]\right)$ |
| Aproksimasi sigmoid | $x\,\sigma(1.702x)$ |
| Nilai penting | $f(0)=0$, $f'(0)=0.5$, minimum $\approx-0.170$ di $x\approx-0.752$ |
| Limit | $x\to\infty$: $f\approx x$; $x\to-\infty$: $f\to0$ |
| FFN | Linear → GELU → Linear |
| PyTorch | `nn.GELU()` atau `nn.GELU(approximate="tanh")` |

| Simbol | Arti |
|---|---|
| $\Phi$, $\varphi$ | CDF dan PDF normal standar |
| $z$, $h$ | Pre-activation dan activation |
| $\mathbf{W}$, $\mathbf{b}$ | Weight dan bias |
| $\eta$ | Learning rate |
| $d_{model}$, $d_{ff}$ | Dimensi input/output dan dimensi hidden FFN |

**Proses:** hitung $z$ → terapkan GELU → proyeksikan → hitung loss → backprop dengan $\text{GELU}'(z)$ → update.

**Prinsip:** *soft*, *smooth*, *non-monotonic*, tanpa parameter.

---

## 10. Asesmen

**Soal 1 (konseptual).** Apa perbedaan mendasar cara ReLU dan GELU melakukan gating? Mengapa GELU tidak disebut dropout walaupun terinspirasi darinya?

**Soal 2 (numerik).** Diketahui $\Phi(1.5)=0.933193$. Hitung $\text{GELU}(1.5)$ dan $\text{GELU}(-1.5)$, lalu periksa dengan sebuah identitas.

**Soal 3 (analitis).** Turunkan $\text{GELU}'(x)$, lalu hitung nilainya pada $x=-1.5$ dengan $\varphi(1.5)=0.129518$. Jika $\partial L/\partial h>0$, ke arah mana gradient descent mendorong $z$?

**Soal 4 (probabilistik).** Untuk $x=1$ dan $m\sim\text{Bernoulli}(\Phi(1))$, hitung mean dan variance dari $xm$. Apa hubungannya dengan GELU?

**Soal 5 (analitis dan numerik).** Sebuah FFN memiliki $d_{model}=768$ dan $d_{ff}=3072$, dengan bias. Berapa jumlah parameternya? Apakah mengganti ReLU dengan GELU mengubahnya? Apa yang terjadi jika activation dihapus?

---

## 11. Jawaban dan Pembahasan

### Jawaban 1
ReLU mengalikan $x$ dengan 0 atau 1 berdasarkan **tanda**. GELU mengalikannya dengan $\Phi(x)$ yang kontinu, berdasarkan **besar** $x$. GELU bukan dropout karena tidak ada sampling: ia adalah expectation dari gate acak, sehingga input yang sama selalu memberi output yang sama.

### Jawaban 2
- $\text{GELU}(1.5)=1.5\times0.933193=1.399789$
- $\Phi(-1.5)=1-0.933193=0.066807$, sehingga $\text{GELU}(-1.5)=-0.100211$
- Cek: $\text{GELU}(1.5)-\text{GELU}(-1.5)=1.399789+0.100211=1.5$ ✓

### Jawaban 3
Dengan product rule: $\frac{d}{dx}[x\Phi(x)]=\Phi(x)+x\varphi(x)$. Karena $\varphi$ fungsi genap:

$$\text{GELU}'(-1.5)=0.066807+(-1.5)(0.129518)=-0.127470$$

$\partial L/\partial z=(\partial L/\partial h)(-0.127470)<0$. Update $z\leftarrow z-\eta\,\partial L/\partial z$ membuat $z$ **naik** (secara konseptual, karena yang benar-benar diperbarui adalah weight dan bias). Ini masuk akal: di daerah tersebut menaikkan $z$ menurunkan $h$, sesuai keinginan loss.

### Jawaban 4
- Mean: $x\,\Phi(1)=0.841345$
- Variance: $1^2\times0.841345\times(1-0.841345)=0.133484$

Mean tersebut persis $\text{GELU}(1)$. Variance-nya hilang pada GELU karena fungsi tersebut deterministik.

### Jawaban 5
- Linear 1: $768\times3072+3072=2{,}362{,}368$
- Linear 2: $3072\times768+768=2{,}360{,}064$
- Total: **4,722,432** (pemisah ribuan ditulis dengan koma)

GELU tidak mengubah jumlah parameter karena tidak memiliki parameter terlatih. Tanpa activation, kedua layer setara dengan satu transformasi affine $768\to768$, sehingga kemampuan nonlinear FFN hilang.

---

## Referensi

- Hendrycks, D., & Gimpel, K. (2016, revisi 2023). *Gaussian Error Linear Units (GELUs)*. https://arxiv.org/abs/1606.08415
- PyTorch Documentation. *torch.nn.GELU*. https://docs.pytorch.org/docs/main/generated/torch.nn.GELU.html
- Vaswani, A., et al. (2017). *Attention Is All You Need*. https://arxiv.org/abs/1706.03762
- Devlin, J., et al. (2018). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. https://arxiv.org/abs/1810.04805
- Shazeer, N. (2020). *GLU Variants Improve Transformer*. https://arxiv.org/abs/2002.05202
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, bab 6. https://www.deeplearningbook.org/
- Open Knowledge Format, *SPEC.md* v0.3. https://github.com/open-knowledge-format/open-knowledge-format

[^hendrycks-gimpel]: Hendrycks & Gimpel, Gaussian Error Linear Units (GELUs).
[^pytorch-gelu]: PyTorch documentation, torch.nn.GELU.
[^vaswani]: Vaswani et al., Attention Is All You Need.
[^bert]: Devlin et al., BERT.
[^shazeer]: Shazeer, GLU Variants Improve Transformer.
[^okf-spec]: Open Knowledge Format specification v0.3.