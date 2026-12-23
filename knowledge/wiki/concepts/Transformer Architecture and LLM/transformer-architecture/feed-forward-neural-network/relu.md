---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:relu
title: ReLU
description: Materi belajar mandiri tentang ReLU, dari prasyarat, forward dan backward pass, dying ReLU, hingga He initialization.
type: Learning Material
status: draft
tags: [artificial-intelligence, deep-learning, feed-forward-neural-network, activation-function, relu]
status: draft
generated: { by: claude/claude-sonnet-5-6, at: "@@NOW@@" }
sources:
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/
    title: "Goodfellow, Bengio, Courville - Deep Learning (2016)"
  - id: nair2010
    resource: https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf
    title: "Nair, Hinton - Rectified Linear Units Improve Restricted Boltzmann Machines (ICML 2010)"
  - id: glorot2011
    resource: https://proceedings.mlr.press/v15/glorot11a.html
    title: "Glorot, Bordes, Bengio - Deep Sparse Rectifier Neural Networks (AISTATS 2011)"
  - id: krizhevsky2012
    resource: https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks
    title: "Krizhevsky, Sutskever, Hinton - ImageNet Classification with Deep CNNs (NeurIPS 2012)"
  - id: maas2013
    resource: https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf
    title: "Maas, Hannun, Ng - Rectifier Nonlinearities Improve Neural Network Acoustic Models (2013)"
  - id: he2015
    resource: https://arxiv.org/abs/1502.01852
    title: "He et al. - Delving Deep into Rectifiers (2015)"
  - id: lu2019
    resource: https://arxiv.org/abs/1903.06733
    title: "Lu et al. - Dying ReLU and Initialization: Theory and Numerical Examples (2019)"
  - id: leshno1993
    resource: https://doi.org/10.1016/S0893-6080(05)80131-5
    title: "Leshno et al. - Multilayer feedforward networks with a nonpolynomial activation function (1993)"
  - id: montufar2014
    resource: https://arxiv.org/abs/1402.1869
    title: "Montufar et al. - On the Number of Linear Regions of Deep Neural Networks (2014)"
  - id: hendrycks2016
    resource: https://arxiv.org/abs/1606.08415
    title: "Hendrycks, Gimpel - Gaussian Error Linear Units (2016)"
  - id: clevert2015
    resource: https://arxiv.org/abs/1511.07289
    title: "Clevert, Unterthiner, Hochreiter - Exponential Linear Units (2015)"
  - id: pytorch-relu
    resource: https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html
    title: "PyTorch Documentation - torch.nn.ReLU"
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: "Open Knowledge Format Specification v0.3"
---


# Rectified Linear Unit (ReLU)

**Bab:** [[Feed Forward Neural Network]]
**Catatan terkait:** [[Activation Function]] · [[Backpropagation]] · [[Gradient Descent]] · [[Weight Initialization]]

> [!info] Catatan format
> Dokumen ini mengikuti OKF v0.3 untuk frontmatter, provenance, dan footnote.[^okf-spec] LaTeX, Mermaid, callout, dan `[[WikiLinks]]` adalah fitur Obsidian di luar dialek body OKF (CommonMark, tabel GFM, footnote). Consumer OKF lain dapat menampilkannya sebagai teks biasa, dan tidak membaca WikiLinks sebagai link.

**Daftar isi:** [[#1. Prasyarat dan Dasar]] · [[#2. Masalah dan Motivasi]] · [[#3. Definisi dan Konsep Inti]] · [[#4. Penjelasan Teknis]] · [[#5. Formulasi Matematis]] · [[#6. Diagram dan Visualisasi]] · [[#7. Contoh Numerik dan Praktik]] · [[#8. Ringkasan]] · [[#9. Cheatsheet]] · [[#10. Asesmen]] · [[#11. Jawaban Asesmen]]

---

## 1. Prasyarat dan Dasar

### 1.1 Neuron buatan

Sebuah neuron menghitung dua hal secara berurutan:

1. **Affine transformation**: jumlah berbobot dari input ditambah bias, $z = \mathbf{w}^\top\mathbf{x} + b$.
2. **Activation function**: fungsi $\phi$ yang diterapkan pada $z$, menghasilkan $a = \phi(z)$.

Nilai $z$ disebut **pre-activation**, sedangkan $a$ disebut **activation**. ReLU adalah salah satu pilihan untuk $\phi$.

### 1.2 Feed Forward Neural Network

**Feed Forward Neural Network (FFNN)** atau **Multilayer Perceptron (MLP)** menyusun neuron dalam layer. Informasi mengalir satu arah, yaitu dari input layer, melalui hidden layer, ke output layer, tanpa siklus.[^goodfellow2016]

### 1.3 Konsep matematika yang diperlukan

| Konsep | Penjelasan singkat | Peran dalam ReLU |
|---|---|---|
| Vektor dan matriks | Perkalian $W\mathbf{x}$ menghitung banyak neuron sekaligus | ReLU diterapkan element-wise pada hasilnya |
| Turunan | Laju perubahan fungsi | Menentukan besar gradient yang melewati ReLU |
| Chain rule | Turunan fungsi komposisi adalah hasil kali turunan | Dasar backpropagation |
| Gradient descent | Parameter digeser berlawanan arah gradient | ReLU memengaruhi parameter mana yang diperbarui |
| Subgradient | Generalisasi turunan untuk fungsi convex yang punya sudut | Diperlukan di titik $z = 0$ |
| Expectation dan variance | Rata-rata dan sebaran variabel acak | Dasar He initialization |

---

## 2. Masalah dan Motivasi

### 2.1 Mengapa perlu non-linearity

Tanpa activation function non-linear, dua layer dapat diringkas menjadi satu:

$$
W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (W_2W_1)\mathbf{x} + (W_2\mathbf{b}_1 + \mathbf{b}_2)
$$

Hasilnya tetap sebuah affine transformation. Menambah layer tidak menambah kemampuan representasi, sehingga network tidak dapat memecahkan masalah seperti XOR.[^goodfellow2016]

### 2.2 Keterbatasan sigmoid dan tanh

Sebelum ReLU umum dipakai, pilihan utama adalah **sigmoid** dan **tanh**.

| Fungsi | Rumus | Turunan maksimum | Masalah utama |
|---|---|---|---|
| Sigmoid | $\sigma(z) = 1/(1+e^{-z})$ | $0{,}25$ | Saturasi di dua sisi, output tidak zero-centered |
| Tanh | $\tanh(z)$ | $1$ (hanya di $z=0$) | Saturasi di dua sisi |

**Saturasi** berarti turunan mendekati nol ketika $\lvert z\rvert$ besar. Saat backpropagation, turunan dari banyak layer dikalikan berantai. Untuk sigmoid, faktor dari activation pada 10 layer paling besar adalah $0{,}25^{10} \approx 9{,}5\times10^{-7}$. Gejala ini disebut **vanishing gradient**: layer awal belajar sangat lambat.

> [!note] Batasan perhitungan
> Gradient yang sebenarnya juga bergantung pada nilai weight. Angka $0{,}25^{10}$ hanya menggambarkan kontribusi activation function.

### 2.3 Solusi yang ditawarkan ReLU

ReLU memiliki turunan tepat $1$ pada seluruh daerah positif, sehingga tidak mengecilkan gradient pada jalur yang aktif. Komputasinya hanya perbandingan dengan nol, tanpa fungsi eksponensial.

- Nair dan Hinton menunjukkan manfaat rectified linear unit pada Restricted Boltzmann Machine.[^nair2010]
- Glorot dkk. menunjukkan bahwa rectifier menghasilkan representasi sparse dan efektif untuk melatih deep network.[^glorot2011]
- Krizhevsky dkk. melaporkan bahwa sebuah CNN empat layer pada CIFAR-10 mencapai training error 25% sekitar enam kali lebih cepat dengan ReLU daripada dengan tanh. Angka ini berlaku untuk eksperimen tersebut, bukan hukum umum.[^krizhevsky2012]

**Aplikasi praktis:** hidden layer pada MLP untuk data tabular, CNN untuk computer vision, sistem rekomendasi, dan acoustic model. Banyak Transformer modern memakai varian halus seperti GELU atau SiLU.

---

## 3. Definisi dan Konsep Inti

> [!abstract] Definisi
> **Rectified Linear Unit (ReLU)** adalah activation function $f:\mathbb{R}\to[0,\infty)$ yang didefinisikan sebagai $f(z)=\max(0,z)$.[^goodfellow2016]

| Istilah | Arti |
|---|---|
| Active unit | Neuron dengan $z > 0$ untuk suatu input |
| Inactive unit | Neuron dengan $z \le 0$ untuk suatu input |
| Dead unit | Neuron yang inactive untuk **seluruh** data training |
| Sparse activation | Banyak activation bernilai tepat nol |
| Activation pattern | Daftar neuron mana yang aktif untuk suatu input |
| Piecewise linear | Fungsi yang linear di tiap potongan domainnya |

### Konsep yang sering tertukar

- **ReLU bukan fungsi linear.** Bentuknya piecewise linear. Syarat linearitas gagal: $f(-1) + f(1) = 1$, sedangkan $f(-1+1) = 0$.
- **Inactive tidak sama dengan dead.** Inactive pada sebagian input adalah hal normal dan diinginkan. Dead berarti tidak pernah aktif.
- **Sparse activation tidak sama dengan sparse weight.** ReLU membuat output neuron nol, bukan membuat weight nol.
- **Tidak differentiable di satu titik tidak berarti tidak bisa dilatih.** Di $z=0$ dipakai subgradient.

---

## 4. Penjelasan Teknis

### 4.1 Intuisi

ReLU bekerja seperti katup satu arah. Sinyal positif diteruskan apa adanya, sinyal negatif ditahan.

```text
 f(z)
  3 |                 /
  2 |               /
  1 |             /
  0 |___________/__________ z
   -3  -2  -1   0   1   2
```

### 4.2 Forward pass

Untuk layer ke-$l$:

$$
\mathbf{z}^{(l)} = W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}, \qquad \mathbf{h}^{(l)} = \max(\mathbf{0}, \mathbf{z}^{(l)})
$$

Operasi $\max$ dilakukan element-wise, dengan $\mathbf{h}^{(0)}=\mathbf{x}$. ReLU umumnya dipakai di **hidden layer**. Activation pada output layer ditentukan oleh tugasnya:

| Tugas | Output activation yang umum |
|---|---|
| Regresi bebas | Identity |
| Regresi dengan target non-negatif | ReLU atau softplus |
| Binary classification | Sigmoid |
| Multi-class classification | Softmax |

### 4.3 Backward pass

ReLU berperan sebagai **gradient gate**. Jika unit aktif, gradient diteruskan tanpa perubahan. Jika tidak aktif, gradient menjadi nol untuk input tersebut.

### 4.4 Titik tidak differentiable

Di $z=0$, turunan kiri bernilai $0$ dan turunan kanan bernilai $1$. Karena ReLU convex, setiap nilai dalam $[0,1]$ adalah subgradient yang sah. Implementasi umumnya memilih $0$. Dokumentasi resmi PyTorch mendefinisikan operasi ini sebagai $\max(0,x)$.[^pytorch-relu]

### 4.5 ReLU network sebagai piecewise linear function

Untuk satu activation pattern tertentu, setiap ReLU berperilaku sebagai identity atau nol. Akibatnya, di dalam satu daerah input dengan pattern yang sama, seluruh network adalah affine function. Network membagi ruang input menjadi banyak **linear region**, dan depth dapat memperbanyak jumlah region secara sangat efisien.[^montufar2014]

Contoh fungsi yang dapat disusun tepat dari ReLU:

$$
\lvert x\rvert = f(x) + f(-x), \qquad \max(a,b) = a + f(b-a)
$$

MLP dengan satu hidden layer dan activation non-polynomial (termasuk ReLU) dapat mengaproksimasi fungsi kontinu pada himpunan kompak dengan error sekecil apa pun, asalkan jumlah neuron cukup.[^leshno1993] Teorema ini tidak menjamin bahwa training akan menemukan weight tersebut.

### 4.6 Dying ReLU

Jika $z \le 0$ untuk seluruh data training, gradient loss terhadap weight dan bias neuron itu bernilai nol.

**Penyebab yang umum:**
- Learning rate terlalu besar sehingga satu update mendorong bias sangat negatif.
- Initialization yang buruk.
- Distribusi input yang bergeser jauh ke daerah negatif.

Pada network yang sangat dalam tetapi sempit, probabilitas network "mati" sejak initialization dapat menjadi tinggi.[^lu2019]

> [!warning] Apakah dead unit bisa hidup lagi?
> Pada hidden layer pertama dengan data tetap dan plain SGD tanpa regularisasi, tidak bisa. Pada layer yang lebih dalam, perubahan weight di layer sebelumnya dapat mengubah input unit tersebut sehingga aktif kembali. Momentum dan weight decay juga dapat menggeser parameternya.

**Mitigasi:** turunkan learning rate, gunakan He initialization, gunakan normalization (misalnya Batch Normalization), atau pakai varian seperti Leaky ReLU.

### 4.7 Kelebihan dan keterbatasan

| Kelebihan | Keterbatasan |
|---|---|
| Komputasi sangat murah | Risiko dying ReLU |
| Tidak saturasi di daerah positif | Output tidak zero-centered |
| Menghasilkan sparse activation | Output tidak terbatas ke atas, activation dapat membesar |
| Mempertahankan gradient pada jalur aktif | Vanishing atau exploding gradient tetap mungkin karena weight |

### 4.8 Varian ReLU

| Varian | Daerah $z \le 0$ | Karakteristik |
|---|---|---|
| Leaky ReLU | $\alpha z$, $\alpha$ kecil dan tetap (misalnya $0{,}01$) | Gradient tetap mengalir[^maas2013] |
| PReLU | $\alpha z$, $\alpha$ dipelajari | Lebih fleksibel, parameter bertambah[^he2015] |
| ELU | $\alpha(e^{z}-1)$ | Halus di sisi negatif, mean output mendekati nol[^clevert2015] |
| GELU | $z\,\Phi(z)$ untuk semua $z$ | Halus, $\Phi$ adalah CDF normal standar[^hendrycks2016] |

---

## 5. Formulasi Matematis

### 5.1 Tabel simbol

| Simbol | Arti |
|---|---|
| $\mathbf{x}\in\mathbb{R}^{d}$ | Vektor input berdimensi $d$ |
| $W^{(l)}\in\mathbb{R}^{n_l\times n_{l-1}}$ | Weight matrix layer $l$ |
| $\mathbf{b}^{(l)}\in\mathbb{R}^{n_l}$ | Vektor bias layer $l$ |
| $n_l$ | Jumlah neuron pada layer $l$ |
| $\mathbf{z}^{(l)}$, $\mathbf{h}^{(l)}$ | Pre-activation dan activation layer $l$ |
| $f$, $f'$ | ReLU dan turunannya |
| $\mathcal{L}$ | Loss function |
| $\boldsymbol{\delta}^{(l)}$ | Error signal $\partial\mathcal{L}/\partial\mathbf{z}^{(l)}$ |
| $\odot$ | Perkalian element-wise |
| $\eta$ | Learning rate |
| $y$, $\hat{y}$ | Target dan prediksi |

### 5.2 Fungsi ReLU

$$
f(z) = \max(0,z) = \begin{cases} z, & z>0 \\ 0, & z\le 0 \end{cases}
$$

- **Cara membaca:** "f dari z sama dengan nilai maksimum antara nol dan z."
- **Simbol:** $z$ adalah pre-activation (bilangan real), $f(z)$ adalah output.
- **Hubungan:** output sama dengan input jika positif, dan nol jika tidak.
- **Intuisi:** hanya bukti positif yang diteruskan.
- **Syarat:** berlaku untuk semua $z\in\mathbb{R}$. Bentuk lain yang setara: $f(z) = (z+\lvert z\rvert)/2$.
- **Peran:** sumber non-linearity pada hidden layer.

### 5.3 Turunan ReLU

$$
f'(z) = \begin{cases} 1, & z>0 \\ 0, & z<0 \end{cases}
$$

- **Cara membaca:** "turunan f terhadap z bernilai satu jika z positif, dan nol jika z negatif."
- **Simbol:** $f'(z)$ adalah laju perubahan output terhadap $z$.
- **Intuisi:** saklar terbuka atau tertutup untuk gradient.
- **Syarat:** tidak terdefinisi di $z=0$. Secara implementasi dipilih subgradient, biasanya $f'(0)=0$.
- **Peran:** menentukan aliran gradient pada backpropagation.

### 5.4 Backpropagation melalui layer ReLU

$$
\boldsymbol{\delta}^{(l)} = \left(W^{(l+1)\top}\boldsymbol{\delta}^{(l+1)}\right)\odot f'(\mathbf{z}^{(l)})
$$

$$
\frac{\partial\mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)}\,\mathbf{h}^{(l-1)\top}, \qquad \frac{\partial\mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}
$$

- **Cara membaca:** "delta layer l sama dengan W transpose layer berikutnya dikali delta berikutnya, lalu dikali per elemen dengan turunan ReLU."
- **Simbol:** lihat tabel 5.1.
- **Hubungan:** gradient weight adalah hasil kali error signal neuron tujuan dengan activation neuron asal.
- **Intuisi:** weight hanya berubah jika neuron tujuannya aktif **dan** input yang dibawanya tidak nol.
- **Syarat:** berlaku untuk hidden layer pada FFNN, dengan konvensi subgradient di nol.
- **Peran:** menghubungkan loss dengan setiap parameter.

### 5.5 Gradient descent update

$$
\theta \leftarrow \theta - \eta\,\frac{\partial\mathcal{L}}{\partial\theta}
$$

- **Cara membaca:** "theta diperbarui menjadi theta dikurangi eta kali gradient loss terhadap theta."
- **Simbol:** $\theta$ adalah parameter apa pun (weight atau bias).
- **Intuisi:** bergerak ke arah yang menurunkan loss secara lokal.
- **Syarat:** penurunan loss hanya dijamin untuk $\eta$ yang cukup kecil pada fungsi yang cukup halus.
- **Peran:** mekanisme belajar.

### 5.6 He initialization

$$
W^{(l)}_{ij} \sim \mathcal{N}\!\left(0,\ \frac{2}{n_{l-1}}\right)
$$

- **Cara membaca:** "setiap weight diambil dari distribusi normal dengan mean nol dan variance dua per jumlah input layer."
- **Simbol:** $n_{l-1}$ adalah jumlah input (**fan-in**). Angka kedua pada $\mathcal{N}$ adalah variance, bukan standard deviation.
- **Intuisi:** ReLU membuang sekitar separuh sinyal, sehingga faktor $2$ mengompensasinya.[^he2015]
- **Syarat asumsi:** weight independen dengan mean nol, independen terhadap input layer, distribusi $z$ simetris di sekitar nol, dan bias awal nol.
- **Peran:** menjaga skala sinyal tetap stabil antarlayer pada awal training.

**Derivasi ringkas.** Untuk satu neuron:

$$
\operatorname{Var}(z^{(l)}) = n_{l-1}\,\operatorname{Var}(w)\,\mathbb{E}\big[(h^{(l-1)})^2\big]
$$

Karena $z$ simetris di sekitar nol, ReLU mempertahankan setengah dari second moment:

$$
\mathbb{E}\big[f(z)^2\big] = \tfrac{1}{2}\,\mathbb{E}[z^2] = \tfrac{1}{2}\operatorname{Var}(z)
$$

Sehingga $\operatorname{Var}(z^{(l)}) = \tfrac{1}{2}\,n_{l-1}\operatorname{Var}(w)\operatorname{Var}(z^{(l-1)})$. Agar variance tetap, diperlukan $\tfrac{1}{2}\,n_{l-1}\operatorname{Var}(w)=1$.

- **Cara membaca:** "variance layer sekarang sama dengan setengah, kali fan-in, kali variance weight, kali variance layer sebelumnya."
- **Catatan:** derivasi ini untuk layer setelah layer pertama, karena input mentah tidak melewati ReLU.

### 5.7 Positive homogeneity

$$
f(\alpha z) = \alpha f(z), \qquad \alpha > 0
$$

- **Cara membaca:** "f dari alpha z sama dengan alpha kali f dari z."
- **Simbol:** $\alpha$ adalah faktor skala positif.
- **Intuisi dan peran:** weight masuk suatu neuron dapat dikali $\alpha$ dan weight keluarnya dibagi $\alpha$ tanpa mengubah fungsi network. Artinya, banyak kumpulan parameter mewakili fungsi yang sama.
- **Syarat:** tidak berlaku untuk $\alpha<0$. Untuk satu neuron, bias juga harus dikali $\alpha$.

---

## 6. Diagram dan Visualisasi

### 6.1 Arsitektur FFNN dengan ReLU

```mermaid
flowchart LR
    x1(("x1")) --> h1["h1 = ReLU(z1)"]
    x1 --> h2["h2 = ReLU(z2)"]
    x2(("x2")) --> h1
    x2 --> h2
    h1 --> y["output y_hat (identity)"]
    h2 --> y
```

Setiap input terhubung ke setiap hidden neuron melalui weight. Kedua hidden neuron menerapkan ReLU, lalu output layer menggabungkannya secara linear. Network ini dipakai pada contoh di bagian 7.

### 6.2 Alur forward dan backward

```mermaid
sequenceDiagram
    participant X as Input
    participant H as Hidden layer ReLU
    participant O as Output
    participant L as Loss
    X->>H: kirim x
    H->>O: kirim h = max(0, z)
    O->>L: kirim y_hat
    L-->>O: gradient terhadap y_hat
    O-->>H: gradient dikali weight output
    Note over H: gate, diteruskan jika z > 0, nol jika tidak
    H-->>X: gradient weight = delta dikali x
```

Panah penuh menunjukkan forward pass, panah putus-putus menunjukkan backward pass. Keputusan "aktif atau tidak" pada forward pass disimpan dan dipakai lagi pada backward pass.

### 6.3 Diagnosis dying ReLU

```mermaid
flowchart TD
    A["Loss stagnan atau performa buruk"] --> B["Ukur fraksi nol tiap neuron pada banyak batch"]
    B --> C{"Ada neuron yang selalu nol?"}
    C -- "Tidak" --> D["Sparsity normal, cari penyebab lain"]
    C -- "Ya" --> E["Periksa learning rate, initialization, skala input"]
    E --> F["Turunkan learning rate atau pakai He initialization"]
    F --> G{"Masih banyak dead unit?"}
    G -- "Ya" --> H["Coba normalization atau Leaky ReLU"]
    G -- "Tidak" --> I["Lanjutkan training"]
```

Diagram ini adalah panduan praktis (heuristik), bukan prosedur baku. Kuncinya, ukur per neuron di banyak batch. Fraksi nol rata-rata 50% saja belum menandakan masalah.

---

## 7. Contoh Numerik dan Praktik

> [!example] Semua angka di bagian ini adalah ilustrasi

### 7.1 Operasi element-wise

Untuk $\mathbf{z} = [-2{,}5,\ 0,\ 0{,}3,\ 4]$:

- $f(\mathbf{z}) = [0,\ 0,\ 0{,}3,\ 4]$
- $f'(\mathbf{z}) = [0,\ 0,\ 1,\ 1]$ dengan konvensi $f'(0)=0$

### 7.2 Satu siklus training lengkap

**Diketahui:**

$$
\mathbf{x}=\begin{bmatrix}2\\1\end{bmatrix},\;
W_1=\begin{bmatrix}0{,}5&-0{,}4\\-0{,}6&0{,}2\end{bmatrix},\;
\mathbf{b}_1=\begin{bmatrix}0{,}1\\0{,}3\end{bmatrix},\;
\mathbf{w}_2=\begin{bmatrix}1{,}5\\-2{,}0\end{bmatrix},\;
b_2=0{,}2
$$

Target $y=2$, loss $\mathcal{L}=\tfrac12(\hat y-y)^2$, dan $\eta=0{,}1$.

**Langkah 1, forward pass**

- $z_1 = 0{,}5(2) - 0{,}4(1) + 0{,}1 = 0{,}7$, sehingga $h_1 = 0{,}7$
- $z_2 = -0{,}6(2) + 0{,}2(1) + 0{,}3 = -0{,}7$, sehingga $h_2 = 0$
- $\hat y = 1{,}5(0{,}7) - 2{,}0(0) + 0{,}2 = 1{,}25$
- $\mathcal{L} = \tfrac12(1{,}25-2)^2 = 0{,}28125$

**Langkah 2, backward pass**

- $\partial\mathcal{L}/\partial\hat y = \hat y - y = -0{,}75$
- $\partial\mathcal{L}/\partial\mathbf{w}_2 = -0{,}75\,[0{,}7,\ 0] = [-0{,}525,\ 0]$
- $\partial\mathcal{L}/\partial b_2 = -0{,}75$
- $\delta_1 = (1{,}5)(-0{,}75)(1) = -1{,}125$
- $\delta_2 = (-2{,}0)(-0{,}75)(0) = 0$
- $\partial\mathcal{L}/\partial W_1 = \boldsymbol\delta\,\mathbf{x}^\top = \begin{bmatrix}-2{,}25&-1{,}125\\0&0\end{bmatrix}$
- $\partial\mathcal{L}/\partial\mathbf{b}_1 = [-1{,}125,\ 0]$

**Langkah 3, update parameter**

| Parameter | Sebelum | Sesudah |
|---|---|---|
| Baris 1 dari $W_1$ | $[0{,}5,\ -0{,}4]$ | $[0{,}725,\ -0{,}2875]$ |
| Baris 2 dari $W_1$ | $[-0{,}6,\ 0{,}2]$ | tetap |
| $\mathbf{b}_1$ | $[0{,}1,\ 0{,}3]$ | $[0{,}2125,\ 0{,}3]$ |
| $\mathbf{w}_2$ | $[1{,}5,\ -2{,}0]$ | $[1{,}5525,\ -2{,}0]$ |
| $b_2$ | $0{,}2$ | $0{,}275$ |

**Langkah 4, verifikasi**

- $h_1 = 0{,}725(2) - 0{,}2875(1) + 0{,}2125 = 1{,}375$
- $\hat y = 1{,}5525(1{,}375) + 0{,}275 \approx 2{,}4097$
- $\mathcal{L} \approx 0{,}0839$

**Interpretasi:** loss turun dari $0{,}281$ ke $0{,}084$ walaupun prediksi melewati target (overshoot). Neuron kedua tidak diperbarui untuk sampel ini. Itu belum berarti ia dead, karena input lain mungkin mengaktifkannya.

### 7.3 Contoh dead unit

Neuron dengan $\mathbf{w}=[0{,}5,\ -1]$ dan $b=-3$, pada tiga data training:

| Input | $z$ | $f(z)$ | $f'(z)$ |
|---|---|---|---|
| $[1,\ 1]$ | $-3{,}5$ | $0$ | $0$ |
| $[2,\ 0]$ | $-2$ | $0$ | $0$ |
| $[0,\ -1]$ | $-2$ | $0$ | $0$ |

Neuron ini dead **terhadap dataset tersebut**. Input lain seperti $[10,0]$ tetap menghasilkan $z=2$.

### 7.4 Skala He initialization

Untuk fan-in $n=256$:

- $\operatorname{Var}(w) = 2/256 = 0{,}0078125$
- Standard deviation $= \sqrt{0{,}0078125} \approx 0{,}0884$

### 7.5 Implementasi NumPy

Kode berikut mereproduksi contoh 7.2.

```python
import numpy as np

x = np.array([2.0, 1.0])
y = 2.0
W1 = np.array([[0.5, -0.4], [-0.6, 0.2]])
b1 = np.array([0.1, 0.3])
w2 = np.array([1.5, -2.0])
b2 = 0.2
lr = 0.1

def forward():
    z = W1 @ x + b1
    h = np.maximum(0, z)
    return z, h, w2 @ h + b2

z, h, y_hat = forward()
print("loss awal:", 0.5 * (y_hat - y) ** 2)

g_out = y_hat - y
delta = w2 * g_out * (z > 0)   # gate ReLU

w2 = w2 - lr * g_out * h
b2 = b2 - lr * g_out
W1 = W1 - lr * np.outer(delta, x)
b1 = b1 - lr * delta

_, _, y_hat = forward()
print("loss akhir:", 0.5 * (y_hat - y) ** 2)
```

Padanan di PyTorch:[^pytorch-relu]

```python
import torch.nn as nn

model = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
nn.init.kaiming_normal_(model[0].weight, nonlinearity="relu")
nn.init.zeros_(model[0].bias)
```

---

## 8. Ringkasan

```mermaid
flowchart TD
    A["FFNN butuh non-linearity"] --> B["ReLU = max(0, z)"]
    B --> C["Turunan 1 di daerah positif"]
    B --> D["Output nol di daerah negatif"]
    C --> E["Gradient terjaga pada jalur aktif"]
    D --> F["Sparse activation"]
    D --> G["Risiko dying ReLU"]
    G --> H["Leaky ReLU, learning rate, initialization"]
    B --> I["Separuh second moment hilang"]
    I --> J["He initialization, variance 2 / fan-in"]
```

Poin yang perlu diingat:

- Tanpa non-linearity, deep network setara dengan satu affine transformation.
- ReLU sederhana, murah, dan tidak saturasi di daerah positif.
- Sifat "nol di daerah negatif" menghasilkan sparsity sekaligus risiko dead unit.
- ReLU mengurangi vanishing gradient, tetapi tidak menghilangkannya.
- ReLU network adalah piecewise linear function.

---

## 9. Cheatsheet

**Rumus utama**

| Nama | Rumus |
|---|---|
| ReLU | $f(z)=\max(0,z)$ |
| Turunan | $f'(z)=1$ jika $z>0$, $0$ jika $z<0$ |
| Forward | $\mathbf{h}^{(l)}=f(W^{(l)}\mathbf{h}^{(l-1)}+\mathbf{b}^{(l)})$ |
| Backward | $\boldsymbol\delta^{(l)}=(W^{(l+1)\top}\boldsymbol\delta^{(l+1)})\odot f'(\mathbf{z}^{(l)})$ |
| Gradient | $\partial\mathcal{L}/\partial W^{(l)}=\boldsymbol\delta^{(l)}\mathbf{h}^{(l-1)\top}$ |
| He init | $\operatorname{Var}(w)=2/n_{\text{in}}$ |
| Leaky ReLU | $\max(z,\alpha z)$ untuk $0<\alpha<1$ |

**Simbol:** $z$ pre-activation, $h$ activation, $W$ weight, $b$ bias, $\delta$ error signal, $\eta$ learning rate, $n_{\text{in}}$ fan-in.

**Istilah:** *active* ($z>0$), *inactive* ($z\le0$ pada suatu input), *dead* (inactive pada semua data training), *sparsity* (banyak output nol).

**Algoritme:** forward pass → hitung loss → backward pass dengan gate ReLU → update parameter.

**Parameter yang sering diatur**

| Parameter | Fungsi |
|---|---|
| Learning rate $\eta$ | Besar langkah update, terlalu besar memicu dead unit |
| $\alpha$ | Kemiringan sisi negatif pada Leaky ReLU |
| Fan-in | Menentukan skala He initialization |
| `inplace` | Opsi `nn.ReLU` untuk menimpa tensor input dan menghemat memori |

**Aturan praktis:** mulai dengan ReLU dan He initialization di hidden layer, pantau dead unit, dan bandingkan varian lain lewat eksperimen.

---

## 10. Asesmen

**Soal 1 (konseptual).** Sebuah network memiliki 20 layer tetapi tidak memakai activation function. Mengapa kemampuan representasinya tidak lebih baik daripada satu layer?

**Soal 2 (numerik).** Diketahui $\mathbf{x}=[1,-2]^\top$, $W=\begin{bmatrix}2&1\\-1&-2\end{bmatrix}$, $\mathbf{b}=[-1,-1]^\top$, hidden activation ReLU, dan output $\hat y = \mathbf{v}^\top\mathbf{h}+c$ dengan $\mathbf{v}=[3,\ 0{,}5]^\top$, $c=1$. Hitung $\mathbf{z}$, $\mathbf{h}$, dan $\hat y$.

**Soal 3 (numerik dan analitis).** Lanjutkan Soal 2 dengan $y=1$ dan $\mathcal{L}=\tfrac12(\hat y-y)^2$. Hitung gradient terhadap $\mathbf{v}$, $c$, $W$, dan $\mathbf{b}$. Mengapa satu baris gradient $W$ bernilai nol?

**Soal 4 (analitis).** Setelah learning rate dinaikkan drastis, 60% neuron pada hidden layer pertama selalu menghasilkan nol untuk seluruh data training. Jelaskan mekanismenya. Apakah menambah epoch dengan plain SGD akan menyelesaikan masalah?

**Soal 5 (numerik dan analitis).** Sebuah ReLU network memiliki lebar 128 di setiap layer. (a) Berapa standard deviation He initialization? (b) Jika dipakai $\operatorname{Var}(w)=1/128$, berapa faktor perubahan variance $z$ setelah melewati 10 layer, berdasarkan asumsi pada bagian 5.6?

---

## 11. Jawaban Asesmen

### Jawaban 1

Komposisi affine transformation tetap affine transformation. Semua weight matrix dapat dikalikan menjadi satu matrix dan semua bias digabung menjadi satu vektor. Network tersebut hanya mampu memodelkan hubungan affine. Depth masih dapat mengubah dinamika optimisasi, tetapi tidak memperluas kelas fungsi.

### Jawaban 2

- $z_1 = 2(1) + 1(-2) - 1 = -1$
- $z_2 = -1(1) - 2(-2) - 1 = 2$
- $\mathbf{h} = [0,\ 2]^\top$
- $\hat y = 3(0) + 0{,}5(2) + 1 = 2$

### Jawaban 3

- $\partial\mathcal{L}/\partial\hat y = 2-1 = 1$
- $\partial\mathcal{L}/\partial\mathbf{v} = 1\cdot\mathbf{h} = [0,\ 2]$
- $\partial\mathcal{L}/\partial c = 1$
- $\boldsymbol\delta = \mathbf{v}\cdot 1\odot[0,\ 1] = [0,\ 0{,}5]$
- $\partial\mathcal{L}/\partial W = \boldsymbol\delta\,\mathbf{x}^\top = \begin{bmatrix}0&0\\0{,}5&-1\end{bmatrix}$
- $\partial\mathcal{L}/\partial\mathbf{b} = [0,\ 0{,}5]$

Baris pertama nol karena $z_1=-1<0$, sehingga $f'(z_1)=0$ dan gate menutup aliran gradient.

### Jawaban 4

Update yang terlalu besar dapat mendorong weight dan bias ke nilai yang membuat $z\le0$ untuk semua data. Pada kondisi itu $f'(z)=0$, sehingga gradient parameter neuron tersebut nol. Karena ini hidden layer pertama, inputnya adalah data yang tidak berubah. Dengan plain SGD tanpa regularisasi, menambah epoch tidak akan menghidupkannya. Solusi praktisnya adalah melatih ulang (atau memuat checkpoint sebelum lonjakan) dengan learning rate lebih kecil, memakai He initialization, atau memakai Leaky ReLU.

### Jawaban 5

**(a)** $\sigma = \sqrt{2/128} = \sqrt{1/64} = 0{,}125$.

**(b)** Faktor per layer adalah $\tfrac12\cdot128\cdot\tfrac{1}{128}=\tfrac12$. Setelah 10 layer, faktornya $(1/2)^{10} = 1/1024 \approx 0{,}00098$. Sinyal menyusut tajam, sehingga faktor $2$ pada He initialization diperlukan.

---

## Referensi

Sesuai OKF, sumber dicatat pada `sources` di frontmatter dan diatribusikan lewat footnote berikut.

[^goodfellow2016]: I. Goodfellow, Y. Bengio, A. Courville, *Deep Learning*, MIT Press, 2016, Bab 6. <https://www.deeplearningbook.org/>
[^nair2010]: V. Nair, G. E. Hinton, "Rectified Linear Units Improve Restricted Boltzmann Machines", ICML 2010. <https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf>
[^glorot2011]: X. Glorot, A. Bordes, Y. Bengio, "Deep Sparse Rectifier Neural Networks", AISTATS 2011. <https://proceedings.mlr.press/v15/glorot11a.html>
[^krizhevsky2012]: A. Krizhevsky, I. Sutskever, G. E. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks", NeurIPS 2012. <https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks>
[^maas2013]: A. L. Maas, A. Y. Hannun, A. Y. Ng, "Rectifier Nonlinearities Improve Neural Network Acoustic Models", ICML Workshop 2013. <https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf>
[^he2015]: K. He, X. Zhang, S. Ren, J. Sun, "Delving Deep into Rectifiers", 2015. <https://arxiv.org/abs/1502.01852>
[^lu2019]: L. Lu, Y. Shin, Y. Su, G. E. Karniadakis, "Dying ReLU and Initialization: Theory and Numerical Examples", 2019. <https://arxiv.org/abs/1903.06733>
[^leshno1993]: M. Leshno, V. Y. Lin, A. Pinkus, S. Schocken, "Multilayer feedforward networks with a nonpolynomial activation function can approximate any function", *Neural Networks*, 1993. <https://doi.org/10.1016/S0893-6080(05)80131-5>
[^montufar2014]: G. Montúfar, R. Pascanu, K. Cho, Y. Bengio, "On the Number of Linear Regions of Deep Neural Networks", 2014. <https://arxiv.org/abs/1402.1869>
[^hendrycks2016]: D. Hendrycks, K. Gimpel, "Gaussian Error Linear Units (GELUs)", 2016. <https://arxiv.org/abs/1606.08415>
[^clevert2015]: D.-A. Clevert, T. Unterthiner, S. Hochreiter, "Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)", 2015. <https://arxiv.org/abs/1511.07289>
[^pytorch-relu]: PyTorch Documentation, `torch.nn.ReLU`. <https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html>
[^okf-spec]: Open Knowledge Format Specification, v0.3. <https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md>