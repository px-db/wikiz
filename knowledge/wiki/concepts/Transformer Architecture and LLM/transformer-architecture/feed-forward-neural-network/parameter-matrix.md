---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:parameter-matrix
title: Parameter Matrix
description: Bentuk, makna, inisialisasi, dan pembaruan weight matrix serta bias pada FFNN.
type: Learning Material
tags: [artificial-intelligence, neural-network, ffnn, parameter-matrix, linear-algebra]
status: draft
generated: { by: claude/claude-sonnet-5-6, at: "2026-12-26T00:00:00Z" }
sources:
  - id: goodfellow
    resource: https://www.deeplearningbook.org/contents/mlp.html
    title: "Goodfellow, Bengio, Courville. Deep Learning, Ch. 6 (MIT Press, 2016)"
  - id: rumelhart
    resource: https://doi.org/10.1038/323533a0
    title: "Rumelhart, Hinton, Williams. Learning representations by back-propagating errors (Nature, 1986)"
  - id: glorot
    resource: https://proceedings.mlr.press/v9/glorot10a.html
    title: "Glorot, Bengio. Understanding the difficulty of training deep feedforward neural networks (AISTATS, 2010)"
  - id: he
    resource: https://arxiv.org/abs/1502.01852
    title: "He, Zhang, Ren, Sun. Delving Deep into Rectifiers (2015)"
  - id: cybenko
    resource: https://doi.org/10.1007/BF02551274
    title: "Cybenko. Approximation by superpositions of a sigmoidal function (1989)"
  - id: pytorch
    resource: https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
    title: "PyTorch documentation: torch.nn.Linear"
  - id: keras
    resource: https://keras.io/api/layers/core_layers/dense/
    title: "Keras documentation: Dense layer"
---

# Parameter Matrix pada Feed Forward Neural Network

## 1. Pengetahuan Prasyarat dan Dasar

### 1.1 Vector, matrix, dan perkalian matrix

- **Scalar** adalah satu bilangan, misalnya $x = 3$.
- **Vector** adalah susunan bilangan satu dimensi. Dokumen ini memakai **column vector**, $\mathbf{x} \in \mathbb{R}^{n}$.
- **Matrix** adalah susunan bilangan dua dimensi, $\mathbf{A} \in \mathbb{R}^{p \times q}$ ($p$ baris, $q$ kolom).

Perkalian $\mathbf{A}\mathbf{B}$ hanya terdefinisi jika jumlah kolom $\mathbf{A}$ sama dengan jumlah baris $\mathbf{B}$:

$$(\mathbf{A}\mathbf{B})_{ij} = \sum_{k=1}^{q} A_{ik} B_{kj}, \qquad \mathbf{A}\in\mathbb{R}^{p\times q},\; \mathbf{B}\in\mathbb{R}^{q\times r}$$

**Cara baca:** "elemen baris $i$ kolom $j$ dari A kali B sama dengan jumlah, untuk $k$ dari 1 sampai $q$, dari $A_{ik}$ kali $B_{kj}$". Hasilnya berukuran $p \times r$.

Operasi lain yang diperlukan:

| Operasi | Notasi | Arti |
|---|---|---|
| Transpose | $\mathbf{A}^\top$ | Menukar baris dan kolom |
| Hadamard product | $\mathbf{a}\odot\mathbf{b}$ | Perkalian elemen per elemen |
| Outer product | $\mathbf{u}\mathbf{v}^\top$ | Matrix dengan elemen $u_i v_j$ |

### 1.2 Dasar Feed Forward Neural Network

**Feed Forward Neural Network (FFNN)** adalah jaringan yang informasinya mengalir satu arah, dari input ke output, tanpa siklus.[^goodfellow]

- **Neuron (unit):** menghitung jumlah berbobot dari input, menambah bias, lalu menerapkan activation function.
- **Layer:** sekumpulan neuron yang dihitung bersamaan.
- **Activation function:** fungsi non-linear seperti ReLU, $\max(0,z)$, atau sigmoid, $\sigma(z) = 1/(1+e^{-z})$.
- **Loss function:** ukuran kesalahan prediksi.
- **Gradient:** turunan parsial loss terhadap setiap parameter. **Chain rule** dipakai untuk menghitungnya.

Hubungannya dengan topik ini: matrix adalah cara ringkas menulis semua weight sebuah layer, dan perkalian matrix adalah cara menghitung semua neuron sekaligus.

## 2. Rumusan Masalah dan Motivasi

Sebuah layer dengan 784 input dan 128 neuron memiliki $784 \times 128 = 100{.}352$ weight. Menulisnya per neuron menimbulkan tiga masalah:

1. **Notasi tidak terkelola.** Indeks dan penjumlahan bertumpuk sehingga turunan sulit ditulis dan diperiksa.
2. **Komputasi lambat.** Loop per neuron tidak memanfaatkan operasi matrix yang dioptimalkan (BLAS, GPU, TPU).
3. **Analisis sulit.** Sifat seperti rank, skala nilai, dan aliran gradient lebih mudah dipelajari pada matrix.

Model linear tunggal, $\hat{y} = \mathbf{w}^\top\mathbf{x} + b$, juga terbatas: ia tidak dapat memecahkan XOR karena kelas-kelasnya tidak linearly separable.[^goodfellow] FFNN mengatasinya dengan menyusun beberapa transformasi berparameter yang diselingi non-linearity. Weight dan bias tidak ditentukan manual, melainkan dipelajari dari data dengan gradient yang dihitung oleh backpropagation.[^rumelhart]

**Aplikasi praktis:** klasifikasi data tabular, regresi (misalnya prediksi harga), classification head pada model vision dan language, serta blok feed-forward di dalam Transformer. Semuanya menyimpan pengetahuan hasil training dalam parameter matrix.

## 3. Definisi dan Konsep Inti

> [!abstract] Definisi
> **Parameter matrix** adalah matrix berisi nilai yang dapat dipelajari (*learnable parameters*) yang mendefinisikan transformasi antar-layer. Pada FFNN, istilah ini umumnya merujuk pada **weight matrix** $\mathbf{W}^{[l]}$, atau pada gabungan weight dan bias dalam satu **augmented matrix** $\boldsymbol{\Theta}^{[l]}$.

- **Weight** $W^{[l]}_{ij}$: kekuatan pengaruh neuron $j$ di layer $l-1$ terhadap neuron $i$ di layer $l$.
- **Bias** $b^{[l]}_i$: pergeseran yang tidak bergantung pada input. Bias adalah parameter, biasanya disimpan sebagai vector terpisah.
- **Baris ke-$i$** dari $\mathbf{W}^{[l]}$: seluruh weight yang *masuk* ke neuron $i$.
- **Kolom ke-$j$** dari $\mathbf{W}^{[l]}$: seluruh weight yang *keluar* dari neuron $j$ di layer sebelumnya.

### Konsep yang sering tertukar

| Pasangan | Perbedaan |
|---|---|
| Parameter vs hyperparameter | Parameter dipelajari dari data ($\mathbf{W}$, $\mathbf{b}$). Hyperparameter ditetapkan di luar proses gradient (learning rate, jumlah layer). |
| Weight vs activation | Weight tetap untuk semua input setelah training. Activation berubah mengikuti input. |
| Parameter matrix vs design matrix | Design matrix $\mathbf{X}$ berisi data, bukan parameter. |
| $\mathbf{W}$ vs $\nabla\mathbf{W}$ | Gradient berukuran sama dengan $\mathbf{W}$, tetapi berisi arah perubahan loss. |
| Linear vs affine | $\mathbf{W}\mathbf{x}$ linear. $\mathbf{W}\mathbf{x}+\mathbf{b}$ affine. |

## 4. Penjelasan Teknis

### 4.1 Arsitektur dan aliran data

```mermaid
flowchart LR
    subgraph L0["Input layer"]
        x1(("x1"))
        x2(("x2"))
    end
    subgraph L1["Hidden layer"]
        h1(("h1"))
        h2(("h2"))
    end
    subgraph L2["Output layer"]
        y(("y_hat"))
    end
    x1 -->|"W1_11"| h1
    x2 -->|"W1_12"| h1
    x1 -->|"W1_21"| h2
    x2 -->|"W1_22"| h2
    h1 -->|"W2_11"| y
    h2 -->|"W2_12"| y
```

Setiap panah adalah satu elemen weight matrix. Indeks ditulis **tujuan dahulu, asal kemudian**: `W1_21` menghubungkan `x1` ke `h2`. Semua panah antara dua layer membentuk satu matrix. Bias tidak digambar agar diagram tetap ringkas.

### 4.2 Shape rule

Jika layer $l-1$ memiliki $n_{l-1}$ unit dan layer $l$ memiliki $n_l$ unit, maka:

$$\mathbf{W}^{[l]} \in \mathbb{R}^{n_l \times n_{l-1}}, \qquad \mathbf{b}^{[l]} \in \mathbb{R}^{n_l}$$

Cara mengingatnya: **(jumlah output) × (jumlah input)**.

### 4.3 Konvensi framework

| Konvensi | Shape weight | Rumus |
|---|---|---|
| Dokumen ini (column vector) | $(n_l, n_{l-1})$ | $\mathbf{z} = \mathbf{W}\mathbf{a}+\mathbf{b}$ |
| PyTorch `nn.Linear`[^pytorch] | `(out_features, in_features)` | $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top+\mathbf{b}$ |
| Keras `Dense`[^keras] | `(input_dim, units)` | $\mathbf{Y} = \mathbf{X}\mathbf{W}+\mathbf{b}$ |

Pada dua baris terakhir, satu baris $\mathbf{X}$ adalah satu sampel. Selalu periksa shape sebelum memindahkan weight antar-framework.

### 4.4 Siklus hidup parameter

```mermaid
flowchart TD
    A["Inisialisasi W dan b"] --> B["Forward propagation"]
    B --> C["Hitung loss"]
    C --> D["Backpropagation: gradient W dan b"]
    D --> E["Optimizer memperbarui W dan b"]
    E --> F{"Kriteria berhenti terpenuhi?"}
    F -->|"Belum"| B
    F -->|"Sudah"| G["Inference dengan parameter tetap"]
```

Forward propagation hanya **membaca** parameter. Backpropagation menghitung gradient. Optimizer yang **mengubah** parameter. Saat inference, parameter tidak berubah.

### 4.5 Mengapa non-linearity diperlukan

Tanpa activation function, dua layer menyatu menjadi satu:

$$\mathbf{W}^{[2]}(\mathbf{W}^{[1]}\mathbf{x}+\mathbf{b}^{[1]})+\mathbf{b}^{[2]} = \underbrace{\mathbf{W}^{[2]}\mathbf{W}^{[1]}}_{\mathbf{W}'}\mathbf{x} + \underbrace{\mathbf{W}^{[2]}\mathbf{b}^{[1]}+\mathbf{b}^{[2]}}_{\mathbf{b}'}$$

Kedalaman tanpa non-linearity tidak menambah jenis fungsi yang dapat direpresentasikan. Dengan non-linearity yang sesuai, satu hidden layer yang cukup lebar dapat mengaproksimasi fungsi kontinu pada domain kompak.[^cybenko] Teorema Cybenko membahas sigmoidal function. Teorema ini **tidak** menjamin bahwa training akan menemukan weight tersebut, atau bahwa lebar yang dibutuhkan efisien.

### 4.6 Rank dan bottleneck

$$\operatorname{rank}(\mathbf{W}^{[l]}) \le \min(n_l, n_{l-1})$$

Rank menyatakan jumlah arah independen yang dipertahankan transformasi linear. Layer yang sangat sempit menjadi **bottleneck**: informasi linear yang hilang di sana tidak dapat dipulihkan sepenuhnya oleh layer sesudahnya.

### 4.7 Inisialisasi dan symmetry

Jika semua neuron dalam satu hidden layer memiliki weight dan bias awal yang identik (termasuk weight keluarnya), mereka menghasilkan activation dan gradient yang identik, sehingga tetap kembar selama training deterministik. Inisialisasi acak memecah symmetry ini. Bias boleh diawali nol selama weight acak.

Skala juga penting. Weight yang terlalu besar dapat membuat activation meledak atau jenuh. Weight yang terlalu kecil membuat sinyal dan gradient mengecil. Xavier[^glorot] dan He initialization[^he] menjaga variance tetap wajar (lihat 5.7).

### 4.8 Kelebihan, keterbatasan, dan kasus penggunaan

| Kelebihan | Keterbatasan |
|---|---|
| Notasi ringkas dan konsisten | Jumlah parameter tumbuh sebanding $n_l \times n_{l-1}$ |
| Cocok untuk komputasi paralel | Tidak memanfaatkan struktur spasial atau urutan secara bawaan |
| Fleksibel untuk banyak jenis fungsi | Risiko overfitting bila data sedikit |
| Dapat dilatih dengan gradient | Makna satu weight sulit ditafsirkan |

Asumsi dokumen ini: layer bersifat **fully connected** (dense), ukuran input tetap, dan activation diterapkan elemen per elemen (kecuali softmax).

## 5. Formulasi Matematis

### 5.1 Tabel simbol

| Simbol | Arti | Ukuran |
|---|---|---|
| $L$ | Jumlah layer berparameter | scalar |
| $l$ | Indeks layer, $1..L$ | scalar |
| $n_l$ | Jumlah unit layer $l$ | scalar |
| $m$ | Jumlah sampel dalam batch | scalar |
| $\mathbf{a}^{[l]}$ | Activation layer $l$, dengan $\mathbf{a}^{[0]}=\mathbf{x}$ | $n_l$ |
| $\mathbf{z}^{[l]}$ | Pre-activation | $n_l$ |
| $\mathbf{W}^{[l]}$ | Weight matrix | $n_l\times n_{l-1}$ |
| $\mathbf{b}^{[l]}$ | Bias vector | $n_l$ |
| $g^{[l]}$, $g'^{[l]}$ | Activation function dan turunannya | - |
| $\mathcal{L}$ | Loss satu sampel | scalar |
| $J$ | Rata-rata loss batch | scalar |
| $\boldsymbol{\delta}^{[l]}$ | Error signal $\partial\mathcal{L}/\partial\mathbf{z}^{[l]}$ | $n_l$ |
| $\eta$ | Learning rate | scalar |

### 5.2 Forward propagation

$$\mathbf{z}^{[l]} = \mathbf{W}^{[l]}\mathbf{a}^{[l-1]} + \mathbf{b}^{[l]}, \qquad \mathbf{a}^{[l]} = g^{[l]}(\mathbf{z}^{[l]})$$

- **Cara baca:** "z layer $l$ sama dengan W layer $l$ dikali activation layer sebelumnya, ditambah bias. a sama dengan g dari z."
- **Intuisi:** setiap neuron memberi skor pada input dengan baris weight miliknya, menggeser skor dengan bias, lalu membentuknya dengan $g$.
- **Syarat:** dimensi cocok dan layer fully connected.
- **Peran:** menghasilkan prediksi.

Bentuk per elemen: $z^{[l]}_i = \sum_{j=1}^{n_{l-1}} W^{[l]}_{ij}a^{[l-1]}_j + b^{[l]}_i$.

### 5.3 Bentuk batch

$$\mathbf{Z}^{[l]} = \mathbf{W}^{[l]}\mathbf{A}^{[l-1]} + \mathbf{b}^{[l]}\mathbf{1}_m^\top$$

- **Cara baca:** "Z sama dengan W dikali A, ditambah b yang disalin ke $m$ kolom."
- **Simbol:** $\mathbf{A}^{[l-1]}\in\mathbb{R}^{n_{l-1}\times m}$, $\mathbf{Z}^{[l]}\in\mathbb{R}^{n_l\times m}$, $\mathbf{1}_m$ vector berisi $m$ angka satu.
- **Intuisi:** parameter yang sama dipakai untuk semua sampel.
- **Syarat:** satu **kolom** adalah satu sampel.

### 5.4 Augmented parameter matrix

$$\boldsymbol{\Theta}^{[l]} = \begin{bmatrix}\mathbf{b}^{[l]} & \mathbf{W}^{[l]}\end{bmatrix} \in \mathbb{R}^{n_l\times(n_{l-1}+1)}, \qquad \mathbf{z}^{[l]} = \boldsymbol{\Theta}^{[l]}\begin{bmatrix}1\\ \mathbf{a}^{[l-1]}\end{bmatrix}$$

- **Cara baca:** "Theta adalah b yang digandeng dengan W. z adalah Theta dikali vector activation yang diberi angka 1 di atasnya."
- **Intuisi:** bias diperlakukan sebagai weight untuk input konstan 1.
- **Syarat:** urutan kolom $\boldsymbol{\Theta}$ harus sesuai dengan posisi angka 1.
- **Peran:** menyederhanakan notasi. Weight decay sering diterapkan pada $\mathbf{W}$ saja, sehingga pemisahan tetap berguna.

### 5.5 Jumlah parameter

$$P = \sum_{l=1}^{L} n_l\,(n_{l-1}+1)$$

- **Cara baca:** "P sama dengan jumlah seluruh layer dari $n_l$ dikali $n_{l-1}$ tambah satu."
- **Intuisi:** tiap neuron memiliki satu weight per input dan satu bias.
- **Syarat:** semua layer dense, memakai bias, tanpa weight sharing.
- **Peran:** memperkirakan memori dan kapasitas model. Jumlah parameter bukan satu-satunya penentu kemampuan generalisasi.

### 5.6 Backpropagation dan pembaruan

Untuk output layer:

$$\boldsymbol{\delta}^{[L]} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{[L]}}$$

Untuk pasangan **sigmoid + binary cross-entropy**, $\mathcal{L} = -[y\ln\hat{y}+(1-y)\ln(1-\hat{y})]$, hasilnya $\delta^{[L]} = \hat{y}-y$.

Untuk hidden layer:

$$\boldsymbol{\delta}^{[l]} = \left((\mathbf{W}^{[l+1]})^\top\boldsymbol{\delta}^{[l+1]}\right)\odot g'^{[l]}(\mathbf{z}^{[l]})$$

Gradient parameter:

$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}^{[l]}} = \boldsymbol{\delta}^{[l]}(\mathbf{a}^{[l-1]})^\top, \qquad \frac{\partial\mathcal{L}}{\partial\mathbf{b}^{[l]}} = \boldsymbol{\delta}^{[l]}$$

Gradient descent:

$$\mathbf{W}^{[l]} \leftarrow \mathbf{W}^{[l]} - \eta\,\frac{\partial J}{\partial\mathbf{W}^{[l]}}, \qquad \mathbf{b}^{[l]} \leftarrow \mathbf{b}^{[l]} - \eta\,\frac{\partial J}{\partial\mathbf{b}^{[l]}}$$

- **Cara baca:** "gradient W sama dengan delta dikali transpose activation sebelumnya." Tanda $\leftarrow$ dibaca "diperbarui menjadi".
- **Intuisi:** gradient $W_{ij}$ besar jika error neuron tujuan $i$ besar **dan** activation neuron asal $j$ besar.
- **Syarat:** fungsi dapat diturunkan (ReLU memakai subgradient di 0), activation elemen per elemen untuk rumus hidden layer, dan semua gradient dihitung dari parameter **lama** sebelum pembaruan.
- **Peran:** inilah mekanisme belajar parameter matrix.[^rumelhart]

Untuk batch: $\partial J/\partial\mathbf{W}^{[l]} = \frac{1}{m}\boldsymbol{\Delta}^{[l]}(\mathbf{A}^{[l-1]})^\top$, dengan kolom $\boldsymbol{\Delta}^{[l]}$ berisi $\boldsymbol{\delta}^{[l]}$ tiap sampel.

### 5.7 Inisialisasi variance

$$\text{Xavier: } \operatorname{Var}(W_{ij}) = \frac{2}{n_{in}+n_{out}}, \qquad \text{He: } \operatorname{Var}(W_{ij}) = \frac{2}{n_{in}}$$

- **Cara baca:** "variance weight sama dengan dua dibagi fan-in tambah fan-out" (Xavier), atau "dua dibagi fan-in" (He).
- **Simbol:** $n_{in}=n_{l-1}$ (fan-in), $n_{out}=n_l$ (fan-out).
- **Intuisi:** semakin banyak suku yang dijumlahkan, semakin kecil tiap weight seharusnya.
- **Syarat:** analisis mengasumsikan weight independen dengan mean nol. Xavier diturunkan dengan pendekatan rezim linear (cocok untuk tanh).[^glorot] He diturunkan untuk rectifier seperti ReLU.[^he]

Untuk bias nol, $\operatorname{Var}(z_i) = n_{in}\operatorname{Var}(W)\,\mathbb{E}[a^2]$. Pada ReLU dengan pre-activation simetris di sekitar nol, $\mathbb{E}[a^2]$ adalah separuh variance pre-activation sebelumnya, sehingga muncul faktor 2.

## 6. Diagram: Aliran Forward dan Backward

```mermaid
sequenceDiagram
    participant X as Input
    participant H as Hidden layer
    participant O as Output layer
    participant C as Loss
    X->>H: a0 = x
    H->>O: a1 = ReLU(W1 a0 + b1)
    O->>C: y_hat = sigmoid(W2 a1 + b2)
    C->>O: delta2 = y_hat - y
    O->>H: W2 transpose x delta2
    Note over O: grad W2 = delta2 x a1 transpose
    Note over H: grad W1 = delta1 x a0 transpose
```

Panah dari atas ke bawah menunjukkan urutan waktu. Tiga pesan pertama adalah forward propagation. Dua pesan berikutnya adalah backward propagation, yang memakai transpose weight matrix untuk mengirim error ke layer sebelumnya. Gradient sebuah matrix memakai error dari sisi output dan activation dari sisi input.

## 7. Contoh Numerik

### 7.1 Menghitung jumlah parameter

Arsitektur 784–128–64–10:

| Layer | Shape $\mathbf{W}$ | Weight | Bias | Total |
|---|---|---|---|---|
| 1 | $128\times784$ | 100.352 | 128 | 100.480 |
| 2 | $64\times128$ | 8.192 | 64 | 8.256 |
| 3 | $10\times64$ | 640 | 10 | 650 |
| Jumlah | | 109.184 | 202 | **109.386** |

Dengan float32 (4 byte), ukuran parameter $109{.}386\times4 = 437{.}544$ byte, sekitar 427 KiB. Memori training lebih besar karena juga menyimpan gradient, activation, dan state optimizer.

### 7.2 Satu iterasi training lengkap (2–2–1)

Hidden memakai ReLU, output memakai sigmoid, loss binary cross-entropy, $\eta=0{,}1$.

$$\mathbf{x}=\begin{bmatrix}1\\2\end{bmatrix},\; y=1,\; \mathbf{W}^{[1]}=\begin{bmatrix}0{,}5&-0{,}2\\0{,}3&0{,}8\end{bmatrix},\; \mathbf{b}^{[1]}=\begin{bmatrix}0{,}1\\-0{,}4\end{bmatrix}$$

$$\mathbf{W}^{[2]}=\begin{bmatrix}0{,}7&-0{,}6\end{bmatrix},\qquad b^{[2]}=0{,}2$$

**Langkah 1, hidden layer:**

$$\mathbf{z}^{[1]}=\begin{bmatrix}0{,}5(1)+(-0{,}2)(2)+0{,}1\\0{,}3(1)+0{,}8(2)-0{,}4\end{bmatrix}=\begin{bmatrix}0{,}2\\1{,}5\end{bmatrix}=\mathbf{a}^{[1]}$$

**Langkah 2, output:**

$$z^{[2]}=0{,}7(0{,}2)+(-0{,}6)(1{,}5)+0{,}2=-0{,}56,\qquad \hat{y}=\sigma(-0{,}56)\approx0{,}363547$$

**Langkah 3, loss:** $\mathcal{L}=-\ln(0{,}363547)\approx1{,}011846$.

**Langkah 4, gradient output:**

$$\delta^{[2]}=\hat{y}-y\approx-0{,}636453$$

$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}^{[2]}}=\delta^{[2]}(\mathbf{a}^{[1]})^\top\approx\begin{bmatrix}-0{,}127291&-0{,}954679\end{bmatrix},\quad\frac{\partial\mathcal{L}}{\partial b^{[2]}}\approx-0{,}636453$$

**Langkah 5, gradient hidden** ($g'=1$ karena kedua $z>0$):

$$\boldsymbol{\delta}^{[1]}=\begin{bmatrix}0{,}7\\-0{,}6\end{bmatrix}(-0{,}636453)\approx\begin{bmatrix}-0{,}445517\\0{,}381872\end{bmatrix}$$

$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}^{[1]}}=\boldsymbol{\delta}^{[1]}\mathbf{x}^\top\approx\begin{bmatrix}-0{,}445517&-0{,}891034\\0{,}381872&0{,}763743\end{bmatrix},\quad\frac{\partial\mathcal{L}}{\partial\mathbf{b}^{[1]}}=\boldsymbol{\delta}^{[1]}$$

**Langkah 6, pembaruan:**

$$\mathbf{W}^{[1]}\approx\begin{bmatrix}0{,}544552&-0{,}110897\\0{,}261813&0{,}723626\end{bmatrix},\quad\mathbf{b}^{[1]}\approx\begin{bmatrix}0{,}144552\\-0{,}438187\end{bmatrix}$$

$$\mathbf{W}^{[2]}\approx\begin{bmatrix}0{,}712729&-0{,}504532\end{bmatrix},\quad b^{[2]}\approx0{,}263645$$

**Langkah 7, verifikasi:** forward propagation ulang memberi $\hat{y}\approx0{,}488880$ dan $\mathcal{L}\approx0{,}715638$. Loss turun dari $1{,}011846$, dan prediksi bergerak ke arah target 1. Penurunan ini tidak dijamin untuk sembarang $\eta$: learning rate terlalu besar dapat menaikkan loss.

### 7.3 Batch tiga sampel

Dengan $\mathbf{W}^{[1]}$ dan $\mathbf{b}^{[1]}$ **awal**, serta tiap kolom sebagai satu sampel:

$$\mathbf{X}=\begin{bmatrix}1&0&2\\2&1&-1\end{bmatrix},\quad\mathbf{Z}^{[1]}=\begin{bmatrix}0{,}2&-0{,}1&1{,}3\\1{,}5&0{,}4&-0{,}6\end{bmatrix},\quad\mathbf{A}^{[1]}=\begin{bmatrix}0{,}2&0&1{,}3\\1{,}5&0{,}4&0\end{bmatrix}$$

Satu matrix $2\times2$ memproses ketiga sampel. Nilai 0 pada $\mathbf{A}^{[1]}$ berasal dari ReLU.

### 7.4 Skala inisialisasi

Untuk $n_{in}=784$ dan $n_{out}=128$:

- Xavier: $\operatorname{Var}=2/912\approx0{,}002193$, standard deviation $\approx0{,}0468$.
- He: $\operatorname{Var}=2/784\approx0{,}002551$, standard deviation $\approx0{,}0505$.

### 7.5 Reproduksi dengan NumPy

```python
import numpy as np

x = np.array([[1.0], [2.0]]); y = 1.0
W1 = np.array([[0.5, -0.2], [0.3, 0.8]]); b1 = np.array([[0.1], [-0.4]])
W2 = np.array([[0.7, -0.6]]);             b2 = np.array([[0.2]])
eta = 0.1

def forward():
    z1 = W1 @ x + b1
    a1 = np.maximum(0, z1)
    p = 1 / (1 + np.exp(-(W2 @ a1 + b2)))
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return z1, a1, p, loss.item()

z1, a1, p, loss = forward()
print(p.item(), loss)

d2 = p - y
d1 = (W2.T @ d2) * (z1 > 0)

W2 -= eta * d2 @ a1.T;  b2 -= eta * d2
W1 -= eta * d1 @ x.T;   b1 -= eta * d1

print(W1, b1, W2, b2, sep="\n")
_, _, p, loss = forward()
print(p.item(), loss)
```

### 7.6 Analogi

Weight matrix mirip *mixing console*: tiap output adalah campuran semua input dengan tingkat volume berbeda. Bias adalah pergeseran dasar tiap output. Analogi ini hanya menjelaskan bagian affine, bukan activation function maupun proses belajar.

## 8. Ringkasan

1. Parameter FFNN terdiri dari weight matrix dan bias vector di setiap layer.
2. Shape $\mathbf{W}^{[l]}$ adalah $n_l\times n_{l-1}$ pada konvensi column vector.
3. Forward propagation memakai parameter, backpropagation menghitung gradient, optimizer memperbaruinya.
4. Non-linearity mencegah banyak layer menyatu menjadi satu transformasi affine.
5. Inisialisasi acak memecah symmetry, dan skalanya memengaruhi kestabilan training.
6. Jumlah parameter menentukan kebutuhan memori dan memengaruhi kapasitas model.

Alur konsepnya: **shape** menentukan jumlah parameter, **inisialisasi** menentukan titik awal, **forward** menghasilkan loss, dan **backward** mengubah parameter.

## 9. Cheatsheet

> [!tip] Ingat
> $\mathbf{W}$: (output × input). Gradient selalu ber-shape sama dengan parameternya.

| Keperluan | Rumus |
|---|---|
| Forward | $\mathbf{z}^{[l]}=\mathbf{W}^{[l]}\mathbf{a}^{[l-1]}+\mathbf{b}^{[l]}$, $\mathbf{a}^{[l]}=g(\mathbf{z}^{[l]})$ |
| Batch | $\mathbf{Z}=\mathbf{W}\mathbf{A}+\mathbf{b}\mathbf{1}^\top$ |
| Augmented | $\boldsymbol{\Theta}=[\mathbf{b}\;\mathbf{W}]$ |
| Jumlah parameter | $P=\sum_l n_l(n_{l-1}+1)$ |
| Error output (sigmoid + BCE) | $\delta=\hat{y}-y$ |
| Error hidden | $\boldsymbol{\delta}^{[l]}=((\mathbf{W}^{[l+1]})^\top\boldsymbol{\delta}^{[l+1]})\odot g'(\mathbf{z}^{[l]})$ |
| Gradient | $\boldsymbol{\delta}^{[l]}(\mathbf{a}^{[l-1]})^\top$ dan $\boldsymbol{\delta}^{[l]}$ |
| Update | $\mathbf{W}\leftarrow\mathbf{W}-\eta\nabla_{\mathbf{W}}J$ |
| Xavier | $\operatorname{Var}=2/(n_{in}+n_{out})$ |
| He | $\operatorname{Var}=2/n_{in}$ |

| Istilah atau parameter | Fungsi |
|---|---|
| $\mathbf{W}$ | Mengatur kombinasi input |
| $\mathbf{b}$ | Menggeser pre-activation |
| $\eta$ | Mengatur ukuran langkah update |
| $n_l$ | Lebar layer (hyperparameter) |
| Fan-in, fan-out | Jumlah koneksi masuk dan keluar |

**Algoritma training:** inisialisasi → forward → loss → backward → update → ulangi.

## 10. Uji Pemahaman

1. **Numerik.** Untuk FFNN 10–8–5–3 dengan bias, tuliskan shape setiap $\mathbf{W}^{[l]}$ dan hitung total parameter.
2. **Konseptual.** Sebuah jaringan memiliki 20 layer linear tanpa activation function. Mengapa kemampuannya tidak melebihi satu transformasi affine? Apa dampak lebar hidden layer yang sangat kecil?
3. **Numerik.** Diberikan $\mathbf{W}=\begin{bmatrix}2&-1\\0&3\\1&1\end{bmatrix}$, $\mathbf{b}=\begin{bmatrix}1\\-2\\0\end{bmatrix}$, $\mathbf{x}=\begin{bmatrix}-1\\2\end{bmatrix}$. Hitung $\mathbf{z}$ dan $\operatorname{ReLU}(\mathbf{z})$.
4. **Analitis.** Semua weight dan bias diisi konstanta yang sama, misalnya 0,5. Apa yang terjadi pada neuron dalam satu hidden layer, dan bagaimana memperbaikinya?
5. **Analitis dan numerik.** Diberikan $\boldsymbol{\delta}=\begin{bmatrix}0{,}5\\-1\end{bmatrix}$, $\mathbf{a}=\begin{bmatrix}2\\0\\1\end{bmatrix}$, $\eta=0{,}2$. Hitung gradient $\mathbf{W}$ dan perubahan $\Delta\mathbf{W}$. Mengapa satu kolom bernilai nol?

## 11. Jawaban dan Pembahasan

### Jawaban 1

Shape: $8\times10$, $5\times8$, dan $3\times5$. Parameter: $(80+8)+(40+5)+(15+3)=88+45+18=\mathbf{151}$.

### Jawaban 2

Komposisi fungsi affine tetap affine: $\mathbf{W}'=\mathbf{W}^{[20]}\cdots\mathbf{W}^{[1]}$, dengan satu bias gabungan $\mathbf{b}'$. Jika lebar tersempit adalah $k$, maka $\operatorname{rank}(\mathbf{W}')\le k$. Jadi bottleneck bahkan dapat membuatnya **lebih terbatas** daripada satu matrix dense.

### Jawaban 3

$$\mathbf{z}=\begin{bmatrix}2(-1)-1(2)+1\\0(-1)+3(2)-2\\1(-1)+1(2)+0\end{bmatrix}=\begin{bmatrix}-3\\4\\1\end{bmatrix},\qquad\operatorname{ReLU}(\mathbf{z})=\begin{bmatrix}0\\4\\1\end{bmatrix}$$

### Jawaban 4

Neuron dalam layer yang sama menerima input sama dengan parameter sama, sehingga activation-nya sama. Karena weight keluarnya juga sama, error signal dan gradient-nya sama. Mereka tetap identik setelah update, sehingga layer yang lebar berperilaku seperti memiliki satu jenis fitur. Perbaikannya: inisialisasi weight acak dengan skala sesuai, misalnya He untuk ReLU.

### Jawaban 5

$$\frac{\partial\mathcal{L}}{\partial\mathbf{W}}=\boldsymbol{\delta}\mathbf{a}^\top=\begin{bmatrix}1&0&0{,}5\\-2&0&-1\end{bmatrix},\qquad\Delta\mathbf{W}=-\eta\,\boldsymbol{\delta}\mathbf{a}^\top=\begin{bmatrix}-0{,}2&0&-0{,}1\\0{,}4&0&0{,}2\end{bmatrix}$$

Kolom kedua nol karena $a_2=0$: untuk sampel ini, perubahan weight dari neuron tersebut tidak memengaruhi loss. Sampel lain tetap dapat menghasilkan gradient pada kolom itu.

## Referensi

Dasar teori diambil dari buku teks[^goodfellow] dan paper asli.[^rumelhart][^glorot][^he][^cybenko] Konvensi shape framework mengacu pada dokumentasi resmi.[^pytorch][^keras]

[^goodfellow]: [Goodfellow, Bengio, Courville. Deep Learning, Ch. 6](https://www.deeplearningbook.org/contents/mlp.html)
[^rumelhart]: [Rumelhart, Hinton, Williams (1986). Learning representations by back-propagating errors](https://doi.org/10.1038/323533a0)
[^glorot]: [Glorot, Bengio (2010). Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html)
[^he]: [He et al. (2015). Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852)
[^cybenko]: [Cybenko (1989). Approximation by superpositions of a sigmoidal function](https://doi.org/10.1007/BF02551274)
[^pytorch]: [PyTorch: torch.nn.Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html)
[^keras]: [Keras: Dense layer](https://keras.io/api/layers/core_layers/dense/)

## Catatan Kepatuhan Format

> [!info] Batasan
> - Struktur mengikuti [spesifikasi OKF v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md). Belum diuji dengan validator OKF.
> - `[[WikiLinks]]` tidak dipakai karena OKF tidak menganggapnya sebagai link.
> - LaTeX, Mermaid, dan callout adalah ekstensi di luar CommonMark/GFM. Obsidian mendukungnya, tetapi consumer OKF lain mungkin menampilkannya sebagai teks, code block, atau blockquote biasa.
> - `status: draft` dan tanpa field `verified`: isi belum ditinjau manusia.