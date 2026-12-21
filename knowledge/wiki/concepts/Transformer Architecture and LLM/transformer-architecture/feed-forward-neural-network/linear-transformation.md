---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:linear-transformation
title: "Linear Transformation"
description: "Materi pembelajaran tentang transformasi linear/afin z = Wx + b sebagai blok dasar lapisan Feed Forward Neural Network: definisi, geometri, formulasi matematis, contoh numerik, dan backpropagation."
type: Learning Material
aliases:
  - Linear Transformation
  - Transformasi Linear
  - Fully Connected Layer
  - Dense Layer
  - Affine Layer
tags: [deep-learning, feed-forward-neural-network, linear-algebra, linear-transformation, obsidian]
language: id
sources:
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/
    title: "Goodfellow, Bengio, Courville (2016). Deep Learning. MIT Press."
  - id: d2l
    resource: https://d2l.ai/
    title: "Zhang, Lipton, Li, Smola. Dive into Deep Learning."
  - id: strang
    resource: https://math.mit.edu/~gs/linearalgebra/
    title: "Strang. Introduction to Linear Algebra."
  - id: hornik1989
    resource: https://doi.org/10.1016/0893-6080(89)90020-8
    title: "Hornik, Stinchcombe, White (1989). Multilayer feedforward networks are universal approximators. Neural Networks 2(5):359-366."
  - id: rumelhart1986
    resource: https://doi.org/10.1038/323533a0
    title: "Rumelhart, Hinton, Williams (1986). Learning representations by back-propagating errors. Nature 323:533-536."
generated:
  by: "claude/sonnet-5.5"
  at: "2026-12-21T06:30:00Z"
---

# Linear Transformation pada Feed Forward Neural Network

> [!info] Posisi materi
> Topik ini adalah bagian dari bab **Feed Forward Neural Network (FFNN)**. Materi ini membahas operasi yang terjadi *sebelum* fungsi aktivasi pada setiap lapisan: $\mathbf{z} = W\mathbf{x} + \mathbf{b}$. Topik terkait yang berada di luar cakupan dokumen ini (fungsi aktivasi, loss function, dan algoritma optimisasi) hanya disinggung seperlunya.

> [!warning] Status kepatuhan OKF
> Dokumen ini disusun menurut OKF **v0.3**, tetapi teks `SPEC.md` tidak dapat dibuka langsung saat penyusunan. Aturan yang dipakai diverifikasi dari ringkasan sekunder (dokumentasi DataHub, yang merujuk ke spesifikasi final 18 November 2026). Rincian ada di bagian [Catatan Kepatuhan OKF dan Keterbatasan](#catatan-kepatuhan-okf-dan-keterbatasan).

---

## 1. Prasyarat dan Dasar-Dasar

### 1.1 Skalar, vektor, dan matriks

| Objek | Notasi | Bentuk (shape) | Contoh |
|---|---|---|---|
| Skalar | $a$ | $1$ | $a = 3$ |
| Vektor (kolom) | $\mathbf{x}$ | $n \times 1$ | $\mathbf{x} = [1, 2, -1]^\top$ |
| Matriks | $W$ | $m \times n$ | $m$ baris, $n$ kolom |
| Transpos | $W^\top$ | $n \times m$ | baris menjadi kolom |

Dalam dokumen ini seluruh vektor adalah **vektor kolom**, kecuali dinyatakan lain.

### 1.2 Perkalian matriks-vektor

Jika $W \in \mathbb{R}^{m \times n}$ dan $\mathbf{x} \in \mathbb{R}^{n}$, maka $W\mathbf{x} \in \mathbb{R}^{m}$ dengan elemen

$$
(W\mathbf{x})_i = \sum_{j=1}^{n} W_{ij}\, x_j .
$$

Ada dua cara memandangnya, dan keduanya berguna:

1. **Pandangan baris:** elemen ke-$i$ adalah *dot product* baris ke-$i$ dari $W$ dengan $\mathbf{x}$.
2. **Pandangan kolom:** $W\mathbf{x}$ adalah *kombinasi linear* kolom-kolom $W$ dengan koefisien $x_1, \dots, x_n$.

> [!note] Syarat dimensi
> Perkalian $W\mathbf{x}$ hanya terdefinisi bila jumlah kolom $W$ sama dengan dimensi $\mathbf{x}$. Kesalahan *shape mismatch* adalah galat paling umum saat mengimplementasikan FFNN.

### 1.3 Definisi transformasi linear

Sebuah fungsi $T: \mathbb{R}^n \to \mathbb{R}^m$ disebut **transformasi linear** (*linear transformation*) bila untuk semua $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$ dan skalar $c$ berlaku

$$
T(\mathbf{u} + \mathbf{v}) = T(\mathbf{u}) + T(\mathbf{v}), \qquad T(c\,\mathbf{u}) = c\,T(\mathbf{u}).
$$

Setiap transformasi linear dari $\mathbb{R}^n$ ke $\mathbb{R}^m$ dapat dinyatakan sebagai $T(\mathbf{x}) = W\mathbf{x}$ untuk suatu matriks tunggal $W \in \mathbb{R}^{m \times n}$.[^strang]

### 1.4 Konsep aljabar linear pendukung

| Konsep | Makna singkat | Relevansi pada FFNN |
|---|---|---|
| Rank | Dimensi ruang kolom $W$; $\operatorname{rank}(W) \le \min(m, n)$ | Membatasi dimensi informasi yang bisa lewat |
| Null space | Himpunan $\mathbf{x}$ dengan $W\mathbf{x} = \mathbf{0}$ | Arah input yang "dihapus" lapisan |
| Komposisi | $T_2 \circ T_1$ berkorespondensi dengan $W_2 W_1$ | Dasar argumen runtuhnya jaringan tanpa aktivasi |
| Turunan (Jacobian) | Untuk $T(\mathbf{x}) = W\mathbf{x}$, Jacobian adalah $W$ | Dasar backpropagation |

### 1.5 Hubungan dengan topik utama

Satu lapisan FFNN *fully connected* memetakan vektor input ke vektor pra-aktivasi dengan transformasi linear (lebih tepatnya afin), kemudian menerapkan fungsi non-linear elemen-demi-elemen. Memahami operasi pertama secara mendalam adalah syarat untuk memahami ukuran parameter, aliran dimensi, dan gradien pada seluruh jaringan.[^goodfellow2016] [^d2l]

---

## 2. Latar Belakang Masalah dan Motivasi

### 2.1 Masalah yang ingin diselesaikan

Banyak tugas pembelajaran mesin berbentuk memetakan input berdimensi tinggi (piksel, token, fitur tabular) ke keluaran yang bermakna (kelas, nilai regresi). Kita membutuhkan keluarga fungsi yang:

1. **dapat diparameterisasi** dengan jumlah parameter terbatas,
2. **dapat dihitung efisien** (perkalian matriks sangat cepat pada CPU/GPU),
3. **dapat diturunkan** sehingga parameter dapat dioptimasi dengan *gradient descent*.

Transformasi linear memenuhi ketiganya dan menjadi blok pembangun dasar.

### 2.2 Keterbatasan pendekatan sebelumnya

- **Fitur buatan tangan (*hand-crafted features*)** membutuhkan keahlian domain dan tidak otomatis menyesuaikan diri terhadap data.
- **Model linear tunggal** (misalnya regresi linear atau perceptron satu lapisan) hanya dapat merepresentasikan fungsi linear/afin dari input. Contoh klasik yang tidak dapat diselesaikan perceptron satu lapisan adalah fungsi **XOR**, karena kedua kelasnya tidak terpisah secara linear.

### 2.3 Mengapa transformasi linear tetap diperlukan

Transformasi linear **belajar representasi**: matriks $W$ menentukan kombinasi fitur input mana yang dibentuk, dan ukuran $m$ menentukan dimensi representasi baru. Kekuatan ekspresif jaringan muncul ketika transformasi linear **disisipi** fungsi non-linear. Teorema aproksimasi universal (Hornik dkk., 1989) menunjukkan bahwa FFNN dengan satu lapisan tersembunyi dan fungsi aktivasi *squashing* dapat mengaproksimasi fungsi kontinu secara sembarang baik pada himpunan kompak, asalkan unit tersembunyi cukup banyak.[^hornik1989]

### 2.4 Signifikansi praktis

Operasi $W\mathbf{x} + \mathbf{b}$ muncul di: lapisan *dense* pada klasifikasi dan regresi, *classifier head* di atas CNN, proyeksi $Q, K, V$ pada Transformer, serta lapisan *embedding* dan *output projection* pada model bahasa. Di *framework* seperti PyTorch dan TensorFlow, ini diimplementasikan sebagai `nn.Linear` dan `Dense`.

---

## 3. Definisi dan Konsep Inti

### 3.1 Lapisan linear (affine layer)

Untuk lapisan dengan $n$ input dan $m$ output, **lapisan linear** didefinisikan sebagai

$$
\mathbf{z} = W\mathbf{x} + \mathbf{b}, \qquad W \in \mathbb{R}^{m \times n},\ \mathbf{b} \in \mathbb{R}^{m}.
$$

### 3.2 Istilah penting

| Istilah | Definisi |
|---|---|
| Bobot (*weight*) $W$ | Matriks parameter yang dapat dilatih; $W_{ij}$ adalah kekuatan koneksi dari input ke-$j$ ke neuron ke-$i$ |
| Bias $\mathbf{b}$ | Vektor parameter penggeser; $b_i$ menggeser keluaran neuron ke-$i$ |
| Pra-aktivasi (*pre-activation*) $\mathbf{z}$ | Keluaran transformasi sebelum fungsi aktivasi |
| Aktivasi $\mathbf{a}$ | $\mathbf{a} = f(\mathbf{z})$, dengan $f$ diterapkan elemen-demi-elemen |
| Fan-in / fan-out | Jumlah input ($n$) / jumlah output ($m$) lapisan |

### 3.3 Salah kaprah yang umum

> [!warning] "Linear" vs "Afin"
> Secara matematis ketat, $\mathbf{x} \mapsto W\mathbf{x} + \mathbf{b}$ adalah transformasi **afin** (*affine*), bukan linear, kecuali $\mathbf{b} = \mathbf{0}$. Sebab: $T(\mathbf{0}) = \mathbf{b} \neq \mathbf{0}$ dan $T(c\mathbf{u}) \ne cT(\mathbf{u})$ bila $\mathbf{b} \ne \mathbf{0}$. Dalam literatur deep learning, istilah "linear layer" hampir selalu berarti transformasi afin ini. Dokumen ini mengikuti kebiasaan tersebut dan menandai perbedaannya bila penting.

Tiga kekeliruan lain:

1. **"Jaringan dalam lebih ekspresif walau tanpa aktivasi."** Salah: tanpa non-linearitas, tumpukan lapisan linear ekuivalen dengan satu lapisan (lihat [§4.4](#44-komposisi-tanpa-aktivasi-runtuh-menjadi-satu-lapisan)).
2. **"Bias tidak penting."** Tanpa bias, hiperplanar keputusan neuron wajib melewati titik asal.
3. **"$W$ dan $W^\top$ bisa dipertukarkan."** Konvensi kolom ($W\mathbf{x}$) dan konvensi baris ($XW^\top$) menghasilkan hasil yang sama hanya jika bentuk matriks diatur dengan benar (lihat [§5.5](#55-bentuk-batch-dan-konvensi-framework)).

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Pandangan satu neuron

Setiap baris $W$ mendefinisikan satu neuron. Neuron ke-$i$ menghitung

$$
z_i = \mathbf{w}_i^\top \mathbf{x} + b_i = \sum_{j=1}^{n} W_{ij} x_j + b_i .
$$

Jadi lapisan dengan $m$ neuron adalah $m$ unit *dot product* paralel yang berbagi input yang sama.

### 4.2 Arsitektur dan aliran data

```mermaid
flowchart LR
    X["Input x (n dimensi)"] --> L1["Transformasi linear 1: z1 = W1 x + b1"]
    L1 --> A1["Aktivasi: a1 = f(z1)"]
    A1 --> L2["Transformasi linear 2: z2 = W2 a1 + b2"]
    L2 --> A2["Aktivasi atau output: y = g(z2)"]
```

**Penjelasan diagram.** Data mengalir satu arah (*feed forward*). Setiap kotak "Transformasi linear" adalah operasi bab ini; setiap kotak "Aktivasi" menyisipkan non-linearitas. Dimensi keluaran lapisan ke-$l$ menentukan dimensi input lapisan ke-$(l+1)$.

### 4.3 Interpretasi geometris

Matriks $W \in \mathbb{R}^{m \times n}$ memetakan ruang $\mathbb{R}^n$ ke $\mathbb{R}^m$. Untuk kasus persegi 2D, beberapa transformasi dasar:

| Efek | Matriks | Contoh pada $[3,4]^\top$ |
|---|---|---|
| Penskalaan (*scaling*) | $\begin{bmatrix}2&0\\0&0.5\end{bmatrix}$ | $[6, 2]^\top$ |
| Rotasi $90^\circ$ berlawanan jarum jam | $\begin{bmatrix}0&-1\\1&0\end{bmatrix}$ | $[-4, 3]^\top$ |
| Geseran (*shear*) | $\begin{bmatrix}1&1\\0&1\end{bmatrix}$ | $[7, 4]^\top$ |
| Proyeksi ke sumbu-$x$ (*rank* 1) | $\begin{bmatrix}1&0\\0&0\end{bmatrix}$ | $[3, 0]^\top$ |

Setiap matriks nyata memiliki dekomposisi nilai singular (SVD) $W = U\Sigma V^\top$: sebuah rotasi/pencerminan ($V^\top$), penskalaan sepanjang sumbu ($\Sigma$), lalu rotasi/pencerminan lain ($U$).[^strang] Konsekuensinya, transformasi linear selalu **mempertahankan garis lurus dan titik asal**, serta memetakan grid reguler menjadi grid jajaran genjang. Bias hanya menambahkan **translasi**.

> [!tip] Intuisi
> Satu lapisan linear "memutar, meregangkan, dan menggeser" ruang data. Hanya lewat non-linearitas, ruang itu dapat "ditekuk" agar kelas yang saling bertumpuk menjadi terpisah.

### 4.4 Komposisi tanpa aktivasi runtuh menjadi satu lapisan

Bila dua lapisan afin ditumpuk tanpa aktivasi:

$$
\mathbf{y} = W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = \underbrace{(W_2W_1)}_{W'}\mathbf{x} + \underbrace{(W_2\mathbf{b}_1 + \mathbf{b}_2)}_{\mathbf{b}'} .
$$

Hasilnya tetap satu transformasi afin. Oleh sebab itu fungsi aktivasi non-linear mutlak diperlukan agar kedalaman memberi kekuatan tambahan.[^goodfellow2016]

### 4.5 Rank dan bottleneck

$\operatorname{rank}(W) \le \min(m, n)$. Bila $m < n$ (lapisan menyempit), informasi pasti hilang: terdapat *null space* berdimensi minimal $n - m$ yang dikirim ke nol. Bila $m > n$, keluaran tetap hidup pada subruang berdimensi paling banyak $n$ di dalam $\mathbb{R}^m$; lapisan melebar tidak menambah informasi baru, hanya menyediakan lebih banyak "fitur" untuk disaring aktivasi berikutnya.

### 4.6 Jumlah parameter dan biaya komputasi

| Besaran | Rumus |
|---|---|
| Parameter bobot | $mn$ |
| Parameter bias | $m$ |
| Total parameter | $mn + m = m(n+1)$ |
| Operasi perkalian-penjumlahan (satu sampel) | $\approx mn$ |

Contoh: lapisan $784 \to 128$ memiliki $128 \times 784 + 128 = 100.480$ parameter.

### 4.7 Asumsi, kelebihan, dan kekurangan

| Aspek | Penjelasan |
|---|---|
| Kelebihan | Sederhana, cepat (dioptimasi BLAS/GPU), gradien analitik tertutup, mudah dianalisis |
| Kekurangan | Tidak menangkap struktur lokal/spasial (dibanding konvolusi); parameter tumbuh kuadratik terhadap lebar; tak ekspresif sendirian |
| Asumsi | Input berupa vektor berdimensi tetap; semua fitur input terhubung ke semua neuron (*fully connected*) |
| Praktik | Inisialisasi bobot (mis. skema Xavier/He) penting agar skala aktivasi dan gradien stabil |

### 4.8 Aplikasi dan kasus penggunaan

- **Klasifikasi dan regresi tabular:** tumpukan lapisan linear + aktivasi (MLP).
- **Classifier head:** lapisan linear terakhir memetakan fitur ke *logit* kelas.
- **Transformer:** proyeksi linear $Q, K, V$, proyeksi keluaran, dan sub-lapisan FFN.
- **Reduksi dimensi:** lapisan linear dengan $m < n$ berfungsi seperti proyeksi (mirip PCA, tetapi dilatih end-to-end).

---

## 5. Formulasi Matematis dan Persamaan

### 5.1 Tabel simbol

| Simbol | Arti | Bentuk |
|---|---|---|
| $n$ | Dimensi input (fan-in) | skalar |
| $m$ | Dimensi output (fan-out) | skalar |
| $\mathbf{x}$ | Vektor input | $n \times 1$ |
| $W$ | Matriks bobot | $m \times n$ |
| $\mathbf{b}$ | Vektor bias | $m \times 1$ |
| $\mathbf{z}$ | Pra-aktivasi | $m \times 1$ |
| $f$ | Fungsi aktivasi (elemen-demi-elemen) | $\mathbb{R}\to\mathbb{R}$ |
| $\mathbf{a}$ | Aktivasi, $\mathbf{a}=f(\mathbf{z})$ | $m \times 1$ |
| $L$ | Loss skalar | skalar |
| $\boldsymbol{\delta}$ | Gradien loss terhadap $\mathbf{z}$, $\partial L/\partial \mathbf{z}$ | $m \times 1$ |
| $B$ | Ukuran batch | skalar |

### 5.2 Persamaan (1): transformasi afin satu lapisan

$$
\mathbf{z} = W\mathbf{x} + \mathbf{b} \tag{1}
$$

- **Arti simbol:** lihat tabel di atas.
- **Cara membaca:** "$\mathbf{z}$ sama dengan $W$ dikali $\mathbf{x}$, ditambah $\mathbf{b}$."
- **Hubungan antarvariabel:** setiap $z_i$ adalah kombinasi linear berbobot semua input ditambah satu konstanta.
- **Intuisi:** neuron $i$ mengukur seberapa searah $\mathbf{x}$ dengan vektor bobot $\mathbf{w}_i$ (dot product), lalu menggeser hasilnya dengan bias.
- **Asumsi dan kondisi:** $\mathbf{x}$ berdimensi tetap $n$; $W$ dan $\mathbf{b}$ konstan terhadap input (dibagi untuk semua sampel).
- **Peran:** operasi inti setiap lapisan *fully connected*.

### 5.3 Persamaan (2): bentuk komponen

$$
z_i = \sum_{j=1}^{n} W_{ij}\,x_j + b_i, \qquad i = 1,\dots,m \tag{2}
$$

Dibaca: "pra-aktivasi neuron ke-$i$ adalah jumlah dari hasil kali bobot $W_{ij}$ dengan input $x_j$ untuk semua $j$, ditambah bias $b_i$." Persamaan ini identik dengan (1), hanya dituliskan per elemen; berguna untuk implementasi manual dan turunan gradien.

### 5.4 Persamaan (3): koordinat homogen

Dengan memperluas input menjadi $\tilde{\mathbf{x}} = [\mathbf{x};\,1] \in \mathbb{R}^{n+1}$ dan $\tilde{W} = [\,W \;\; \mathbf{b}\,] \in \mathbb{R}^{m \times (n+1)}$:

$$
\mathbf{z} = \tilde{W}\,\tilde{\mathbf{x}} \tag{3}
$$

Dibaca: "transformasi afin $=$ transformasi linear murni pada ruang yang diperluas satu dimensi." Intuisinya, bias diperlakukan sebagai bobot untuk input konstan $1$. Ini menyederhanakan penurunan teori, tetapi implementasi praktis biasanya memisahkan $\mathbf{b}$.

### 5.5 Bentuk batch dan konvensi framework

Untuk $B$ sampel yang disusun sebagai **baris** matriks $X \in \mathbb{R}^{B \times n}$:

$$
Z = X W^\top + \mathbf{1}_B\, \mathbf{b}^\top \tag{4}
$$

dengan $Z \in \mathbb{R}^{B \times m}$ dan $\mathbf{1}_B$ vektor kolom berisi angka satu (bias di-*broadcast* ke setiap baris). Baris ke-$k$ dari $Z$ sama dengan $(W\mathbf{x}^{(k)} + \mathbf{b})^\top$. Konvensi ini dipakai oleh `torch.nn.Linear`, yang menyimpan bobot berbentuk $(m, n)$ (out_features, in_features) dan menghitung $XW^\top + \mathbf{b}$. Konvensi lain (misalnya sebagian materi/TensorFlow lama) menyimpan bobot sebagai $n \times m$ dan menghitung $XW + \mathbf{b}$; selalu periksa bentuknya.

### 5.6 Persamaan (5)–(7): gradien (backpropagation)

Misalkan $L$ adalah loss skalar dan $\boldsymbol{\delta} = \partial L / \partial \mathbf{z} \in \mathbb{R}^m$ sudah diketahui dari lapisan di atasnya. Maka

$$
\frac{\partial L}{\partial W} = \boldsymbol{\delta}\,\mathbf{x}^\top \tag{5}
$$

$$
\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol{\delta} \tag{6}
$$

$$
\frac{\partial L}{\partial \mathbf{x}} = W^\top \boldsymbol{\delta} \tag{7}
$$

- **Cara membaca (5):** "gradien terhadap bobot adalah *outer product* antara sinyal galat $\boldsymbol{\delta}$ dan input $\mathbf{x}$." Elemen $(i,j)$ bernilai $\delta_i x_j$: bobot $W_{ij}$ diubah proporsional terhadap galat neuron $i$ dan aktivitas input $j$.
- **Cara membaca (6):** bias menerima galat neuron apa adanya karena $\partial z_i/\partial b_i = 1$.
- **Cara membaca (7):** galat dirambatkan mundur ke input melalui **transpos** $W$ (karena Jacobian $\partial \mathbf{z}/\partial\mathbf{x} = W$). Hasilnya menjadi $\boldsymbol{\delta}$ bagi lapisan sebelumnya setelah dikalikan turunan aktivasi.
- **Kondisi:** berlaku untuk satu sampel; untuk batch, gradien $W$ dan $\mathbf{b}$ dijumlahkan (atau dirata-ratakan) atas sampel, yakni $\partial L/\partial W = \sum_k \boldsymbol{\delta}^{(k)} \mathbf{x}^{(k)\top}$.
- **Peran:** inilah rumus yang dipakai algoritma backpropagation untuk memperbarui parameter.[^rumelhart1986]

### 5.7 Persamaan (8): pembaruan parameter

$$
W \leftarrow W - \eta\,\frac{\partial L}{\partial W}, \qquad \mathbf{b} \leftarrow \mathbf{b} - \eta\,\frac{\partial L}{\partial \mathbf{b}} \tag{8}
$$

dengan $\eta > 0$ adalah *learning rate*. Dibaca: "geser parameter berlawanan arah gradien dengan langkah sebesar $\eta$." Ini bentuk paling sederhana (*gradient descent*); optimizer seperti Adam memodifikasi langkah ini.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Satu lapisan $3 \to 2$ sebagai graf koneksi

```mermaid
flowchart LR
    x1(("x1")) --> z1(("z1"))
    x2(("x2")) --> z1
    x3(("x3")) --> z1
    x1 --> z2(("z2"))
    x2 --> z2
    x3 --> z2
    b1["b1"] -.-> z1
    b2["b2"] -.-> z2
```

**Penjelasan.** Setiap garis padat adalah satu elemen $W_{ij}$ (total $2 \times 3 = 6$ bobot). Garis putus-putus adalah bias. Setiap neuron keluaran terhubung ke **semua** input; inilah arti *fully connected*.

### 6.2 Aliran dimensi pada jaringan $n \to h \to k$

```mermaid
flowchart TB
    A["x : n x 1"] --> B["W1 : h x n, b1 : h x 1"]
    B --> C["z1 : h x 1"]
    C --> D["a1 = f(z1) : h x 1"]
    D --> E["W2 : k x h, b2 : k x 1"]
    E --> F["z2 : k x 1"]
```

**Penjelasan.** Kolom $W_1$ harus sama dengan $n$ dan kolom $W_2$ harus sama dengan $h$. Diagram ini adalah alat cepat untuk memeriksa konsistensi dimensi.

### 6.3 Urutan forward dan backward

```mermaid
sequenceDiagram
    participant X as Input x
    participant LIN as Lapisan Linear
    participant ACT as Aktivasi f
    participant LOSS as Loss L
    X->>LIN: z = Wx + b
    LIN->>ACT: z
    ACT->>LOSS: a = f(z)
    LOSS-->>ACT: dL/da
    ACT-->>LIN: delta = dL/dz
    LIN-->>X: W^T delta (ke lapisan sebelumnya)
    Note over LIN: dL/dW = delta x^T dan dL/db = delta
```

**Penjelasan.** Panah padat adalah *forward pass*, panah putus-putus adalah *backward pass*. Lapisan linear menyimpan $\mathbf{x}$ dari forward pass karena dibutuhkan untuk menghitung $\partial L/\partial W$.

### 6.4 Ilustrasi berbasis teks: $W\mathbf{x}$

```text
        W (2x3)             x (3x1)      Wx (2x1)
  [ 0.5  -1.0   2.0 ]     [  1 ]     [ 0.5*1 + (-1)*2 + 2*(-1) ]   [ -3.5 ]
  [ 1.0   0.0   0.5 ]  *  [  2 ]  =  [ 1.0*1 +   0*2 + 0.5*(-1) ] = [  0.5 ]
                          [ -1 ]
```

---

## 7. Contoh Numerik dan Ilustrasi Praktis

### 7.1 Contoh A: forward pass satu sampel

Diberikan lapisan $3 \to 2$:

$$
W = \begin{bmatrix} 0{,}5 & -1 & 2 \\ 1 & 0 & 0{,}5 \end{bmatrix},\quad
\mathbf{b} = \begin{bmatrix} 0{,}1 \\ -0{,}2 \end{bmatrix},\quad
\mathbf{x} = \begin{bmatrix} 1 \\ 2 \\ -1 \end{bmatrix}.
$$

**Langkah 1: $W\mathbf{x}$**

- Baris 1: $0{,}5(1) + (-1)(2) + 2(-1) = 0{,}5 - 2 - 2 = -3{,}5$
- Baris 2: $1(1) + 0(2) + 0{,}5(-1) = 1 - 0{,}5 = 0{,}5$

**Langkah 2: tambah bias**

$$
\mathbf{z} = \begin{bmatrix} -3{,}5 + 0{,}1 \\ 0{,}5 - 0{,}2 \end{bmatrix} = \begin{bmatrix} -3{,}4 \\ 0{,}3 \end{bmatrix}.
$$

**Interpretasi.** Neuron 1 sangat "negatif" terhadap input ini (bobot positif pada $x_1$ tidak cukup melawan $-1 \cdot x_2$ dan $2 \cdot x_3$ yang negatif), sedangkan neuron 2 sedikit positif. Bila aktivasinya ReLU, neuron 1 akan mati ($0$) dan neuron 2 meneruskan $0{,}3$.

### 7.2 Contoh B: batch dua sampel

Tambahkan $\mathbf{x}^{(2)} = [0, 1, 2]^\top$. Susun $X \in \mathbb{R}^{2\times3}$ dan hitung $Z = XW^\top + \mathbf{1}\mathbf{b}^\top$ (Persamaan 4):

$$
X = \begin{bmatrix} 1 & 2 & -1 \\ 0 & 1 & 2 \end{bmatrix},\quad
W^\top = \begin{bmatrix} 0{,}5 & 1 \\ -1 & 0 \\ 2 & 0{,}5 \end{bmatrix}.
$$

$$
XW^\top = \begin{bmatrix} -3{,}5 & 0{,}5 \\ 0(0{,}5) + 1(-1) + 2(2) & 0(1) + 1(0) + 2(0{,}5) \end{bmatrix}
= \begin{bmatrix} -3{,}5 & 0{,}5 \\ 3 & 1 \end{bmatrix}.
$$

$$
Z = \begin{bmatrix} -3{,}5 + 0{,}1 & 0{,}5 - 0{,}2 \\ 3 + 0{,}1 & 1 - 0{,}2 \end{bmatrix}
= \begin{bmatrix} -3{,}4 & 0{,}3 \\ 3{,}1 & 0{,}8 \end{bmatrix}.
$$

Baris pertama sama dengan Contoh A, sehingga konsisten.

### 7.3 Contoh C: bukti runtuhnya dua lapisan tanpa aktivasi

Tambahkan lapisan kedua $2 \to 1$: $W_2 = [1,\ 2]$, $b_2 = 0{,}5$. Pakai $W_1 = W$, $\mathbf{b}_1 = \mathbf{b}$, $\mathbf{x}$ dari Contoh A.

**Jalur dua lapisan:** $y = 1(-3{,}4) + 2(0{,}3) + 0{,}5 = -3{,}4 + 0{,}6 + 0{,}5 = -2{,}3$.

**Jalur satu lapisan ekuivalen** (Persamaan di §4.4):

$$
W' = W_2W_1 = [\,1(0{,}5) + 2(1),\ \ 1(-1) + 2(0),\ \ 1(2) + 2(0{,}5)\,] = [\,2{,}5,\ -1,\ 3\,],
$$

$$
b' = W_2\mathbf{b}_1 + b_2 = 1(0{,}1) + 2(-0{,}2) + 0{,}5 = 0{,}2.
$$

$$
y = W'\mathbf{x} + b' = 2{,}5(1) - 1(2) + 3(-1) + 0{,}2 = 2{,}5 - 2 - 3 + 0{,}2 = -2{,}3. \checkmark
$$

**Dengan ReLU di antara kedua lapisan:** $\mathbf{a}_1 = \text{ReLU}(\mathbf{z}_1) = [0,\ 0{,}3]^\top$, sehingga $y = 1(0) + 2(0{,}3) + 0{,}5 = 1{,}1 \neq -2{,}3$. Hasil berbeda, artinya jaringan **tidak lagi** ekuivalen dengan satu lapisan afin. Inilah peran non-linearitas.

### 7.4 Contoh D: gradien (backward pass)

Misalkan dari lapisan di atas diperoleh $\boldsymbol{\delta} = [0{,}5,\ -1]^\top$ untuk lapisan pada Contoh A.

**Gradien bobot** (Persamaan 5), $\boldsymbol{\delta}\mathbf{x}^\top$ dengan $\mathbf{x}^\top = [1, 2, -1]$:

$$
\frac{\partial L}{\partial W} = \begin{bmatrix} 0{,}5\cdot1 & 0{,}5\cdot2 & 0{,}5\cdot(-1) \\ -1\cdot1 & -1\cdot2 & -1\cdot(-1) \end{bmatrix}
= \begin{bmatrix} 0{,}5 & 1 & -0{,}5 \\ -1 & -2 & 1 \end{bmatrix}.
$$

**Gradien bias** (Persamaan 6): $[0{,}5,\ -1]^\top$.

**Gradien input** (Persamaan 7), $W^\top\boldsymbol{\delta}$:

$$
\begin{bmatrix} 0{,}5 & 1 \\ -1 & 0 \\ 2 & 0{,}5 \end{bmatrix}\begin{bmatrix} 0{,}5 \\ -1 \end{bmatrix}
= \begin{bmatrix} 0{,}25 - 1 \\ -0{,}5 + 0 \\ 1 - 0{,}5 \end{bmatrix}
= \begin{bmatrix} -0{,}75 \\ -0{,}5 \\ 0{,}5 \end{bmatrix}.
$$

**Pembaruan** dengan $\eta = 0{,}1$ (Persamaan 8): $W_{11} \leftarrow 0{,}5 - 0{,}1(0{,}5) = 0{,}45$, $b_1 \leftarrow 0{,}1 - 0{,}1(0{,}5) = 0{,}05$, dan seterusnya untuk elemen lain.

> [!tip] Verifikasi bentuk
> $\boldsymbol{\delta}\mathbf{x}^\top$ berbentuk $(2\times1)(1\times3) = 2\times3$, sama dengan $W$. Gradien parameter **selalu** berbentuk sama dengan parameternya.

---

## 8. Ringkasan dan Poin Penting

1. Lapisan *fully connected* menghitung $\mathbf{z} = W\mathbf{x} + \mathbf{b}$; $W \in \mathbb{R}^{m\times n}$, $\mathbf{b}\in\mathbb{R}^m$.
2. Secara ketat operasi ini **afin**; ia linear hanya bila $\mathbf{b}=\mathbf{0}$. Dengan koordinat homogen, keduanya setara.
3. Geometri: rotasi/penskalaan/geseran/proyeksi ruang oleh $W$, plus translasi oleh $\mathbf{b}$; kapasitas informasi dibatasi $\operatorname{rank}(W)\le\min(m,n)$.
4. Tanpa aktivasi non-linear, tumpukan lapisan runtuh menjadi satu transformasi afin ($W'=W_2W_1$, $\mathbf{b}'=W_2\mathbf{b}_1+\mathbf{b}_2$).
5. Jumlah parameter $m(n+1)$; biaya komputasi $\approx mn$ per sampel.
6. Backpropagation: $\partial L/\partial W=\boldsymbol{\delta}\mathbf{x}^\top$, $\partial L/\partial\mathbf{b}=\boldsymbol{\delta}$, $\partial L/\partial\mathbf{x}=W^\top\boldsymbol{\delta}$.
7. Waspadai konvensi bentuk: kolom ($W\mathbf{x}$) vs baris ($XW^\top$, seperti `nn.Linear`).

**Keterkaitan konsep:** transformasi linear *membentuk* representasi, aktivasi *menekuk* ruang, loss *mengukur* kualitas, dan backpropagation *menyalurkan* galat melalui transpos $W$ untuk memperbarui parameter.

---

## 9. Kartu Referensi Cepat (Cheatsheet)

**Definisi**

| Istilah | Ringkas |
|---|---|
| Linear layer | $\mathbf{z}=W\mathbf{x}+\mathbf{b}$ (afin) |
| Pra-aktivasi / aktivasi | $\mathbf{z}$ / $\mathbf{a}=f(\mathbf{z})$ |
| Fan-in / fan-out | $n$ / $m$ |
| Rank | $\le\min(m,n)$ |

**Persamaan kunci**

| Nama | Persamaan |
|---|---|
| Forward | $\mathbf{z}=W\mathbf{x}+\mathbf{b}$ |
| Komponen | $z_i=\sum_j W_{ij}x_j+b_i$ |
| Batch (baris) | $Z=XW^\top+\mathbf{1}\mathbf{b}^\top$ |
| Homogen | $\mathbf{z}=[W\ \mathbf{b}]\,[\mathbf{x};1]$ |
| Kolaps 2 lapisan | $W'=W_2W_1$, $\mathbf{b}'=W_2\mathbf{b}_1+\mathbf{b}_2$ |
| Grad. bobot | $\boldsymbol{\delta}\mathbf{x}^\top$ |
| Grad. bias | $\boldsymbol{\delta}$ |
| Grad. input | $W^\top\boldsymbol{\delta}$ |
| Update | $\theta\leftarrow\theta-\eta\,\partial L/\partial\theta$ |

**Simbol & bentuk:** $\mathbf{x}\in\mathbb{R}^{n}$, $W\in\mathbb{R}^{m\times n}$, $\mathbf{b},\mathbf{z},\boldsymbol{\delta}\in\mathbb{R}^{m}$, $X\in\mathbb{R}^{B\times n}$, $Z\in\mathbb{R}^{B\times m}$.

**Proses:** (1) hitung $\mathbf{z}$ → (2) aktivasi $f(\mathbf{z})$ → (3) simpan $\mathbf{x}$ → (4) backward: terima $\boldsymbol{\delta}$ → (5) hitung tiga gradien → (6) update parameter.

**Parameter:** parameter total $m(n+1)$; operasi $\approx mn$; hiperparameter terkait: lebar $m$, inisialisasi $W$, *learning rate* $\eta$.

**Prinsip:** tanpa non-linearitas, kedalaman tidak berguna; gradien berbentuk sama dengan parameter; periksa konvensi bentuk sebelum mengimplementasikan.

---

## 10. Evaluasi Pengetahuan

**Soal 1 (konseptual).** Jelaskan mengapa $\mathbf{x}\mapsto W\mathbf{x}+\mathbf{b}$ tidak tepat disebut transformasi linear dalam arti matematis ketat, dan jelaskan mengapa jaringan tiga lapisan *fully connected* tanpa fungsi aktivasi tidak lebih ekspresif daripada satu lapisan.

**Soal 2 (numerik).** Sebuah lapisan $2\to3$ memiliki
$W=\begin{bmatrix}1&-1\\2&0\\0&3\end{bmatrix}$, $\mathbf{b}=[0,\,1,\,-1]^\top$, dan input $\mathbf{x}=[2,\,1]^\top$. Hitung $\mathbf{z}$.

**Soal 3 (numerik).** Sebuah FFNN memiliki arsitektur $10\to20\to5$ dengan bias pada kedua lapisan. Hitung jumlah total parameter yang dapat dilatih.

**Soal 4 (analitis-numerik).** Diberikan $W_1=\begin{bmatrix}1&0\\1&1\end{bmatrix}$, $\mathbf{b}_1=[1,\,0]^\top$, $W_2=[2,\ 1]$, $b_2=3$ tanpa aktivasi. (a) Tentukan $W'$ dan $b'$ untuk satu lapisan ekuivalen. (b) Verifikasi dengan $\mathbf{x}=[1,\,2]^\top$.

**Soal 5 (analitis).** Untuk lapisan dengan $W=\begin{bmatrix}1&2\\0&1\end{bmatrix}$, input $\mathbf{x}=[3,\,-1]^\top$, dan $\boldsymbol{\delta}=[1,\,2]^\top$, hitung $\partial L/\partial W$, $\partial L/\partial\mathbf{b}$, dan $\partial L/\partial\mathbf{x}$. Jelaskan mengapa $\partial L/\partial\mathbf{x}$ memakai $W^\top$ dan bukan $W$.

---

## 11. Jawaban dan Pembahasan

**Jawaban Soal 1.**
Transformasi linear harus memenuhi $T(\mathbf{0})=\mathbf{0}$ serta aditivitas dan homogenitas. Untuk $T(\mathbf{x})=W\mathbf{x}+\mathbf{b}$, $T(\mathbf{0})=\mathbf{b}$, sehingga bila $\mathbf{b}\neq\mathbf{0}$ sifat tersebut gagal; operasi ini adalah transformasi **afin**. Untuk tiga lapisan tanpa aktivasi:
$\mathbf{y}=W_3(W_2(W_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2)+\mathbf{b}_3=(W_3W_2W_1)\mathbf{x}+(W_3W_2\mathbf{b}_1+W_3\mathbf{b}_2+\mathbf{b}_3)$,
yaitu satu transformasi afin dengan $W'=W_3W_2W_1$ dan $\mathbf{b}'$ sesuai. Karena komposisi fungsi afin selalu afin, kelas fungsi yang dapat dipelajari tidak bertambah.

**Jawaban Soal 2.**
- $W\mathbf{x}$: baris 1: $1(2)+(-1)(1)=1$; baris 2: $2(2)+0(1)=4$; baris 3: $0(2)+3(1)=3$.
- Tambah bias: $z_1=1+0=1$, $z_2=4+1=5$, $z_3=3-1=2$.
- $\mathbf{z}=[1,\,5,\,2]^\top$.

**Jawaban Soal 3.**
- Lapisan 1 ($10\to20$): $20\times10+20=220$.
- Lapisan 2 ($20\to5$): $5\times20+5=105$.
- Total: $220+105=\mathbf{325}$ parameter.

**Jawaban Soal 4.**
(a) $W'=W_2W_1=[\,2(1)+1(1),\ 2(0)+1(1)\,]=[\,3,\ 1\,]$.
$b'=W_2\mathbf{b}_1+b_2=2(1)+1(0)+3=5$.
(b) Dua lapisan: $W_1\mathbf{x}=[1,\ 1+2]=[1,\,3]$; $+\mathbf{b}_1=[2,\,3]$; $y=2(2)+1(3)+3=10$.
Satu lapisan: $3(1)+1(2)+5=10$. Hasilnya sama. $\checkmark$

**Jawaban Soal 5.**
- $\partial L/\partial W=\boldsymbol{\delta}\mathbf{x}^\top=\begin{bmatrix}1\cdot3&1\cdot(-1)\\2\cdot3&2\cdot(-1)\end{bmatrix}=\begin{bmatrix}3&-1\\6&-2\end{bmatrix}$.
- $\partial L/\partial\mathbf{b}=\boldsymbol{\delta}=[1,\,2]^\top$.
- $\partial L/\partial\mathbf{x}=W^\top\boldsymbol{\delta}=\begin{bmatrix}1&0\\2&1\end{bmatrix}\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}1\\4\end{bmatrix}$.

Alasan transpos: dengan aturan rantai, $\dfrac{\partial L}{\partial x_j}=\sum_i\dfrac{\partial L}{\partial z_i}\dfrac{\partial z_i}{\partial x_j}=\sum_i\delta_iW_{ij}=(W^\top\boldsymbol{\delta})_j$. Perubahan $x_j$ memengaruhi semua $z_i$ melalui kolom ke-$j$ dari $W$, sehingga jumlah dilakukan atas indeks baris $i$; itu adalah perkalian dengan $W^\top$. Dimensi juga konsisten: $W^\top$ berbentuk $n\times m$ dan $\boldsymbol{\delta}$ berbentuk $m\times1$, menghasilkan vektor $n\times1$, sama seperti $\mathbf{x}$.

---

## Catatan Kepatuhan OKF dan Keterbatasan

**Yang diterapkan (menurut ringkasan OKF v0.3):**

- Bundle berupa direktori Markdown dengan YAML frontmatter; `index.md` di akar mendeklarasikan `okf_version: "0.3"` dan menautkan konsep.
- File konsep ini memiliki field wajib `type` (bebas, di sini `Learning Material`) serta `description`.
- `sources` ditulis di frontmatter dengan `id`; isi dokumen merujuknya lewat **footnote dengan label yang sama dengan `id`**.
- `generated` mencatat produsen dan waktu (format datetime lengkap dengan offset). Field `verified` sengaja tidak diisi: **dokumen ini belum ditinjau manusia**, sehingga berstatus *unverified* menurut konvensi OKF.
- `tags` ditulis sebagai daftar YAML. Field tambahan (`title`, `aliases`, `language`) adalah ekstensi; menurut ringkasan, OKF meminta konsumen mempertahankan field yang tidak dikenal.

**Keterbatasan dan ketidaksesuaian yang diakui:**

1. **Teks `SPEC.md` tidak dapat diakses langsung.** Kepatuhan diverifikasi dari ringkasan DataHub, bukan dari spesifikasi primer. Validator resmi (`skills/okf-generate/scripts/validate.py`) belum dijalankan terhadap bundle ini; disarankan menjalankannya sebelum dipakai.
2. **Konflik `[[WikiLinks]]` vs OKF.** Ringkasan menyatakan OKF mengharuskan tautan konsep berupa tautan Markdown standar (mis. `concept.md`), bukan `[[Wikilink]]`. Permintaan Obsidian agar memakai WikiLinks **tidak diikuti** untuk tautan antar-konsep demi menjaga kepatuhan OKF. Tautan Markdown relatif tetap dapat diklik di Obsidian. Tautan internal ke heading dalam satu halaman memakai sintaks tautan Markdown biasa.
3. **Tautan ke konsep lain** (fungsi aktivasi, loss, optimizer) tidak dibuat karena file-nya belum ada di bundle; menautkannya akan menghasilkan tautan rusak.
4. **Ekstensi Obsidian** yang dipakai: callout (`> [!note]`), footnote, dan Mermaid (bawaan Obsidian). Tidak ada plugin tambahan.

---

## Referensi

[^goodfellow2016]: Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*. MIT Press. Bab 6 (*Deep Feedforward Networks*). https://www.deeplearningbook.org/
[^d2l]: Zhang, A., Lipton, Z. C., Li, M., Smola, A. J. *Dive into Deep Learning*. https://d2l.ai/ (bab Multilayer Perceptrons; dirujuk sebagai bacaan pendamping).
[^strang]: Strang, G. *Introduction to Linear Algebra*. Wellesley-Cambridge Press. https://math.mit.edu/~gs/linearalgebra/ (transformasi linear, rank, SVD).
[^hornik1989]: Hornik, K., Stinchcombe, M., White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366. https://doi.org/10.1016/0893-6080(89)90020-8
[^rumelhart1986]: Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0

Sumber spesifikasi OKF yang dirujuk: dokumentasi DataHub, "What is OKF (Open Knowledge Format)?" https://docs.datahub.com/docs/standards/okf, yang menautkan ke repositori proyek https://github.com/open-knowledge-format/open-knowledge-format.
