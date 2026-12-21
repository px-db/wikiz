---
id: okf:concept:pengertian-feed-forward-network
title: "Pengertian Feed-Forward Network"
description: "Pengertian Feed Forward Network (FFN): definisi, motivasi, formulasi matematis, contoh numerik, cheatsheet, dan asesmen. Bagian dari bab Feed Forward Neural Network."
type: Reference
status: draft
confidence: 0.9
tags:
  - transformer
  - feed-forward-network
  - neural-network
  - machine-learning
sources:
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/contents/mlp.html
    title: "Goodfellow, Bengio, Courville (2016). Deep Learning, Bab 6: Deep Feedforward Networks. MIT Press."
  - id: rosenblatt1958
    resource: https://doi.org/10.1037/h0042519
    title: "Rosenblatt (1958). The perceptron: a probabilistic model for information storage and organization in the brain. Psychological Review 65(6)."
  - id: rumelhart1986
    resource: https://doi.org/10.1038/323533a0
    title: "Rumelhart, Hinton, Williams (1986). Learning representations by back-propagating errors. Nature 323."
  - id: cybenko1989
    resource: https://doi.org/10.1007/BF02551274
    title: "Cybenko (1989). Approximation by superpositions of a sigmoidal function. Mathematics of Control, Signals and Systems 2."
  - id: hornik1989
    resource: https://doi.org/10.1016/0893-6080(89)90020-8
    title: "Hornik, Stinchcombe, White (1989). Multilayer feedforward networks are universal approximators. Neural Networks 2(5)."
  - id: hornik1991
    resource: https://doi.org/10.1016/0893-6080(91)90009-T
    title: "Hornik (1991). Approximation capabilities of multilayer feedforward networks. Neural Networks 4(2)."
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani et al. (2017). Attention Is All You Need. arXiv:1706.03762."
  - id: okf
    resource: https://docs.datahub.com/docs/standards/okf
    title: "DataHub: What is OKF (Open Knowledge Format)? Ringkasan spesifikasi OKF 0.3."
generated:
  by: "claude/sonnet-5.5"
  at: "2026-12-21T00:00:00Z"
---


# Pengertian Feed Forward Network

> [!abstract] Ringkasan
> **Feed Forward Network** (FFN) adalah model parametrik berupa komposisi fungsi-fungsi berlapis yang informasinya mengalir **satu arah** dari input ke output, tanpa siklus atau umpan balik.[^goodfellow2016] Dokumen ini adalah bagian dari bab **Feed Forward Neural Network** dan membahas *pengertian* FFN: apa itu, mengapa dibutuhkan, bagaimana ia dirumuskan secara matematis, serta bagaimana ia menghitung keluaran.

> [!info] Cakupan
> Dokumen ini fokus pada **definisi dan mekanisme forward pass**. Pelatihan lengkap (backpropagation, optimisasi, regularisasi) hanya disinggung secukupnya dan sebaiknya dibahas pada topik tersendiri dalam bab yang sama.

---

## 1. Prasyarat dan Fondasi

### 1.1 Prasyarat yang dibutuhkan

| Prasyarat | Mengapa dibutuhkan untuk FFN |
|---|---|
| Vektor dan matriks | Input, aktivasi, dan bobot direpresentasikan sebagai vektor dan matriks. |
| Perkalian matriks–vektor | Satu lapisan FFN pada dasarnya adalah $W\mathbf{a} + \mathbf{b}$ diikuti fungsi nonlinier. |
| Fungsi dan komposisi fungsi | FFN adalah komposisi $f^{(L)} \circ \dots \circ f^{(1)}$. |
| Fungsi linier vs nonlinier | Memahami mengapa nonlinieritas wajib ada (lihat §5.9). |
| Turunan parsial dan gradien | Diperlukan untuk pelatihan (hanya disinggung di sini). |
| *Supervised learning* | FFN umumnya dilatih dari pasangan data $(\mathbf{x}, y)$. |
| Regresi linier dan logistik | Keduanya adalah kasus khusus FFN satu neuron tanpa lapisan tersembunyi. |
| Graf berarah asiklik (*directed acyclic graph*, DAG) | "Feed forward" secara formal berarti graf komputasinya tidak memiliki siklus. |

### 1.2 Terminologi dasar

| Istilah | Arti singkat |
|---|---|
| Input (*input*) | Vektor fitur $\mathbf{x}\in\mathbb{R}^{n_0}$ yang masuk ke jaringan. |
| Neuron / unit | Satuan komputasi: kombinasi linier input lalu fungsi aktivasi. |
| Lapisan (*layer*) | Kumpulan neuron yang menerima input yang sama dan dihitung paralel. |
| Bobot (*weight*) | Parameter pengali yang menentukan kekuatan hubungan antarunit. |
| Bias (*bias*) | Parameter penambah yang menggeser keluaran sebelum aktivasi. |
| Fungsi aktivasi (*activation function*) | Fungsi nonlinier skalar yang diterapkan elemen demi elemen. |
| Lapisan tersembunyi (*hidden layer*) | Lapisan di antara input dan output; nilainya tidak diamati langsung dari data. |
| *Forward propagation* | Proses menghitung keluaran dari input dengan melewati lapisan secara berurutan. |

### 1.3 Hubungan prasyarat dengan topik utama

Satu neuron adalah gabungan dua hal yang sudah dikenal: **model linier** ($\mathbf{w}^\top\mathbf{x}+b$) dan **fungsi nonlinier** $\varphi$. FFN adalah hasil **menumpuk** banyak neuron secara berlapis. Maka memahami FFN berarti memahami (a) satu neuron, (b) cara neuron disusun menjadi lapisan dengan perkalian matriks, dan (c) cara lapisan dirangkai dengan komposisi fungsi.

---

## 2. Pernyataan Masalah dan Motivasi

### 2.1 Masalah yang ingin diselesaikan

Pada *supervised learning* kita ingin menemukan fungsi $f^*$ yang memetakan input $\mathbf{x}$ ke target $y$, tetapi $f^*$ tidak diketahui; yang tersedia hanya contoh data. Kita memilih keluarga fungsi parametrik $f(\mathbf{x};\theta)$ lalu mencari $\theta$ yang membuat $f$ mendekati $f^*$.[^goodfellow2016] FFN adalah salah satu keluarga fungsi tersebut yang sangat ekspresif.

### 2.2 Keterbatasan pendekatan sebelumnya

1. **Model linier hanya dapat memisahkan data secara linier.** Contoh klasik adalah fungsi **XOR**, yang tidak dapat dipelajari oleh satu unit ambang (perceptron tunggal).[^goodfellow2016] Bukti singkatnya ada pada Soal 4.
2. **Rekayasa fitur manual (*manual feature engineering*).** Agar model linier berhasil, manusia harus merancang fitur yang tepat. Ini mahal dan bergantung pada domain.
3. **Perceptron satu lapis.** Perceptron awal[^rosenblatt1958] belum memiliki lapisan tersembunyi sehingga kapasitasnya terbatas pada pemisahan linier.

### 2.3 Mengapa FFN dibutuhkan

FFN **mempelajari representasi fitur sekaligus pengklasifikasinya**. Lapisan tersembunyi mentransformasi input ke ruang representasi baru tempat masalah menjadi lebih mudah diselesaikan oleh lapisan keluaran. Dengan algoritma *backpropagation*, parameter seluruh lapisan dapat dilatih secara efisien.[^rumelhart1986]

### 2.4 Signifikansi praktis

- Regresi dan klasifikasi pada data tabular.
- Pendekatan fungsi (*function approximation*) umum.
- Komponen di dalam arsitektur lain, misalnya sub-lapisan *position-wise feed-forward* pada Transformer.[^vaswani2017]
- Fondasi konseptual bagi arsitektur yang lebih khusus seperti CNN.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi formal

> [!note] Definisi
> **Feed Forward Network** adalah fungsi parametrik $f(\mathbf{x};\theta)$ yang dihitung oleh sebuah graf komputasi berarah **tanpa siklus**, sehingga keluaran suatu unit hanya bergantung pada unit-unit di lapisan sebelumnya. Tidak ada koneksi umpan balik (*feedback connection*) yang mengembalikan keluaran model sebagai input bagi dirinya sendiri.[^goodfellow2016]

Pada bentuk berlapis (*layered*) yang paling umum, FFN adalah komposisi

$$
f(\mathbf{x};\theta) = f^{(L)}\!\big(f^{(L-1)}(\cdots f^{(1)}(\mathbf{x})\cdots)\big)
$$

dengan $L$ adalah jumlah lapisan berparameter, dan $f^{(l)}$ adalah lapisan ke-$l$.

### 3.2 Konsep-konsep penting

| Konsep | Penjelasan |
|---|---|
| Kedalaman (*depth*) | Jumlah lapisan berparameter $L$ (umumnya tidak menghitung lapisan input). |
| Lebar (*width*) | Jumlah unit pada sebuah lapisan, $n_l$. |
| *Fully connected* (*dense*) | Setiap unit di lapisan $l$ terhubung ke semua unit di lapisan $l-1$. |
| Arsitektur | Pilihan $L$, $n_l$, dan fungsi aktivasi. |
| Hiperparameter | Pengaturan yang tidak dipelajari langsung oleh gradien (mis. $L$, $n_l$, laju belajar $\eta$). |

### 3.3 Istilah yang sering tertukar

| Istilah | Perbedaan |
|---|---|
| **FFN vs MLP** | *Multilayer perceptron* (MLP) adalah FFN yang berlapis dan *fully connected*. FFN adalah istilah yang lebih luas: CNN pun bersifat *feedforward*. Dalam praktik, banyak buku memakai keduanya hampir bergantian untuk jaringan *dense*. |
| **FFN vs RNN** | RNN memiliki siklus/umpan balik temporal; FFN tidak. |
| **"Feed forward" vs *forward pass*** | *Feedforward* adalah **sifat arsitektur** (tanpa siklus). *Forward pass* adalah **proses komputasi** menghitung keluaran. |
| **"Feed forward" vs "tanpa umpan balik saat pelatihan"** | Salah kaprah umum. Saat pelatihan, galat tetap dipropagasikan **mundur** (*backpropagation*) untuk menghitung gradien. Sifat *feedforward* hanya mengacu pada aliran komputasi **keluaran model**. |
| **Neuron buatan vs neuron biologis** | Neuron buatan hanyalah fungsi matematis sederhana; FFN tidak dimaksudkan sebagai model biologis yang akurat.[^goodfellow2016] |

---

## 4. Penjelasan Teknis Terperinci

### 4.1 Dari intuisi ke formalisme

**Intuisi.** Bayangkan lini produksi: bahan mentah (input) melewati beberapa stasiun (lapisan). Setiap stasiun mengubah bentuk bahan, dan hasil satu stasiun menjadi bahan bagi stasiun berikutnya. Tidak ada barang yang dikirim kembali ke stasiun sebelumnya selama proses produksi berlangsung.

**Formal.** Setiap "stasiun" adalah transformasi afin (kombinasi linier ditambah bias) diikuti fungsi aktivasi nonlinier. Transformasi afin mencampur fitur, sedangkan nonlinieritas membuat komposisi berlapis lebih ekspresif daripada satu transformasi linier.

### 4.2 Komponen dan cara kerjanya

1. **Lapisan input.** Hanya meneruskan $\mathbf{x}$; tidak ada komputasi berparameter.
2. **Lapisan tersembunyi.** Menghitung $\mathbf{z}^{(l)}=W^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)}$ lalu $\mathbf{a}^{(l)}=\varphi(\mathbf{z}^{(l)})$.
3. **Lapisan output.** Bentuknya bergantung tugas: linier untuk regresi, sigmoid untuk klasifikasi biner, *softmax* untuk klasifikasi multikelas.
4. **Parameter.** $\theta=\{W^{(l)},\mathbf{b}^{(l)}\}_{l=1}^{L}$.

### 4.3 Arsitektur umum

```mermaid
flowchart LR
    subgraph IN["Lapisan input"]
        x1["x₁"]
        x2["x₂"]
    end
    subgraph HID["Lapisan tersembunyi"]
        h1["h₁"]
        h2["h₂"]
        h3["h₃"]
    end
    subgraph OUT["Lapisan output"]
        y["ŷ"]
    end
    x1 --> h1 & h2 & h3
    x2 --> h1 & h2 & h3
    h1 --> y
    h2 --> y
    h3 --> y
```

**Penjelasan diagram.** Diagram menunjukkan FFN 2–3–1: dua input, tiga unit tersembunyi, satu output. Setiap panah adalah satu bobot. Semua panah mengarah ke kanan dan tidak ada panah kembali, itulah makna *feedforward*. Setiap unit tersembunyi menerima **kedua** input (*fully connected*).

### 4.4 Komputasi satu neuron

```mermaid
flowchart LR
    A["Input x"] --> B["Kombinasi linier: z = wᵀx + b"]
    B --> C["Aktivasi: a = φ(z)"]
    C --> D["Output a"]
```

**Penjelasan diagram.** Neuron melakukan dua tahap. Tahap pertama menghitung jumlah berbobot ditambah bias ($z$). Tahap kedua memasukkan $z$ ke fungsi aktivasi $\varphi$ untuk menghasilkan keluaran neuron ($a$).

### 4.5 Alur forward propagation

```mermaid
flowchart TD
    X["x = a⁽⁰⁾"] --> Z1["z⁽¹⁾ = W⁽¹⁾ a⁽⁰⁾ + b⁽¹⁾"]
    Z1 --> A1["a⁽¹⁾ = φ(z⁽¹⁾)"]
    A1 --> Z2["z⁽²⁾ = W⁽²⁾ a⁽¹⁾ + b⁽²⁾"]
    Z2 --> A2["ŷ = a⁽²⁾ = g(z⁽²⁾)"]
    A2 --> LOSS["Loss ℓ(ŷ, y)"]
```

**Penjelasan diagram.** Ini adalah *forward pass* untuk FFN dengan satu lapisan tersembunyi. Nilai mengalir secara berurutan; setiap kotak hanya bergantung pada kotak sebelumnya. $g$ adalah aktivasi lapisan output (mis. sigmoid) dan $\varphi$ aktivasi lapisan tersembunyi (mis. ReLU). *Loss* hanya dihitung saat pelatihan atau evaluasi.

### 4.6 Posisi FFN di antara arsitektur lain

```mermaid
flowchart TD
    NN["Jaringan saraf tiruan"] --> FF["Feedforward: graf tanpa siklus"]
    NN --> REC["Recurrent: ada siklus umpan balik"]
    FF --> MLP["MLP / jaringan dense"]
    FF --> CNN["CNN"]
    FF --> TFFFN["Sub-lapisan FFN dalam Transformer"]
```

**Penjelasan diagram.** FFN adalah keluarga luas yang mencakup MLP, CNN, dan modul FFN di dalam Transformer; yang membedakannya dari jaringan *recurrent* hanyalah ada atau tidaknya siklus pada graf komputasi.

### 4.7 Bagaimana FFN dilatih (ringkas)

Secara konseptual: (1) lakukan *forward pass* untuk mendapat $\hat{y}$; (2) hitung *loss*; (3) hitung gradien $\nabla_\theta J$ dengan *backpropagation*;[^rumelhart1986] (4) perbarui parameter, mis. $\theta\leftarrow\theta-\eta\nabla_\theta J$. Rinciannya dibahas pada topik terpisah.

### 4.8 Asumsi, kelebihan, dan keterbatasan

| Aspek | Penjelasan |
|---|---|
| **Asumsi** | Input berupa vektor berdimensi tetap; tidak ada struktur urutan atau spasial yang dimanfaatkan secara eksplisit; pasangan data diasumsikan berasal dari distribusi yang sama (i.i.d.) saat pelatihan. |
| **Kelebihan** | Sederhana; sangat ekspresif; belajar representasi otomatis; komputasi paralel efisien lewat perkalian matriks. |
| **Keterbatasan** | Tidak memanfaatkan struktur urutan atau spasial (CNN/RNN/Transformer lebih cocok); jumlah parameter tumbuh cepat pada input berdimensi tinggi; rentan *overfitting* tanpa regularisasi; sifatnya *black box* sehingga sulit diinterpretasi; hasil sensitif terhadap hiperparameter dan inisialisasi. |

### 4.8.1 Contoh penggunaan

Prediksi harga rumah dari fitur numerik (regresi); klasifikasi *churn* pelanggan dari data tabular (klasifikasi biner); klasifikasi digit tulisan tangan dengan input piksel yang diratakan; serta transformasi per-posisi pada sub-lapisan Transformer.[^vaswani2017]

> [!tip] Topik terkait (tanpa tautan)
> Fungsi aktivasi, Backpropagation, Gradient Descent, Regularisasi, CNN, RNN, Transformer. Topik-topik ini belum menjadi berkas dalam bundel ini sehingga sengaja tidak ditautkan (lihat catatan kepatuhan OKF di akhir dokumen).

---

## 5. Formulasi Matematis dan Persamaan

### 5.0 Tabel simbol

| Simbol | Arti | Dimensi / Keterangan |
|---|---|---|
| $\mathbf{x}$ | Vektor input | $\mathbb{R}^{n_0}$ |
| $L$ | Jumlah lapisan berparameter | bilangan bulat $\ge 1$ |
| $n_l$ | Jumlah unit pada lapisan $l$ | $n_0$ = dimensi input |
| $W^{(l)}$ | Matriks bobot lapisan $l$ | $\mathbb{R}^{n_l\times n_{l-1}}$ |
| $\mathbf{b}^{(l)}$ | Vektor bias lapisan $l$ | $\mathbb{R}^{n_l}$ |
| $\mathbf{z}^{(l)}$ | Pra-aktivasi lapisan $l$ | $\mathbb{R}^{n_l}$ |
| $\mathbf{a}^{(l)}$ | Aktivasi lapisan $l$; $\mathbf{a}^{(0)}=\mathbf{x}$ | $\mathbb{R}^{n_l}$ |
| $\varphi, g$ | Aktivasi lapisan tersembunyi, aktivasi lapisan output | fungsi skalar (elemen demi elemen) |
| $\hat{y}$ | Prediksi model, $\hat{y}=\mathbf{a}^{(L)}$ | bergantung tugas |
| $\theta$ | Seluruh parameter $\{W^{(l)},\mathbf{b}^{(l)}\}$ | himpunan parameter |
| $\ell$ | Fungsi *loss* untuk satu sampel | skalar $\ge 0$ |
| $J(\theta)$ | Rata-rata *loss* (*empirical risk*) | skalar |
| $N$ | Jumlah sampel pelatihan | bilangan bulat |
| $\eta$ | Laju belajar (*learning rate*) | skalar $>0$ |

### 5.1 Satu neuron

$$
z = \mathbf{w}^\top \mathbf{x} + b = \sum_{j=1}^{n} w_j x_j + b, \qquad a = \varphi(z)
$$

- **Simbol:** $w_j$ bobot input ke-$j$; $b$ bias; $\varphi$ aktivasi.
- **Dibaca:** "$z$ sama dengan jumlah dari semua input dikali bobotnya masing-masing, ditambah bias; keluaran $a$ adalah $\varphi$ dari $z$."
- **Intuisi:** $z$ mengukur seberapa searah $\mathbf{x}$ dengan pola $\mathbf{w}$; $b$ menggeser ambang; $\varphi$ memutuskan bagaimana skor tersebut diubah menjadi keluaran.
- **Asumsi:** $\mathbf{x}$ dan $\mathbf{w}$ berdimensi sama.
- **Peran:** unit komputasi dasar. Bila $\varphi$ adalah identitas dan $\hat{y}=z$, ini regresi linier; bila $\varphi$ sigmoid, ini regresi logistik.

### 5.2 Satu lapisan dalam bentuk matriks

$$
\mathbf{z}^{(l)} = W^{(l)}\,\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}, \qquad \mathbf{a}^{(l)} = \varphi^{(l)}\!\big(\mathbf{z}^{(l)}\big)
$$

- **Simbol:** lihat tabel §5.0; $\varphi^{(l)}$ diterapkan elemen demi elemen.
- **Dibaca:** "Pra-aktivasi lapisan $l$ adalah matriks bobot kali aktivasi lapisan sebelumnya, ditambah bias. Aktivasi lapisan $l$ adalah fungsi aktivasi dari pra-aktivasi tersebut."
- **Intuisi:** baris ke-$i$ dari $W^{(l)}$ adalah vektor bobot neuron ke-$i$. Satu perkalian matriks menghitung **semua neuron lapisan** sekaligus, inilah alasan FFN efisien di perangkat keras paralel.
- **Asumsi:** lapisan *fully connected*. Untuk $B$ sampel sekaligus (*batch*), $\mathbf{a}^{(l-1)}$ menjadi matriks $n_{l-1}\times B$ dan bias di-*broadcast*.
- **Peran:** blok bangunan berulang dari FFN.

### 5.3 Forward propagation (komposisi seluruh jaringan)

$$
\mathbf{a}^{(0)}=\mathbf{x},\qquad \mathbf{a}^{(l)}=\varphi^{(l)}\!\big(W^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)}\big)\ \ (l=1,\dots,L),\qquad \hat{y}=\mathbf{a}^{(L)}
$$

- **Dibaca:** "Mulai dari input, terapkan rumus lapisan berulang dari lapisan 1 hingga $L$; hasil lapisan terakhir adalah prediksi."
- **Intuisi:** rangkaian transformasi yang setiap tahapnya hanya memerlukan hasil tahap sebelumnya, itulah sifat *feedforward*.
- **Asumsi:** dimensi cocok antarlapisan: $W^{(l)}$ berukuran $n_l\times n_{l-1}$.
- **Peran:** definisi operasional fungsi $f(\mathbf{x};\theta)$ yang dihasilkan FFN.

### 5.4 Fungsi aktivasi umum

**Sigmoid**

$$
\sigma(z)=\frac{1}{1+e^{-z}}\in(0,1)
$$

Dibaca: "satu dibagi satu ditambah eksponen negatif $z$." Memampatkan bilangan real ke interval (0,1) sehingga dapat ditafsirkan sebagai probabilitas pada klasifikasi biner. Kelemahan: jenuh (*saturate*) untuk $|z|$ besar sehingga gradien kecil.

**Tangen hiperbolik**

$$
\tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}\in(-1,1)
$$

Dibaca: "tanh dari $z$." Mirip sigmoid tetapi berpusat di nol.

**ReLU (*rectified linear unit*)**

$$
\mathrm{ReLU}(z)=\max(0,z)
$$

Dibaca: "ambil yang terbesar antara nol dan $z$." Sederhana dan murah dihitung; umum dipakai di lapisan tersembunyi pada jaringan modern.[^goodfellow2016] Unit dengan $z<0$ menghasilkan 0.

**Softmax** (lapisan output multikelas, $K$ kelas)

$$
\mathrm{softmax}(\mathbf{z})_k=\frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}}
$$

Dibaca: "peluang kelas $k$ adalah eksponen skor kelas $k$ dibagi jumlah eksponen semua skor." Menghasilkan vektor nonnegatif yang berjumlah 1.

**Peran umum fungsi aktivasi:** menyuntikkan **nonlinieritas**, tanpanya kedalaman jaringan tidak menambah kemampuan (lihat §5.9). Aktivasi dipilih agar kompatibel dengan tugas dan kestabilan pelatihan.

### 5.5 Fungsi loss

**Galat kuadrat (regresi)**

$$
\ell(\hat{y},y)=(\hat{y}-y)^2
$$

**Entropi silang biner (*binary cross-entropy*, klasifikasi biner dengan $\hat{y}\in(0,1)$, $y\in\{0,1\}$)**

$$
\ell(\hat{y},y)=-\big[\,y\ln\hat{y}+(1-y)\ln(1-\hat{y})\,\big]
$$

- **Dibaca:** untuk $y=1$ *loss* adalah $-\ln\hat{y}$; untuk $y=0$ adalah $-\ln(1-\hat{y})$.
- **Intuisi:** *loss* kecil bila model memberi probabilitas tinggi pada kelas yang benar; mendekati tak hingga bila model yakin tetapi salah.
- **Asumsi:** $\hat{y}$ adalah probabilitas kelas 1 (keluaran sigmoid).
- **Peran:** mengukur seberapa buruk prediksi, sebagai sinyal yang diminimalkan saat pelatihan.

### 5.6 Risiko empiris (fungsi objektif)

$$
J(\theta)=\frac{1}{N}\sum_{i=1}^{N}\ell\big(f(\mathbf{x}_i;\theta),\,y_i\big)
$$

- **Dibaca:** "rata-rata *loss* atas seluruh $N$ sampel pelatihan."
- **Intuisi:** satu angka yang meringkas kualitas parameter $\theta$ pada data latih.
- **Asumsi:** sampel diperlakukan setara dan berasal dari distribusi yang sama.
- **Peran:** fungsi yang diminimalkan: $\theta^\star\approx\arg\min_\theta J(\theta)$.

### 5.7 Pembaruan parameter (gradient descent)

$$
\theta \leftarrow \theta - \eta\,\nabla_\theta J(\theta)
$$

- **Dibaca:** "geser parameter sedikit berlawanan arah gradien *loss*; besar geseran diatur $\eta$."
- **Intuisi:** menuruni permukaan *loss* menuju nilai yang lebih rendah.
- **Asumsi:** $J$ terdiferensialkan (hampir di mana-mana), $\eta$ dipilih cukup kecil.
- **Peran:** inti pelatihan; gradiennya dihitung dengan *backpropagation*.[^rumelhart1986] Disebut di sini hanya agar gambaran utuh.

### 5.8 Jumlah parameter

$$
|\theta|=\sum_{l=1}^{L}\big(n_{l-1}\,n_l+n_l\big)
$$

- **Dibaca:** "untuk tiap lapisan, jumlah bobot ($n_{l-1}\times n_l$) ditambah jumlah bias ($n_l$), lalu dijumlahkan."
- **Intuisi:** mengukur kapasitas dan biaya memori model.
- **Asumsi:** semua lapisan *fully connected* dengan bias.
- **Peran:** alat cepat untuk memperkirakan ukuran model.

### 5.9 Mengapa nonlinieritas wajib: keruntuhan linier

Bila $\varphi$ adalah fungsi identitas pada FFN dua lapisan:

$$
\hat{y}=W^{(2)}\big(W^{(1)}\mathbf{x}+\mathbf{b}^{(1)}\big)+\mathbf{b}^{(2)}=\underbrace{\big(W^{(2)}W^{(1)}\big)}_{W_{\text{eff}}}\mathbf{x}+\underbrace{\big(W^{(2)}\mathbf{b}^{(1)}+\mathbf{b}^{(2)}\big)}_{\mathbf{b}_{\text{eff}}}
$$

- **Dibaca:** "dua transformasi afin yang dikomposisikan sama dengan satu transformasi afin."
- **Intuisi:** komposisi fungsi linier tetap linier, sehingga lapisan tambahan tidak menambah daya ungkap.
- **Asumsi:** semua aktivasi linier; dimensi cocok.
- **Peran:** alasan matematis keberadaan fungsi aktivasi nonlinier. Dengan induksi, hasil yang sama berlaku untuk $L$ lapisan.

### 5.10 Teorema aproksimasi universal (*universal approximation theorem*)

*Pernyataan informal.* Untuk fungsi kontinu $f$ pada himpunan kompak $K\subset\mathbb{R}^{n}$ dan sembarang $\varepsilon>0$, terdapat FFN dengan **satu lapisan tersembunyi** berhingga yang memenuhi

$$
\sup_{\mathbf{x}\in K}\big|f(\mathbf{x})-\hat{f}(\mathbf{x})\big|<\varepsilon .
$$

Hasil ini dibuktikan untuk aktivasi sigmoid oleh Cybenko[^cybenko1989] dan diperumum untuk kelas aktivasi yang lebih luas (nonkonstan, terbatas, kontinu) oleh Hornik dkk.[^hornik1989][^hornik1991]

- **Dibaca:** "FFN selebar cukup dapat menyamai fungsi kontinu mana pun pada daerah terbatas hingga ketelitian yang diinginkan."
- **Intuisi:** kombinasi cukup banyak unit nonlinier dapat membangun bentuk fungsi apa pun, mirip menyusun kurva dari banyak potongan kecil.
- **Asumsi/syarat:** domain kompak, fungsi target kontinu, aktivasi memenuhi syarat teorema, lebar jaringan boleh sangat besar.
- **Peran dan batasan:** menjamin **keberadaan** (*existence*) jaringan yang mampu, **bukan** bahwa pelatihan akan menemukannya, bukan pula ukuran yang efisien, dan tidak menjamin generalisasi ke data baru.

---

## 6. Diagram dan Penjelasan Visual

Diagram-diagram utama telah disajikan berdekatan dengan penjelasannya:

| Diagram | Lokasi | Tujuan |
|---|---|---|
| Arsitektur FFN 2–3–1 | §4.3 | Memperlihatkan aliran satu arah dan koneksi penuh antarlapisan. |
| Komputasi satu neuron | §4.4 | Memisahkan tahap kombinasi linier dan aktivasi. |
| Alur *forward propagation* | §4.5 | Menunjukkan urutan komputasi $\mathbf{z}\to\mathbf{a}\to\hat{y}\to$ *loss*. |
| Taksonomi arsitektur | §4.6 | Memposisikan FFN terhadap RNN dan keluarga lain. |

Berikut tambahan ilustrasi untuk contoh numerik pada §7.1 (FFN 2–2–1):

```mermaid
flowchart LR
    X["x = (1, 2)"] --> Z1["z¹ = (1.1, -0.1)"]
    Z1 --> H["h = ReLU = (1.1, 0)"]
    H --> Z2["z² = 0.71"]
    Z2 --> Y["ŷ = σ(0.71) ≈ 0.6704"]
    Y --> L["Loss BCE untuk y=1: ≈ 0.3999"]
```

**Penjelasan.** Setiap kotak menunjukkan nilai nyata pada tiap tahap contoh. Perhatikan bahwa ReLU mengubah $-0.1$ menjadi $0$, sehingga unit tersembunyi kedua tidak berkontribusi pada contoh ini.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

### 7.1 Contoh 1: Forward pass FFN 2–2–1 (ReLU + sigmoid)

**Setelan.** Dua input, dua unit tersembunyi beraktivasi ReLU, satu output beraktivasi sigmoid. Nilai parameter berikut dipilih untuk ilustrasi (bukan hasil pelatihan).

$$
\mathbf{x}=\begin{pmatrix}1\\2\end{pmatrix},\quad
W^{(1)}=\begin{pmatrix}0.2&0.4\\-0.5&0.3\end{pmatrix},\quad
\mathbf{b}^{(1)}=\begin{pmatrix}0.1\\-0.2\end{pmatrix},\quad
W^{(2)}=\begin{pmatrix}0.6&-0.4\end{pmatrix},\quad
b^{(2)}=0.05
$$

**Langkah 1: pra-aktivasi lapisan tersembunyi.**

$$
z^{(1)}_1=0.2(1)+0.4(2)+0.1=0.2+0.8+0.1=1.1
$$

$$
z^{(1)}_2=-0.5(1)+0.3(2)-0.2=-0.5+0.6-0.2=-0.1
$$

**Langkah 2: aktivasi ReLU.**

$$
\mathbf{a}^{(1)}=\big(\max(0,1.1),\ \max(0,-0.1)\big)=(1.1,\ 0)
$$

**Langkah 3: pra-aktivasi output.**

$$
z^{(2)}=0.6(1.1)+(-0.4)(0)+0.05=0.66+0+0.05=0.71
$$

**Langkah 4: sigmoid.** $e^{-0.71}\approx 0.4916$ sehingga

$$
\hat{y}=\sigma(0.71)=\frac{1}{1+0.4916}\approx 0.6704
$$

**Langkah 5: *loss* bila label sebenarnya $y=1$.**

$$
\ell=-\ln(0.6704)\approx 0.3999
$$

**Interpretasi.** Model memberi probabilitas sekitar 67% bahwa sampel termasuk kelas 1. Dengan ambang 0,5 prediksinya kelas 1 (benar bila $y=1$). *Loss* sekitar 0,40 menunjukkan keyakinan yang masih dapat ditingkatkan lewat pelatihan. Jumlah parameter jaringan ini: $(2\cdot2+2)+(2\cdot1+1)=6+3=9$.

### 7.2 Contoh 2: Keruntuhan linier (verifikasi numerik §5.9)

Gunakan parameter yang sama tetapi aktivasi identitas.

**Cara A (lapis demi lapis).**

$$
\mathbf{z}^{(1)}=(1.1,\,-0.1),\qquad
\hat{y}=0.6(1.1)+(-0.4)(-0.1)+0.05=0.66+0.04+0.05=0.75
$$

**Cara B (satu lapisan ekuivalen).**

$$
W_{\text{eff}}=W^{(2)}W^{(1)}=\big(0.6\cdot0.2+(-0.4)(-0.5),\ \ 0.6\cdot0.4+(-0.4)(0.3)\big)=(0.32,\ 0.12)
$$

$$
b_{\text{eff}}=W^{(2)}\mathbf{b}^{(1)}+b^{(2)}=0.6(0.1)+(-0.4)(-0.2)+0.05=0.19
$$

$$
\hat{y}=0.32(1)+0.12(2)+0.19=0.75
$$

**Interpretasi.** Kedua cara menghasilkan 0,75. Tanpa nonlinieritas, jaringan dua lapis identik dengan satu lapis, sehingga kedalaman tidak berguna.

### 7.3 Contoh 3: FFN menyelesaikan XOR

Gunakan FFN 2–2–1 dengan aktivasi ReLU pada lapisan tersembunyi dan output linier:

$$
h_1=\mathrm{ReLU}(x_1+x_2),\qquad h_2=\mathrm{ReLU}(x_1+x_2-1),\qquad \hat{y}=h_1-2h_2
$$

| $x_1$ | $x_2$ | $h_1$ | $h_2$ | $\hat{y}=h_1-2h_2$ | XOR |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 | 1 |
| 1 | 0 | 1 | 0 | 1 | 1 |
| 1 | 1 | 2 | 1 | $2-2=0$ | 0 |

**Interpretasi.** Lapisan tersembunyi memetakan data ke ruang $(h_1,h_2)$ tempat keempat titik dapat dipisahkan oleh fungsi linier. Bobot ini adalah satu solusi buatan untuk ilustrasi, bukan hasil pelatihan; contoh sejenis dibahas pada literatur.[^goodfellow2016]

### 7.4 Contoh 4: Menghitung jumlah parameter FFN 784–128–64–10

Gunakan rumus §5.8.

| Lapisan | Bobot | Bias | Total |
|---|---|---|---|
| 784 → 128 | $784\times128=100{,}352$ | 128 | 100,480 |
| 128 → 64 | $128\times64=8{,}192$ | 64 | 8,256 |
| 64 → 10 | $64\times10=640$ | 10 | 650 |
| **Jumlah** | | | **109,386** |

**Interpretasi.** Hampir seluruh parameter terkonsentrasi pada lapisan pertama karena input berdimensi besar. Inilah salah satu alasan FFN *dense* kurang efisien untuk input berdimensi sangat tinggi seperti gambar beresolusi besar.

---

## 8. Ringkasan dan Poin Penting

- FFN adalah **komposisi fungsi berlapis** dengan aliran informasi satu arah (graf tanpa siklus).
- Setiap lapisan melakukan **transformasi afin + aktivasi nonlinier**: $\mathbf{a}^{(l)}=\varphi(W^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)})$.
- **Nonlinieritas** adalah syarat agar kedalaman berguna; tanpanya jaringan runtuh menjadi model linier tunggal.
- Lapisan tersembunyi **mempelajari representasi**, menggantikan rekayasa fitur manual.
- FFN adalah **aproksimator universal** secara teoretis, tetapi teorema hanya menjamin keberadaan, bukan keberhasilan pelatihan atau generalisasi.
- *Feedforward* menyatakan sifat arsitektur; saat pelatihan, gradien tetap mengalir **mundur** lewat *backpropagation*.
- MLP adalah kasus khusus FFN; CNN dan modul FFN pada Transformer juga bersifat *feedforward*.

**Keterkaitan konsep:** data $\to$ *forward pass* (komposisi lapisan) $\to$ prediksi $\to$ *loss* $\to$ gradien (*backpropagation*) $\to$ pembaruan parameter $\to$ ulangi.

---

## 9. Kartu Referensi Cepat (Cheatsheet)

**Definisi.** FFN = fungsi parametrik berlapis; graf komputasi tanpa siklus.

**Istilah kunci.** *input, hidden, output layer; weight $W$; bias $\mathbf{b}$; activation $\varphi$; depth $L$; width $n_l$; forward pass; loss; hyperparameter.*

**Persamaan inti**

| Nama | Rumus |
|---|---|
| Neuron | $a=\varphi(\mathbf{w}^\top\mathbf{x}+b)$ |
| Lapisan | $\mathbf{a}^{(l)}=\varphi(W^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)})$ |
| Prediksi | $\hat{y}=\mathbf{a}^{(L)}$, dengan $\mathbf{a}^{(0)}=\mathbf{x}$ |
| Sigmoid | $\sigma(z)=1/(1+e^{-z})$ |
| ReLU | $\max(0,z)$ |
| Softmax | $e^{z_k}/\sum_j e^{z_j}$ |
| MSE (satu sampel) | $(\hat{y}-y)^2$ |
| BCE | $-[y\ln\hat{y}+(1-y)\ln(1-\hat{y})]$ |
| Objektif | $J=\frac1N\sum_i\ell(f(\mathbf{x}_i;\theta),y_i)$ |
| Update | $\theta\leftarrow\theta-\eta\nabla_\theta J$ |
| Jumlah parameter | $\sum_l(n_{l-1}n_l+n_l)$ |

**Dimensi.** $W^{(l)}\in\mathbb{R}^{n_l\times n_{l-1}}$, $\mathbf{b}^{(l)},\mathbf{z}^{(l)},\mathbf{a}^{(l)}\in\mathbb{R}^{n_l}$.

**Pilihan aktivasi output.** Regresi → linier; biner → sigmoid; multikelas → softmax.

**Proses.** Forward pass → loss → backprop → update.

**Prinsip.** Tanpa nonlinieritas = model linier; UAT = keberadaan, bukan keterlatihan; hiperparameter ($L$, $n_l$, $\eta$) ditetapkan oleh perancang.

---

## 10. Asesmen Pengetahuan

**Soal 1 (konseptual).** Jelaskan mengapa FFN dua lapis tanpa fungsi aktivasi nonlinier tidak lebih ekspresif daripada satu lapisan linier. Tunjukkan dengan menurunkan $W_{\text{eff}}$ dan $\mathbf{b}_{\text{eff}}$.

**Soal 2 (numerik).** Hitung jumlah parameter (bobot + bias) FFN *fully connected* dengan arsitektur 20–16–8–3.

**Soal 3 (numerik).** FFN 2–2–1 memiliki $\mathbf{x}=(1,1)^\top$, $W^{(1)}=\begin{pmatrix}1&0.5\\-1&2\end{pmatrix}$, $\mathbf{b}^{(1)}=(0,1)^\top$, aktivasi ReLU pada lapisan tersembunyi, $W^{(2)}=(2,\,-1)$, $b^{(2)}=0.5$, dan output linier. (a) Hitung $\hat{y}$. (b) Bila $y=2$, hitung galat kuadrat. (c) Hitung jumlah parameter.

**Soal 4 (analitis).** Buktikan bahwa satu unit ambang (*threshold unit*) $\hat{y}=\mathbb{1}[w_1x_1+w_2x_2+b>0]$ tidak dapat menghasilkan fungsi XOR.

**Soal 5 (konseptual).** Apa yang dijamin dan **tidak** dijamin oleh teorema aproksimasi universal untuk FFN? Berikan minimal dua hal pada masing-masing kategori.

---

## 11. Jawaban dan Penjelasan Asesmen

### Jawaban Soal 1

Misalkan $\varphi$ identitas. Maka

$$
\hat{y}=W^{(2)}\big(W^{(1)}\mathbf{x}+\mathbf{b}^{(1)}\big)+\mathbf{b}^{(2)}=\big(W^{(2)}W^{(1)}\big)\mathbf{x}+\big(W^{(2)}\mathbf{b}^{(1)}+\mathbf{b}^{(2)}\big)
$$

sehingga $W_{\text{eff}}=W^{(2)}W^{(1)}$ dan $\mathbf{b}_{\text{eff}}=W^{(2)}\mathbf{b}^{(1)}+\mathbf{b}^{(2)}$. Hasilnya adalah satu transformasi afin tunggal, jadi lapisan tambahan tidak menambah kelas fungsi yang dapat diwakili. Untuk $L$ lapisan, argumen yang sama berlaku secara induktif karena komposisi fungsi afin selalu afin.

### Jawaban Soal 2

Gunakan $|\theta|=\sum_l(n_{l-1}n_l+n_l)$.

- 20 → 16: $20\times16+16=320+16=336$
- 16 → 8: $16\times8+8=128+8=136$
- 8 → 3: $8\times3+3=24+3=27$

Total: $336+136+27=\mathbf{499}$ parameter.

### Jawaban Soal 3

(a) Pra-aktivasi tersembunyi:

$$
z^{(1)}_1=1(1)+0.5(1)+0=1.5,\qquad z^{(1)}_2=-1(1)+2(1)+1=2
$$

ReLU: $\mathbf{a}^{(1)}=(1.5,\ 2)$ karena keduanya positif. Output linier:

$$
\hat{y}=2(1.5)+(-1)(2)+0.5=3-2+0.5=\mathbf{1.5}
$$

(b) Galat kuadrat: $(1.5-2)^2=(-0.5)^2=\mathbf{0.25}$.

(c) Parameter: $W^{(1)}$ = 4, $\mathbf{b}^{(1)}$ = 2, $W^{(2)}$ = 2, $b^{(2)}$ = 1, total $\mathbf{9}$.

### Jawaban Soal 4

Andaikan unit tersebut mampu menghitung XOR. Maka keempat syarat berikut harus terpenuhi:

| Input | Target | Syarat |
|---|---|---|
| (0,0) | 0 | $b\le 0$ |
| (0,1) | 1 | $w_2+b>0$ |
| (1,0) | 1 | $w_1+b>0$ |
| (1,1) | 0 | $w_1+w_2+b\le 0$ |

Jumlahkan syarat kedua dan ketiga: $w_1+w_2+2b>0$. Dari syarat keempat, $w_1+w_2\le -b$, sehingga

$$
w_1+w_2+2b\le -b+2b=b\le 0 ,
$$

yang bertentangan dengan $w_1+w_2+2b>0$. Jadi tidak ada $(w_1,w_2,b)$ yang memenuhi; secara geometris, titik (0,1),(1,0) tidak dapat dipisahkan dari (0,0),(1,1) oleh satu garis lurus. Tambahan lapisan tersembunyi nonlinier (lihat §7.3) mengatasi hal ini.

### Jawaban Soal 5

**Dijamin:** (1) untuk fungsi kontinu pada himpunan kompak dan aktivasi yang memenuhi syarat teorema, ada FFN satu lapisan tersembunyi yang mendekati fungsi tersebut sedekat yang diinginkan;[^cybenko1989][^hornik1991] (2) kemampuan ini bersifat umum, tidak bergantung pada bentuk fungsi targetnya selama syarat terpenuhi.

**Tidak dijamin:** (1) bahwa algoritma pelatihan (mis. *gradient descent*) benar-benar menemukan parameter tersebut; (2) bahwa jumlah unit yang diperlukan kecil atau praktis (bisa sangat besar); (3) bahwa model akan **menggeneralisasi** ke data baru, karena teorema berbicara tentang aproksimasi fungsi, bukan tentang galat pada data yang belum terlihat.

---

## Catatan Kepatuhan OKF dan Obsidian

> [!warning] Batasan verifikasi
> - **Sumber yang dirujuk.** Spesifikasi OKF primer (`SPEC.md` di repositori GitHub) **tidak dapat dibuka langsung** pada sesi ini. Aturan OKF yang diterapkan bersumber dari ringkasan sekunder yang memuat rujukan ke spesifikasi versi 0.3.[^okf] Silakan verifikasi ulang terhadap teks spesifikasi final sebelum dipakai sebagai bundel produksi.
> - **Validator.** Berkas ini **belum dijalankan** melalui validator referensi OKF (`skills/okf-generate/scripts/validate.py`), jadi klaim "konformant" belum terbukti. Anda dapat menjalankannya pada folder bundel.
> - **Penerapan yang dilakukan.** Direktori Markdown; bidang `type` di *frontmatter* (satu-satunya bidang wajib per ringkasan tersebut); `description`, `tags` sebagai daftar YAML, serta `sources` dan `generated`; berkas `index.md` akar dengan `okf_version: "0.3"`; sitasi lewat catatan kaki yang labelnya cocok dengan `id` sumber. Tidak ada bidang `verified`, sehingga konsep ini berstatus **belum diverifikasi** (*unverified*) menurut konvensi tersebut.
> - **`[[WikiLinks]]` tidak dipakai.** Permintaan awal menyarankan WikiLinks, tetapi ringkasan OKF 0.3 menyebut tautan antarkonsep harus berupa tautan Markdown standar ke berkas konsep, bukan `[[...]]`. Karena itu topik terkait dibiarkan sebagai teks biasa sampai berkasnya tersedia; setelah ada, gunakan format `[Judul](nama-berkas.md)` (Obsidian juga mendukung format ini).
> - **Obsidian.** Bidang `sources` dan `generated` bertipe objek/daftar bersarang; panel *Properties* Obsidian dapat menampilkannya sebagai tidak didukung, tetapi isi berkas tetap valid dan terbaca. Diagram Mermaid, LaTeX, callout, dan catatan kaki adalah fitur bawaan Obsidian.
> - **Isi contoh.** Nilai parameter pada §7 dan §7.3 dibuat untuk ilustrasi, bukan hasil pelatihan atau data nyata.

---

## Referensi

[^goodfellow2016]: Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Bab 6: Deep Feedforward Networks. MIT Press. https://www.deeplearningbook.org/contents/mlp.html
[^rosenblatt1958]: Rosenblatt, F. (1958). The perceptron: a probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6). https://doi.org/10.1037/h0042519
[^rumelhart1986]: Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323. https://doi.org/10.1038/323533a0
[^cybenko1989]: Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems*, 2. https://doi.org/10.1007/BF02551274
[^hornik1989]: Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5). https://doi.org/10.1016/0893-6080(89)90020-8
[^hornik1991]: Hornik, K. (1991). Approximation capabilities of multilayer feedforward networks. *Neural Networks*, 4(2). https://doi.org/10.1016/0893-6080(91)90009-T
[^vaswani2017]: Vaswani, A., et al. (2017). Attention Is All You Need. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
[^okf]: DataHub. What is OKF (Open Knowledge Format)? https://docs.datahub.com/docs/standards/okf (ringkasan spesifikasi OKF 0.3; repositori: https://github.com/open-knowledge-format/open-knowledge-format)