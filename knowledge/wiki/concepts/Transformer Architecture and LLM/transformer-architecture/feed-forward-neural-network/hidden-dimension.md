---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:hidden-dimension
title: "Hidden Dimension"
description: "Materi belajar mandiri tentang hidden dimension: definisi, matematika, pengaruh terhadap kapasitas dan biaya, contoh numerik, dan evaluasi."
type: "Learning Material"
status: draft
tags: [deep-learning, feed-forward-neural-network, hidden-dimension]
aliases: ["Hidden Dimension", "Hidden Size", "Layer Width"]
status: draft
generated: { by: "claude/sonnet-5.6", at: "2026-12-22" }
sources:
  - id: goodfellow2016
    resource: https://www.deeplearningbook.org/contents/mlp.html
    title: "Goodfellow, Bengio, Courville: Deep Learning, Bab 6"
  - id: cybenko1989
    resource: https://doi.org/10.1007/BF02551274
    title: "Cybenko (1989), Approximation by superpositions of a sigmoidal function"
  - id: hornik1989
    resource: https://doi.org/10.1016/0893-6080(89)90020-8
    title: "Hornik, Stinchcombe, White (1989), Multilayer feedforward networks are universal approximators"
  - id: leshno1993
    resource: https://doi.org/10.1016/S0893-6080(05)80131-5
    title: "Leshno dkk. (1993), Multilayer feedforward networks with a nonpolynomial activation function"
  - id: barron1993
    resource: https://doi.org/10.1109/18.256500
    title: "Barron (1993), Universal approximation bounds for superpositions of a sigmoidal function"
  - id: lu2017
    resource: https://arxiv.org/abs/1709.02540
    title: "Lu dkk. (2017), The Expressive Power of Neural Networks: A View from the Width"
  - id: nakkiran2019
    resource: https://arxiv.org/abs/1912.02292
    title: "Nakkiran dkk. (2019), Deep Double Descent"
  - id: he2015
    resource: https://arxiv.org/abs/1502.01852
    title: "He dkk. (2015), Delving Deep into Rectifiers"
  - id: glorot2010
    resource: https://proceedings.mlr.press/v9/glorot10a.html
    title: "Glorot dan Bengio (2010), Understanding the difficulty of training deep feedforward neural networks"
  - id: vaswani2017
    resource: https://arxiv.org/abs/1706.03762
    title: "Vaswani dkk. (2017), Attention Is All You Need"
  - id: shazeer2020
    resource: https://arxiv.org/abs/2002.05202
    title: "Shazeer (2020), GLU Variants Improve Transformer"
---


# Hidden Dimension pada Feed Forward Neural Network

Bagian dari bab [Feed Forward Neural Network](feed-forward-neural-network.md).

> [!abstract] Tujuan pembelajaran
> Setelah mempelajari materi ini, Anda diharapkan mampu:
> 1. mendefinisikan *hidden dimension* secara tepat dan membedakannya dari *depth*;
> 2. menentukan *shape* semua matriks serta menghitung jumlah parameter dan biaya komputasi;
> 3. menjelaskan pengaruhnya terhadap *capacity*, *generalization*, dan *training*;
> 4. memilih nilai *hidden dimension* melalui eksperimen yang sistematis.

**Daftar isi:** [[#1. Pengetahuan Prasyarat dan Fundamental|1]] · [[#2. Permasalahan dan Motivasi|2]] · [[#3. Definisi dan Konsep Inti|3]] · [[#4. Penjelasan Teknis Mendalam|4]] · [[#5. Formulasi Matematis|5]] · [[#6. Diagram dan Penjelasan Visual|6]] · [[#7. Contoh Numerik dan Ilustrasi Praktis|7]] · [[#8. Ringkasan dan Poin Kunci|8]] · [[#9. Quick Reference Card|9]] · [[#10. Asesmen Pengetahuan|10]] · [[#11. Jawaban dan Pembahasan|11]]

---

## 1. Pengetahuan Prasyarat dan Fundamental

### 1.1 Vektor, matriks, dan dimensi

Sebuah **vektor** $\mathbf{x} \in \mathbb{R}^{D}$ adalah daftar berurutan berisi $D$ bilangan riil. Contohnya, data rumah berupa luas, jumlah kamar, dan usia bangunan membentuk vektor dengan $D = 3$.

Sebuah **matriks** $\mathbf{W} \in \mathbb{R}^{H \times D}$ memiliki $H$ baris dan $D$ kolom. Perkalian $\mathbf{W}\mathbf{x}$ menghasilkan vektor di $\mathbb{R}^{H}$. Dengan kata lain, matriks memetakan ruang berdimensi $D$ ke ruang berdimensi $H$. Inilah mekanisme dasar yang "menciptakan" *hidden dimension*.

### 1.2 Affine transformation

$$
\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}
$$

$\mathbf{W}$ (*weight*) merotasi, meregangkan, atau memproyeksikan data. $\mathbf{b}$ (*bias*) menggesernya. Komposisi beberapa *affine transformation* tetap merupakan satu *affine transformation*.

### 1.3 Activation function

*Activation function* $\phi$ adalah fungsi nonlinear yang umumnya diterapkan per elemen.

| Nama | Rumus | Rentang keluaran |
|---|---|---|
| Sigmoid | $\sigma(z) = 1/(1+e^{-z})$ | $(0, 1)$ |
| Tanh | $\tanh(z)$ | $(-1, 1)$ |
| ReLU | $\max(0, z)$ | $[0, \infty)$ |

### 1.4 Loss, gradient, dan backpropagation

**Loss function** $\mathcal{L}$ mengukur kesalahan prediksi. **Gradient** menunjukkan arah perubahan parameter yang menaikkan *loss* paling cepat, sehingga *gradient descent* bergerak ke arah sebaliknya. **Backpropagation** menghitung *gradient* secara efisien dengan *chain rule*.

### 1.5 Hubungan prasyarat dengan topik

| Prasyarat | Perannya pada hidden dimension |
|---|---|
| Matriks | Ukuran matriks ditentukan oleh $H$ |
| Nonlinearitas | Membuat penambahan unit menambah daya ekspresi |
| Gradient | Setiap unit memiliki parameter yang harus dilatih |
| Generalization | Menentukan apakah kapasitas tambahan bermanfaat pada data baru |

---

## 2. Permasalahan dan Motivasi

### 2.1 Keterbatasan model linear

Model linear hanya dapat membentuk *decision boundary* berupa *hyperplane*. Contoh klasiknya adalah **XOR**: titik $(0,1)$ dan $(1,0)$ berkelas 1, sedangkan $(0,0)$ dan $(1,1)$ berkelas 0. Tidak ada satu garis lurus pun yang dapat memisahkan kedua kelas tersebut.[^goodfellow2016]

### 2.2 Gagasan solusi: representasi perantara

Daripada memaksa model memisahkan data pada ruang asal, kita memetakan data ke **ruang representasi** baru tempat masalahnya menjadi lebih mudah. Ukuran ruang baru itulah *hidden dimension*.

Pada pendekatan konvensional, fitur perantara dirancang secara manual (*feature engineering*) atau ditentukan oleh *kernel* tetap. Cara ini membutuhkan pengetahuan domain dan tidak selalu cocok dengan data. *Neural network* **mempelajari** fitur tersebut dari data.[^goodfellow2016]

### 2.3 Mengapa ukurannya menjadi masalah desain

| $H$ terlalu kecil | $H$ terlalu besar |
|---|---|
| *Information bottleneck* | Memori dan komputasi boros |
| Risiko *underfitting* | Risiko *overfitting*, terutama tanpa regularisasi dan data cukup |
| Fitur penting saling berdesakan | *Latency* dan konsumsi energi meningkat |

*Hidden dimension* adalah **hyperparameter**: nilainya ditetapkan sebelum *training* dan tidak diperbarui oleh *gradient descent*.

### 2.4 Aplikasi nyata

- Klasifikasi data tabular, misalnya risiko kredit.
- *Classification head* di atas model *pretrained*.
- *Position-wise feed-forward network* di dalam Transformer.[^vaswani2017]
- *Autoencoder*, dengan *hidden layer* sempit untuk kompresi.
- Model pada perangkat terbatas (*edge device*), tempat $H$ menentukan apakah model muat di memori.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi formal

> [!important] Definisi
> **Hidden dimension** (atau *hidden size*, *layer width*) adalah banyaknya komponen pada vektor representasi $\mathbf{h}$ yang dihasilkan suatu *hidden layer*. Pada *fully connected layer*, nilainya sama dengan jumlah *neuron* (unit) pada layer tersebut. Jika $\mathbf{h} \in \mathbb{R}^{H}$, maka *hidden dimension*-nya adalah $H$.

Disebut *hidden* karena data latih hanya menyediakan *input* dan *target*. Nilai yang seharusnya dimiliki $\mathbf{h}$ tidak diberikan secara langsung.[^goodfellow2016]

### 3.2 Istilah penting

| Istilah | Arti |
|---|---|
| *Unit / neuron* | Satu komponen $h_i$ beserta bobot masuk dan biasnya |
| *Width* | Jumlah unit pada satu layer |
| *Depth* | Jumlah layer berparameter (konvensi dapat berbeda antarpustaka dan buku) |
| *Hidden representation* | Vektor $\mathbf{h}$ untuk satu sampel |
| *Capacity* | Keragaman fungsi yang dapat direpresentasikan atau dipelajari model |
| *Bottleneck* | Layer yang lebih sempit daripada layer di sekitarnya |
| *Expansion ratio* | Perbandingan *hidden dimension* terhadap dimensi input blok |

### 3.3 Konsep yang sering tertukar

> [!warning] Hindari kekeliruan berikut
> - **Hidden dimension vs jumlah hidden layer.** $H$ mengukur lebar, sedangkan $L$ mengukur jumlah *hidden layer*.
> - **Hidden dimension vs jumlah parameter.** $H$ memengaruhi jumlah parameter, tetapi keduanya bukan hal yang sama.
> - **Hidden dimension vs batch size.** Pada *tensor* $\mathbf{H} \in \mathbb{R}^{N \times H}$, $N$ adalah jumlah sampel dan $H$ adalah jumlah fitur.
> - **Hidden dimension vs intrinsic dimension.** Vektor berukuran 512 tidak berarti data benar-benar memanfaatkan 512 derajat kebebasan.
> - **Hidden dimension vs hidden state.** *Hidden state* pada RNN adalah **vektornya**. *Hidden size* adalah **ukurannya**.
> - **Transformer.** Konfigurasi bernama `hidden_size` sering merujuk pada $d_{model}$, sedangkan dimensi dalam FFN disebut $d_{ff}$ atau `intermediate_size`. Selalu periksa dokumentasi model.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Intuisi: setiap unit adalah detektor fitur

Unit ke-$i$ menghitung:

$$
h_i = \phi(\mathbf{w}_i^{\top}\mathbf{x} + b_i)
$$

Vektor $\mathbf{w}_i$ adalah "pola yang dicari", dan $h_i$ menyatakan respons terhadap pola tersebut. Dengan $H$ unit, jaringan memiliki $H$ sudut pandang terhadap input. Ini hanya analogi: pada model nyata, satu fitur sering tersebar di banyak unit (*distributed representation*) dan satu unit tidak selalu dapat ditafsirkan.

### 4.2 Alur dua layer

1. **Proyeksi:** $\mathbf{z} = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1$ mengubah ukuran dari $D$ menjadi $H$.
2. **Aktivasi:** $\mathbf{h} = \phi(\mathbf{z})$ menambahkan nonlinearitas.
3. **Pembacaan:** $\hat{\mathbf{y}} = \mathbf{W}_2\mathbf{h} + \mathbf{b}_2$ menggabungkan fitur menjadi $K$ keluaran.

### 4.3 Expansion, compression, dan constant width

| Pola | Contoh | Kegunaan umum |
|---|---|---|
| *Expansion* ($H > D$) | 512 → 2048 → 512 | Memberi ruang untuk kombinasi fitur |
| *Compression* ($H < D$) | 784 → 32 → 784 | Kompresi, *autoencoder* |
| *Constant* | 256 → 256 → 256 | Memudahkan *residual connection* |
| *Funnel* | 1024 → 256 → 64 | Ringkasan bertahap menuju keluaran |

### 4.4 Mengapa nonlinearitas wajib

Tanpa $\phi$:

$$
\hat{\mathbf{y}} = \mathbf{W}_2(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1+\mathbf{b}_2)
$$

Sebesar apa pun $H$, model tetap *affine*. Selain itu, $H$ yang kecil membatasi *rank* (lihat [[#5.4 Batas rank dan bottleneck|5.4]]).

### 4.5 Pengaruh pada daya ekspresi

**Universal Approximation Theorem** menyatakan bahwa jaringan dengan satu *hidden layer* yang cukup lebar dapat mengaproksimasi fungsi kontinu pada himpunan *compact* dengan ketelitian sembarang, asalkan aktivasinya memenuhi syarat.[^cybenko1989][^hornik1989][^leshno1993]

> [!caution] Apa yang tidak dijamin teorema ini
> - tidak memberi tahu nilai $H$ yang diperlukan untuk suatu masalah;
> - tidak menjamin *gradient descent* menemukan parameter tersebut;
> - tidak menjamin *generalization* pada data baru;
> - tidak menyatakan bahwa satu layer lebar adalah desain paling efisien.

Untuk jaringan ReLU yang dalam dengan lebar terbatas, terdapat pula hasil universal approximation. Lu dkk. menunjukkan bahwa lebar $D+4$ cukup untuk fungsi Lebesgue-integrable dari $\mathbb{R}^D$ ke $\mathbb{R}$ dalam norma $L^1$, dengan *depth* yang boleh bertambah.[^lu2017]

### 4.6 Width vs depth

| Aspek | Memperlebar ($H$ naik) | Memperdalam ($L$ naik) |
|---|---|---|
| Representasi | Lebih banyak fitur paralel | Komposisi fitur bertingkat |
| Parameter | Kira-kira kuadratik terhadap $H$ antar *hidden layer* | Kira-kira linear terhadap $L$ |
| Paralelisme | Baik pada GPU | Layer harus dihitung berurutan |
| Optimisasi | Relatif mudah | Dapat memerlukan *residual* atau *normalization* |

### 4.7 Dampak pada training dan generalization

- **Initialization.** Varians bobot perlu disesuaikan dengan lebar layer agar skala sinyal stabil. Pilihan umum adalah Xavier untuk tanh dan He untuk ReLU.[^glorot2010][^he2015]
- **Overfitting.** Pandangan klasik menyatakan kapasitas berlebih menurunkan *generalization*. Namun, hubungan *test error* dengan ukuran model tidak selalu berbentuk U. Fenomena **double descent** menunjukkan error dapat turun, naik di sekitar *interpolation threshold*, lalu turun lagi.[^nakkiran2019] Fenomena ini bergantung pada kondisi eksperimen, bukan hukum universal.
- **Regularisasi.** *Weight decay*, *dropout*, dan *early stopping* membantu mengendalikan model lebar.
- **Dead ReLU.** Sebagian unit dapat selalu bernilai 0, sehingga lebar efektifnya lebih kecil daripada $H$.

### 4.8 Studi kasus: FFN pada Transformer

$$
\text{FFN}(\mathbf{x}) = \max(0,\ \mathbf{x}\mathbf{W}_1+\mathbf{b}_1)\,\mathbf{W}_2+\mathbf{b}_2
$$

Di sini $\mathbf{x}$ ditulis sebagai *row vector*. Arsitektur Transformer asli memakai $d_{model}=512$ dan $d_{ff}=2048$, sehingga *expansion ratio*-nya 4.[^vaswani2017] Varian **SwiGLU** memiliki tiga matriks bobot:

$$
\text{FFN}_{\text{SwiGLU}}(\mathbf{x}) = \big(\text{Swish}(\mathbf{x}\mathbf{W}) \odot \mathbf{x}\mathbf{V}\big)\mathbf{W}_2
$$

Agar anggaran parameter dan komputasinya sebanding, dimensi dalamnya diskalakan sekitar $2/3$.[^shazeer2020]

### 4.9 Cara memilih hidden dimension

1. Tetapkan *metric* evaluasi dan batas memori atau *latency*.
2. Latih *baseline* sederhana.
3. Cari pada skala geometris, misalnya $H \in \{32, 64, 128, 256, 512\}$.
4. Bandingkan *training error* dan *validation error*.
5. Ulangi dengan beberapa *random seed*.
6. Pilih model **terkecil** yang performanya memadai.
7. Gunakan *test set* hanya untuk evaluasi akhir.

Kelipatan 8, 64, atau pangkat dua sering dipakai karena pertimbangan efisiensi *hardware*. Ini bukan keharusan matematis, dan manfaatnya perlu diukur.

### 4.10 Kelebihan, keterbatasan, dan asumsi

| Kelebihan menambah $H$ | Keterbatasan |
|---|---|
| Kapasitas representasi naik | Manfaat marginal dapat mengecil |
| Mengurangi *bottleneck* | Parameter dan aktivasi bertambah |
| Mudah diparalelkan | Tidak memperbaiki data yang buruk atau bias |

Materi ini mengasumsikan layer *fully connected* (*dense*). Pada CNN, konsep yang analog dengan lebar adalah jumlah *channel*, dengan rumus parameter yang berbeda.

---

## 5. Formulasi Matematis

### 5.1 Tabel simbol

| Simbol | Arti | Shape atau tipe |
|---|---|---|
| $D$ | Dimensi input | bilangan bulat positif |
| $H$ | Hidden dimension | bilangan bulat positif |
| $K$ | Dimensi output | bilangan bulat positif |
| $L$ | Jumlah hidden layer | bilangan bulat positif |
| $N$ | Jumlah sampel dalam batch | bilangan bulat positif |
| $\mathbf{x}$ | Vektor input | $\mathbb{R}^{D}$ |
| $\mathbf{W}_1, \mathbf{b}_1$ | Bobot dan bias pertama | $\mathbb{R}^{H\times D}$, $\mathbb{R}^{H}$ |
| $\mathbf{W}_2, \mathbf{b}_2$ | Bobot dan bias kedua | $\mathbb{R}^{K\times H}$, $\mathbb{R}^{K}$ |
| $\mathbf{z}$ | Pre-activation | $\mathbb{R}^{H}$ |
| $\mathbf{h}$ | Hidden representation | $\mathbb{R}^{H}$ |
| $\hat{\mathbf{y}}, \mathbf{t}$ | Prediksi dan target | $\mathbb{R}^{K}$ |
| $\phi, \phi'$ | Activation function dan turunannya | per elemen |
| $\odot$ | Hadamard product (perkalian per elemen) | operator |
| $P$ | Jumlah parameter | bilangan bulat |
| $\eta$ | Learning rate | bilangan positif |

### 5.2 Forward pass

$$
\mathbf{h} = \phi(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1), \qquad \hat{\mathbf{y}} = \mathbf{W}_2\mathbf{h}+\mathbf{b}_2
$$

- **Cara membaca:** "h sama dengan phi dari W-satu kali x ditambah b-satu; y-topi sama dengan W-dua kali h ditambah b-dua."
- **Intuisi:** input diubah menjadi $H$ fitur, lalu fitur digabungkan menjadi keluaran.
- **Asumsi:** *column vector*, layer *dense*, $\phi$ diterapkan per elemen, dan output linear (lazim untuk regresi atau *logits*).
- **Peran:** mendefinisikan secara formal di mana $H$ muncul.

Untuk *batch* dengan konvensi baris: $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}_1^{\top} + \mathbf{1}\mathbf{b}_1^{\top})$, dengan $\mathbf{X}\in\mathbb{R}^{N\times D}$ dan $\mathbf{H}\in\mathbb{R}^{N\times H}$. Simbol $\mathbf{1}$ adalah vektor berisi angka satu sepanjang $N$.

### 5.3 Jumlah parameter

Untuk satu *hidden layer*:

$$
P = \underbrace{H(D+1)}_{\text{input ke hidden}} + \underbrace{K(H+1)}_{\text{hidden ke output}} = H(D+K+1)+K
$$

- **Cara membaca:** "P sama dengan H dikali jumlah D, K, dan satu, lalu ditambah K."
- **Intuisi:** setiap unit tambahan membawa $D$ bobot masuk, 1 bias, dan $K$ bobot keluar.
- **Syarat:** semua layer *dense*, memakai bias, tanpa *weight sharing*.
- **Peran:** memperkirakan ukuran model.

Untuk $L$ *hidden layer* dengan lebar sama ($L \ge 1$):

$$
P = H(D+1) + (L-1)\,H(H+1) + K(H+1)
$$

Suku $(L-1)H(H+1)$ menunjukkan pertumbuhan **kuadratik** terhadap $H$ dan linear terhadap $L$. Untuk $L=1$, suku ini bernilai nol.

### 5.4 Batas rank dan bottleneck

Untuk jaringan **tanpa aktivasi nonlinear**:

$$
\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le \min(D, H, K)
$$

- **Cara membaca:** "rank dari W-dua kali W-satu tidak melebihi nilai terkecil di antara D, H, dan K."
- **Intuisi:** informasi harus melewati "pipa" berdimensi $H$.
- **Syarat:** berlaku untuk hasil kali matriks linear. Dengan aktivasi nonlinear, pemetaan keseluruhan tidak lagi dapat diringkas sebagai satu matriks, sehingga batas ini tidak berlaku langsung.
- **Peran:** menjelaskan mekanisme *linear bottleneck*.

### 5.5 Biaya komputasi dan memori

Untuk satu sampel pada *forward pass* (satu *hidden layer*):

$$
\text{MACs} = HD + HK = H(D+K), \qquad M_{\text{param}} = P \cdot s
$$

- $\text{MACs}$ adalah jumlah operasi *multiply-accumulate*.
- $s$ adalah ukuran per parameter dalam byte (4 untuk `float32`, 2 untuk `float16`).
- **Cara membaca:** "MACs sama dengan H kali jumlah D dan K."
- **Asumsi:** bias dan biaya aktivasi diabaikan. Memori *training* lebih besar karena menyimpan *gradient*, status *optimizer*, dan aktivasi (sekitar $N \cdot H$ nilai untuk $\mathbf{H}$).

### 5.6 Universal approximation

$$
\forall \varepsilon > 0,\ \exists H, \theta : \quad \sup_{\mathbf{x}\in\mathcal{K}} \left| f(\mathbf{x}) - f_{H,\theta}(\mathbf{x}) \right| < \varepsilon
$$

| Simbol | Arti |
|---|---|
| $\varepsilon$ | Toleransi error |
| $\theta$ | Seluruh parameter jaringan |
| $f$ | Fungsi target kontinu bernilai skalar |
| $f_{H,\theta}$ | Jaringan satu hidden layer dengan lebar $H$ |
| $\mathcal{K}$ | Himpunan compact (tertutup dan terbatas) di $\mathbb{R}^{D}$ |
| $\sup$ | Batas atas terkecil, di sini error terburuk |

- **Cara membaca:** "untuk setiap epsilon positif, ada H dan theta sehingga error terburuk pada K lebih kecil daripada epsilon."
- **Syarat:** $f$ kontinu, $\mathcal{K}$ compact, dan (versi Leshno dkk.) $\phi$ *locally bounded*, kontinu hampir di mana-mana, serta bukan polinomial.[^leshno1993]
- **Peran:** dasar teoretis bahwa lebar menambah daya aproksimasi. Ini adalah teorema **eksistensi**.

Barron memberikan laju aproksimasi untuk kelas fungsi tertentu:[^barron1993]

$$
\mathbb{E}_{\mathbf{x}}\left[(f(\mathbf{x})-f_{H}(\mathbf{x}))^2\right] \le \frac{c\,C_f^2}{H}
$$

Di sini $f_H$ adalah jaringan *sigmoidal* dengan $H$ unit yang sesuai, $C_f$ adalah ukuran kerumitan berbasis momen Fourier pertama $f$, dan $c$ adalah konstanta yang bergantung pada radius domain. Dibaca: "*mean squared error* paling besar sebanding dengan $1/H$." Batas ini hanya berlaku bila $C_f$ berhingga, dan tidak menyatakan bahwa *training* pasti mencapainya.

### 5.7 Linear region pada ReLU

Untuk satu *hidden layer* ReLU, jumlah maksimum daerah linear adalah:

$$
R_{\max} = \sum_{j=0}^{D} \binom{H}{j}
$$

- $R_{\max}$: jumlah daerah maksimum; $\binom{H}{j}$: kombinasi $j$ dari $H$ (bernilai 0 jika $j>H$).
- **Cara membaca:** "jumlah kombinasi H pilih j, untuk j dari nol sampai D."
- **Intuisi:** setiap unit membentuk satu *hyperplane* tempat ia berubah dari mati menjadi aktif.
- **Syarat:** maksimum tercapai bila *hyperplane* berada pada posisi umum (*general position*).
- **Peran:** memberi gambaran geometris hubungan $H$ dan kerumitan fungsi. Untuk $D=1$, $R_{\max}=H+1$.

### 5.8 Backpropagation

Dengan $\mathcal{L}=\tfrac12\lVert\hat{\mathbf{y}}-\mathbf{t}\rVert^2$:

$$
\mathbf{g} = \hat{\mathbf{y}}-\mathbf{t}, \qquad \boldsymbol{\delta} = (\mathbf{W}_2^{\top}\mathbf{g}) \odot \phi'(\mathbf{z})
$$

$$
\frac{\partial\mathcal{L}}{\partial\mathbf{W}_2}=\mathbf{g}\,\mathbf{h}^{\top},\quad \frac{\partial\mathcal{L}}{\partial\mathbf{b}_2}=\mathbf{g},\quad \frac{\partial\mathcal{L}}{\partial\mathbf{W}_1}=\boldsymbol{\delta}\,\mathbf{x}^{\top},\quad \frac{\partial\mathcal{L}}{\partial\mathbf{b}_1}=\boldsymbol{\delta}
$$

$$
\theta \leftarrow \theta - \eta\,\frac{\partial\mathcal{L}}{\partial\theta}
$$

- $\mathbf{g}$ adalah error output, $\boldsymbol{\delta}$ adalah error pada *hidden layer*, dan $\theta$ mewakili parameter apa pun.
- **Cara membaca:** "delta adalah W-dua transpose kali g, lalu dikalikan per elemen dengan turunan phi."
- **Intuisi:** setiap unit menerima porsi kesalahan sesuai kontribusinya.
- **Syarat:** $\phi$ terdiferensialkan. Untuk ReLU di $z=0$ dipilih sebuah *subgradient*, biasanya 0.

### 5.9 Initialization yang bergantung pada lebar

$$
\operatorname{Var}(W_{ij}) = \frac{2}{n_{in}+n_{out}} \ \text{(Xavier)}, \qquad \operatorname{Var}(W_{ij}) = \frac{2}{n_{in}} \ \text{(He)}
$$

$n_{in}$ dan $n_{out}$ adalah jumlah unit masuk dan keluar layer, dan $W_{ij}$ adalah satu elemen bobot. Dibaca: "varians bobot He adalah dua per jumlah input." Tujuannya menjaga skala sinyal antarlayer. Penurunannya mengasumsikan antara lain bobot independen berrata-rata nol; He ditujukan untuk aktivasi *rectifier*.[^glorot2010][^he2015]

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Arsitektur dengan D = 2, H = 3, K = 1

```mermaid
flowchart LR
    subgraph IN["Input (D = 2)"]
        x1(("x1"))
        x2(("x2"))
    end
    subgraph HID["Hidden layer (H = 3)"]
        h1(("h1"))
        h2(("h2"))
        h3(("h3"))
    end
    subgraph OUT["Output (K = 1)"]
        y(("y"))
    end
    x1 --> h1
    x1 --> h2
    x1 --> h3
    x2 --> h1
    x2 --> h2
    x2 --> h3
    h1 --> y
    h2 --> y
    h3 --> y
```

Setiap panah adalah satu bobot: $2\times3 + 3\times1 = 9$ bobot. Ditambah $3+1=4$ bias, totalnya 13 parameter. Menambah satu *hidden unit* menambah 2 bobot masuk, 1 bobot keluar, dan 1 bias.

### 6.2 Aliran shape

```mermaid
flowchart LR
    X["x : D"] --> A["Affine W1, b1"]
    A --> Z["z : H"]
    Z --> P["Activation"]
    P --> Hh["h : H"]
    Hh --> B["Affine W2, b2"]
    B --> Y["y : K"]
```

Hidden dimension muncul pada `z` dan `h`. Aktivasi per elemen tidak mengubah ukurannya.

### 6.3 Urutan satu iterasi training

```mermaid
sequenceDiagram
    participant D as Data
    participant H as Hidden layer
    participant O as Output layer
    participant L as Loss
    D->>H: input x
    H->>O: representasi h
    O->>L: prediksi y
    L-->>O: gradient g
    O-->>H: error delta
    Note over H,O: Semua parameter diperbarui
```

Panah penuh menunjukkan *forward pass*. Panah putus-putus menunjukkan *backward pass*.

### 6.4 Alur pemilihan H

```mermaid
flowchart TD
    A["Latih model dengan H awal"] --> B{"Training error tinggi?"}
    B -- Ya --> C["Periksa data dan optimisasi, lalu coba H lebih besar"]
    C --> A
    B -- Tidak --> D{"Validation error jauh lebih tinggi?"}
    D -- Ya --> E["Tambah regularisasi atau data, atau coba H lain"]
    E --> A
    D -- Tidak --> F{"Memenuhi batas latency dan memori?"}
    F -- Tidak --> G["Kecilkan H"]
    G --> A
    F -- Ya --> I["Terima model"]
```

Diagram ini adalah **heuristik**. *Training error* tinggi juga dapat disebabkan *learning rate* yang buruk atau fitur yang tidak informatif.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Semua angka berikut adalah contoh ilustratif.

### 7.1 Forward pass, backward pass, dan update

**Diketahui:** $D=2$, $H=3$, $K=1$, ReLU, $\eta=0.1$, target $t=2$.

$$
\mathbf{x}=\begin{bmatrix}1\\2\end{bmatrix},\;
\mathbf{W}_1=\begin{bmatrix}0.5&-0.2\\0.3&0.8\\-0.6&0.1\end{bmatrix},\;
\mathbf{b}_1=\begin{bmatrix}0.1\\-0.5\\0.2\end{bmatrix},\;
\mathbf{W}_2=\begin{bmatrix}1.0&0.5&-0.7\end{bmatrix},\; b_2=0.1
$$

**Langkah 1, pre-activation:**

- $z_1 = 0.5(1) + (-0.2)(2) + 0.1 = 0.2$
- $z_2 = 0.3(1) + 0.8(2) - 0.5 = 1.4$
- $z_3 = -0.6(1) + 0.1(2) + 0.2 = -0.2$

**Langkah 2, aktivasi:** $\mathbf{h} = [0.2,\ 1.4,\ 0]^{\top}$. Unit ketiga tidak aktif untuk sampel ini.

**Langkah 3, output dan loss:**

$$
\hat{y} = 1.0(0.2)+0.5(1.4)-0.7(0)+0.1 = 1.0, \qquad \mathcal{L}=\tfrac12(1-2)^2=0.5
$$

**Langkah 4, gradient:** $g=-1$, $\phi'(\mathbf{z}) = [1,1,0]^{\top}$, sehingga $\boldsymbol\delta=[-1,\ -0.5,\ 0]^{\top}$.

$$
\frac{\partial\mathcal{L}}{\partial\mathbf{W}_1}=\begin{bmatrix}-1&-2\\-0.5&-1\\0&0\end{bmatrix},\qquad \frac{\partial\mathcal{L}}{\partial\mathbf{W}_2}=[-0.2,\ -1.4,\ 0],\qquad \frac{\partial\mathcal{L}}{\partial b_2}=-1
$$

**Langkah 5, update:**

$$
\mathbf{W}_1'=\begin{bmatrix}0.6&0.0\\0.35&0.9\\-0.6&0.1\end{bmatrix},\;\mathbf{b}_1'=\begin{bmatrix}0.2\\-0.45\\0.2\end{bmatrix},\;\mathbf{W}_2'=[1.02,\ 0.64,\ -0.7],\;b_2'=0.2
$$

**Langkah 6, verifikasi:** $\mathbf{h}'=[0.8,\ 1.7,\ 0]^{\top}$, sehingga $\hat y' = 1.02(0.8)+0.64(1.7)+0.2 = 2.104$ dan $\mathcal{L}' \approx 0.0054$.

**Interpretasi:** *loss* turun dari 0.5 menjadi sekitar 0.0054 untuk sampel ini. Parameter masuk unit ketiga tidak berubah karena *gradient*-nya nol. Satu langkah pada satu sampel tidak membuktikan model akan baik pada data lain.

### 7.2 Pengaruh H pada ukuran model (784 → H → 10)

Dengan $P = 795H + 10$ dan `float32`:

| $H$ | Parameter | Memori parameter | MACs per sampel |
|---:|---:|---:|---:|
| 32 | 25.450 | 101,8 kB | 25.408 |
| 128 | 101.770 | 407,1 kB | 101.632 |
| 512 | 407.050 | 1,63 MB | 406.528 |
| 2048 | 1.628.170 | 6,51 MB | 1.626.112 |

Contoh untuk $H=128$: $P = 128(785)+10(129) = 100.480+1.290 = 101.770$. Pada jaringan satu *hidden layer*, menaikkan $H$ empat kali lipat membuat parameter naik hampir empat kali lipat. Akurasi **tidak** dapat disimpulkan dari tabel ini.

### 7.3 Lebar vs dalam ($D=100$, $K=10$)

- **Satu layer, $H=256$:** $P = 256(111)+10 = 28.426$.
- **Dua layer, $H=128$:** $P = 128(101) + 128(129) + 10(129) = 12.928+16.512+1.290 = 30.730$.

Keduanya memiliki total 256 *hidden unit*, tetapi jumlah parameter dan struktur komputasinya berbeda.

### 7.4 XOR dengan H = 2

$$
h_1=\text{ReLU}(x_1+x_2),\quad h_2=\text{ReLU}(x_1+x_2-1),\quad \hat y = h_1-2h_2
$$

| $x_1$ | $x_2$ | $h_1$ | $h_2$ | $\hat y$ |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 2 | 1 | 0 |

Dua unit cukup.[^goodfellow2016] Dengan **satu** unit beraktivasi monoton dan output linear, keluaran hanyalah fungsi monoton dari satu proyeksi input, sehingga *threshold*-nya tetap berupa satu garis pemisah. XOR tidak dapat diselesaikan.

### 7.5 Lebih banyak unit, aproksimasi lebih halus

Aproksimasi $f(x)=x^2$ pada $[0,1]$ dengan $H$ unit ReLU dapat disusun secara eksplisit:

$$
\hat f_H(x) = \frac1H\,\text{ReLU}(x) + \sum_{i=1}^{H-1}\frac2H\,\text{ReLU}\!\left(x-\frac iH\right)
$$

Di sini $i$ adalah indeks titik patah. Fungsi ini adalah interpolasi *piecewise linear* dengan error maksimum $1/(4H^2)$.

Untuk $H=4$ dan $x=0.6$:

$$
\hat f_4(0.6) = 0.25(0.6)+0.5(0.35)+0.5(0.10)+0.5(0) = 0.375
$$

Nilai sebenarnya 0,36, sehingga error 0,015 (di bawah batas 0,015625).

| $H$ | Error maksimum |
|---:|---:|
| 2 | 0,0625 |
| 4 | 0,015625 |
| 8 | 0,00390625 |

Laju $1/H^2$ ini khusus untuk konstruksi dan fungsi tersebut, bukan aturan umum.

### 7.6 FFN Transformer (512 → H → 512)

- **ReLU FFN dengan bias, $H=2048$:** $P = 2048(513)+512(2049) = 2.099.712$.
- **SwiGLU tanpa bias, $H=1365$:** $P = 3(512)(1365) = 2.096.640$.

Nilai $1365 \approx \tfrac{8}{3}\cdot512$ membuat anggaran parameternya hampir sama.[^shazeer2020]

### 7.7 Implementasi PyTorch

```python
import torch
from torch import nn

def build_ffn(d_in: int, d_hidden: int, d_out: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(d_in, d_hidden),
        nn.ReLU(),
        nn.Linear(d_hidden, d_out),
    )

x = torch.randn(32, 784)          # batch N = 32
for h in (32, 128, 512):
    model = build_ffn(784, h, 10)
    n_params = sum(p.numel() for p in model.parameters())
    print(h, model[0](x).shape, n_params)
```

`model[0](x).shape` bernilai `(32, H)`: dimensi pertama adalah *batch*, dimensi kedua adalah *hidden dimension*.

---

## 8. Ringkasan dan Poin Kunci

1. *Hidden dimension* $H$ adalah ukuran vektor representasi pada *hidden layer*.
2. $H$ menentukan *shape* $\mathbf{W}_1$ dan $\mathbf{W}_2$, sehingga memengaruhi parameter, komputasi, dan memori.
3. Nonlinearitas diperlukan agar lebar tambahan menambah daya ekspresi.
4. *Universal approximation* menjamin **keberadaan** aproksimator, bukan keberhasilan *training* atau *generalization*.
5. Pada jaringan dalam dengan lebar seragam, parameter tumbuh kuadratik terhadap $H$.
6. Model lebih besar tidak otomatis lebih baik atau lebih buruk; keputusan harus berbasis *validation*.

```mermaid
flowchart TD
    H["Hidden dimension H"] --> S["Shape matriks"]
    S --> P["Parameter dan biaya"]
    H --> C["Capacity"]
    C --> T["Training error"]
    C --> G["Generalization"]
    P --> K["Keputusan desain"]
    T --> K
    G --> K
```

---

## 9. Quick Reference Card

> [!tip] Definisi satu kalimat
> *Hidden dimension* adalah jumlah komponen representasi internal yang dihasilkan sebuah *hidden layer*.

### Rumus

| Kebutuhan | Rumus |
|---|---|
| Forward | $\mathbf{h}=\phi(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)$, $\hat{\mathbf{y}}=\mathbf{W}_2\mathbf{h}+\mathbf{b}_2$ |
| Parameter, 1 hidden layer | $H(D+K+1)+K$ |
| Parameter, $L$ hidden layer | $H(D+1)+(L-1)H(H+1)+K(H+1)$ |
| MACs, 1 hidden layer | $H(D+K)$ |
| Error hidden | $\boldsymbol\delta=(\mathbf{W}_2^\top\mathbf{g})\odot\phi'(\mathbf{z})$ |
| Gradient bobot | $\boldsymbol\delta\mathbf{x}^\top$ dan $\mathbf{g}\mathbf{h}^\top$ |
| Linear region maksimum | $\sum_{j=0}^{D}\binom{H}{j}$ |
| Rank (model linear) | $\le\min(D,H,K)$ |

### Simbol

$D$: input · $H$: hidden · $K$: output · $L$: jumlah hidden layer · $N$: batch · $\phi$: aktivasi · $\eta$: learning rate · $\mathbf{g}$: error output

### Parameter umum

| Parameter | Fungsi |
|---|---|
| `hidden_size`, `d_hidden` | Lebar representasi (periksa konteksnya) |
| `d_model` | Dimensi utama Transformer |
| `d_ff`, `intermediate_size` | Dimensi dalam FFN |
| `num_hidden_layers` | Depth |
| `dropout` | Regularisasi |
| `weight_decay` | Penalti ukuran bobot |

### Prosedur memilih H

Tetapkan batas → buat *baseline* → cari pada skala geometris → bandingkan *train* dan *validation* → ulangi dengan beberapa *seed* → pilih yang terkecil dan memadai → uji sekali pada *test set*.

---

## 10. Asesmen Pengetahuan

**Soal 1 (Konseptual).** Seseorang berkata, "Menurut *Universal Approximation Theorem*, saya cukup memperbesar $H$ dan model pasti akurat pada data baru." Jelaskan mengapa pernyataan ini keliru.

**Soal 2 (Numerik).** Sebuah jaringan *dense* dengan bias berarsitektur 20 → 64 → 3. Hitung jumlah parameternya. Berapa jumlahnya jika $H$ digandakan, dan apakah total parameter tepat menjadi dua kali lipat?

**Soal 3 (Numerik).** Dengan ReLU, hitung $\mathbf{h}$ dan $\hat y$ untuk:

$$
\mathbf{x}=\begin{bmatrix}2\\-1\end{bmatrix},\ \mathbf{W}_1=\begin{bmatrix}1&1\\-1&2\end{bmatrix},\ \mathbf{b}_1=\begin{bmatrix}0\\1\end{bmatrix},\ \mathbf{W}_2=[3,\ 5],\ b_2=-1
$$

**Soal 4 (Analitis).** Jaringan 10 → 2 → 10 tanpa aktivasi dilatih untuk meniru $\mathbf{y}=\mathbf{x}$ bagi semua $\mathbf{x}\in\mathbb{R}^{10}$. Dapatkah ia melakukannya dengan sempurna? Apa yang berubah jika $H=10$?

**Soal 5 (Analitis).** Model A ($H=64$): *training error* 18%, *validation error* 19%. Model B ($H=1024$): *training error* 1%, *validation error* 15%. Target *validation error* paling tinggi 16%, dan perangkat hanya sanggup menjalankan $H \le 512$. Apa diagnosis Anda dan eksperimen apa yang dilakukan selanjutnya?

---

## 11. Jawaban dan Pembahasan

### Jawaban 1

Teorema tersebut hanya menjamin **adanya** jaringan yang mengaproksimasi fungsi kontinu pada domain *compact*. Teorema tidak menjamin *gradient descent* menemukan parameternya, tidak menentukan $H$, dan tidak membahas data terbatas, *noise*, atau pergeseran distribusi. Akurasi pada data baru harus diuji secara empiris.

### Jawaban 2

- $H=64$: $64(20+3+1)+3 = 1.536+3 = \mathbf{1.539}$.
- $H=128$: $128(24)+3 = \mathbf{3.075}$.

Total **tidak tepat** dua kali lipat ($2\times1.539=3.078$) karena 3 bias output tidak bergantung pada $H$.

### Jawaban 3

- $z_1 = 1(2)+1(-1)+0 = 1$
- $z_2 = -1(2)+2(-1)+1 = -3$
- $\mathbf{h} = [1,\ 0]^{\top}$
- $\hat y = 3(1)+5(0)-1 = \mathbf{2}$

### Jawaban 4

**Tidak.** $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1)\le 2$, sedangkan matriks identitas $10\times10$ memiliki *rank* 10. Karena pemetaan harus berlaku untuk semua $\mathbf{x}$ (bias dapat dibuat nol pada $\mathbf{x}=\mathbf{0}$), informasi pasti hilang.

Dengan $H=10$, solusi eksak ada, misalnya $\mathbf{W}_1=\mathbf{W}_2=\mathbf{I}$ dan bias nol. Catatan: jika data hanya berada pada *affine subspace* berdimensi paling tinggi 2, $H=2$ dapat cukup.

### Jawaban 5

Model A menunjukkan indikasi **underfitting**, karena kedua error tinggi dan berdekatan. Model B memenuhi target error dengan *gap* lebih besar (14 poin persentase), tetapi **melanggar batas perangkat**. *Gap* besar saja tidak berarti Model B lebih buruk, sebab *validation error*-nya lebih rendah.

Langkah berikutnya: uji $H\in\{128,256,512\}$ dengan regularisasi yang disetel, beberapa *seed*, dan ukur *latency*. Pilih $H$ terkecil yang mencapai *validation error* ≤ 16%. Jika tidak ada, pertimbangkan *depth*, fitur atau data tambahan, atau *knowledge distillation*. *Test set* tetap disimpan untuk evaluasi akhir.

---

## Catatan Kepatuhan Format

> [!info] OKF v0.3 dan Obsidian
> - Struktur *bundle*, *frontmatter*, `sources`, dan footnote mengikuti spesifikasi OKF v0.3 pada repository [open-knowledge-format](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md). Belum dijalankan validator resmi.
> - Tautan antar-*concept* memakai Markdown link standar. `[[WikiLinks]]` hanya dipakai untuk navigasi internal di Obsidian, karena OKF tidak menganggapnya sebagai link.
> - LaTeX, Mermaid, dan callout bukan bagian dari dialek *body* OKF (CommonMark dengan tabel GFM dan footnote). *Consumer* lain mungkin menampilkannya sebagai teks atau blockquote biasa.
> - Status dokumen `draft`: belum diverifikasi manusia.
> - Tautan akademik ditulis dari pengetahuan penyusun dan tidak dibuka ulang saat penyusunan. Periksa sebelum dikutip secara formal.

## Referensi

Rujukan berikut terhubung ke `sources` pada *frontmatter*.

[^goodfellow2016]: [Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Bab 6. MIT Press.](https://www.deeplearningbook.org/contents/mlp.html)
[^cybenko1989]: [Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *MCSS*, 2, 303–314.](https://doi.org/10.1007/BF02551274)
[^hornik1989]: [Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366.](https://doi.org/10.1016/0893-6080%2889%2990020-8)
[^leshno1993]: [Leshno, M., Lin, V. Ya., Pinkus, A., & Schocken, S. (1993). *Neural Networks*, 6(6), 861–867.](https://doi.org/10.1016/S0893-6080%2805%2980131-5)
[^barron1993]: [Barron, A. R. (1993). Universal approximation bounds for superpositions of a sigmoidal function. *IEEE Trans. Information Theory*, 39(3), 930–945.](https://doi.org/10.1109/18.256500)
[^lu2017]: [Lu, Z., dkk. (2017). The Expressive Power of Neural Networks: A View from the Width. NeurIPS.](https://arxiv.org/abs/1709.02540)
[^nakkiran2019]: [Nakkiran, P., dkk. (2019). Deep Double Descent. arXiv:1912.02292.](https://arxiv.org/abs/1912.02292)
[^glorot2010]: [Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. AISTATS.](https://proceedings.mlr.press/v9/glorot10a.html)
[^he2015]: [He, K., dkk. (2015). Delving Deep into Rectifiers. ICCV.](https://arxiv.org/abs/1502.01852)
[^vaswani2017]: [Vaswani, A., dkk. (2017). Attention Is All You Need. NeurIPS.](https://arxiv.org/abs/1706.03762)
[^shazeer2020]: [Shazeer, N. (2020). GLU Variants Improve Transformer. arXiv:2002.05202.](https://arxiv.org/abs/2002.05202)