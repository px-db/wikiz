---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:implementasi-feed-forward-network
title: "Implementasi Feed Forward Network"
description: Teori, matematika, dan implementasi FFN dari nol dengan NumPy serta padanannya di PyTorch.
type: Learning Material
tags: [artificial-intelligence, deep-learning, neural-network, feed-forward-network]
status: draft
generated: { by: claude/sonnet-5-6, at: "2026-12-26T10:08:47Z" }
x-claude-chapter: Feed Forward Neural Network
sources:
  - id: okf-spec
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: Open Knowledge Format Specification v0.3
  - id: goodfellow
    resource: https://www.deeplearningbook.org/contents/mlp.html
    title: Goodfellow, Bengio, Courville (2016), Deep Learning, Chapter 6
  - id: rumelhart
    resource: https://doi.org/10.1038/323533a0
    title: Rumelhart, Hinton, Williams (1986), Learning representations by back-propagating errors, Nature 323
  - id: cybenko
    resource: https://doi.org/10.1007/BF02551274
    title: Cybenko (1989), Approximation by superpositions of a sigmoidal function
  - id: hornik
    resource: https://doi.org/10.1016/0893-6080(89)90020-8
    title: Hornik, Stinchcombe, White (1989), Multilayer feedforward networks are universal approximators
  - id: leshno
    resource: https://doi.org/10.1016/S0893-6080(05)80131-5
    title: Leshno et al. (1993), Multilayer feedforward networks with a nonpolynomial activation function can approximate any function
  - id: glorot
    resource: https://proceedings.mlr.press/v9/glorot10a.html
    title: Glorot, Bengio (2010), Understanding the difficulty of training deep feedforward neural networks
  - id: he
    resource: https://arxiv.org/abs/1502.01852
    title: He et al. (2015), Delving Deep into Rectifiers
  - id: adam
    resource: https://arxiv.org/abs/1412.6980
    title: Kingma, Ba (2014), Adam, A Method for Stochastic Optimization
  - id: dropout
    resource: https://jmlr.org/papers/v15/srivastava14a.html
    title: Srivastava et al. (2014), Dropout, A Simple Way to Prevent Neural Networks from Overfitting
  - id: transformer
    resource: https://arxiv.org/abs/1706.03762
    title: Vaswani et al. (2017), Attention Is All You Need
  - id: torch-ce
    resource: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
    title: PyTorch documentation, CrossEntropyLoss
---


# Implementasi Feed Forward Network

> [!info] Posisi dalam kurikulum
> **Bab:** Feed Forward Neural Network. **Topik:** Implementasi Feed Forward Network.

> [!warning] Catatan kepatuhan format
> Berkas ini mengikuti OKF v0.3: frontmatter YAML dengan `type`, serta bundle dengan `index.md`.[^okf-spec] Namun, OKF menyarankan (*SHOULD NOT*) agar body tidak bergantung pada ekstensi di luar CommonMark, tabel GFM, dan footnote. LaTeX, rendering Mermaid, callout, dan WikiLinks di dokumen ini adalah ekstensi untuk Obsidian. OKF juga tidak menganggap WikiLinks sebagai link antar-concept, sehingga di sini WikiLinks hanya dipakai untuk navigasi internal. Status dokumen adalah `draft` karena belum ditinjau manusia.

## Daftar Isi

- [[#1. Prasyarat dan Dasar]]
- [[#2. Rumusan Masalah dan Motivasi]]
- [[#3. Definisi dan Konsep Inti]]
- [[#4. Penjelasan Teknis]]
- [[#5. Formulasi Matematika]]
- [[#6. Diagram]]
- [[#7. Contoh Numerik dan Praktik]]
- [[#8. Ringkasan]]
- [[#9. Cheatsheet]]
- [[#10. Soal Evaluasi]]
- [[#11. Jawaban dan Pembahasan]]
- [[#Referensi]]

---

## 1. Prasyarat dan Dasar

### 1.1 Aljabar linear

Sebuah **vektor** $\mathbf{x} \in \mathbb{R}^{n}$ adalah daftar berisi $n$ bilangan, misalnya fitur satu sampel data. **Matriks** $W \in \mathbb{R}^{p \times n}$ memetakan vektor berdimensi $n$ ke dimensi $p$ lewat perkalian $W\mathbf{x}$. Aturan shape-nya adalah $(p \times n)(n \times 1) = (p \times 1)$. Operasi $\odot$ (*Hadamard product*) mengalikan elemen pada posisi yang sama.

Hubungannya dengan topik ini: setiap layer pada FFN pada dasarnya adalah satu perkalian matriks, satu penjumlahan, lalu satu fungsi nonlinear.

### 1.2 Kalkulus

**Turunan parsial** $\partial L / \partial w$ mengukur perubahan $L$ jika hanya $w$ yang diubah sedikit. **Gradient** $\nabla_W L$ mengumpulkan semua turunan parsial tersebut. **Chain rule** menghitung turunan fungsi komposisi:

$$\frac{dL}{dx} = \frac{dL}{du}\cdot\frac{du}{dx}$$

Chain rule adalah dasar dari algoritma backpropagation.

### 1.3 Probabilitas

Klasifikasi biner memodelkan label $y \in \{0,1\}$ dengan distribusi Bernoulli. Klasifikasi multikelas memakai distribusi kategorikal. Loss function yang umum diturunkan dari **negative log-likelihood** kedua distribusi ini.

### 1.4 Pemrograman

Anda perlu memahami Python, array NumPy, *broadcasting*, serta perbedaan operator `@` (perkalian matriks) dan `*` (perkalian per elemen).

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah

Kita memiliki data berpasangan $(\mathbf{x}, \mathbf{y})$ yang dihasilkan oleh hubungan $f^{*}$ yang tidak diketahui. Tujuannya adalah membangun fungsi $f(\mathbf{x}; \theta)$ dan mencari parameter $\theta$ agar $f \approx f^{*}$, termasuk pada data baru (*generalization*).

### 2.2 Keterbatasan metode sebelumnya

- **Model linear** (linear regression, logistic regression, single-layer perceptron) hanya membentuk *decision boundary* berupa hyperplane. Masalah **XOR** tidak dapat dipisahkan dengan satu garis lurus.
- **Feature engineering manual** dapat mengatasi nonlinearitas, misalnya dengan menambahkan fitur $x_1 x_2$, tetapi memerlukan pengetahuan domain dan sulit dilakukan pada data berdimensi tinggi.

FFN mengatasi keduanya dengan **mempelajari representasi fitur** di hidden layer secara otomatis.[^goodfellow]

### 2.3 Mengapa perlu memahami implementasi

Framework seperti PyTorch menyembunyikan detail backpropagation. Memahami implementasi membantu Anda melacak *shape mismatch*, loss yang menjadi `NaN`, gradient yang hilang, dan kesalahan pemasangan output layer dengan loss function.

### 2.4 Aplikasi nyata

Contohnya adalah prediksi churn dan credit scoring pada data tabular, classification head di atas model pretrained, regresi sensor, serta sublayer FFN di dalam arsitektur Transformer.[^transformer]

## 3. Definisi dan Konsep Inti

**Feed Forward Neural Network (FFN atau FNN)** adalah neural network yang graf komputasinya asiklik: informasi mengalir dari input, melalui hidden layer, ke output, tanpa koneksi umpan balik.[^goodfellow]

| Istilah | Definisi |
| --- | --- |
| Neuron (unit) | Menghitung weighted sum ditambah bias, lalu menerapkan activation function |
| Layer | Sekumpulan neuron yang dihitung pada tahap yang sama |
| Weight dan bias | Parameter yang dipelajari dari data |
| Hyperparameter | Nilai yang ditetapkan perancang: jumlah layer, learning rate, batch size |
| Activation function | Fungsi nonlinear yang diterapkan pada pre-activation |
| Logit | Skor mentah output sebelum sigmoid atau softmax |
| Forward propagation | Perhitungan output dari input |
| Loss function | Ukuran kesalahan prediksi |
| Backpropagation | Algoritma efisien untuk menghitung gradient |
| Optimizer | Aturan pembaruan parameter memakai gradient |
| Epoch, batch, iteration | Satu lintasan seluruh data, sekumpulan sampel, satu pembaruan parameter |

### 3.1 Konsep yang sering tertukar

- **Backpropagation** menghitung gradient. **Gradient descent** memakai gradient untuk memperbarui parameter.[^rumelhart]
- **Feed forward** menjelaskan arah komputasi saat inference. Backpropagation tidak membuat FFN menjadi recurrent, karena aliran gradient hanyalah prosedur pelatihan.
- **MLP** sering dipakai sebagai sinonim FFN *fully connected*. Secara lebih luas, CNN juga bersifat feedforward.
- **Perceptron** klasik memakai step function yang tidak dapat dilatih dengan gradient. MLP modern memakai aktivasi yang hampir di mana-mana dapat diturunkan.
- **Position-wise FFN** pada Transformer adalah FFN kecil yang diterapkan dengan parameter sama pada setiap posisi token dalam satu layer.[^transformer]

## 4. Penjelasan Teknis

### 4.1 Arsitektur

Jaringan memiliki $L$ layer berparameter (input tidak dihitung). Layer $l$ memiliki $n_l$ neuron, dengan $n_0$ sebagai jumlah fitur input. Setiap layer melakukan dua langkah: transformasi affine, lalu aktivasi.

### 4.2 Activation function

| Fungsi | Rumus | Turunan | Kelebihan | Kekurangan |
| --- | --- | --- | --- | --- |
| Sigmoid | $\sigma(z)=\frac{1}{1+e^{-z}}$ | $\sigma(z)(1-\sigma(z))$ | Cocok untuk output probabilitas biner | Turunan maksimum 0,25, rawan *vanishing gradient* |
| Tanh | $\tanh(z)$ | $1-\tanh^2(z)$ | *Zero-centered* | Tetap mengalami saturasi |
| ReLU | $\max(0,z)$ | $1$ jika $z>0$, $0$ jika $z<0$ | Murah, gradient tidak menyusut di sisi positif | Neuron dapat "mati" (*dying ReLU*) |

ReLU tidak memiliki turunan di $z=0$. Implementasi memilih salah satu subgradient, biasanya 0.

### 4.3 Pasangan output layer dan loss

| Tugas | Output | Loss |
| --- | --- | --- |
| Regresi | Linear | Mean Squared Error |
| Klasifikasi biner | Sigmoid, 1 unit | Binary Cross-Entropy (BCE) |
| Multikelas, satu label | Softmax, $K$ unit | Categorical Cross-Entropy |
| Multilabel | Sigmoid per label | BCE per label |

### 4.4 Inisialisasi parameter

Jika semua weight dalam satu layer bernilai sama, semua neuron menerima gradient sama dan tetap identik (*symmetry problem*). Weight harus diinisialisasi acak, sedangkan bias boleh nol.

- **Xavier/Glorot** menjaga variansi sinyal untuk aktivasi seperti tanh: $\mathrm{Var}(w)=\frac{2}{n_{in}+n_{out}}$.[^glorot]
- **He** memperhitungkan bahwa ReLU mematikan sebagian sinyal: $\mathrm{Var}(w)=\frac{2}{n_{in}}$.[^he]

### 4.5 Alur pelatihan

1. Inisialisasi parameter.
2. Acak urutan data, lalu bagi menjadi mini-batch.
3. Lakukan forward pass dan hitung loss.
4. Lakukan backward pass untuk memperoleh gradient.
5. Perbarui parameter.
6. Ulangi sampai validation loss berhenti membaik (*early stopping*).

### 4.6 Regularization

- **L2 / weight decay** menambahkan penalti terhadap weight besar.
- **Dropout** mematikan unit secara acak dengan probabilitas $p$ saat training. Pada *inverted dropout*, aktivasi yang tersisa dibagi $1-p$, sehingga inference tidak memerlukan penskalaan.[^dropout]
- **Early stopping** menghentikan pelatihan sebelum model terlalu menyesuaikan diri dengan data training.

### 4.7 Asumsi, kelebihan, dan keterbatasan

**Asumsi:** data training mewakili data saat digunakan, input berdimensi tetap, dan loss dapat diturunkan hampir di mana-mana.

**Kelebihan:** fleksibel, mudah diimplementasikan, dan komputasinya mudah diparalelkan.

**Keterbatasan:** tidak memanfaatkan struktur spasial atau urutan secara bawaan, jumlah parameter cepat membesar, optimasinya *non-convex*, dan kurang mudah ditafsirkan. Untuk data tabular, metode berbasis pohon seperti gradient boosting sering kali kompetitif, sehingga perlu dibandingkan.

> [!note] Universal Approximation Theorem
> Jaringan dengan satu hidden layer dan aktivasi yang sesuai (nonpolinomial) dapat mengaproksimasi fungsi kontinu pada himpunan kompak dengan akurasi sembarang, asalkan jumlah unitnya cukup.[^cybenko][^hornik][^leshno] Teorema ini menjamin **keberadaan** parameter. Teorema ini tidak menjamin bahwa gradient descent akan menemukannya, bahwa jumlah unitnya praktis, atau bahwa model akan generalisasi dengan baik.

## 5. Formulasi Matematika

**Konvensi:** sampel disusun sebagai **kolom**. Jadi $X \in \mathbb{R}^{n_0 \times m}$. Konvensi ini dipakai pada rumus dan kode NumPy.

### 5.1 Tabel simbol

| Simbol | Makna | Shape |
| --- | --- | --- |
| $m$ | Jumlah sampel dalam batch | skalar |
| $L$ | Jumlah layer berparameter | skalar |
| $n_l$ | Jumlah neuron layer $l$ | skalar |
| $W^{[l]}$ | Weight layer $l$ | $n_l \times n_{l-1}$ |
| $\mathbf{b}^{[l]}$ | Bias layer $l$ | $n_l \times 1$ |
| $Z^{[l]}$ | Pre-activation | $n_l \times m$ |
| $A^{[l]}$ | Activation, dengan $A^{[0]}=X$ | $n_l \times m$ |
| $g^{[l]}$ | Activation function layer $l$ | fungsi |
| $\Delta^{[l]}$ | $\partial J/\partial Z^{[l]}$ (error signal) | $n_l \times m$ |
| $Y, \hat{Y}$ | Label dan prediksi | $n_L \times m$ |
| $J$ | Rata-rata loss pada batch | skalar |
| $\eta$ | Learning rate | skalar |
| $\theta$ | Seluruh parameter | himpunan |

### 5.2 Forward propagation

$$Z^{[l]} = W^{[l]}A^{[l-1]} + \mathbf{b}^{[l]}, \qquad A^{[l]} = g^{[l]}\!\left(Z^{[l]}\right)$$

- **Cara baca:** "Z layer l sama dengan W layer l dikali A layer sebelumnya, ditambah bias; A layer l adalah g dari Z."
- **Hubungan dan intuisi:** $W$ mencampur fitur, $\mathbf{b}$ menggeser ambang, dan $g$ membengkokkan ruang representasi.
- **Kondisi:** berlaku untuk layer *dense*. Bias di-*broadcast* ke $m$ kolom.
- **Peran:** menghasilkan prediksi.

**Mengapa nonlinearitas wajib ada?** Tanpa $g$, dua layer menyusut menjadi satu:

$$W^{[2]}(W^{[1]}\mathbf{x}+\mathbf{b}^{[1]})+\mathbf{b}^{[2]} = (W^{[2]}W^{[1]})\mathbf{x} + (W^{[2]}\mathbf{b}^{[1]}+\mathbf{b}^{[2]})$$

### 5.3 Softmax

$$\hat{y}_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

- **Simbol:** $z_k$ adalah logit kelas $k$, $K$ jumlah kelas, $\hat{y}_k$ probabilitas kelas $k$.
- **Cara baca:** "eksponensial logit k dibagi jumlah eksponensial semua logit."
- **Intuisi:** mengubah skor menjadi bilangan positif berjumlah 1. Selisih antar-logit menentukan rasio probabilitas.
- **Kondisi:** kelas saling eksklusif. Demi stabilitas numerik, kurangi semua logit dengan $\max_j z_j$.

### 5.4 Loss function

$$J_{MSE}=\frac{1}{m}\sum_{i=1}^{m}\lVert \hat{\mathbf{y}}^{(i)}-\mathbf{y}^{(i)}\rVert^2$$

$$J_{BCE}=-\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\ln\hat{y}^{(i)}+(1-y^{(i)})\ln(1-\hat{y}^{(i)})\right]$$

$$J_{CE}=-\frac{1}{m}\sum_{i=1}^{m}\sum_{k=1}^{K}y_k^{(i)}\ln\hat{y}_k^{(i)}$$

- **Simbol:** indeks $(i)$ adalah nomor sampel, $y_k$ bernilai 1 untuk kelas yang benar (*one-hot*).
- **Cara baca:** "rata-rata negatif logaritma probabilitas yang diberikan model pada jawaban benar" (untuk cross-entropy).
- **Intuisi:** prediksi salah dengan keyakinan tinggi dihukum sangat besar.
- **Kondisi:** $\hat{y}$ berada di $(0,1)$. MSE sesuai dengan asumsi noise Gaussian, BCE dengan Bernoulli, dan CE dengan kategorikal, dengan sampel dianggap independen.
- **Peran:** menjadi objektif yang diminimalkan.

Bentuk BCE yang stabil, dihitung langsung dari logit $z$:

$$\ell(z,y)=\max(z,0)-zy+\ln\left(1+e^{-\lvert z\rvert}\right)$$

### 5.5 Backpropagation

**Output layer** (sigmoid + BCE, atau softmax + CE):

$$\Delta^{[L]} = \frac{1}{m}\left(\hat{Y}-Y\right)$$

Penurunan untuk kasus biner dengan satu sampel:

$$\frac{\partial \ell}{\partial z}=\frac{\partial \ell}{\partial \hat{y}}\cdot\frac{\partial \hat{y}}{\partial z}=\left(-\frac{y}{\hat{y}}+\frac{1-y}{1-\hat{y}}\right)\hat{y}(1-\hat{y})=\hat{y}-y$$

**Hidden layer** ($l=L-1,\dots,1$):

$$\Delta^{[l]} = \left(W^{[l+1]\top}\Delta^{[l+1]}\right)\odot g^{[l]\prime}\!\left(Z^{[l]}\right)$$

**Gradient parameter:**

$$\frac{\partial J}{\partial W^{[l]}} = \Delta^{[l]}A^{[l-1]\top}, \qquad \frac{\partial J}{\partial \mathbf{b}^{[l]}} = \Delta^{[l]}\mathbf{1}_m$$

- **Simbol:** $\top$ adalah transpose, $g'$ turunan aktivasi, $\mathbf{1}_m$ vektor kolom berisi $m$ angka satu (menjumlahkan antar-sampel).
- **Cara baca:** "delta layer l adalah W layer berikutnya transpose dikali delta berikutnya, lalu dikalikan per elemen dengan turunan aktivasi."
- **Intuisi:** kesalahan didistribusikan mundur sesuai besar kontribusi tiap koneksi.
- **Kondisi:** $g$ dapat diturunkan atau memiliki subgradient. Faktor $1/m$ sudah termasuk dalam $\Delta^{[L]}$, sehingga tidak dibagi lagi.
- **Peran:** menghitung semua gradient dalam satu lintasan mundur.

### 5.6 Pembaruan parameter

$$\theta \leftarrow \theta - \eta\,\nabla_\theta J$$

Dibaca: "theta baru sama dengan theta lama dikurangi learning rate kali gradient". Gradient menunjuk arah kenaikan tercepat, sehingga kita bergerak berlawanan. Penurunan loss hanya terjamin untuk langkah yang cukup kecil pada fungsi yang mulus.

Dengan L2 regularization:

$$J_{reg}=J+\frac{\lambda}{2}\sum_{l}\lVert W^{[l]}\rVert_F^2, \qquad \nabla_{W}J_{reg}=\nabla_W J+\lambda W$$

Di sini $\lambda \ge 0$ adalah kekuatan penalti dan $\lVert\cdot\rVert_F$ adalah Frobenius norm.

**Adam** menyesuaikan langkah tiap parameter:[^adam]

$$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t, \qquad v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$$

$$\theta_t=\theta_{t-1}-\eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}$$

Di sini $g_t$ adalah gradient pada iterasi $t$, $m_t$ rata-rata bergerak gradient, $v_t$ rata-rata bergerak kuadratnya (dengan $m_0=v_0=0$), $\beta_1,\beta_2$ faktor peluruhan, dan $\epsilon$ konstanta kecil. Nilai default dari makalah: $\eta=0.001$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$. Operasinya per elemen.

### 5.7 Gradient checking

$$\frac{\partial J}{\partial \theta_j}\approx\frac{J(\theta_j+\varepsilon)-J(\theta_j-\varepsilon)}{2\varepsilon}$$

Di sini $\theta_j$ adalah satu parameter dan $\varepsilon$ gangguan kecil (misalnya $10^{-6}$ dengan *float64*). Galat aproksimasinya berorde $\varepsilon^2$ pada titik yang mulus. Hasilnya bisa menyesatkan di sekitar titik patah ReLU.

### 5.8 Jumlah parameter dan biaya komputasi

$$P=\sum_{l=1}^{L}\left(n_l\,n_{l-1}+n_l\right)$$

Biaya forward dan backward untuk satu batch berorde $O\!\left(m\sum_l n_l n_{l-1}\right)$. Training juga menyimpan $A^{[l]}$, sehingga memori aktivasinya berorde $O\!\left(m\sum_l n_l\right)$.

## 6. Diagram

### 6.1 Arsitektur 2-2-1

```mermaid
flowchart LR
    x1(("x1")) --> h1(("h1 ReLU"))
    x1 --> h2(("h2 ReLU"))
    x2(("x2")) --> h1
    x2 --> h2
    h1 --> o(("output sigmoid"))
    h2 --> o
    o --> p["probabilitas kelas 1"]
```

Setiap panah membawa satu weight. Hidden dan output unit masing-masing memiliki satu bias, sehingga totalnya $(2\times2+2)+(2\times1+1)=9$ parameter.

### 6.2 Training loop

```mermaid
flowchart TD
    A["Inisialisasi W dan b"] --> B["Ambil mini-batch"]
    B --> C["Forward pass"]
    C --> D["Hitung loss"]
    D --> E["Backward pass"]
    E --> F["Update parameter"]
    F --> G{"Batch habis?"}
    G -- "Belum" --> B
    G -- "Sudah" --> H{"Validation loss membaik?"}
    H -- "Ya" --> B
    H -- "Tidak, setelah patience" --> I["Selesai"]
```

Siklus dalam berjalan per iteration. Pemeriksaan validation dilakukan per epoch. Kode NumPy di bagian 7 memakai jumlah epoch tetap agar tetap ringkas.

### 6.3 Interaksi forward dan backward

```mermaid
sequenceDiagram
    participant D as Data
    participant N as Network
    participant L as Loss
    participant O as Optimizer
    D->>N: X
    N->>N: forward, simpan Z dan A
    N->>L: logit
    D->>L: label y
    L->>N: delta output
    N->>N: backpropagation
    N->>O: gradient
    O->>N: parameter baru
```

Nilai $Z$ dan $A$ yang disimpan saat forward dipakai kembali saat backward. Inilah pertukaran memori dengan kecepatan.

## 7. Contoh Numerik dan Praktik

### 7.1 Satu iterasi dihitung manual

**Data:** $\mathbf{x}=\begin{bmatrix}1.0\\0.5\end{bmatrix}$, $y=1$, $\eta=0.1$.

$$W^{[1]}=\begin{bmatrix}0.4&-0.2\\0.3&0.8\end{bmatrix},\; \mathbf{b}^{[1]}=\begin{bmatrix}0.1\\-0.3\end{bmatrix},\; W^{[2]}=\begin{bmatrix}0.7&-0.5\end{bmatrix},\; b^{[2]}=0.2$$

**Langkah 1, hidden layer:**

$$z^{[1]}_1=0.4(1.0)-0.2(0.5)+0.1=0.4,\qquad z^{[1]}_2=0.3(1.0)+0.8(0.5)-0.3=0.4$$

$$\mathbf{a}^{[1]}=\mathrm{ReLU}(\mathbf{z}^{[1]})=[0.4,\;0.4]^\top$$

**Langkah 2, output:**

$$z^{[2]}=0.7(0.4)-0.5(0.4)+0.2=0.28,\qquad \hat{y}=\sigma(0.28)=0.569546$$

**Langkah 3, loss:** $J=-\ln(0.569546)=0.562915$.

**Langkah 4, backward:**

$$\delta^{[2]}=\hat{y}-y=-0.430454$$

$$\nabla W^{[2]}=\delta^{[2]}\mathbf{a}^{[1]\top}=[-0.172182,\;-0.172182],\qquad \nabla b^{[2]}=-0.430454$$

Kedua $z^{[1]}$ positif, sehingga turunan ReLU bernilai 1:

$$\boldsymbol{\delta}^{[1]}=W^{[2]\top}\delta^{[2]}=\begin{bmatrix}-0.301318\\0.215227\end{bmatrix}$$

$$\nabla W^{[1]}=\boldsymbol{\delta}^{[1]}\mathbf{x}^\top=\begin{bmatrix}-0.301318&-0.150659\\0.215227&0.107613\end{bmatrix},\qquad \nabla\mathbf{b}^{[1]}=\boldsymbol{\delta}^{[1]}$$

Gradient layer 1 memakai $W^{[2]}$ **sebelum** diperbarui.

**Langkah 5, update:**

| Parameter | Lama | Baru |
| --- | --- | --- |
| $W^{[1]}$ baris 1 | $[0.4,\,-0.2]$ | $[0.430132,\,-0.184934]$ |
| $W^{[1]}$ baris 2 | $[0.3,\,0.8]$ | $[0.278477,\,0.789239]$ |
| $\mathbf{b}^{[1]}$ | $[0.1,\,-0.3]$ | $[0.130132,\,-0.321523]$ |
| $W^{[2]}$ | $[0.7,\,-0.5]$ | $[0.717218,\,-0.482782]$ |
| $b^{[2]}$ | $0.2$ | $0.243045$ |

**Langkah 6, verifikasi:** forward ulang menghasilkan $\mathbf{a}^{[1]}=[0.467796,\,0.351574]$, $z^{[2]}=0.408824$, $\hat{y}=0.600806$, dan $J=0.509483$.

**Interpretasi:** probabilitas kelas benar naik dari 0,570 menjadi 0,601, dan loss turun dari 0,563 menjadi 0,509. Satu langkah ini belum membuktikan model akan generalisasi.

### 7.2 Implementasi dari nol (NumPy)

Kode berikut menyelesaikan masalah XOR kontinu: label bernilai 1 jika tanda kedua fitur berbeda.

```python
import numpy as np


def relu(z):
    return np.maximum(0.0, z)


def sigmoid(z):
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_from_logits(z, y):
    """Binary cross-entropy yang stabil secara numerik, dihitung dari logit."""
    return np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z))))


class FeedForwardNetwork:
    """FFN klasifikasi biner: hidden layer ReLU, output satu logit.
    Konvensi shape: X = (n_fitur, m_sampel), y = (1, m_sampel)."""

    def __init__(self, layer_sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.standard_normal((n_out, n_in)) * np.sqrt(2.0 / n_in)
                  for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])]
        self.b = [np.zeros((n_out, 1)) for n_out in layer_sizes[1:]]

    def forward(self, X):
        A, Z = [X], []
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            z = W @ A[-1] + b
            Z.append(z)
            is_output = l == len(self.W) - 1
            A.append(z if is_output else relu(z))
        return Z, A

    def backward(self, Z, A, y):
        m = y.shape[1]
        dW = [None] * len(self.W)
        db = [None] * len(self.b)
        delta = (sigmoid(Z[-1]) - y) / m
        for l in reversed(range(len(self.W))):
            dW[l] = delta @ A[l].T
            db[l] = delta.sum(axis=1, keepdims=True)
            if l > 0:
                delta = (self.W[l].T @ delta) * (Z[l - 1] > 0)
        return dW, db

    def loss(self, X, y):
        Z, _ = self.forward(X)
        return bce_from_logits(Z[-1], y)

    def step(self, dW, db, lr):
        for l in range(len(self.W)):
            self.W[l] -= lr * dW[l]
            self.b[l] -= lr * db[l]

    def fit(self, X, y, lr=0.1, epochs=200, batch_size=32, seed=1):
        rng = np.random.default_rng(seed)
        m = X.shape[1]
        for epoch in range(1, epochs + 1):
            order = rng.permutation(m)
            for start in range(0, m, batch_size):
                idx = order[start:start + batch_size]
                Z, A = self.forward(X[:, idx])
                dW, db = self.backward(Z, A, y[:, idx])
                self.step(dW, db, lr)
            if epoch == 1 or epoch % 50 == 0:
                print(f"epoch {epoch:3d}  loss={self.loss(X, y):.4f}")

    def predict(self, X):
        Z, _ = self.forward(X)
        return (Z[-1] > 0).astype(int)


def gradient_check(net, X, y, eps=1e-6):
    Z, A = net.forward(X)
    dW, db = net.backward(Z, A, y)
    worst = 0.0
    for params, grads in ((net.W, dW), (net.b, db)):
        for P, G in zip(params, grads):
            for i in np.ndindex(P.shape):
                old = P[i]
                P[i] = old + eps
                plus = net.loss(X, y)
                P[i] = old - eps
                minus = net.loss(X, y)
                P[i] = old
                num = (plus - minus) / (2 * eps)
                err = abs(num - G[i]) / max(1e-8, abs(num) + abs(G[i]))
                worst = max(worst, err)
    return worst


def make_xor(m, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(2, m))
    y = ((X[0] * X[1]) < 0).astype(float).reshape(1, m)
    return X, y


if __name__ == "__main__":
    X_train, y_train = make_xor(800, seed=10)
    X_test, y_test = make_xor(200, seed=20)

    net = FeedForwardNetwork([2, 16, 16, 1], seed=0)
    print(f"gradient check: {gradient_check(net, X_train[:, :8], y_train[:, :8]):.2e}")
    net.fit(X_train, y_train)
    print(f"train acc: {(net.predict(X_train) == y_train).mean():.3f}")
    print(f"test  acc: {(net.predict(X_test) == y_test).mean():.3f}")
```

**Output yang diperoleh** saat kode dijalankan untuk penyusunan materi ini:

```text
gradient check: 1.60e-07
epoch   1  loss=0.5751
epoch  50  loss=0.0426
epoch 100  loss=0.0281
epoch 150  loss=0.0204
epoch 200  loss=0.0178
train acc: 0.998
test  acc: 0.995
```

Angka dapat sedikit berbeda pada versi NumPy atau perangkat lain. Nilai gradient check yang kecil menunjukkan gradient analitik sesuai dengan gradient numerik pada sampel yang diuji.

**Komponen kode:**

| Bagian | Fungsi |
| --- | --- |
| `__init__` | He initialization, bias nol |
| `forward` | Menghitung dan menyimpan $Z$ dan $A$ |
| `backward` | Menerapkan rumus pada bagian 5.5 |
| `bce_from_logits` | Loss stabil tanpa `log(0)` |
| `fit` | Shuffling dan mini-batch SGD |
| `gradient_check` | Membandingkan gradient analitik dan numerik |

### 7.3 Padanan PyTorch

Kode ini belum dijalankan dalam penyusunan materi karena PyTorch tidak tersedia di lingkungan pengujian.

```python
import torch
from torch import nn

torch.manual_seed(0)

def make_xor(m):
    X = torch.rand(m, 2) * 2 - 1          # PyTorch: baris = sampel
    y = (X[:, 0] * X[:, 1] < 0).float().unsqueeze(1)
    return X, y

X_train, y_train = make_xor(800)
X_test, y_test = make_xor(200)

model = nn.Sequential(
    nn.Linear(2, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 1),                     # output logit, tanpa Sigmoid
)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X_train, y_train),
    batch_size=32, shuffle=True,
)

for epoch in range(100):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()             # gradient PyTorch terakumulasi
        loss = loss_fn(model(xb), yb)
        loss.backward()                   # autograd = backpropagation
        optimizer.step()

model.eval()
with torch.no_grad():
    acc = ((model(X_test) > 0).float() == y_test).float().mean()
print(f"test acc: {acc.item():.3f}")
```

PyTorch memakai shape `(m, n)`, yaitu transpose dari konvensi rumus di atas. Inisialisasi default `nn.Linear` juga berbeda dari kode NumPy. Untuk multikelas, gunakan `nn.CrossEntropyLoss` dengan **logit mentah** dan label berupa indeks kelas.[^torch-ce]

### 7.4 Panduan debugging

| Gejala | Kemungkinan penyebab | Tindakan |
| --- | --- | --- |
| Loss menjadi `NaN` | Learning rate terlalu besar, `log(0)`, data rusak | Turunkan $\eta$, hitung dari logit, periksa data |
| Loss tidak turun | Bug gradient, fitur tidak diskalakan, label salah | Gradient check, standardisasi, periksa data |
| Tidak bisa overfit 10 sampel | Hampir pasti ada bug atau kapasitas terlalu kecil | Matikan regularization, periksa shape |
| Train baik, test buruk | Overfitting atau *distribution shift* | Tambah data, dropout, weight decay |

> [!tip] Praktik yang baik
> Hitung mean dan standard deviation **hanya dari data training**, lalu gunakan nilai yang sama untuk validation dan test. Pilih hyperparameter dengan validation set, bukan test set.

## 8. Ringkasan

1. FFN adalah komposisi transformasi affine dan fungsi nonlinear tanpa siklus.
2. Nonlinearitas membuat kedalaman bermakna.
3. Forward propagation menghasilkan prediksi, loss mengukur kesalahan, backpropagation menghitung gradient, dan optimizer memperbarui parameter.
4. Output layer harus dipasangkan dengan loss yang sesuai, dan sebaiknya dihitung dari logit.
5. Inisialisasi, scaling fitur, dan learning rate sangat memengaruhi keberhasilan pelatihan.
6. Verifikasi implementasi dengan pemeriksaan shape, gradient check, dan uji overfit pada batch kecil.

Keterkaitannya: **arsitektur** menentukan fungsi yang dapat direpresentasikan, **loss** menentukan tujuan, **backpropagation dan optimizer** menentukan cara mencapainya, sedangkan **evaluasi pada data baru** menentukan apakah hasilnya berguna.

## 9. Cheatsheet

| Topik | Isi penting |
| --- | --- |
| Forward | $Z^{[l]}=W^{[l]}A^{[l-1]}+b^{[l]}$, $A^{[l]}=g(Z^{[l]})$ |
| Delta output | $\Delta^{[L]}=(\hat{Y}-Y)/m$ (sigmoid+BCE, softmax+CE) |
| Delta hidden | $\Delta^{[l]}=(W^{[l+1]\top}\Delta^{[l+1]})\odot g'(Z^{[l]})$ |
| Gradient | $\nabla W=\Delta^{[l]}A^{[l-1]\top}$, $\nabla b=\Delta^{[l]}\mathbf{1}_m$ |
| Update | $\theta\leftarrow\theta-\eta\nabla_\theta J$ |
| Parameter | $P=\sum_l(n_l n_{l-1}+n_l)$ |
| He / Xavier | $\mathrm{Var}(w)=2/n_{in}$ / $2/(n_{in}+n_{out})$ |
| Softmax | $\hat{y}_k=e^{z_k}/\sum_j e^{z_j}$ |
| Cross-entropy | $-\ln\hat{y}_{\text{kelas benar}}$ (satu sampel) |

**Simbol:** $W$ weight, $b$ bias, $Z$ pre-activation, $A$ activation, $g$ fungsi aktivasi, $\Delta$ error signal, $\eta$ learning rate, $m$ ukuran batch, $n_l$ jumlah neuron.

**Algoritma:** inisialisasi → shuffle → forward → loss → backward → update → validasi.

| Hyperparameter | Fungsi | Titik awal yang umum dicoba |
| --- | --- | --- |
| Learning rate | Ukuran langkah | $10^{-3}$ untuk Adam |
| Batch size | Sampel per update | 32 sampai 256 |
| Hidden layer dan unit | Kapasitas model | Mulai kecil, lalu tambah |
| Dropout $p$ | Regularization | 0 sampai 0,5 |
| Weight decay | Menekan weight besar | $0$ sampai $10^{-2}$ |

Nilai pada tabel adalah heuristik, bukan aturan teoretis.

## 10. Soal Evaluasi

1. **Konseptual.** Mengapa FFN dengan lima hidden layer tanpa activation function tetap tidak dapat menyelesaikan XOR?
2. **Numerik.** Untuk arsitektur 784-128-64-10, berapa total parameter? Berapa shape $W^{[1]}$ dan $Z^{[2]}$ jika $m=32$?
3. **Numerik.** Logit suatu sampel adalah $[2, 1, 0]$ dan kelas benarnya adalah kelas pertama. Hitung probabilitas softmax, cross-entropy loss, dan gradient loss terhadap logit.
4. **Analitis.** Semua weight dan bias diinisialisasi dengan konstanta yang sama, $c$. Apa yang terjadi pada neuron dalam satu hidden layer, dan mengapa?
5. **Analitis.** Model PyTorch 3 kelas diakhiri `nn.Softmax(dim=1)` lalu memakai `nn.CrossEntropyLoss`. Apa masalahnya, dan berapa nilai loss terkecil yang dapat didekati?

## 11. Jawaban dan Pembahasan

### Jawaban 1

Komposisi fungsi affine tetap affine (bagian 5.2). Berapa pun jumlah layer-nya, decision boundary tetap berupa satu hyperplane, sedangkan XOR tidak *linearly separable*.

### Jawaban 2

- Layer 1: $784\times128+128=100{.}480$
- Layer 2: $128\times64+64=8{.}256$
- Layer 3: $64\times10+10=650$
- **Total: 109.386 parameter**

$W^{[1]}$ berukuran $128\times784$ dan $Z^{[2]}$ berukuran $64\times32$. Ukuran batch tidak memengaruhi jumlah parameter.

### Jawaban 3

Eksponensialnya adalah $e^2=7.3891$, $e^1=2.7183$, $e^0=1$, dengan jumlah $11.1073$.

$$\hat{\mathbf{y}}=[0.665241,\;0.244728,\;0.090031]$$

$$\ell=-\ln(0.665241)=0.407606$$

$$\frac{\partial\ell}{\partial\mathbf{z}}=\hat{\mathbf{y}}-\mathbf{y}=[-0.334759,\;0.244728,\;0.090031]$$

Gradient descent akan menaikkan logit kelas benar dan menurunkan dua logit lainnya. Jumlah komponen gradient sama dengan nol.

### Jawaban 4

Semua neuron dalam satu layer menerima input sama, memiliki parameter sama, sehingga menghasilkan aktivasi sama. Weight keluarnya juga sama, sehingga gradient-nya identik. Setelah update, mereka tetap identik. Layer tersebut secara efektif hanya berperilaku seperti satu neuron yang disalin. Inisialisasi acak memecah simetri ini.

### Jawaban 5

`nn.CrossEntropyLoss` sudah menerapkan log-softmax secara internal dan mengharapkan logit,[^torch-ce] sehingga softmax diterapkan dua kali. Input ke loss terbatas pada $[0,1]$. Kasus terbaik adalah input $[1,0,0]$:

$$\ell_{min}=-\ln\frac{e}{e+2}=-\ln(0.5761)\approx0.5514$$

Loss tidak dapat mendekati nol dan gradient melemah. Solusinya adalah menghapus `nn.Softmax` dari model, lalu memakai softmax hanya saat probabilitas perlu ditampilkan.

## Referensi

Tautan akademik berikut disusun dari pengetahuan model dan **tidak dibuka ulang** saat materi dibuat, sehingga perlu diperiksa sebelum dikutip secara formal. Hanya spesifikasi OKF yang dibaca langsung.

- [Spesifikasi OKF v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md)
- [Deep Learning, Bab 6](https://www.deeplearningbook.org/contents/mlp.html)
- [Rumelhart et al. (1986)](https://doi.org/10.1038/323533a0)
- [Cybenko (1989)](https://doi.org/10.1007/BF02551274)
- [Hornik et al. (1989)](<https://doi.org/10.1016/0893-6080(89)90020-8>)
- [Leshno et al. (1993)](<https://doi.org/10.1016/S0893-6080(05)80131-5>)
- [Glorot dan Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html)
- [He et al. (2015)](https://arxiv.org/abs/1502.01852)
- [Kingma dan Ba (2014)](https://arxiv.org/abs/1412.6980)
- [Srivastava et al. (2014)](https://jmlr.org/papers/v15/srivastava14a.html)
- [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762)
- [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

[^okf-spec]: Open Knowledge Format Specification v0.3
[^goodfellow]: Goodfellow, Bengio, Courville (2016), Deep Learning, Bab 6
[^rumelhart]: Rumelhart, Hinton, Williams (1986)
[^cybenko]: Cybenko (1989)
[^hornik]: Hornik, Stinchcombe, White (1989)
[^leshno]: Leshno et al. (1993)
[^glorot]: Glorot dan Bengio (2010)
[^he]: He et al. (2015)
[^adam]: Kingma dan Ba (2014)
[^dropout]: Srivastava et al. (2014)
[^transformer]: Vaswani et al. (2017)
[^torch-ce]: Dokumentasi PyTorch, CrossEntropyLoss
