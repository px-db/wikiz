---
id: okf:concept:transformer-llm:transformer-architecture:feed-forward-neural-network:activation-functions
title: Activation Functions
description: Materi belajar tentang activation function pada Feed Forward Neural Network, dari dasar hingga gradient flow, inisialisasi, dan pemilihan fungsi.
type: Learning Material
status: draft
tags: [artificial-intelligence, deep-learning, feed-forward-neural-network, activation-functions]
status: draft
generated: { by: claude/sonnet-5.6, at: "2026-12-22T13:37:41Z" }
sources:
  - id: goodfellow
    resource: https://www.deeplearningbook.org/
    title: "Goodfellow, Bengio, Courville - Deep Learning (2016)"
  - id: cybenko
    resource: https://doi.org/10.1007/BF02551274
    title: "Cybenko - Approximation by superpositions of a sigmoidal function (1989)"
  - id: leshno
    resource: https://doi.org/10.1016/S0893-6080(05)80131-5
    title: "Leshno et al. - Multilayer feedforward networks with a nonpolynomial activation function (1993)"
  - id: lecun
    resource: http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf
    title: "LeCun et al. - Efficient BackProp (1998)"
  - id: glorot2010
    resource: https://proceedings.mlr.press/v9/glorot10a.html
    title: "Glorot, Bengio - Understanding the difficulty of training deep feedforward neural networks (2010)"
  - id: nair
    resource: https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf
    title: "Nair, Hinton - Rectified Linear Units Improve Restricted Boltzmann Machines (2010)"
  - id: glorot2011
    resource: https://proceedings.mlr.press/v15/glorot11a.html
    title: "Glorot, Bordes, Bengio - Deep Sparse Rectifier Neural Networks (2011)"
  - id: maas
    resource: https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf
    title: "Maas, Hannun, Ng - Rectifier Nonlinearities Improve Neural Network Acoustic Models (2013)"
  - id: he
    resource: https://arxiv.org/abs/1502.01852
    title: "He et al. - Delving Deep into Rectifiers (2015)"
  - id: elu
    resource: https://arxiv.org/abs/1511.07289
    title: "Clevert, Unterthiner, Hochreiter - Exponential Linear Units (2015)"
  - id: selu
    resource: https://arxiv.org/abs/1706.02515
    title: "Klambauer et al. - Self-Normalizing Neural Networks (2017)"
  - id: gelu
    resource: https://arxiv.org/abs/1606.08415
    title: "Hendrycks, Gimpel - Gaussian Error Linear Units (2016)"
  - id: silu
    resource: https://arxiv.org/abs/1702.03118
    title: "Elfwing, Uchibe, Doya - Sigmoid-Weighted Linear Units (2017)"
  - id: swish
    resource: https://arxiv.org/abs/1710.05941
    title: "Ramachandran, Zoph, Le - Searching for Activation Functions (2017)"
  - id: glu
    resource: https://arxiv.org/abs/2002.05202
    title: "Shazeer - GLU Variants Improve Transformer (2020)"
  - id: pytorch
    resource: https://docs.pytorch.org/docs/stable/nn.html
    title: "PyTorch documentation - torch.nn"
---


# Activation Functions

Bab: [Feed Forward Neural Network](feed-forward-neural-network.md)

> [!info] Cara memakai materi ini
> Baca bagian 1 sampai 7 secara berurutan. Gunakan bagian 9 sebagai referensi cepat. Kerjakan bagian 10 sebelum membuka bagian 11.

**Daftar isi**

- [[#1. Pengetahuan Prasyarat]]
- [[#2. Problem Statement dan Motivasi]]
- [[#3. Definisi dan Konsep Inti]]
- [[#4. Penjelasan Teknis]]
- [[#5. Formulasi Matematis]]
- [[#6. Diagram dan Visualisasi]]
- [[#7. Contoh Numerik]]
- [[#8. Ringkasan]]
- [[#9. Cheatsheet]]
- [[#10. Asesmen]]
- [[#11. Jawaban dan Pembahasan]]
- [[#Catatan Format dan Referensi]]

---

## 1. Pengetahuan Prasyarat

### 1.1 Vector, matrix, dan transformasi affine

Input sebuah network dinyatakan sebagai vector $x \in \mathbb{R}^{n}$. Sebuah layer mengalikannya dengan weight matrix $W \in \mathbb{R}^{m \times n}$ lalu menambahkan bias vector $b \in \mathbb{R}^{m}$:

$$z = Wx + b$$

Operasi ini disebut **transformasi affine**: transformasi linear ($Wx$) ditambah pergeseran ($b$). Activation function bekerja pada hasilnya, yaitu $z$.

### 1.2 Turunan, chain rule, dan gradient

**Turunan** $\phi'(z)$ menyatakan seberapa besar output berubah ketika input berubah sedikit. **Chain rule** menghitung turunan fungsi komposisi:

$$\frac{dL}{dw} = \frac{dL}{da} \cdot \frac{da}{dz} \cdot \frac{dz}{dw}$$

Suku tengah, $da/dz = \phi'(z)$, adalah turunan activation function. Karena itu bentuk turunannya sama pentingnya dengan bentuk fungsinya.

### 1.3 Gradient descent dan backpropagation

Training meminimalkan **loss function** $L$ dengan memperbarui parameter berlawanan arah gradient:

$$w \leftarrow w - \eta \frac{\partial L}{\partial w}$$

dengan $\eta$ sebagai **learning rate**. **Backpropagation** adalah cara efisien menghitung seluruh gradient dengan menerapkan chain rule dari layer output ke layer input. Lihat [Backpropagation](backpropagation.md).

### 1.4 Probabilitas dasar

Diperlukan untuk memahami output layer dan GELU:

- Distribusi Bernoulli (dua kelas) dan categorical (banyak kelas).
- Cumulative distribution function (CDF) distribusi normal standar, $\Phi(z) = P(X \le z)$.
- Negative log-likelihood, yang menghasilkan cross-entropy loss.

---

## 2. Problem Statement dan Motivasi

### 2.1 Layer linear yang ditumpuk tetap linear

Misalkan sebuah network dua layer tanpa activation function:

$$\hat{y} = W_2(W_1 x + b_1) + b_2 = \underbrace{(W_2 W_1)}_{W'} x + \underbrace{(W_2 b_1 + b_2)}_{b'}$$

Hasilnya hanyalah satu transformasi affine. Dengan induksi, $L$ layer linear tetap setara dengan satu layer affine. Menambah kedalaman tidak menambah jenis fungsi yang dapat direpresentasikan.[^goodfellow]

### 2.2 Contoh klasik: XOR

| $x_1$ | $x_2$ | XOR |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Setiap fungsi affine $f(x) = w_1x_1 + w_2x_2 + b$ memenuhi $f(0,0) + f(1,1) = f(0,1) + f(1,0)$. XOR menuntut ruas kiri bernilai $0$ dan ruas kanan bernilai $2$. Jadi tidak ada fungsi affine yang dapat menghasilkan XOR secara tepat. Solusi dengan ReLU ditunjukkan pada [[#7.1 XOR dengan ReLU]].

### 2.3 Keterbatasan pendekatan sebelumnya

| Pendekatan | Keterbatasan |
|---|---|
| Model linear (linear atau logistic regression) | Decision boundary berupa hyperplane pada ruang fitur asli |
| Feature engineering manual | Membutuhkan pengetahuan domain dan sulit untuk data berdimensi tinggi |
| Step function (perceptron) | Turunannya nol hampir di mana-mana, sehingga gradient descent tidak mendapat sinyal |
| Sigmoid atau tanh pada deep network | Mudah mengalami saturation dan vanishing gradient |

Activation function **nonlinear** dan dapat diturunkan (setidaknya hampir di mana-mana) memungkinkan network mempelajari representasinya sendiri dengan gradient-based optimization.

### 2.4 Aplikasi nyata

- **Computer vision:** ReLU dan variannya pada convolutional network.
- **Natural language processing:** GELU dan SwiGLU pada Transformer.
- **Diagnosis atau deteksi fraud:** sigmoid pada output untuk probabilitas biner.
- **Klasifikasi banyak kelas:** softmax pada output.

---

## 3. Definisi dan Konsep Inti

### 3.1 Definisi

> [!abstract] Activation function
> Fungsi $\phi$ yang diterapkan pada **pre-activation** $z$ sebuah layer untuk menghasilkan **activation** $a = \phi(z)$. Pada hidden layer, tujuan utamanya adalah memberikan nonlinearity.

### 3.2 Terminologi

| Istilah | Arti |
|---|---|
| Pre-activation (logit pada output) | Nilai $z = Wx+b$ sebelum activation |
| Element-wise | Diterapkan pada tiap komponen secara terpisah, misalnya ReLU |
| Vector-wise | Output tiap komponen bergantung pada seluruh vector, misalnya softmax |
| Saturation | Daerah tempat turunan mendekati nol |
| Zero-centered | Output tersebar di sekitar nol |
| Monotonic | Tidak pernah turun (atau tidak pernah naik) |
| Sparsity | Banyak activation bernilai tepat nol |
| Vanishing gradient | Gradient mengecil secara eksponensial ke arah layer awal |
| Exploding gradient | Gradient membesar secara tak terkendali |

### 3.3 Konsep yang sering tertukar

- **Activation function vs loss function.** Activation mengubah nilai di dalam network. Loss mengukur kesalahan prediksi terhadap target.
- **Sigmoid vs softmax.** Sigmoid memperlakukan tiap output secara independen (cocok untuk multi-label). Softmax membuat output saling bersaing dan berjumlah 1 (cocok untuk multi-class dengan satu jawaban benar).
- **Logit vs probability.** Logit bernilai pada $(-\infty, \infty)$. Probability bernilai pada $[0,1]$.
- **Tidak differentiable vs tidak dapat di-train.** ReLU tidak differentiable di $z=0$, tetapi tetap dapat di-train dengan memilih sebuah subgradient.
- **Vanishing gradient vs dying ReLU.** Yang pertama adalah pelemahan sinyal akibat perkalian banyak faktor kecil. Yang kedua adalah neuron yang output-nya nol untuk seluruh data, sehingga weight masuknya tidak mendapat gradient.

---

## 4. Penjelasan Teknis

### 4.1 Posisi activation function

Pada layer ke-$l$:

$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}, \qquad a^{[l]} = \phi^{[l]}\left(z^{[l]}\right), \qquad a^{[0]} = x$$

Pada **forward pass**, $\phi$ menentukan nilai yang diteruskan. Pada **backward pass**, $\phi'$ menentukan seberapa kuat gradient diteruskan. Satu fungsi memengaruhi keduanya.

### 4.2 Keluarga sigmoidal

**Sigmoid (logistic)** memampatkan input ke $(0,1)$.

- Kelebihan: halus dan dapat ditafsirkan sebagai probability Bernoulli.
- Kekurangan: saturation di kedua ujung, turunan maksimum hanya $0.25$, tidak zero-centered.

**Tanh** memampatkan input ke $(-1,1)$.

- Kelebihan: zero-centered dan turunan maksimum $1$, sehingga umumnya lebih mudah dioptimasi daripada sigmoid pada hidden layer.[^lecun]
- Kekurangan: tetap mengalami saturation.

> [!note] Mengapa zero-centered membantu
> Jika semua input sebuah neuron positif, gradient seluruh weight neuron itu untuk satu sampel memiliki tanda yang sama. Arah update menjadi terbatas dan lintasan optimasi cenderung zig-zag.[^lecun]

### 4.3 Keluarga rectifier

**ReLU** adalah $\max(0,z)$.[^nair][^glorot2011]

- Kelebihan: murah dihitung, tidak saturate pada sisi positif, menghasilkan sparsity.
- Kekurangan: tidak zero-centered, dan berisiko **dying ReLU**, misalnya setelah update yang terlalu besar mendorong bias sangat negatif.

**Leaky ReLU** memberi slope kecil $\alpha$ pada sisi negatif sehingga gradient tidak pernah tepat nol.[^maas] **PReLU** menjadikan $\alpha$ parameter yang dipelajari.[^he]

**ELU** memakai kurva eksponensial pada sisi negatif. Output-nya dapat negatif, sehingga rata-rata activation lebih dekat ke nol, dengan biaya komputasi eksponensial.[^elu]

**SELU** adalah ELU berskala dengan konstanta khusus agar mean dan variance activation cenderung stabil. Sifat ini bergantung pada syarat tertentu, terutama arsitektur fully connected, inisialisasi LeCun normal, input yang dinormalisasi, dan AlphaDropout bila dropout dipakai.[^selu]

### 4.4 Keluarga smooth dan gated

**GELU** mengalikan input dengan $\Phi(z)$, yaitu gating halus berdasarkan besar input.[^gelu] Fungsi ini banyak dipakai pada Transformer seperti BERT dan GPT.

**SiLU / Swish** adalah $z\,\sigma(\beta z)$. SiLU adalah kasus $\beta=1$.[^silu][^swish] GELU dan SiLU sama-sama smooth dan **non-monotonic**: keduanya sedikit turun di bawah nol pada daerah negatif.

**Softplus** adalah versi halus dari ReLU. Fungsi ini berguna ketika output harus positif, misalnya untuk memprediksi variance.

**SwiGLU** bukan sekadar fungsi element-wise. Ia merupakan varian Gated Linear Unit: dua proyeksi linear, satu dilewatkan ke Swish, lalu keduanya dikalikan element-wise.[^glu]

### 4.5 Output layer

Activation pada output ditentukan oleh **jenis target**, bukan oleh kemudahan training hidden layer.[^goodfellow]

| Tugas | Output activation | Loss | Asumsi distribusi |
|---|---|---|---|
| Regression nilai bebas | Identity | Mean squared error | Gaussian dengan variance tetap |
| Binary classification | Sigmoid | Binary cross-entropy | Bernoulli |
| Multi-class | Softmax | Categorical cross-entropy | Categorical |
| Multi-label | Sigmoid per label | BCE per label | Bernoulli, independen bersyarat pada input |
| Nilai positif | Softplus atau exponential | Sesuai likelihood | Misalnya Poisson untuk exponential |

> [!warning] Numerical stability di PyTorch
> `nn.CrossEntropyLoss` menerima **logits**, jadi jangan menambahkan softmax sebelumnya. Untuk binary atau multi-label, gunakan `nn.BCEWithLogitsLoss` tanpa sigmoid sebelumnya.[^pytorch]

### 4.6 Vanishing dan exploding gradient

Gradient pada layer awal mengandung perkalian berantai dari matrix weight dan turunan activation. Untuk sigmoid, tiap faktor turunan paling besar $0.25$. Pada 10 layer, kontribusi faktor turunan saja paling besar $0.25^{10} \approx 9.5 \times 10^{-7}$. Weight juga ikut menentukan besar gradient, sehingga angka ini bukan batas gradient total.

Penanganan yang umum:

1. Activation non-saturating seperti ReLU.
2. Inisialisasi yang sesuai.[^glorot2010][^he]
3. Normalization (batch normalization atau layer normalization).
4. Residual connection.
5. Gradient clipping, khusus untuk exploding gradient.

### 4.7 Universal approximation

Network dengan satu hidden layer yang cukup lebar dapat mengaproksimasi fungsi kontinu pada himpunan compact dengan error sekecil apa pun. Cybenko membuktikannya untuk activation sigmoidal.[^cybenko] Leshno dkk. menunjukkan bahwa, untuk activation yang locally bounded dan piecewise continuous, syarat perlu dan cukupnya adalah activation tersebut **bukan polynomial**.[^leshno]

> [!warning] Batasan teorema
> Teorema ini menyatakan bahwa weight yang sesuai **ada**. Teorema ini tidak menjamin gradient descent akan menemukannya, tidak menjamin jumlah neuron yang efisien, dan tidak menjamin generalisasi.

### 4.8 Panduan praktis pemilihan

Panduan berikut adalah **heuristik empiris**, bukan hukum matematis.

- MLP atau CNN umum: mulai dengan ReLU.
- Banyak neuron mati: periksa learning rate dan inisialisasi, lalu coba Leaky ReLU atau ELU.
- Transformer: ikuti arsitektur acuan, biasanya GELU atau SwiGLU.
- Recurrent network dengan gate (LSTM, GRU): sigmoid untuk gate, tanh untuk candidate state.
- Output layer: ikuti tabel pada bagian 4.5.

---

## 5. Formulasi Matematis

### 5.0 Tabel simbol

| Simbol | Arti |
|---|---|
| $x$ | Input vector |
| $W^{[l]}, b^{[l]}$ | Weight matrix dan bias pada layer $l$ |
| $z$, $z_i$ | Pre-activation (skalar atau komponen ke-$i$) |
| $a$ | Activation |
| $\phi, \phi'$ | Activation function dan turunannya |
| $\alpha$ | Slope negatif (Leaky ReLU, PReLU) atau skala sisi negatif (ELU, SELU) |
| $\beta$ | Parameter ketajaman Swish |
| $\lambda$ | Faktor skala SELU |
| $\Phi, \varphi$ | CDF dan PDF distribusi normal standar |
| $T$ | Temperature softmax, $T>0$ |
| $K$ | Jumlah kelas |
| $p_i$, $y_i$ | Probability prediksi dan target kelas $i$ |
| $\delta_{ij}$ | Kronecker delta: 1 jika $i=j$, selain itu 0 |
| $\delta^{[l]}$ | Error signal $\partial L / \partial z^{[l]}$ |
| $\odot$ | Perkalian element-wise |
| $L$ | Loss (tanpa superskrip) atau indeks layer terakhir (sebagai superskrip) |

### 5.1 Sigmoid

$$\sigma(z) = \frac{1}{1+e^{-z}}, \qquad \sigma'(z) = \sigma(z)\,\big(1-\sigma(z)\big)$$

- **Dibaca:** "sigma z sama dengan satu per satu tambah e pangkat negatif z."
- **Intuisi:** $z$ adalah **log-odds**, karena $z = \ln\frac{a}{1-a}$ dengan $a=\sigma(z)$.
- **Hubungan variabel:** $a$ naik monoton terhadap $z$; turunan terbesar ($0.25$) terjadi di $z=0$.
- **Domain dan syarat:** semua $z$ real. Tafsiran sebagai probability mensyaratkan target biner dan training dengan likelihood Bernoulli.
- **Peran:** output binary classification dan gate.

Penurunan turunannya:

$$\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \frac{1}{1+e^{-z}} \cdot \frac{e^{-z}}{1+e^{-z}} = \sigma(z)\big(1-\sigma(z)\big)$$

### 5.2 Tanh

$$\tanh(z) = \frac{e^{z}-e^{-z}}{e^{z}+e^{-z}} = 2\sigma(2z) - 1, \qquad \tanh'(z) = 1 - \tanh^2(z)$$

- **Dibaca:** "tangen hiperbolik z."
- **Intuisi:** sigmoid yang diregangkan dan digeser agar simetris terhadap nol.
- **Hubungan variabel:** fungsi ganjil, $\tanh(-z) = -\tanh(z)$.
- **Syarat:** berlaku untuk semua $z$ real.
- **Peran:** hidden state pada RNN dan hidden layer yang dangkal.

### 5.3 ReLU, Leaky ReLU, dan PReLU

$$\mathrm{ReLU}(z) = \max(0,z), \qquad \mathrm{ReLU}'(z) = \begin{cases} 1 & z>0 \\ 0 & z<0 \end{cases}$$

$$\mathrm{LReLU}(z) = \begin{cases} z & z>0 \\ \alpha z & z\le 0 \end{cases}, \qquad \mathrm{LReLU}'(z) = \begin{cases} 1 & z>0 \\ \alpha & z<0 \end{cases}$$

- **Dibaca:** "ReLU z adalah nilai maksimum antara nol dan z."
- **Intuisi:** sinyal positif diteruskan utuh, sinyal negatif dimatikan (ReLU) atau dilemahkan (Leaky).
- **Syarat di $z=0$:** turunan tidak terdefinisi. Subgradient ReLU berada pada $[0,1]$, dan implementasi umumnya memilih 0.
- **Parameter:** $\alpha$ tetap pada Leaky ReLU (default PyTorch 0.01) dan dipelajari pada PReLU (nilai awal default 0.25).[^pytorch]
- **Peran:** default hidden layer pada banyak arsitektur.

### 5.4 ELU dan SELU

$$\mathrm{ELU}(z) = \begin{cases} z & z>0 \\ \alpha(e^{z}-1) & z\le 0 \end{cases}, \qquad \mathrm{SELU}(z) = \lambda \cdot \mathrm{ELU}_{\alpha}(z)$$

Turunan ELU adalah $1$ untuk $z>0$ dan $\alpha e^{z}$ untuk $z<0$. Untuk SELU, $\lambda \approx 1.0507$ dan $\alpha \approx 1.6733$.

- **Dibaca:** "ELU z sama dengan z jika z positif, selain itu alpha kali e pangkat z dikurangi satu."
- **Intuisi:** sisi negatif saturate secara halus menuju $-\alpha$.
- **Syarat:** $\alpha>0$; ELU mulus di nol (turunan kontinu) jika $\alpha=1$. Sifat self-normalizing SELU memerlukan syarat pada bagian 4.3.
- **Peran:** alternatif ReLU ketika output negatif diinginkan.

### 5.5 GELU

$$\mathrm{GELU}(z) = z\,\Phi(z) = \frac{z}{2}\left[1 + \mathrm{erf}\left(\frac{z}{\sqrt{2}}\right)\right], \qquad \mathrm{GELU}'(z) = \Phi(z) + z\,\varphi(z)$$

- **Dibaca:** "z dikali peluang sebuah variabel normal standar tidak melebihi z."
- **Intuisi:** $\Phi(z)$ berperan sebagai gate antara 0 dan 1. Secara probabilistik, $\mathrm{GELU}(z) = \mathbb{E}[z \cdot \mathbf{1}(X \le z)]$ dengan $X \sim \mathcal{N}(0,1)$.
- **Hubungan variabel:** mendekati $z$ untuk $z$ besar positif dan mendekati 0 untuk $z$ besar negatif. Minimumnya sekitar $-0.170$ di $z \approx -0.752$.
- **Syarat:** semua $z$ real. Tersedia pula aproksimasi berbasis tanh, $0.5z\left(1+\tanh\left[\sqrt{2/\pi}\,(z+0.044715z^3)\right]\right)$.[^gelu]
- **Peran:** hidden layer pada Transformer.

### 5.6 SiLU / Swish dan Softplus

$$\mathrm{Swish}_\beta(z) = z\,\sigma(\beta z), \qquad \mathrm{Swish}_\beta'(z) = \sigma(\beta z) + \beta z\,\sigma(\beta z)\big(1-\sigma(\beta z)\big)$$

$$\mathrm{Softplus}(z) = \ln(1+e^{z}), \qquad \mathrm{Softplus}'(z) = \sigma(z)$$

- **Dibaca:** "Swish z adalah z dikali sigmoid beta z"; "softplus z adalah logaritma natural dari satu tambah e pangkat z."
- **Intuisi:** pada Swish, $\beta=0$ memberi $z/2$ (linear), sedangkan $\beta \to \infty$ mendekati ReLU.
- **Syarat:** semua $z$ real; $\beta$ dapat tetap atau dipelajari. SiLU ($\beta=1$) minimum sekitar $-0.278$ di $z \approx -1.278$.
- **Peran:** Swish untuk hidden layer, Softplus untuk output positif.

### 5.7 Softmax

$$p_i = \frac{e^{z_i/T}}{\sum_{j=1}^{K} e^{z_j/T}}, \qquad \frac{\partial p_i}{\partial z_j} = \frac{1}{T}\,p_i\,(\delta_{ij} - p_j)$$

- **Dibaca:** "probability kelas i adalah eksponensial logit i dibagi jumlah eksponensial seluruh logit."
- **Intuisi:** eksponensial membuat semua nilai positif, normalisasi membuat jumlahnya 1.
- **Sifat:** $\mathrm{softmax}(z + c\mathbf{1}) = \mathrm{softmax}(z)$. Untuk komputasi stabil, kurangi semua logit dengan $\max_j z_j$.
- **Temperature:** $T>1$ meratakan distribusi, $T<1$ menajamkannya.
- **Syarat:** $T>0$; kelas saling eksklusif.
- **Peran:** output multi-class dan attention weight pada Transformer.

### 5.8 Softmax dengan cross-entropy

Untuk $T=1$:

$$L = -\sum_{i=1}^{K} y_i \ln p_i, \qquad \frac{\partial L}{\partial z_i} = p_i - y_i$$

- **Dibaca:** "gradient loss terhadap logit i adalah prediksi dikurangi target."
- **Syarat:** $y$ adalah one-hot atau distribusi probability ($\sum_i y_i = 1$).
- **Intuisi:** koreksi sebanding dengan selisih prediksi dan target.

Penurunannya:

$$\frac{\partial L}{\partial z_j} = -\sum_i \frac{y_i}{p_i}\,p_i(\delta_{ij}-p_j) = -y_j + p_j\sum_i y_i = p_j - y_j$$

Pasangan **sigmoid + binary cross-entropy** memberi bentuk serupa, $\partial L/\partial z = a - y$. Faktor $\sigma'(z)$ saling menghilangkan, sehingga prediksi yang sangat salah tetap memperoleh gradient kuat.

### 5.9 Peran activation dalam backpropagation

Untuk activation element-wise:

$$\delta^{[L]} = \nabla_{a^{[L]}}\mathcal{L} \odot \phi'\big(z^{[L]}\big), \qquad \delta^{[l]} = \left( (W^{[l+1]})^{\top} \delta^{[l+1]} \right) \odot \phi'\big(z^{[l]}\big)$$

$$\frac{\partial L}{\partial W^{[l]}} = \delta^{[l]} \big(a^{[l-1]}\big)^{\top}, \qquad \frac{\partial L}{\partial b^{[l]}} = \delta^{[l]}$$

Di sini $\mathcal{L}$ adalah loss. Rumus $\delta^{[L]}$ element-wise tidak berlaku untuk softmax karena Jacobian-nya tidak diagonal; gunakan hasil pada 5.8.

- **Dibaca:** "error layer l adalah error layer berikutnya yang dibawa mundur oleh transpose weight, lalu dikalikan turunan activation."
- **Intuisi:** $\phi'$ bekerja seperti keran yang mengatur aliran gradient.

### 5.10 Kaitan dengan weight initialization

$$\text{Xavier: } \mathrm{Var}(w) = \frac{2}{n_{in}+n_{out}}, \qquad \text{He: } \mathrm{Var}(w) = \frac{2}{n_{in}}$$

dengan $n_{in}$ dan $n_{out}$ sebagai jumlah input dan output layer.

- **Intuisi:** menjaga variance sinyal agar tidak mengecil atau membesar antar layer.
- **Asumsi:** weight independen bermean nol; Xavier mengasumsikan rezim kira-kira linear (misalnya tanh di sekitar nol),[^glorot2010] sedangkan He memperhitungkan ReLU.[^he]
- **Asal faktor 2:** jika $z$ simetris di sekitar nol, $\mathbb{E}[\mathrm{ReLU}(z)^2] = \tfrac{1}{2}\mathrm{Var}(z)$. Separuh energi sinyal hilang, sehingga variance weight digandakan.
- **Leaky ReLU:** $\mathrm{Var}(w) = \dfrac{2}{(1+\alpha^2)\,n_{in}}$.

---

## 6. Diagram dan Visualisasi

### 6.1 Komputasi satu neuron

```mermaid
flowchart LR
    X1["x1"] -->|w1| S["Weighted sum: z = w·x + b"]
    X2["x2"] -->|w2| S
    B["bias b"] --> S
    S --> F["Activation: a = φ(z)"]
    F --> O["Output a"]
```

Weighted sum menggabungkan input. Activation function lalu menentukan respons neuron terhadap hasil gabungan itu.

### 6.2 Arsitektur feed forward

```mermaid
flowchart LR
    I["Input x"] --> L1["Affine layer 1"]
    L1 --> A1["Hidden activation (ReLU)"]
    A1 --> L2["Affine layer 2"]
    L2 --> A2["Hidden activation (ReLU)"]
    A2 --> L3["Output layer (logits)"]
    L3 --> OA["Output activation (sigmoid atau softmax)"]
    OA --> Y["Prediksi"]
```

Affine layer dan activation berselang-seling. Tanpa blok activation, seluruh rantai dapat diringkas menjadi satu affine layer.

### 6.3 Forward dan backward pass

```mermaid
sequenceDiagram
    participant X as Input
    participant H as Hidden layer
    participant O as Output layer
    participant L as Loss
    X->>H: kirim x
    H->>O: kirim a = φ(z)
    O->>L: kirim prediksi
    L-->>O: gradient loss
    O-->>H: error dikali transpose W
    Note over H: dikalikan φ'(z)
    H-->>X: gradient untuk W dan b layer 1
```

Panah penuh menunjukkan forward pass. Panah putus-putus menunjukkan backward pass, tempat $\phi'(z)$ memperkuat atau melemahkan gradient.

### 6.4 Taksonomi

```mermaid
flowchart TD
    AF["Activation functions"] --> SG["Sigmoidal"]
    AF --> RF["Rectifier"]
    AF --> SM["Smooth atau gated"]
    AF --> VW["Vector-wise"]
    SG --> S1["Sigmoid"]
    SG --> S2["Tanh"]
    RF --> R1["ReLU"]
    RF --> R2["Leaky ReLU, PReLU"]
    RF --> R3["ELU, SELU"]
    SM --> M1["GELU"]
    SM --> M2["SiLU atau Swish"]
    SM --> M3["Softplus, SwiGLU"]
    VW --> V1["Softmax"]
```

Pengelompokan ini bersifat pedagogis. Beberapa fungsi dapat masuk ke lebih dari satu kelompok.

### 6.5 Alur pemilihan output activation

```mermaid
flowchart TD
    Q["Apa jenis target?"] -->|Nilai kontinu| R{"Harus positif?"}
    R -->|Tidak| ID["Identity"]
    R -->|Ya| SP["Softplus atau exponential"]
    Q -->|Kategori| C{"Bisa lebih dari satu label benar?"}
    C -->|Ya| SIG["Sigmoid per label"]
    C -->|Tidak| K{"Hanya dua kelas?"}
    K -->|Ya| BIN["Sigmoid satu output"]
    K -->|Tidak| SMX["Softmax"]
```

### 6.6 Sketsa bentuk kurva

```text
 Sigmoid               ReLU                 Leaky ReLU
 1 |        _____      |          /         |          /
   |      /            |        /           |        /
0.5|     +             |      /             |      /
   |    /              |    /          -----|----+
 0 |___/               |___+          -     |
   -----0-----> z      -----0----> z        0  (slope kiri = α)
```

Sketsa ini hanya ilustrasi kualitatif, bukan grafik berskala.

---

## 7. Contoh Numerik

### 7.1 XOR dengan ReLU

Konstruksi dari Goodfellow dkk.:[^goodfellow]

$$h = \mathrm{ReLU}\left(\begin{bmatrix}1&1\\1&1\end{bmatrix}x + \begin{bmatrix}0\\-1\end{bmatrix}\right), \qquad \hat{y} = \begin{bmatrix}1 & -2\end{bmatrix} h$$

| $x$ | $z$ | $h$ | $\hat{y}$ |
|---|---|---|---|
| $(0,0)$ | $(0,-1)$ | $(0,0)$ | 0 |
| $(0,1)$ | $(1,0)$ | $(1,0)$ | 1 |
| $(1,0)$ | $(1,0)$ | $(1,0)$ | 1 |
| $(1,1)$ | $(2,1)$ | $(2,1)$ | 0 |

ReLU "melipat" ruang input sehingga XOR dapat dipisahkan.

### 7.2 Perbandingan nilai dan turunan

Parameter: Leaky ReLU $\alpha=0.01$, ELU $\alpha=1$.

**Nilai fungsi $\phi(z)$**

| Fungsi | $z=-2$ | $z=0$ | $z=2$ |
|---|---:|---:|---:|
| Sigmoid | 0.1192 | 0.5 | 0.8808 |
| Tanh | -0.9640 | 0 | 0.9640 |
| ReLU | 0 | 0 | 2 |
| Leaky ReLU | -0.02 | 0 | 2 |
| ELU | -0.8647 | 0 | 2 |
| GELU | -0.0455 | 0 | 1.9545 |
| SiLU | -0.2384 | 0 | 1.7616 |

**Turunan $\phi'(z)$**

| Fungsi | $z=-2$ | $z=0$ | $z=2$ |
|---|---:|---:|---:|
| Sigmoid | 0.1050 | 0.25 | 0.1050 |
| Tanh | 0.0707 | 1 | 0.0707 |
| ReLU | 0 | 0 (konvensi) | 1 |
| Leaky ReLU | 0.01 | tidak terdefinisi | 1 |
| ELU | 0.1353 | 1 | 1 |
| GELU | -0.0852 | 0.5 | 1.0852 |
| SiLU | -0.0908 | 0.5 | 1.0908 |

Contoh langkah untuk sigmoid di $z=2$:

1. $e^{-2} = 0.135335$
2. $\sigma(2) = 1/1.135335 = 0.880797$
3. $\sigma'(2) = 0.880797 \times 0.119203 = 0.104994$

**Interpretasi:** pada $|z|=2$, sigmoid dan tanh sudah melemahkan gradient sekitar 10 sampai 14 kali, sedangkan ReLU meneruskannya utuh di sisi positif.

### 7.3 Satu iterasi training lengkap

Network 2-2-1, hidden ReLU, output sigmoid, loss BCE.

$$x=\begin{bmatrix}1\\2\end{bmatrix},\; y=1,\; W^{[1]}=\begin{bmatrix}0.5&-0.4\\0.3&0.2\end{bmatrix},\; b^{[1]}=\begin{bmatrix}0.1\\-0.1\end{bmatrix},\; W^{[2]}=\begin{bmatrix}1.0&-1.5\end{bmatrix},\; b^{[2]}=0.2,\; \eta=0.1$$

**Forward pass**

1. $z^{[1]}_1 = 0.5(1) - 0.4(2) + 0.1 = -0.2$
2. $z^{[1]}_2 = 0.3(1) + 0.2(2) - 0.1 = 0.6$
3. $a^{[1]} = (0,\; 0.6)$
4. $z^{[2]} = 1.0(0) - 1.5(0.6) + 0.2 = -0.7$
5. $a^{[2]} = \sigma(-0.7) = 0.331812$
6. $L = -\ln(0.331812) = 1.103186$

**Backward pass**

1. $\delta^{[2]} = a^{[2]} - y = -0.668188$
2. $\partial L/\partial W^{[2]} = \delta^{[2]} a^{[1]\top} = (0,\; -0.400913)$
3. $\partial L/\partial b^{[2]} = -0.668188$
4. $(W^{[2]})^\top \delta^{[2]} = (-0.668188,\; 1.002282)$
5. $\mathrm{ReLU}'(z^{[1]}) = (0,\; 1)$, sehingga $\delta^{[1]} = (0,\; 1.002282)$
6. $\dfrac{\partial L}{\partial W^{[1]}} = \delta^{[1]}x^\top = \begin{bmatrix}0&0\\1.002282&2.004564\end{bmatrix}$ dan $\partial L/\partial b^{[1]} = (0,\; 1.002282)$

**Update**

- $W^{[2]} = (1.0,\; -1.459909)$ dan $b^{[2]} = 0.266819$
- Baris kedua $W^{[1]} = (0.199772,\; -0.000456)$ dan $b^{[1]}_2 = -0.200228$
- Parameter neuron pertama tidak berubah karena turunan ReLU-nya nol.

**Forward pass ulang**

1. $z^{[1]} = (-0.2,\; -0.001368)$, sehingga $a^{[1]} = (0,\; 0)$
2. $z^{[2]} = 0.266819$, sehingga $a^{[2]} = 0.566312$
3. $L = -\ln(0.566312) = 0.568610$

**Interpretasi:** loss turun dari 1.1032 menjadi 0.5686. Namun kedua hidden neuron kini tidak aktif **untuk sampel ini**. Keduanya belum tentu "mati", karena sampel lain masih dapat mengaktifkannya. Jika keduanya tidak aktif untuk seluruh data, weight layer pertama berhenti belajar.

### 7.4 Softmax dan temperature

Logits $z = (2.0,\; 1.0,\; 0.1)$ dengan kelas benar adalah kelas pertama.

1. $e^{z} = (7.389056,\; 2.718282,\; 1.105171)$
2. Jumlah $= 11.212509$
3. $p = (0.6590,\; 0.2424,\; 0.0986)$
4. $L = -\ln 0.6590 = 0.4170$
5. $\partial L/\partial z = p - y = (-0.3410,\; 0.2424,\; 0.0986)$

Dengan $T=2$: $p = (0.5017,\; 0.3043,\; 0.1940)$. Distribusi menjadi lebih rata, tetapi urutan kelas tidak berubah.

### 7.5 Vanishing gradient pada 10 layer

Hanya faktor turunan yang dihitung (weight diabaikan):

| Kondisi tiap layer | Hasil kali 10 faktor |
|---|---|
| Sigmoid pada $z=0$ (kasus terbaik) | $0.25^{10} \approx 9.5\times10^{-7}$ |
| Tanh pada $z=2$ | $0.0707^{10} \approx 3.1\times10^{-12}$ |
| ReLU aktif | $1^{10} = 1$ |

### 7.6 Implementasi Python

```python
import numpy as np

def sigmoid(z):
    # Stabil untuk z bernilai besar
    return np.exp(-np.logaddexp(0.0, -z))

def relu(z):
    return np.maximum(0.0, z)

def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)

def softmax(z, T=1.0):
    s = z / T
    s = s - np.max(s, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)

z = np.array([2.0, 1.0, 0.1])
print(softmax(z))         # kira-kira [0.659 0.242 0.099]
print(softmax(z, T=2.0))  # kira-kira [0.502 0.304 0.194]
```

---

## 8. Ringkasan

1. Tanpa nonlinearity, deep network setara dengan satu transformasi affine.
2. Activation function memengaruhi forward pass (nilai) dan backward pass (gradient).
3. Sigmoid dan tanh mengalami saturation, yang berkontribusi pada vanishing gradient.
4. ReLU mengurangi masalah itu di sisi positif, tetapi membawa risiko dying ReLU.
5. Leaky ReLU, PReLU, dan ELU mempertahankan gradient di sisi negatif. GELU dan SiLU menawarkan kurva halus.
6. Output activation dipilih berdasarkan distribusi target dan dipasangkan dengan loss yang sesuai.
7. Activation, initialization, normalization, dan arsitektur harus dipertimbangkan bersama.

Alur konsepnya: **nonlinearity** memberi kapasitas representasi, **turunan** menentukan kemudahan optimasi, dan **initialization** menjaga sinyal tetap stabil agar keduanya bekerja.

---

## 9. Cheatsheet

### Fungsi utama

| Fungsi | Rumus | Range | Turunan | Penggunaan |
|---|---|---|---|---|
| Identity | $z$ | $\mathbb{R}$ | $1$ | Output regression |
| Sigmoid | $1/(1+e^{-z})$ | $(0,1)$ | $a(1-a)$ | Output biner, gate |
| Tanh | $\tanh z$ | $(-1,1)$ | $1-a^2$ | RNN |
| ReLU | $\max(0,z)$ | $[0,\infty)$ | $0$ atau $1$ | Default hidden |
| Leaky ReLU | $\max(\alpha z, z)$, $0<\alpha<1$ | $\mathbb{R}$ | $\alpha$ atau $1$ | Cegah neuron mati |
| ELU | $z$; $\alpha(e^z-1)$ | $(-\alpha,\infty)$ | $1$; $\alpha e^z$ | Hidden |
| GELU | $z\Phi(z)$ | $\approx[-0.170,\infty)$ | $\Phi+z\varphi$ | Transformer |
| SiLU | $z\sigma(z)$ | $\approx[-0.278,\infty)$ | $\sigma+z\sigma(1-\sigma)$ | Hidden |
| Softplus | $\ln(1+e^z)$ | $(0,\infty)$ | $\sigma(z)$ | Output positif |
| Softmax | $e^{z_i}/\sum_j e^{z_j}$ | $(0,1)$, jumlah 1 | $p_i(\delta_{ij}-p_j)$ | Multi-class |

### Istilah dan simbol

| Istilah atau simbol | Inti |
|---|---|
| $z$, $a$ | Sebelum dan sesudah activation |
| $\phi'$ | Pengatur aliran gradient |
| $\alpha$, $\beta$, $T$ | Slope negatif, ketajaman Swish, temperature |
| Saturation | $\phi' \approx 0$ |
| Dying ReLU | Output nol untuk seluruh data |
| Logit | Input sigmoid atau softmax |

### Parameter umum

| Parameter | Nilai umum | Fungsi |
|---|---|---|
| Leaky ReLU $\alpha$ | 0.01 | Gradient di sisi negatif |
| PReLU $\alpha$ awal | 0.25 | Slope yang dipelajari |
| ELU $\alpha$ | 1.0 | Batas saturation negatif |
| SELU $\lambda$, $\alpha$ | 1.0507, 1.6733 | Self-normalization |
| Softmax $T$ | 1.0 | Ketajaman distribusi |

### Prinsip dan proses

1. Forward: $z = Wa + b$, lalu $a = \phi(z)$.
2. Backward: $\delta^{[l]} = (W^{[l+1]\top}\delta^{[l+1]}) \odot \phi'(z^{[l]})$.
3. Softmax atau sigmoid dengan cross-entropy: gradient terhadap logit $= \text{prediksi} - \text{target}$.
4. ReLU dipasangkan dengan He initialization; tanh dengan Xavier.
5. Jangan menerapkan softmax atau sigmoid dua kali sebelum loss berbasis logits.

---

## 10. Asesmen

**Soal 1 (konseptual).** Sebuah network memiliki 50 layer dengan activation $\phi(z) = 3z + 1$. Apakah network ini dapat menyelesaikan XOR secara tepat? Jelaskan secara matematis.

**Soal 2 (numerik).** Sebuah neuron memiliki $w = (2,-1)$, $b=-3$, dan input $x=(1,1)$. Untuk sigmoid, ReLU, dan Leaky ReLU ($\alpha=0.01$), hitung $a$ dan $\partial a/\partial w_1$.

**Soal 3 (analitis).** Sebuah hidden neuron ReLU memiliki $z<0$ untuk seluruh sampel training. Tanpa weight decay dan momentum, serta dengan layer sebelumnya yang dibekukan, apakah weight masuk neuron ini dapat berubah? Bagaimana jika layer sebelumnya tidak dibekukan? Sebutkan dua tindakan pencegahan.

**Soal 4 (numerik).** Logits $z=(1,3,0)$ dan kelas benar adalah kelas pertama. Hitung probability, cross-entropy loss, dan gradient terhadap logits. Apa yang terjadi jika semua logits ditambah 10?

**Soal 5 (analitis).** Sebuah model mendeteksi penyakit pada foto rontgen. Satu pasien dapat memiliki beberapa penyakit sekaligus dari 5 jenis. Seorang engineer memakai softmax. Jelaskan kesalahannya dan usulkan output activation serta loss yang tepat.

---

## 11. Jawaban dan Pembahasan

### Jawaban 1

**Tidak.** $\phi(z) = 3z+1$ adalah fungsi affine. Komposisi fungsi affine tetap affine, sehingga seluruh network dapat ditulis $f(x) = w^\top x + c$. Fungsi demikian selalu memenuhi $f(0,0)+f(1,1) = f(0,1)+f(1,0)$, sedangkan XOR menuntut $0 = 2$. Kedalaman tidak membantu. Yang diperlukan adalah nonlinearity.

### Jawaban 2

$z = 2(1) - 1(1) - 3 = -2$ dan $\partial a/\partial w_1 = \phi'(z)\,x_1$.

| Fungsi | $a$ | $\partial a / \partial w_1$ |
|---|---:|---:|
| Sigmoid | 0.1192 | $0.1192 \times 0.8808 \times 1 = 0.1050$ |
| ReLU | 0 | 0 |
| Leaky ReLU | -0.02 | 0.01 |

ReLU tidak meneruskan gradient untuk sampel ini. Leaky ReLU masih meneruskannya, meskipun kecil.

### Jawaban 3

Jika layer sebelumnya dibekukan, input neuron untuk tiap sampel tetap. Karena $\mathrm{ReLU}'(z)=0$ pada semua sampel, gradient weight dan bias neuron tersebut nol, sehingga **tidak berubah**.

Jika layer sebelumnya masih di-train (melalui neuron lain), distribusi input neuron itu dapat berubah. Akibatnya $z$ bisa kembali positif. Jadi neuron "mati" tidak selalu permanen pada deep network.

Pencegahan (cukup dua): menurunkan learning rate, memakai He initialization, memakai Leaky ReLU, PReLU, atau ELU, dan menambahkan normalization.

### Jawaban 4

1. $e^{z} = (2.718282,\; 20.085537,\; 1)$ dengan jumlah $23.803819$
2. $p = (0.1142,\; 0.8438,\; 0.0420)$
3. $L = -\ln 0.1142 = 2.1698$
4. $\nabla_z L = p - y = (-0.8858,\; 0.8438,\; 0.0420)$

Jika semua logits ditambah 10, faktor $e^{10}$ muncul di pembilang dan penyebut lalu saling menghilangkan. Probability, loss, dan gradient **tidak berubah**. Gradient negatif pada kelas pertama berarti gradient descent akan **menaikkan** logit tersebut.

### Jawaban 5

Softmax memaksa $\sum_i p_i = 1$, sehingga kenaikan probability satu penyakit menurunkan probability penyakit lain. Ini mengasumsikan tepat satu penyakit benar, yang bertentangan dengan kondisi multi-label. Softmax juga tidak dapat menyatakan "tidak ada penyakit" kecuali ada kelas khusus.

Gunakan **5 output sigmoid** dengan **binary cross-entropy per label** (`nn.BCEWithLogitsLoss` pada logits). Threshold tiap label sebaiknya ditentukan dari validation set sesuai konsekuensi klinis false positive dan false negative.

---

## Catatan Format dan Referensi

### Status dan batasan kepatuhan OKF

- Dokumen ini mengikuti spesifikasi [OKF v0.3](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md): frontmatter YAML dengan `type`, `sources`, `generated`, `status`, footnote per klaim, serta `index.md` dengan `okf_version`. Belum diuji dengan validator otomatis.
- `status: draft` dipakai dan field `verified` sengaja tidak diisi karena belum ada review manusia.
- Body OKF memakai CommonMark, tabel GFM, dan footnote. **LaTeX, callout, dan WikiLinks** adalah ekstensi Obsidian yang diminta. OKF menyarankan producer tidak bergantung pada ekstensi lain, jadi consumer non-Obsidian mungkin menampilkannya sebagai teks biasa.
- `[[WikiLinks]]` hanya dipakai untuk navigasi dalam dokumen. OKF tidak menganggapnya sebagai link, sehingga relasi antar-concept memakai Markdown link standar.
- Link ke `feed-forward-neural-network.md` dan `backpropagation.md` mengarah ke concept yang belum ditulis. OKF mengizinkan broken link.

### Referensi

Daftar lengkap juga tersedia pada `sources` di frontmatter. Data bibliografi dan URL publikasi di bawah ditulis dari pengetahuan penulis (AI) dan tidak dibuka satu per satu saat dokumen disusun. Periksa sebelum dikutip secara formal.

[^goodfellow]: Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*. MIT Press. <https://www.deeplearningbook.org/>
[^cybenko]: Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. <https://doi.org/10.1007/BF02551274>
[^leshno]: Leshno, M., Lin, V., Pinkus, A., Schocken, S. (1993). Multilayer feedforward networks with a nonpolynomial activation function can approximate any function. <https://doi.org/10.1016/S0893-6080(05)80131-5>
[^lecun]: LeCun, Y., Bottou, L., Orr, G., Müller, K.-R. (1998). Efficient BackProp. <http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf>
[^glorot2010]: Glorot, X., Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. <https://proceedings.mlr.press/v9/glorot10a.html>
[^nair]: Nair, V., Hinton, G. (2010). Rectified linear units improve restricted Boltzmann machines. <https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf>
[^glorot2011]: Glorot, X., Bordes, A., Bengio, Y. (2011). Deep sparse rectifier neural networks. <https://proceedings.mlr.press/v15/glorot11a.html>
[^maas]: Maas, A., Hannun, A., Ng, A. (2013). Rectifier nonlinearities improve neural network acoustic models. <https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf>
[^he]: He, K., Zhang, X., Ren, S., Sun, J. (2015). Delving deep into rectifiers. <https://arxiv.org/abs/1502.01852>
[^elu]: Clevert, D.-A., Unterthiner, T., Hochreiter, S. (2015). Fast and accurate deep network learning by exponential linear units. <https://arxiv.org/abs/1511.07289>
[^selu]: Klambauer, G. dkk. (2017). Self-normalizing neural networks. <https://arxiv.org/abs/1706.02515>
[^gelu]: Hendrycks, D., Gimpel, K. (2016). Gaussian error linear units. <https://arxiv.org/abs/1606.08415>
[^silu]: Elfwing, S., Uchibe, E., Doya, K. (2017). Sigmoid-weighted linear units. <https://arxiv.org/abs/1702.03118>
[^swish]: Ramachandran, P., Zoph, B., Le, Q. (2017). Searching for activation functions. <https://arxiv.org/abs/1710.05941>
[^glu]: Shazeer, N. (2020). GLU variants improve Transformer. <https://arxiv.org/abs/2002.05202>
[^pytorch]: PyTorch Documentation, `torch.nn`. <https://docs.pytorch.org/docs/stable/nn.html>