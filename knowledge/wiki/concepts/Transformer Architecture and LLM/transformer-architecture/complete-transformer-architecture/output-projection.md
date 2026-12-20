---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:output-projection
title: "Output Projection"
description: "Academic learning material covering attention output projection, mathematical formulations, implementation, and its role in Transformer architecture."
type: "Learning Material"
status: draft
confidence: 0.5
tags:
  - artificial-intelligence
  - deep-learning
  - transformer
  - output-projection
  - multi-head-attention
  - linear-transformation
generated:
  by: "chatgpt/luna"
  at: "2026-12-20T00:00:00Z"
sources:
  - id: vaswani-2017
    resource: "https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need"
    title: "Attention Is All You Need"
    author: "Ashish Vaswani et al."
  - id: annotated-transformer
    resource: "https://nlp.seas.harvard.edu/annotated-transformer/"
    title: "The Annotated Transformer"
    author: "Harvard NLP"
  - id: okf-spec
    resource: "https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md"
    title: "Open Knowledge Format Specification v0.3"
relations: []
---

# **Output Projection dalam Arsitektur Transformer**

## **Pendahuluan**

**Output Projection** merupakan salah satu operasi linear penting dalam arsitektur Transformer. Operasi ini mengubah representasi internal (*hidden representation*) menjadi representasi baru yang sesuai dengan kebutuhan tahap berikutnya dalam jaringan neural network.

Istilah *Output Projection* dapat merujuk pada beberapa operasi berbeda, bergantung pada bagian Transformer yang sedang dibahas.

Dalam materi ini, kita akan membedakan tiga penggunaan utamanya:

1. **Multi-Head Attention Output Projection (**`W_O`**)** — menggabungkan hasil dari beberapa attention heads menjadi satu representasi dengan dimensi model.
2. **Feed-Forward Network Output Projection (**`W_2`**)** — mengubah representasi intermediate dari Feed-Forward Network kembali ke dimensi model.
3. **Language Model Output Projection (**`W_vocab`**)** — memetakan hidden representation menjadi vocabulary logits untuk memprediksi token berikutnya.

Fokus utama pembahasan: Output Projection pada Multi-Head Attention, kemudian hubungannya dengan keseluruhan Transformer hingga Language Model Head.

> **Konsep inti:** Projection bukan sekadar memindahkan data dari satu dimensi ke dimensi lain. Projection merupakan transformasi yang dipelajari (*learned transformation*) melalui proses training, sehingga model dapat membentuk representasi yang sesuai untuk operasi berikutnya.

## **1. Prerequisite Knowledge and Fundamentals**

### **1.1. Vector dan Matrix**

Sebelum memahami Output Projection, kita perlu memahami dua struktur matematika yang menjadi fondasi operasi tersebut.

**Vector** adalah kumpulan nilai numerik yang tersusun dalam satu dimensi.

Contoh:

\\[ \mathbf{x} = \begin{bmatrix} 0.2 & 0.5 & 0.8 \end{bmatrix} \\]

Vector di atas mempunyai tiga elemen sehingga dimensinya adalah 3.

**Matrix** adalah kumpulan nilai numerik yang disusun dalam baris dan kolom.

\\[ W = \begin{bmatrix} 0.2 & 0.1 & 0.4 \\\ 0.3 & 0.5 & 0.2 \end{bmatrix} \\]

Matrix tersebut memiliki ukuran \\(2 \times 3\\).

Dalam Neural Network, matrix sering digunakan untuk menyimpan parameter yang dipelajari selama training.

### **1.2. Linear Transformation**

Linear Transformation adalah operasi matematika yang memetakan sebuah vector ke representasi vector lainnya menggunakan matrix.

Persamaan dasarnya:

\\[ \boxed{\mathbf{y}=\mathbf{x}W} \\]

Dengan:

- \\(\mathbf{x}\\): input vector.
- \\(W\\): weight matrix.
- \\(\mathbf{y}\\): output vector.

Secara intuitif, setiap elemen output merupakan kombinasi berbobot (*weighted combination*) dari elemen input.

Contohnya:

\\[ \begin{bmatrix} 1 & 2 & 3 \end{bmatrix} \begin{bmatrix} 1 & 0 \\\ 0 & 1 \\\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 4 & 5 \end{bmatrix} \\]

Artinya, input dengan tiga dimensi diubah menjadi output dengan dua dimensi.

Perlu diperhatikan bahwa transformasi linear dapat mengubah dimensi, tetapi tidak selalu mempertahankan seluruh informasi input.

### **1.3. Hidden Representation**

Dalam Transformer, setiap token direpresentasikan menggunakan vector yang disebut *hidden representation* atau *hidden state*.

Misalnya:

```
Input:
"Saya membeli saham"

Token:
["Saya", "membeli", "saham"]

Hidden representation:

Saya     → [0.2, 0.4, 0.1, 0.8]
membeli  → [0.5, 0.3, 0.7, 0.2]
saham    → [0.9, 0.1, 0.6, 0.4]
```

Setiap token memiliki representasi numerik yang dapat diproses oleh Attention, Feed-Forward Network, dan komponen Transformer lainnya.

### **1.4. Dimensionality**

Dimensi menunjukkan jumlah elemen dalam sebuah representasi vector.

Misalnya:

\\[ d\_{\text{model}}=512 \\]

Artinya setiap token mempunyai hidden representation sepanjang 512 elemen.

Dalam Transformer, dimensi ini menjadi ukuran representasi utama yang digunakan untuk menghubungkan berbagai sublayer.

### **1.5. Hubungan dengan Output Projection**

Output Projection menggunakan prinsip Linear Transformation untuk mengubah representasi hasil pemrosesan internal menjadi dimensi dan ruang representasi yang diperlukan.

Alur sederhananya:

```
flowchart TD
    A["Input Vector"] --> B["Linear Transformation"]
    B --> C["Output Vector"]
    D["Learned Weight Matrix"] --> B
    C --> E["Next Neural Network Layer"]
```

Output Projection menggunakan weight matrix yang dipelajari selama training, bukan sekadar operasi reshape atau pemotongan dimensi.

## **2. Problem Statement and Motivation**

### **2.1. Masalah yang Ingin Diselesaikan**

Dalam Transformer, pemrosesan informasi sering dilakukan menggunakan beberapa representasi yang mempunyai dimensi berbeda.

Contoh paling jelas terdapat pada Multi-Head Attention.

Setiap Attention Head menghasilkan representasi sendiri. Hasil dari beberapa head perlu digabungkan agar dapat digunakan kembali oleh komponen Transformer berikutnya.

Masalahnya:

- Setiap head mempelajari pola hubungan token yang berbeda.
- Hasil beberapa head mempunyai dimensi gabungan yang lebih besar.
- Sublayer berikutnya membutuhkan representasi dengan dimensi yang konsisten.
- Informasi dari berbagai head perlu dikombinasikan secara terlatih, bukan hanya ditumpuk.

Output Projection menyelesaikan masalah tersebut.

### **2.2. Mengapa Concatenation Saja Tidak Cukup?**

Misalkan terdapat empat Attention Heads.

Setiap head menghasilkan vector dengan dimensi 64.

\\[ d\_{\text{head}}=64 \\]

Setelah digabungkan:

\\[ d\_{\text{concat}}=4 \times 64=256 \\]

Jika dimensi utama Transformer adalah:

\\[ d\_{\text{model}}=256 \\]

Dalam kasus ini, dimensi hasil concatenation kebetulan sudah sama dengan dimensi model.

Namun, concatenation hanya menggabungkan vector. Ia tidak melakukan pembelajaran kombinasi antar-head.

Output Projection memberikan kemampuan kepada model untuk mempelajari bagaimana informasi dari berbagai head harus dikombinasikan.

### **2.3. Mengapa Projection Dibutuhkan?**

Bayangkan empat Attention Heads mempunyai fungsi konseptual berbeda:

| Head   | Pola yang mungkin dipelajari         |
| ------ | ------------------------------------ |
| Head 1 | Hubungan antar-token yang berdekatan |
| Head 2 | Hubungan subjek dan objek            |
| Head 3 | Hubungan semantik                    |
| Head 4 | Hubungan kontekstual jarak jauh      |

Tabel ini hanya ilustrasi konseptual, bukan jaminan bahwa setiap head akan mempunyai spesialisasi tersebut.

Output Projection memungkinkan model mempelajari kombinasi informasi dari semua head.

Dengan demikian, hasil akhirnya bukan sekadar kumpulan empat representasi, tetapi representasi baru yang telah dikombinasikan berdasarkan parameter yang dipelajari.

### **2.4. Posisi Output Projection dalam Transformer**

Output Projection bukan satu-satunya projection dalam Transformer. Kita perlu membedakan fungsi masing-masing.

| Komponen                    | Operasi                 | Tujuan                                           |
| --------------------------- | ----------------------- | ------------------------------------------------ |
| Query Projection            | \\(W_Q\\)               | Membentuk Query                                  |
| Key Projection              | \\(W_K\\)               | Membentuk Key                                    |
| Value Projection            | \\(W_V\\)               | Membentuk Value                                  |
| Attention Output Projection | \\(W_O\\)               | Menggabungkan hasil Attention Heads              |
| FFN First Projection        | \\(W_1\\)               | Memperbesar dimensi intermediate                 |
| FFN Output Projection       | \\(W_2\\)               | Mengembalikan dimensi ke \\(d\_{\text{model}}\\) |
| Vocabulary Projection       | \\(W\_{\text{vocab}}\\) | Menghasilkan skor setiap token dalam vocabulary  |

Pembahasan utama selanjutnya adalah \\(W_O\\), yaitu Output Projection pada Multi-Head Attention.

## **3. Definitions and Core Concepts**

### **3.1. Definisi Output Projection**

**Output Projection** adalah operasi transformasi linear yang menggunakan parameter weight matrix terlatih untuk memetakan hasil suatu komputasi ke ruang representasi (*representation space*) yang dibutuhkan oleh komponen selanjutnya.

Dalam Multi-Head Attention:

\\[ \boxed{ O = CW_O } \\]

Keterangan:

- \\(C\\): hasil concatenation seluruh Attention Heads.
- \\(W_O\\): output projection matrix.
- \\(O\\): hasil Output Projection.

Operasi ini memungkinkan informasi dari berbagai Attention Heads dikombinasikan menjadi satu representasi.

### **3.2. Perbedaan Projection dan Concatenation**

Kedua operasi ini memiliki fungsi berbeda.

**Concatenation**

Menggabungkan beberapa vector dengan menyusun elemen-elemen vector secara berdampingan.

Misalnya:

\\[ H_1=[1,2] \\]

\\[ H_2=[3,4] \\]

Maka:

\\[ C=\operatorname{Concat}(H_1,H_2) =[1,2,3,4] \\]

Concatenation menghasilkan vector berdimensi lebih besar.

**Projection**

Mengubah representasi tersebut menggunakan weight matrix.

\\[ O=CW_O \\]

Projection menghasilkan kombinasi berbobot dari elemen-elemen concatenated vector.

| Aspek                             | Concatenation         | Output Projection                                   |
| --------------------------------- | --------------------- | --------------------------------------------------- |
| Operasi                           | Penggabungan          | Transformasi linear                                 |
| Parameter terlatih                | Tidak                 | Ya                                                  |
| Mengubah dimensi                  | Biasanya memperbesar  | Dapat memperkecil, mempertahankan, atau memperbesar |
| Mencampurkan informasi antar-head | Tidak secara langsung | Ya                                                  |
| Fungsi utama                      | Mengumpulkan hasil    | Mempelajari kombinasi hasil                         |

### **3.3. Learned Weight Matrix**

Weight matrix \\(W_O\\) merupakan parameter model yang nilainya diperbarui selama proses training.

Pada awal training, nilainya biasanya diinisialisasi menggunakan metode inisialisasi parameter tertentu.

Selanjutnya, gradient descent dan backpropagation memperbarui parameter tersebut berdasarkan loss function.

Dengan demikian, model belajar bagaimana menggabungkan informasi dari berbagai Attention Heads.

### **3.4. Output Projection Bukan Activation Function**

Hal ini penting untuk dibedakan.

Output Projection biasanya merupakan Linear Layer:

\\[ Y=XW+b \\]

Sementara Activation Function seperti ReLU, GELU, atau SiLU menerapkan fungsi non-linear.

Contohnya:

\\[ \operatorname{ReLU}(x)=\max(0,x) \\]

Output Projection pada Multi-Head Attention standar tidak secara otomatis diikuti activation function khusus di dalam operasi projection itu sendiri.

## **4. Detailed Technical Explanation**

### **4.1. Alur Multi-Head Attention**

Untuk memahami Output Projection secara mendalam, kita harus memahami bagaimana hasil Attention Heads dihasilkan.

Multi-Head Attention terdiri dari beberapa proses:

1. Input menerima Query, Key, dan Value.
2. Setiap input diproyeksikan menggunakan weight matrix masing-masing.
3. Proses Attention dilakukan secara paralel.
4. Hasil setiap Attention Head dikumpulkan.
5. Hasil tersebut digabungkan menggunakan Concatenation.
6. Output Projection mengubah hasil gabungan menjadi representasi akhir.

Diagram:

```
flowchart TD
    A["Input: Q, K, V"] --> B["Head 1: Attention"]
    A --> C["Head 2: Attention"]
    A --> D["Head 3: Attention"]
    A --> E["Head h: Attention"]

    B --> F["Concatenation"]
    C --> F
    D --> F
    E --> F

    F --> G["Output Projection W_O"]
    G --> H["Multi-Head Attention Output"]
    H --> I["Residual Connection"]
    I --> J["Layer Normalization"]
```

Diagram ini menunjukkan struktur konseptual. Implementasi detail Residual Connection dan Layer Normalization bergantung pada konfigurasi Transformer yang digunakan.

### **4.2. Tahap 1 — Attention Head menghasilkan output**

Setiap Attention Head menghasilkan representasi berdasarkan hubungan Query dan Key, kemudian menggunakan bobot Attention untuk mengombinasikan Value.

Persamaan Scaled Dot-Product Attention:

\\[ \operatorname{Attention}(Q,K,V) = \operatorname{Softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right)V \\]

Hasil dari masing-masing head diberi notasi:

\\[ H_i=\operatorname{Attention}(Q_i,K_i,V_i) \\]

Misalkan terdapat empat head:

\\[ H_1,H_2,H_3,H_4 \\]

Setiap head menghasilkan informasi yang diproses melalui mekanisme Attention masing-masing.

### **4.3. Tahap 2 — Concatenation**

Setelah semua head selesai melakukan Attention, hasilnya digabungkan.

\\[ C=\operatorname{Concat}(H_1,H_2,\ldots,H_h) \\]

Jika setiap head mempunyai dimensi \\(d_v\\), maka dimensi hasil concatenation adalah:

\\[ \boxed{d_C=h \times d_v} \\]

Contoh:

\\[ h=4,\qquad d_v=64 \\]

Maka:

\\[ d_C=4\times64=256 \\]

Setiap token sekarang mempunyai representasi dengan 256 elemen.

### **4.4. Tahap 3 — Output Projection**

Ini merupakan inti pembahasan.

Concatenated representation kemudian dikalikan dengan weight matrix \\(W_O\\).

\\[ \boxed{O=CW_O} \\]

Dalam konfigurasi standar:

\\[ W_O\in\mathbb{R}^{(h d_v)\times d\_{\text{model}}} \\]

Jika:

\\[ h=4,\quad d_v=64,\quad d\_{\text{model}}=256 \\]

Maka:

\\[ W_O\in\mathbb{R}^{256\times256} \\]

Hasilnya:

\\[ O\in\mathbb{R}^{256} \\]

Dengan demikian, dimensi representasi kembali menjadi 256.

Visualisasi perubahan dimensi

```
Attention Head 1     [64]
Attention Head 2     [64]
Attention Head 3     [64]
Attention Head 4     [64]
                     │
                     ▼
               CONCATENATION
                     │
                     ▼
               [256 elements]
                     │
                     ▼
             OUTPUT PROJECTION
                  W_O
               [256 × 256]
                     │
                     ▼
              [256 elements]
                     │
                     ▼
              Next Transformer Layer
```

### **4.5. Bagaimana W_O Menggabungkan Informasi?**

Misalkan concatenated vector adalah:

\\[ C=[c_1,c_2,c_3,c_4] \\]

Output Projection menggunakan matrix:

\\[ W_O= \begin{bmatrix} w\_{11}&w\_{12}\\\ w\_{21}&w\_{22}\\\ w\_{31}&w\_{32}\\\ w\_{41}&w\_{42} \end{bmatrix} \\]

Hasilnya:

\\[ O=CW_O \\]

Sehingga:

\\[ o_1=c_1w\_{11}+c_2w\_{21} +c_3w\_{31}+c_4w\_{41} \\]

\\[ o_2=c_1w\_{12}+c_2w\_{22} +c_3w\_{32}+c_4w\_{42} \\]

Perhatikan bahwa setiap elemen output merupakan kombinasi dari seluruh elemen input.

Inilah alasan mengapa Output Projection dapat menggabungkan informasi dari berbagai Attention Heads.

### **4.6. Peran Bias**

Dalam implementasi umum, Output Projection dapat memiliki bias.

Persamaannya:

\\[ \boxed{O=CW_O+b_O} \\]

Bias merupakan vector tambahan yang dipelajari selama training.

Namun, bias tidak selalu digunakan. Konfigurasi implementasi dapat mengatur `bias=False`.

### **4.7. Hubungan dengan Residual Connection**

Output Projection tidak berdiri sendiri dalam Transformer Block.

Pada arsitektur Transformer original, hasil Multi-Head Attention digabungkan dengan input awal menggunakan Residual Connection, kemudian dinormalisasi.

Secara konseptual:

\\[ Y=\operatorname{LayerNorm}(X+\operatorname{MHA}(X)) \\]

Dengan:

\\[ \operatorname{MHA}(X)=CW_O \\]

Sehingga:

\\[ Y=\operatorname{LayerNorm}(X+CW_O) \\]

Untuk arsitektur Post-LayerNorm seperti Transformer original, persamaan tersebut sesuai dengan urutan operasi yang dimaksud.

Pada Pre-LayerNorm, urutannya berbeda:

\\[ Y=X+\operatorname{MHA}(\operatorname{LayerNorm}(X)) \\]

Perbedaan ini penting karena Transformer modern tidak semuanya menggunakan susunan layer yang sama.

### **4.8. Output Projection pada Cross-Attention**

Output Projection juga digunakan dalam Cross-Attention.

Perbedaannya bukan pada fungsi \\(W_O\\), tetapi pada asal Query, Key, dan Value.

Pada Encoder-Decoder Cross-Attention:

- Query berasal dari Decoder.
- Key berasal dari Encoder.
- Value berasal dari Encoder.

Setiap Attention Head memproses hubungan antara representasi Decoder dan representasi Encoder.

Setelah itu, hasil semua head tetap melalui Concatenation dan Output Projection.

```
flowchart TD
    A["Encoder Output"] --> B["Key Projection"]
    A --> C["Value Projection"]

    D["Decoder Hidden State"] --> E["Query Projection"]

    B --> F["Cross-Attention"]
    C --> F
    E --> F

    F --> G["Multiple Attention Heads"]
    G --> H["Concatenation"]
    H --> I["Output Projection W_O"]
    I --> J["Cross-Attention Output"]
    J --> K["Decoder Sublayer"]
```

Jadi, Output Projection mempunyai fungsi yang konsisten pada Self-Attention maupun Cross-Attention: mengombinasikan hasil berbagai head ke dalam representasi output yang diperlukan.

### **4.9. Output Projection pada Feed-Forward Network**

Feed-Forward Network (FFN) juga memiliki operasi yang sering disebut output projection.

Arsitektur FFN standar terdiri dari dua Linear Layers:

\\[ \operatorname{FFN}(x) = \max(0,xW_1+b_1)W_2+b_2 \\]

Pada arsitektur ini:

- \\(W_1\\) memperbesar dimensi representasi.
- \\(W_2\\) mengembalikan dimensi ke ukuran model.

Misalnya:

\\[ d\_{\text{model}}=256 \\]

\\[ d\_{\text{ff}}=1024 \\]

Maka:

\\[ W_1\in\mathbb{R}^{256\times1024} \\]

\\[ W_2\in\mathbb{R}^{1024\times256} \\]

Alurnya:

```
Input             [256]
                   │
                   ▼
          Linear Projection W1
                   │
                   ▼
                [1024]
                   │
                   ▼
                 ReLU
                   │
                   ▼
          Linear Projection W2
                   │
                   ▼
                [256]
                   │
                   ▼
                 Output
```

Perlu diperhatikan bahwa FFN Output Projection berbeda dengan Multi-Head Attention Output Projection.

| Aspek   | Attention Output Projection          | FFN Output Projection           |
| ------- | ------------------------------------ | ------------------------------- |
| Matrix  | \\(W_O\\)                            | \\(W_2\\)                       |
| Input   | Concatenated Attention Heads         | FFN intermediate representation |
| Fungsi  | Mengombinasikan informasi antar-head | Mengembalikan dimensi FFN       |
| Operasi | Linear                               | Linear                          |
| Lokasi  | Setelah Multi-Head Attention         | Setelah activation pada FFN     |

### **4.10. Output Projection pada Language Model**

Dalam Language Model seperti GPT, terdapat satu lagi penggunaan penting: memetakan hidden representation menjadi skor vocabulary.

Misalkan:

\\[ d\_{\text{model}}=768 \\]

\\[ V=50000 \\]

Dengan \\(V\\) adalah jumlah token dalam vocabulary.

Output Projection untuk Language Model menggunakan matrix:

\\[ W\_{\text{vocab}} \in \mathbb{R}^{768\times50000} \\]

Persamaannya:

\\[ \boxed{ Z=HW\_{\text{vocab}}+b\_{\text{vocab}} } \\]

Hasilnya adalah:

\\[ Z\in\mathbb{R}^{T\times50000} \\]

Setiap baris berisi skor untuk seluruh token vocabulary.

Skor tersebut disebut **logits**.

Selanjutnya, logits diproses menggunakan Softmax untuk memperoleh probabilitas token.

\\[ P(y_t=i) = \frac{e^{z\_{t,i}}} {\sum\_{j=1}^{V}e^{z\_{t,j}}} \\]

Artinya, Language Model Output Projection mempunyai tujuan yang berbeda dari Attention Output Projection: menghasilkan skor untuk pemilihan token, bukan menggabungkan Attention Heads.

### **4.11. Tiga Penggunaan Output Projection dalam Transformer**

```
flowchart TD
    A["Transformer Architecture"]

    A --> B["Multi-Head Attention"]
    A --> C["Feed-Forward Network"]
    A --> D["Language Model Head"]

    B --> E["W_O"]
    C --> F["W_2"]
    D --> G["W_vocab"]

    E --> H["Combined Attention Representation"]
    F --> I["Model Dimension Representation"]
    G --> J["Vocabulary Logits"]
    J --> K["Softmax"]
    K --> L["Token Probability"]
```

Ketiganya menggunakan prinsip transformasi linear, tetapi mempunyai input, output, dan tujuan yang berbeda.

## **5. Mathematical Formulations and Equations**

Bagian ini membahas formulasi matematis Output Projection secara lebih formal.

### **5.1. Persamaan Umum Linear Projection**

\\[ \boxed{Y=XW+b} \\]

| Simbol                | Arti                  | Dimensi                                    |
| --------------------- | --------------------- | ------------------------------------------ |
| \\(X\\)               | Input representation  | \\(T\times d\_{\text{in}}\\)               |
| \\(W\\)               | Weight matrix         | \\(d\_{\text{in}}\times d\_{\text{out}}\\) |
| \\(b\\)               | Bias vector           | \\(d\_{\text{out}}\\)                      |
| \\(Y\\)               | Output representation | \\(T\times d\_{\text{out}}\\)              |
| \\(T\\)               | Sequence length       | Skalar                                     |
| \\(d\_{\text{in}}\\)  | Input dimension       | Skalar                                     |
| \\(d\_{\text{out}}\\) | Output dimension      | Skalar                                     |

**Cara membaca:**

"Y sama dengan X dikalikan W, kemudian ditambahkan bias b."

Intuisi matematis:

Setiap token mempunyai input vector. Matrix \\(W\\) mengatur bagaimana seluruh komponen input berkontribusi terhadap setiap komponen output.

Bias menggeser hasil transformasi.

### **5.2. Persamaan Multi-Head Attention**

Berdasarkan arsitektur Transformer original:

\\[ \boxed{ \operatorname{MultiHead}(Q,K,V) = \operatorname{Concat}(H_1,\ldots,H_h)W_O } \\]

Dengan:

\\[ H_i= \operatorname{Attention} (QW_i^Q,KW_i^K,VW_i^V) \\]

Persamaan ini menjelaskan bahwa setiap head menghasilkan representasi tersendiri, kemudian semua representasi tersebut digabungkan dan dikalikan dengan output projection matrix.

Sumber: Vaswani et al. (2017).[^attention]

### **5.3. Dimensi Weight Matrix**

Jika:

- Jumlah head adalah \\(h\\).
- Dimensi Value setiap head adalah \\(d_v\\).
- Dimensi model adalah \\(d\_{\text{model}}\\).

Maka:

\\[ \boxed{ W_O\in\mathbb{R}^{hd_v\times d\_{\text{model}}} } \\]

Dimensi concatenated representation:

\\[ d_C=hd_v \\]

Dimensi hasil:

\\[ \boxed{ d_O=d\_{\text{model}} } \\]

Pada konfigurasi standar dengan:

\\[ d_v=\frac{d\_{\text{model}}}{h} \\]

Maka:

\\[ hd_v=d\_{\text{model}} \\]

Sehingga \\(W_O\\) berbentuk matrix persegi.

Namun, hal tersebut merupakan konfigurasi umum, bukan persyaratan matematis mutlak.

### **5.4. Persamaan Elemen per Elemen**

Misalkan:

\\[ C=[c_1,c_2,\ldots,c_n] \\]

Dan:

\\[ W_O= \begin{bmatrix} w\_{11}&w\_{12}&\cdots&w\_{1m}\\\ w\_{21}&w\_{22}&\cdots&w\_{2m}\\\ \vdots&\vdots&\ddots&\vdots\\\ w\_{n1}&w\_{n2}&\cdots&w\_{nm} \end{bmatrix} \\]

Maka setiap elemen output adalah:

\\[ \boxed{ o_j=\sum\_{i=1}^{n}c_iw\_{ij}+b_j } \\]

Cara membaca:

"Output pada posisi j merupakan penjumlahan seluruh elemen input yang masing-masing dikalikan dengan bobot pada kolom j, kemudian ditambah bias."

Persamaan ini memperlihatkan mekanisme pencampuran informasi secara eksplisit.

### **5.5. Jumlah Parameter**

Untuk Linear Layer dengan bias:

\\[ \boxed{ N\_{\text{parameters}} =d\_{\text{in}}d\_{\text{out}}+d\_{\text{out}} } \\]

Untuk Attention Output Projection:

\\[ \boxed{ N\_{W_O} =(hd_v)d\_{\text{model}}+d\_{\text{model}} } \\]

Jika tidak menggunakan bias:

\\[ N\_{W_O}=(hd_v)d\_{\text{model}} \\]

Jumlah parameter ini tidak bergantung pada sequence length karena weight matrix digunakan bersama oleh semua posisi token.

### **5.6. Computational Complexity**

Untuk input sequence sepanjang \\(T\\):

\\[ X\in\mathbb{R}^{T\times d\_{\text{in}}} \\]

Kompleksitas perkalian matrix:

\\[ \boxed{ O(Td\_{\text{in}}d\_{\text{out}}) } \\]

Khusus Attention Output Projection:

\\[ \boxed{ O(Thd_vd\_{\text{model}}) } \\]

Jika \\(hd_v=d\_{\text{model}}=d\\):

\\[ O(Td^2) \\]

Ini merupakan biaya komputasi tambahan setelah Attention Heads selesai menghasilkan output.

### **5.7. Gradient dan Backpropagation**

Output Projection bukan parameter statis. Bobotnya dipelajari melalui backpropagation.

Misalkan:

\\[ Y=XW \\]

Dan terdapat loss function:

\\[ L=L(Y) \\]

Gradient terhadap weight matrix adalah:

\\[ \boxed{ \frac{\partial L}{\partial W} = X^T\frac{\partial L}{\partial Y} } \\]

Sedangkan gradient terhadap input:

\\[ \boxed{ \frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y}W^T } \\]

Gradient terhadap bias:

\\[ \boxed{ \frac{\partial L}{\partial b} = \sum\_{t=1}^{T} \frac{\partial L}{\partial Y_t} } \\]

Persamaan ini menjelaskan dua hal:

1. Model memperbarui \\(W_O\\) berdasarkan kontribusinya terhadap loss.
2. Gradient juga diteruskan kembali ke Attention Heads sebelumnya.

Dengan demikian, Attention Heads dan Output Projection belajar secara bersama-sama (*end-to-end training*).

### **5.8. Mengapa Disebut Projection?**

Dalam Neural Network, istilah *projection* umumnya digunakan untuk pemetaan linear dari satu ruang representasi ke ruang representasi lain.

Namun, secara aljabar linear, transformasi \\(XW_O\\) tidak otomatis merupakan orthogonal projection.

Agar menjadi orthogonal projection matrix dalam pengertian matematika klasik, suatu matrix harus memenuhi:

\\[ P^2=P \\]

dan untuk proyeksi ortogonal real:

\\[ P^T=P \\]

Weight matrix Output Projection Transformer pada umumnya tidak diwajibkan memenuhi kedua kondisi tersebut.

Jadi, istilah Output Projection dalam Transformer berarti learned linear mapping, bukan proyeksi ortogonal dalam geometri.

Ini merupakan perbedaan terminologi yang penting secara akademis.

## **6. Diagrams and Visual Explanations**

### **6.1. Complete Data Flow**

Diagram berikut memperlihatkan posisi Output Projection dalam keseluruhan Transformer Block.

```
flowchart TD
    A["Input Embedding + Positional Encoding"]
    A --> B["Multi-Head Attention"]

    B --> C1["Query Projection"]
    B --> C2["Key Projection"]
    B --> C3["Value Projection"]

    C1 --> D["Attention Computation"]
    C2 --> D
    C3 --> D

    D --> E["Head 1 ... Head h"]
    E --> F["Concatenation"]
    F --> G["Output Projection W_O"]

    G --> H["Residual Connection"]
    A --> H
    H --> I["Layer Normalization"]

    I --> J["Feed-Forward Network"]
    J --> K["FFN Output Projection W_2"]
    K --> L["Residual Connection + Layer Normalization"]
    L --> M["Next Transformer Block"]
```

Catatan: Diagram ini menggambarkan Post-LayerNorm secara konseptual. Dalam implementasi nyata, FFN mempunyai dua Linear Layers, dan residual connection menggabungkan input sublayer dengan hasil sublayer.

### **6.2. Alur Data Berdasarkan Dimensi**

Contoh konfigurasi:

\\[ d\_{\text{model}}=512,\quad h=8 \\]

\\[ d_v=64 \\]

```
flowchart LR
    A["Head 1: 64"] --> E["Concatenate"]
    B["Head 2: 64"] --> E
    C["Head 3: 64"] --> E
    D["Head 8: 64"] --> E

    E --> F["512 Dimensions"]
    F --> G["W_O: 512 × 512"]
    G --> H["512 Dimensions"]
```

Semua head menghasilkan 64 elemen per token.

Setelah concatenation:

\\[ 8\times64=512 \\]

Setelah Output Projection, dimensi tetap 512.

### **6.3. Hubungan Antar-Head dan Output**

Salah satu cara untuk memahami \\(W_O\\) adalah dengan melihatnya sebagai matrix yang mempunyai blok-blok berdasarkan asal Attention Head.

Misalkan:

\\[ C=[H_1,H_2,H_3,H_4] \\]

Matrix output projection dapat dibagi menjadi:

\\[ W_O= \begin{bmatrix} W\_{O,1}\\\ W\_{O,2}\\\ W\_{O,3}\\\ W\_{O,4} \end{bmatrix} \\]

Maka:

\\[ O= H_1W\_{O,1} + H_2W\_{O,2} + H_3W\_{O,3} + H_4W\_{O,4} \\]

Persamaan ini memberikan interpretasi yang sangat penting.

Setiap head memberikan kontribusi terhadap output melalui bagian matrix yang bersesuaian.

Kontribusi tersebut kemudian dijumlahkan.

Namun, jangan menganggap setiap blok matrix hanya mengatur satu fungsi semantik tertentu. Fungsi aktualnya dipelajari melalui training.

## **7. Numerical Examples and Practical Illustrations**

### **7.1. Contoh Sederhana dengan Dua Attention Heads**

Untuk mempermudah perhitungan, kita gunakan dua head, masing-masing memiliki dua dimensi.

Head pertama:

\\[ H_1=[1,2] \\]

Head kedua:

\\[ H_2=[3,4] \\]

### **Langkah 1 — Concatenation**

\\[ C=[1,2,3,4] \\]

Dimensi:

\\[ d_C=2+2=4 \\]

### **Langkah 2 — Menentukan Weight Matrix**

Gunakan matrix ilustratif berikut:

\\[ W_O= \begin{bmatrix} 1&0\\\ 0&1\\\ 1&1\\\ 2&0 \end{bmatrix} \\]

Dimensi:

\\[ W_O\in\mathbb{R}^{4\times2} \\]

### **Langkah 3 — Melakukan Perkalian Matrix**

\\[ O=CW_O \\]

Substitusi:

\\[ O= \begin{bmatrix} 1&2&3&4 \end{bmatrix} \begin{bmatrix} 1&0\\\ 0&1\\\ 1&1\\\ 2&0 \end{bmatrix} \\]

Elemen pertama:

\\[ o_1=(1\times1)+(2\times0)+(3\times1)+(4\times2) \\]

\\[ o_1=1+0+3+8=12 \\]

Elemen kedua:

\\[ o_2=(1\times0)+(2\times1)+(3\times1)+(4\times0) \\]

\\[ o_2=0+2+3+0=5 \\]

Hasil:

\\[ \boxed{O=[12,5]} \\]

Hasil perhitungan

CONCATENATED INPUT

# **[1, 2, 3, 4]**

OUTPUT PROJECTION

# **[12, 5]**

4 dimensi input dipetakan menjadi 2 dimensi output.

Interpretasi:

- Input berasal dari dua Attention Heads.
- Kedua hasil head dikombinasikan.
- Output Projection menghasilkan dua nilai baru.
- Kedua nilai tersebut merupakan kombinasi berbobot dari seluruh input.

### **7.2. Contoh dengan Bias**

Misalkan:

\\[ b_O=[1,-2] \\]

Maka:

\\[ O=CW_O+b_O \\]

\\[ O=[12,5]+[1,-2] \\]

\\[ \boxed{O=[13,3]} \\]

Bias mengubah nilai akhir tanpa mengubah dimensi output.

### **7.3. Contoh dengan Beberapa Token**

Sekarang gunakan tiga token dan dua Attention Heads.

\\[ H_1= \begin{bmatrix} 1&2\\\ 2&1\\\ 1&1 \end{bmatrix} \\]

\\[ H_2= \begin{bmatrix} 3&4\\\ 1&3\\\ 2&2 \end{bmatrix} \\]

Concatenation dilakukan per token:

\\[ C= \begin{bmatrix} 1&2&3&4\\\ 2&1&1&3\\\ 1&1&2&2 \end{bmatrix} \\]

Dengan matrix yang sama:

\\[ W_O= \begin{bmatrix} 1&0\\\ 0&1\\\ 1&1\\\ 2&0 \end{bmatrix} \\]

Maka:

\\[ O=CW_O \\]

Hasilnya:

\\[ \boxed{ O= \begin{bmatrix} 10&5\\\ 5&2\\\ 6&3 \end{bmatrix} } \\]

Perhatikan:

- Input mempunyai tiga token.
- Setiap token mempunyai empat dimensi.
- Output tetap mempunyai tiga token.
- Setiap token sekarang mempunyai dua dimensi.

Output Projection mengubah dimensi fitur, bukan jumlah token.

### **7.4. Contoh Dimensi Transformer Sebenarnya**

Gunakan konfigurasi:

| Parameter                               | Nilai |
| --------------------------------------- | ----- |
| Sequence length \\(T\\)                 | 100   |
| Model dimension \\(d\_{\text{model}}\\) | 512   |
| Number of heads \\(h\\)                 | 8     |
| Head dimension \\(d_v\\)                | 64    |
| Output dimension                        | 512   |

Dimensi hasil concatenation:

\\[ d_C=8\times64=512 \\]

Dimensi input:

\\[ C\in\mathbb{R}^{100\times512} \\]

Dimensi weight:

\\[ W_O\in\mathbb{R}^{512\times512} \\]

Hasil:

\\[ O\in\mathbb{R}^{100\times512} \\]

Jumlah parameter tanpa bias:

\\[ 512\times512=262144 \\]

Dengan bias:

\\[ 262144+512=262656 \\]

Jumlah operasi multiply-accumulate untuk seluruh sequence, berdasarkan perkalian matrix standar:

\\[ 100\times512\times512 \\]

\\[ =26,214,400 \\]

Jadi, Output Projection membutuhkan sekitar 26,2 juta MACs untuk satu sequence tersebut, tidak termasuk operasi penambahan bias.

### **7.5. Simulasi Pengaruh Perubahan Weight Matrix**

Misalkan:

\\[ C=[1,2,3,4] \\]

Dengan matrix pertama:

\\[ W_A= \begin{bmatrix} 1&0\\\ 0&1\\\ 1&1\\\ 2&0 \end{bmatrix} \\]

Hasil:

\\[ O_A=[12,5] \\]

Sekarang ubah weight matrix:

\\[ W_B= \begin{bmatrix} 1&0\\\ 0&1\\\ 0&1\\\ 0&1 \end{bmatrix} \\]

Hasil:

\\[ O_B=[1,9] \\]

Input tidak berubah, tetapi output berubah karena weight matrix berbeda.

Ini menunjukkan bahwa \\(W_O\\) menentukan bagaimana informasi input dikombinasikan.

### **7.6. Contoh Implementasi PyTorch**

Berikut implementasi sederhana Output Projection:

```
import torchimport torch.nn as nn# Configurationbatch_size = 2seq_length = 10d_model = 512num_heads = 8d_head = d_model // num_heads# Simulated attention headsheads = [    torch.randn(batch_size, seq_length, d_head)    for _ in range(num_heads)]# Concatenationconcat = torch.cat(heads, dim=-1)print("Concatenated:", concat.shape)# Output Projectionoutput_projection = nn.Linear(    d_model,    d_model,    bias=True)output = output_projection(concat)print("Output:", output.shape)
```

Output:

```
Concatenated: torch.Size([2, 10, 512])
Output:       torch.Size([2, 10, 512])
```

Penjelasan:

- `torch.cat()` menggabungkan hasil seluruh head pada dimensi terakhir.
- `nn.Linear()` membuat weight matrix dan bias.
- Linear layer melakukan transformasi untuk setiap token.
- Batch dan sequence length tetap dipertahankan.

Catatan: Ini merupakan simulasi bagian Output Projection, bukan implementasi lengkap Multi-Head Attention.

### **7.7. Penerapan pada Prediksi Harga Saham**

Dalam konteks Time-Series Transformer, Output Projection juga mempunyai peranan penting.

Misalnya input berupa 60 hari data OHLCV.

Setiap hari direpresentasikan menggunakan hidden dimension 256.

\\[ X\in\mathbb{R}^{60\times256} \\]

Misalkan Transformer menggunakan delapan Attention Heads:

\\[ h=8,\quad d_v=32 \\]

Setiap head menghasilkan:

\\[ H_i\in\mathbb{R}^{60\times32} \\]

Setelah concatenation:

\\[ C\in\mathbb{R}^{60\times256} \\]

Setelah Output Projection:

\\[ O\in\mathbb{R}^{60\times256} \\]

Representasi tersebut dapat diteruskan ke Transformer Block berikutnya.

Setelah seluruh Transformer selesai, model dapat menggunakan Prediction Head untuk menghasilkan prediksi OHLC.

Misalnya:

\\[ W\_{\text{pred}}\in\mathbb{R}^{256\times40} \\]

Jika model memprediksi empat variabel OHLC selama sepuluh hari:

\\[ 10\times4=40 \\]

Maka hasilnya dapat di-reshape menjadi:

\\[ \hat{Y}\in\mathbb{R}^{10\times4} \\]

Penting: \\(W_O\\) bukan matrix yang langsung menghasilkan prediksi OHLC. Matrix tersebut menggabungkan informasi Attention Heads. Prediction Head mempunyai fungsi berbeda.

## **8. Summary and Key Takeaways**

### **8.1. Ringkasan Konsep**

Output Projection adalah transformasi linear yang menggunakan learned weight matrix untuk mengubah representasi internal menjadi representasi output.

Dalam Multi-Head Attention, prosesnya:

\\[ \boxed{ O=\operatorname{Concat}(H_1,\ldots,H_h)W_O } \\]

Proses tersebut mempunyai tiga tahap utama:

1. Setiap Attention Head menghasilkan representasi berdasarkan hasil Attention.
2. Concatenation menggabungkan semua representasi head.
3. Output Projection mempelajari kombinasi informasi dan menghasilkan representasi akhir.

### **8.2. Hal-Hal Penting yang Harus Dipahami**

| No. | Prinsip                | Penjelasan                                                                   |
| --- | ---------------------- | ---------------------------------------------------------------------------- |
| 1   | Learned transformation | \\(W_O\\) dipelajari melalui training                                        |
| 2   | Head integration       | Menggabungkan informasi dari berbagai Attention Heads                        |
| 3   | Dimension mapping      | Mengubah dimensi concatenated representation                                 |
| 4   | Shared parameters      | Matrix yang sama digunakan untuk semua posisi token dalam layer              |
| 5   | Backpropagation        | Gradient diteruskan melalui Output Projection                                |
| 6   | Residual connection    | Output projection menjadi bagian dari hasil Attention Sublayer               |
| 7   | Linear operation       | Tidak otomatis mengandung activation function                                |
| 8   | Multiple applications  | Digunakan pada Attention, FFN, dan Language Model Head dengan tujuan berbeda |

### **8.3. Hubungan Antar-Komponen Transformer**

Untuk memahami keseluruhan Transformer, perhatikan hubungan berikut:

```
flowchart TD
    A["Input Embedding"] --> B["Q, K, V Projection"]
    B --> C["Scaled Dot-Product Attention"]
    C --> D["Multiple Attention Heads"]
    D --> E["Concatenation"]
    E --> F["Attention Output Projection W_O"]
    F --> G["Residual + Normalization"]
    G --> H["Feed-Forward Network"]
    H --> I["FFN Output Projection W_2"]
    I --> J["Residual + Normalization"]
    J --> K["Next Transformer Block"]
    K --> L["Final Hidden Representation"]
    L --> M["Vocabulary / Prediction Head"]
```

### **8.4. Kesimpulan Akademis**

Ada tiga hal yang paling penting untuk diingat:

**Pertama:** Concatenation hanya menggabungkan representasi, sedangkan Output Projection mempelajari bagaimana representasi tersebut dikombinasikan.

**Kedua:** Output Projection bukan sekadar mekanisme untuk mengembalikan dimensi. Ia juga merupakan parameter pembelajaran yang memungkinkan model membentuk representasi gabungan dari berbagai Attention Heads.

**Ketiga:** Output Projection pada Attention, FFN, dan Language Model Head menggunakan prinsip matematis yang serupa, tetapi mempunyai fungsi arsitektural yang berbeda.

## **9. Quick Reference Card (Cheatsheet)**

# **OUTPUT PROJECTION**

TRANSFORMER ARCHITECTURE · QUICK REFERENCE

**1. Definisi**

Learned linear transformation untuk memetakan input representation ke output representation.

**2. Persamaan utama**

\\[ O=CW_O+b_O \\]

**3. Multi-Head Attention**

\\[ O=\operatorname{Concat}(H_1,\ldots,H_h)W_O \\]

**4. Dimensi**

\\[ C\in\mathbb{R}^{T\times hd_v} \\]

\\[ W_O\in\mathbb{R}^{hd_v\times d\_{\text{model}}} \\]

\\[ O\in\mathbb{R}^{T\times d\_{\text{model}}} \\]

**5. Parameter count**

\\[ N=hd_vd\_{\text{model}}+d\_{\text{model}} \\]

(Dengan bias.)

**6. Computational complexity**

\\[ O(Thd_vd\_{\text{model}}) \\]

**7. Gradient**

\\[ \frac{\partial L}{\partial W_O} = C^T\frac{\partial L}{\partial O} \\]

**8. Terminologi**

| Istilah                 | Fungsi                          |
| ----------------------- | ------------------------------- |
| \\(W_Q\\)               | Query Projection                |
| \\(W_K\\)               | Key Projection                  |
| \\(W_V\\)               | Value Projection                |
| \\(W_O\\)               | Attention Output Projection     |
| \\(W_1\\)               | FFN Expansion                   |
| \\(W_2\\)               | FFN Output Projection           |
| \\(W\_{\text{vocab}}\\) | Vocabulary Projection           |
| Concat                  | Menggabungkan head              |
| Logits                  | Skor sebelum Softmax            |
| Bias                    | Parameter tambahan linear layer |

**9. Prinsip utama**

```
Attention Heads
      ↓
Concatenation
      ↓
Output Projection
      ↓
Combined Representation
      ↓
Next Sublayer
```

## **10. Knowledge Assessment**

Cobalah menjawab pertanyaan berikut sebelum membaca bagian jawaban.

**Pertanyaan 1 — Conceptual**

Apa perbedaan fundamental antara Concatenation dan Output Projection? Mengapa Transformer tidak cukup hanya menggunakan Concatenation?

**Pertanyaan 2 — Dimensional Analysis**

Sebuah Transformer mempunyai konfigurasi:

- \\(d\_{\text{model}}=768\\)
- \\(h=12\\)
- \\(d_v=64\\)
- Sequence length = 100

Tentukan:

1. Dimensi output setiap Attention Head.
2. Dimensi hasil Concatenation.
3. Dimensi matrix \\(W_O\\).
4. Dimensi output setelah Output Projection.

**Pertanyaan 3 — Numerical**

Diketahui:

\\[ C=[2,1,3] \\]

\\[ W_O= \begin{bmatrix} 1&2\\\ 0&1\\\ 2&0 \end{bmatrix} \\]

Hitung:

\\[ O=CW_O \\]

**Pertanyaan 4 — Analytical**

Mengapa perubahan nilai \\(W_O\\) dapat mengubah hasil Multi-Head Attention meskipun hasil Attention Heads tidak berubah?

Jelaskan hubungan antara \\(W_O\\), training, dan backpropagation.

**Pertanyaan 5 — Architecture**

Jelaskan perbedaan fungsi ketiga matrix berikut:

- \\(W_O\\)
- \\(W_2\\)
- \\(W\_{\text{vocab}}\\)

Mengapa ketiganya tidak boleh dianggap mempunyai fungsi yang sama meskipun semuanya menggunakan Linear Transformation?

## **11. Assessment Answers and Explanations**

### **Jawaban 1 — Concatenation vs Output Projection**

**Concatenation** menggabungkan beberapa vector menjadi satu vector yang lebih besar.

Contoh:

\\[ [1,2]+[3,4] \\]

Dalam konteks concatenation:

\\[ [1,2,3,4] \\]

Sedangkan Output Projection melakukan transformasi linear:

\\[ O=CW_O \\]

Perbedaan fundamental:

- Concatenation tidak mempelajari bobot kombinasi.
- Output Projection mempunyai weight matrix yang dipelajari.
- Output Projection memungkinkan setiap elemen output dipengaruhi oleh elemen-elemen dari berbagai head.

Jadi, Concatenation mengumpulkan informasi, sedangkan Output Projection mempelajari cara mengolah informasi tersebut menjadi representasi baru.

### **Jawaban 2 — Dimensional Analysis**

Diketahui:

\\[ d\_{\text{model}}=768 \\]

\\[ h=12 \\]

\\[ d_v=64 \\]

\\[ T=100 \\]

**1. Dimensi setiap Attention Head**

\\[ H_i\in\mathbb{R}^{100\times64} \\]

**2. Dimensi Concatenation**

\\[ d_C=h\times d_v \\]

\\[ =12\times64=768 \\]

Sehingga:

\\[ C\in\mathbb{R}^{100\times768} \\]

**3. Dimensi&#x20;**\\(W_O\\)

\\[ W_O\in\mathbb{R}^{768\times768} \\]

**4. Dimensi output**

\\[ O=CW_O \\]

\\[ O\in\mathbb{R}^{100\times768} \\]

Kesimpulan: Output Projection mempertahankan dimensi model, tetapi mengubah nilai representasinya.

### **Jawaban 3 — Numerical**

Diketahui:

\\[ C=[2,1,3] \\]

\\[ W_O= \begin{bmatrix} 1&2\\\ 0&1\\\ 2&0 \end{bmatrix} \\]

Perkalian:

\\[ O= \begin{bmatrix} 2&1&3 \end{bmatrix} \begin{bmatrix} 1&2\\\ 0&1\\\ 2&0 \end{bmatrix} \\]

Elemen pertama:

\\[ o_1=(2\times1)+(1\times0)+(3\times2) \\]

\\[ o_1=2+0+6=8 \\]

Elemen kedua:

\\[ o_2=(2\times2)+(1\times1)+(3\times0) \\]

\\[ o_2=4+1+0=5 \\]

Hasil:

\\[ \boxed{O=[8,5]} \\]

Dimensi berubah dari tiga elemen menjadi dua elemen.

### **Jawaban 4 — Analytical**

Output Projection menggunakan matrix \\(W_O\\) untuk mengombinasikan seluruh elemen input.

Persamaan:

\\[ O=CW_O \\]

Jika \\(W_O\\) berubah, kombinasi berbobot juga berubah.

Dalam training:

1. Attention Heads menghasilkan \\(C\\).
2. Output Projection menghasilkan \\(O\\).
3. Model menghitung Loss.
4. Backpropagation menghitung gradient.
5. Optimizer memperbarui \\(W_O\\).
6. Proses diulang sampai model memperoleh parameter yang sesuai dengan objective training.

Gradient:

\\[ \frac{\partial L}{\partial W_O} = C^T\frac{\partial L}{\partial O} \\]

Artinya, Output Projection merupakan bagian dari parameter yang dipelajari model melalui training.

### **Jawaban 5 — Architecture**

| Matrix                  | Fungsi                                                   |
| ----------------------- | -------------------------------------------------------- |
| \\(W_O\\)               | Menggabungkan hasil Multi-Head Attention                 |
| \\(W_2\\)               | Mengembalikan dimensi intermediate FFN ke dimensi model  |
| \\(W\_{\text{vocab}}\\) | Mengubah hidden representation menjadi vocabulary logits |

Contohnya:

\\(W_O\\)

Input berasal dari Concatenation seluruh Attention Heads.

\\[ O=CW_O \\]

\\(W_2\\)

Input berasal dari hasil activation pada FFN.

\\[ Y=\operatorname{Activation}(XW_1+b_1)W_2+b_2 \\]

\\(W\_{\text{vocab}}\\)

Input berasal dari final hidden representation.

\\[ Z=HW\_{\text{vocab}}+b\_{\text{vocab}} \\]

Kemudian:

\\[ P=\operatorname{Softmax}(Z) \\]

Ketiganya berbeda karena posisi, input, tujuan, dan output yang dihasilkan berbeda.

## **12. References and Further Reading**

Referensi berikut digunakan sebagai landasan teknis dan akademis.

### **12.1. Original Research Papers**

1\. **Vaswani, A., et al. (2017).** *Attention Is All You Need.*

Paper original yang memperkenalkan arsitektur Transformer dan formulasi Multi-Head Attention, termasuk Output Projection \\(W^O\\).

[NeurIPS – Attention Is All You Need](https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need?utm_source=chatgpt.com)

### **12.2. Technical Implementation and Educational References**

2. **Harvard NLP – The Annotated Transformer.**

   Implementasi dan penjelasan teknis Transformer menggunakan PyTorch. Berguna untuk memahami proses Concatenation dan Linear Output Projection dalam implementasi nyata.

   [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/?utm_source=chatgpt.com)
3. **Stanford University – Transformer Lecture Materials.**

   Materi akademis tentang Multi-Head Attention, representasi vector, dan projection matrix.

   [Stanford CS230 – Transformers](https://cs230.stanford.edu/?utm_source=chatgpt.com)

### **12.3. Mathematical Foundation**

4\. **Gilbert Strang – Introduction to Linear Algebra.**

Referensi untuk memahami matrix multiplication, linear transformations, basis, dan proyeksi dalam aljabar linear.

[MIT OpenCourseWare – Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/?utm_source=chatgpt.com)

### **12.4. Documentation Standard**

5\. **Open Knowledge Format (OKF), Version 0.3.**

Digunakan sebagai acuan struktur metadata, provenance, trust, lifecycle, dan organisasi dokumen.

[OKF Official Specification](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md?utm_source=chatgpt.com)

## **13. Dokumentasi dan Kesesuaian Open Knowledge Format**

**Catatan standar:** Repository yang diminta saat ini mendokumentasikan OKF versi 0.3. OKF bukan sekadar template Markdown dengan YAML frontmatter. Standar tersebut mendefinisikan struktur Knowledge Bundle, Concept Documents, metadata, provenance, trust, lifecycle, serta hubungan antar-dokumen.[^okf]

Catatan implementasi:

- `type` merupakan field wajib OKF.
- `title`, `description`, `tags`, dan `sources` digunakan sebagai metadata dokumen.
- `sources` mencatat asal materi dan mendukung atribusi klaim melalui footnotes.
- Body menggunakan Markdown dengan tabel dan code blocks.
- Mermaid dan WikiLinks merupakan fasilitas kompatibilitas Obsidian, bukan persyaratan inti OKF.
- `status`, `generated`, dan `verified` tidak wajib ditambahkan jika informasi yang diperlukan belum tersedia.

**Batasan verifikasi:** Struktur metadata dan organisasi dokumen telah disesuaikan dengan spesifikasi OKF v0.3. Namun, dokumen ini belum menjalani validasi otomatis menggunakan validator OKF. Karena itu, kesesuaian struktural tidak boleh disamakan dengan sertifikasi hasil validasi.

Contoh atribusi sumber sesuai mekanisme OKF:

[^attention]\: Vaswani et al. (2017), *Attention Is All You Need*, bagian 3.2.2, Multi-Head Attention. Sumber: [NeurIPS](https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need?utm_source=chatgpt.com).\
[^okf]\: Open Knowledge Format v0.3, khususnya bagian 3–5 tentang bundle structure, concept documents, provenance, trust, dan lifecycle. Sumber: [OKF Specification](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md?utm_source=chatgpt.com).

**Akhir materi — Output Projection dalam Complete Transformer Architecture.**

Materi lanjutan yang secara konseptual paling tepat dipelajari setelah ini adalah **Feed-Forward Network (FFN) dan mekanisme Output Projection&#x20;**\\(W_2\\), karena keduanya memperlihatkan bagaimana Transformer mengolah representasi Attention menjadi representasi fitur yang lebih kaya.