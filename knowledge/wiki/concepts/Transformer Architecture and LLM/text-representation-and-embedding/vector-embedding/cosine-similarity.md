---
id: okf:concept:transformer-llm:text-representation-and-embedding:vector-embedding:cosine-similarity
title: Cosine Similarity
description: Ukuran kemiripan arah antara dua vektor bukan nol dan penggunaannya pada vector embedding.
type: concept
status: draft
confidence: 0.5
tags: [ai, embedding, linear-algebra, information-retrieval]
status: draft
generated: { by: claude/sonnet-5.6, at: "2026-12-25T00:00:00Z" }
sources:
  - id: manning
    resource: https://nlp.stanford.edu/IR-book/html/htmledition/dot-products-1.html
    title: Manning, Raghavan, Schütze - Introduction to Information Retrieval (Dot products)
  - id: salton
    resource: https://doi.org/10.1145/361219.361220
    title: Salton, Wong, Yang - A Vector Space Model for Automatic Indexing (1975)
  - id: mikolov
    resource: https://arxiv.org/abs/1301.3781
    title: Mikolov et al. - Efficient Estimation of Word Representations in Vector Space (2013)
  - id: sbert
    resource: https://arxiv.org/abs/1908.10084
    title: Reimers, Gurevych - Sentence-BERT (2019)
  - id: simcse
    resource: https://arxiv.org/abs/2104.08821
    title: Gao, Yao, Chen - SimCSE (2021)
  - id: hnsw
    resource: https://arxiv.org/abs/1603.09320
    title: Malkov, Yashunin - Hierarchical Navigable Small World graphs
  - id: ethayarajh
    resource: https://arxiv.org/abs/1909.00512
    title: Ethayarajh - How Contextual are Contextualized Word Representations? (2019)
  - id: steck
    resource: https://arxiv.org/abs/2403.05440
    title: Steck, Ekanadham, Kallus - Is Cosine-Similarity of Embeddings Really About Similarity? (2024)
  - id: sklearn
    resource: https://scikit-learn.org/stable/modules/metrics.html
    title: scikit-learn User Guide - Pairwise metrics
  - id: okf
    resource: https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md
    title: Open Knowledge Format Specification v0.3
---


# Cosine Similarity

> Bab: [Vector Embedding](vector-embedding.md)

> [!abstract] Tujuan belajar
> Setelah mempelajari materi ini, Anda dapat menghitung cosine similarity, menjelaskan makna geometrisnya, membedakannya dari ukuran lain, menerapkannya pada pencarian berbasis embedding, dan mengenali batasannya.

**Daftar isi:** 1 Prasyarat · 2 Masalah dan motivasi · 3 Definisi · 4 Penjelasan teknis · 5 Formulasi matematis · 6 Diagram · 7 Contoh numerik · 8 Ringkasan · 9 Cheatsheet · 10 Soal · 11 Jawaban · Referensi

---

## 1. Pengetahuan Prasyarat dan Dasar

### 1.1 Vektor dan ruang vektor
**Vektor** adalah daftar bilangan berurutan, misalnya $\mathbf{a} = (3, 4) \in \mathbb{R}^2$. Secara geometris, vektor dapat dipandang sebagai panah dari titik asal (origin). Ia memiliki **arah (direction)** dan **panjang (magnitude)**. Cosine similarity hanya memperhatikan arah.

### 1.2 Dot product
Dot product (inner product) mengalikan komponen yang seletak lalu menjumlahkannya:

$$
\mathbf{a}\cdot\mathbf{b}=\sum_{i=1}^{d} a_i b_i
$$

Hasilnya satu bilangan (skalar). Nilainya dipengaruhi oleh arah **dan** panjang kedua vektor.

### 1.3 L2 norm
Panjang Euclidean sebuah vektor:

$$
\lVert\mathbf{a}\rVert=\sqrt{\sum_{i=1}^{d}a_i^2}=\sqrt{\mathbf{a}\cdot\mathbf{a}}
$$

### 1.4 Unit vector dan L2 normalization
$$
\hat{\mathbf{a}}=\frac{\mathbf{a}}{\lVert\mathbf{a}\rVert},\qquad \lVert\hat{\mathbf{a}}\rVert=1,\qquad \mathbf{a}\neq\mathbf{0}
$$

Normalisasi membuang informasi panjang dan mempertahankan arah.

### 1.5 Fungsi cosinus

| Sudut $\theta$ | $\cos\theta$ | Arti geometris |
| --- | --- | --- |
| $0^\circ$ | $1$ | Searah |
| $60^\circ$ | $0{,}5$ | Membentuk sudut lancip |
| $90^\circ$ | $0$ | Tegak lurus (orthogonal) |
| $180^\circ$ | $-1$ | Berlawanan arah |

Pada rentang $[0^\circ,180^\circ]$, cosinus selalu menurun. Jadi **sudut makin kecil berarti cosinus makin besar**.

### 1.6 Keterkaitan dengan topik
Model embedding mengubah objek menjadi vektor. Dot product dan norm adalah bahan untuk menghitung sudut antar-vektor, dan sudut itulah yang dipakai sebagai proksi kemiripan.

---

## 2. Rumusan Masalah dan Motivasi

### 2.1 Masalah
Komputer perlu menjawab pertanyaan "seberapa mirip objek X dengan objek Y?" secara numerik dan efisien. Contohnya, dokumen mana yang paling relevan dengan sebuah query.

### 2.2 Keterbatasan pendekatan konvensional

| Pendekatan | Cara kerja | Keterbatasan |
| --- | --- | --- |
| Exact keyword matching | Mencocokkan string | Tidak mengenali sinonim; tidak memberi gradasi kemiripan yang kaya |
| Dot product mentah | $\mathbf{a}\cdot\mathbf{b}$ | Vektor yang panjang bisa menang walau arahnya kurang cocok |
| Euclidean distance | Jarak antar-ujung vektor | Dua dokumen dengan proporsi kata sama tetapi panjang berbeda dianggap jauh |

Masalah panjang dokumen adalah motivasi klasik dalam **Vector Space Model**: cosine similarity menormalisasi pengaruh panjang vektor.[^manning][^salton]

### 2.3 Intuisi
Dokumen A berisi "data" 2 kali dan "model" 1 kali. Dokumen B adalah A yang disalin 10 kali, sehingga berisi 20 dan 10. Topiknya sama. Jarak Euclidean keduanya besar, tetapi sudutnya $0^\circ$.

### 2.4 Aplikasi nyata
- **Semantic search** dan **Retrieval-Augmented Generation (RAG)**: mencari potongan teks yang paling dekat dengan query.
- **Recommender system**: mencari item yang mirip.
- **Clustering dan deduplikasi** teks atau gambar.
- **Semantic textual similarity**, misalnya dengan Sentence-BERT.[^sbert]
- **Representation learning** berbasis contrastive loss.[^simcse]

---

## 3. Definisi dan Konsep Inti

> [!important] Definisi
> **Cosine similarity** antara dua vektor bukan nol $\mathbf{a},\mathbf{b}\in\mathbb{R}^d$ adalah cosinus sudut di antara keduanya, setara dengan dot product dari kedua vektor yang sudah dinormalisasi.

### 3.1 Terminologi
- **Similarity**: makin besar nilainya, makin mirip.
- **Distance / dissimilarity**: makin kecil nilainya, makin mirip.
- **Cosine distance**: $1-\text{cosine similarity}$.
- **Angular distance**: sudut $\theta$ itu sendiri, sering dibagi $\pi$.
- **Nearest neighbor search**: mencari vektor dengan similarity tertinggi (atau distance terkecil).

### 3.2 Konsep yang sering tertukar

| Klaim keliru | Penjelasan yang benar |
| --- | --- |
| "Cosine similarity adalah persentase kemiripan" | Nilai 0,8 **bukan** berarti 80% mirip atau probabilitas 0,8 |
| "Rentangnya selalu 0 sampai 1" | Secara umum $[-1,1]$. Rentang $[0,1]$ hanya berlaku jika semua komponen non-negatif, misalnya TF-IDF |
| "Nilai $-1$ berarti antonim" | Artinya arah vektor berlawanan. Makna linguistiknya bergantung pada model |
| "Nilai $0$ berarti pasti tidak berhubungan" | Artinya orthogonal dalam ruang representasi tersebut |
| "Cosine distance adalah metric" | Tidak. Ia dapat melanggar triangle inequality (lihat 5.6) |
| "Cosine sama dengan Pearson correlation" | Sama hanya jika kedua vektor sudah mean-centered |

---

## 4. Penjelasan Teknis Mendetail

### 4.1 Alur kerja dasar
1. **Encoding**: model embedding mengubah objek menjadi vektor berdimensi $d$.
2. **Normalisasi**: setiap vektor dibagi dengan norm-nya.
3. **Scoring**: hitung dot product antar-vektor ternormalisasi.
4. **Ranking**: urutkan skor dari yang terbesar.
5. **Keputusan**: ambil top-$k$ atau terapkan threshold.

> [!warning] Konsistensi ruang embedding
> Query dan dokumen harus berasal dari model (atau pasangan encoder) yang dirancang untuk berbagi ruang vektor yang sama. Membandingkan vektor dari dua model yang tidak diselaraskan tidak bermakna, meskipun dimensinya sama.

### 4.2 Dari mana "makna" berasal
Cosine similarity tidak memahami makna. Ia hanya mengukur sudut. Makna berasal dari **proses pelatihan**. Pada Word2Vec, kata yang muncul dalam konteks serupa cenderung memperoleh vektor yang berdekatan.[^mikolov] Pada contrastive learning, pasangan positif didorong agar cosine similarity-nya tinggi dan pasangan negatif agar rendah.[^simcse]

Akibatnya, "mirip" berarti mirip **menurut tujuan pelatihan model**. Kalimat "saya suka film ini" dan "saya tidak suka film ini" bisa mendapat skor tinggi karena topik dan strukturnya sama.

### 4.3 Komputasi skala besar
Simpan vektor yang sudah dinormalisasi. Untuk matriks dokumen $\hat{X}\in\mathbb{R}^{n\times d}$ dan query $\hat{Q}\in\mathbb{R}^{m\times d}$:

$$
S=\hat{Q}\,\hat{X}^{\top},\qquad S\in\mathbb{R}^{m\times n},\qquad S_{jk}=\cos(\mathbf{q}_j,\mathbf{x}_k)
$$

- Satu pasangan: $O(d)$.
- Pencarian exact satu query: $O(nd)$, ditambah biaya memilih top-$k$.
- Untuk $n$ besar, dipakai **Approximate Nearest Neighbor (ANN)** seperti HNSW, yang menukar sedikit akurasi (recall) dengan kecepatan.[^hnsw]

### 4.4 Implementasi

```python
import numpy as np

def l2_normalize(X):
    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity tidak terdefinisi untuk vektor nol")
    return X / norms

def top_k(query, docs, k=3):
    scores = l2_normalize(docs) @ l2_normalize(query)
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]
```

Library seperti scikit-learn menyediakan `cosine_similarity` untuk matriks dense maupun sparse.[^sklearn] Penanganan vektor nol berbeda antar-library, jadi periksa dokumentasinya.

### 4.5 Topik lanjutan

**a. Dimensi tinggi.** Untuk dua unit vector acak yang independen dan terdistribusi seragam pada sphere di $\mathbb{R}^d$, rata-rata cosinusnya $0$ dan variansinya $1/d$. Pada $d=768$, simpangan bakunya sekitar $0{,}036$. Embedding hasil pelatihan **tidak** terdistribusi acak seragam, jadi angka ini hanya pembanding teoretis.

**b. Anisotropy.** Embedding kontekstual dapat mengumpul pada arah tertentu, sehingga pasangan acak pun memiliki cosine yang relatif tinggi.[^ethayarajh] Karena itu threshold harus dikalibrasi pada data validasi untuk setiap model.

**c. Arbitrariness pada model tertentu.** Steck et al. menunjukkan secara analitis bahwa pada sebagian model matrix factorization linear dengan regularisasi, cosine similarity antar-embedding dapat bergantung pada penskalaan dimensi yang tidak ditentukan secara unik, walaupun dot product prediksinya tetap.[^steck] Temuan ini bukan berarti cosine similarity selalu salah. Pelajarannya: ukuran similarity sebaiknya sesuai dengan objective pelatihan (contoh di 7.5).

**d. Temperature.** Dalam contrastive loss, cosine dibagi parameter $\tau$ sebelum softmax:

$$
\ell_i=-\log\frac{\exp(\cos(\mathbf{h}_i,\mathbf{h}_i^{+})/\tau)}{\sum_{j=1}^{N}\exp(\cos(\mathbf{h}_i,\mathbf{h}_j^{+})/\tau)}
$$

$\mathbf{h}_i$ adalah embedding anchor, $\mathbf{h}_i^{+}$ pasangan positifnya, $N$ ukuran batch, dan $\tau>0$ temperature. Nilai $\tau$ yang kecil mempertajam distribusi softmax. Karena cosine terbatas pada $[-1,1]$, $\tau$ membantu memperlebar rentang logit.[^simcse]

### 4.6 Asumsi, kelebihan, dan kekurangan

**Asumsi:** vektor tidak nol, berada dalam ruang yang sama, dan **arah** membawa informasi yang relevan.

| Kelebihan | Kekurangan |
| --- | --- |
| Tidak terpengaruh penskalaan positif | Membuang informasi magnitude, yang kadang bermakna (misalnya popularitas item) |
| Rentang terbatas $[-1,1]$ | Skor tidak otomatis terkalibrasi |
| Efisien, cocok untuk sparse vector | Tidak terdefinisi untuk vektor nol |
| Mudah dipakai dengan vector database | Bergantung sepenuhnya pada kualitas embedding |

---

## 5. Formulasi Matematis

### 5.1 Tabel simbol

| Simbol | Arti |
| --- | --- |
| $\mathbf{a},\mathbf{b}$ | Vektor yang dibandingkan |
| $a_i,b_i$ | Komponen ke-$i$ |
| $d$ | Jumlah dimensi |
| $\lVert\cdot\rVert$ | L2 norm |
| $\hat{\mathbf{a}}$ | Unit vector dari $\mathbf{a}$ |
| $\theta$ | Sudut antara $\mathbf{a}$ dan $\mathbf{b}$, $0\le\theta\le\pi$ |
| $D_C$ | Cosine distance |
| $D_\theta$ | Angular distance ternormalisasi |

### 5.2 Persamaan utama

$$
\cos(\mathbf{a},\mathbf{b})=\cos\theta=\frac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert}=\frac{\sum_{i=1}^{d}a_ib_i}{\sqrt{\sum_{i=1}^{d}a_i^2}\sqrt{\sum_{i=1}^{d}b_i^2}}
$$

- **Cara membaca:** "cosine similarity a dan b sama dengan dot product a dan b dibagi hasil kali norm a dan norm b."
- **Hubungan variabel:** pembilang mengukur kesearahan yang masih tercampur panjang; penyebut menghapus pengaruh panjang.
- **Syarat:** $\mathbf{a}\neq\mathbf{0}$ dan $\mathbf{b}\neq\mathbf{0}$, pada ruang Euclidean real.
- **Peran:** fungsi skor untuk membandingkan embedding.

### 5.3 Penurunan dari law of cosines
Pada segitiga dengan sisi $\mathbf{a}$, $\mathbf{b}$, dan $\mathbf{a}-\mathbf{b}$:

$$
\lVert\mathbf{a}-\mathbf{b}\rVert^2=\lVert\mathbf{a}\rVert^2+\lVert\mathbf{b}\rVert^2-2\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta
$$

Ruas kiri juga dapat diuraikan:

$$
\lVert\mathbf{a}-\mathbf{b}\rVert^2=\lVert\mathbf{a}\rVert^2+\lVert\mathbf{b}\rVert^2-2\,\mathbf{a}\cdot\mathbf{b}
$$

Menyamakan keduanya menghasilkan $\mathbf{a}\cdot\mathbf{b}=\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$. Semua simbol sesuai tabel 5.1.

### 5.4 Batas nilai
Berdasarkan **Cauchy-Schwarz inequality**:

$$
\lvert\mathbf{a}\cdot\mathbf{b}\rvert\le\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert\;\Rightarrow\;-1\le\cos(\mathbf{a},\mathbf{b})\le1
$$

Dibaca: "nilai mutlak dot product tidak melebihi hasil kali kedua norm." Kesamaan terjadi jika satu vektor adalah kelipatan vektor lainnya.

### 5.5 Sifat penting
- **Symmetry:** $\cos(\mathbf{a},\mathbf{b})=\cos(\mathbf{b},\mathbf{a})$.
- **Scale invariance:** untuk skalar $\alpha,\beta\neq0$,

$$
\cos(\alpha\mathbf{a},\beta\mathbf{b})=\operatorname{sign}(\alpha\beta)\,\cos(\mathbf{a},\mathbf{b})
$$

  Dibaca: "penskalaan hanya dapat mengubah tanda, tidak mengubah besar nilai." $\operatorname{sign}$ bernilai $+1$ atau $-1$.
- **Tidak translation invariant:** menambahkan vektor yang sama ke $\mathbf{a}$ dan $\mathbf{b}$ umumnya mengubah hasil.

### 5.6 Cosine distance dan angular distance

$$
D_C(\mathbf{a},\mathbf{b})=1-\cos(\mathbf{a},\mathbf{b}),\qquad D_C\in[0,2]
$$

Dibaca: "cosine distance sama dengan satu dikurangi cosine similarity." Intuisinya membalik skor kemiripan menjadi ukuran ketidakmiripan.

**Bukan metric.** Ambil $\mathbf{x}=(1,0)$, $\mathbf{y}=(1,1)$, $\mathbf{z}=(0,1)$. Diperoleh $D_C(\mathbf{x},\mathbf{z})=1$, sedangkan $D_C(\mathbf{x},\mathbf{y})+D_C(\mathbf{y},\mathbf{z})\approx0{,}586$. Triangle inequality dilanggar.

$$
D_\theta(\mathbf{a},\mathbf{b})=\frac{\arccos\big(\cos(\mathbf{a},\mathbf{b})\big)}{\pi},\qquad D_\theta\in[0,1]
$$

Dibaca: "arc cosinus dari cosine similarity, dibagi pi." $D_\theta$ adalah metric pada unit vector (arah). Pada vektor mentah, dua vektor yang searah berjarak nol walaupun tidak identik.

### 5.7 Hubungan dengan Euclidean distance

$$
\lVert\hat{\mathbf{a}}-\hat{\mathbf{b}}\rVert^2=2\big(1-\cos(\mathbf{a},\mathbf{b})\big)
$$

Dibaca: "kuadrat jarak Euclidean antar-unit vector sama dengan dua kali cosine distance." Berlaku **hanya** setelah L2 normalization. Konsekuensinya, pada vektor ternormalisasi, ranking menurut cosine similarity (menurun), dot product (menurun), dan Euclidean distance (menaik) identik.

### 5.8 Gradient (dipakai saat pelatihan)

$$
\nabla_{\mathbf{a}}\cos(\mathbf{a},\mathbf{b})=\frac{\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert}-\cos(\mathbf{a},\mathbf{b})\,\frac{\mathbf{a}}{\lVert\mathbf{a}\rVert^2}
$$

- **Simbol:** $\nabla_{\mathbf{a}}$ adalah gradient terhadap $\mathbf{a}$.
- **Cara membaca:** "gradient cosine terhadap a sama dengan b per hasil kali norm, dikurangi cosine kali a per norm a kuadrat."
- **Intuisi:** gradient selalu tegak lurus terhadap $\mathbf{a}$, sehingga langkah kecil terutama memutar arah vektor.
- **Syarat:** kedua vektor tidak nol.

### 5.9 Hubungan dengan Pearson correlation

$$
r(\mathbf{a},\mathbf{b})=\cos(\mathbf{a}-\bar a\mathbf{1},\;\mathbf{b}-\bar b\mathbf{1})
$$

Dibaca: "korelasi Pearson adalah cosine similarity setelah setiap vektor dikurangi rata-ratanya." $\bar a$ dan $\bar b$ adalah rata-rata komponen, $\mathbf{1}$ vektor berisi angka satu. Syarat: kedua vektor tidak konstan.

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Ilustrasi sudut

```text
       ^
       |        b
       |      /
       |    /        a
       |  /     __--
       |/ θ __--
       +--------------------->
```

Makin sempit $\theta$, makin besar $\cos\theta$. Memanjangkan panah $\mathbf{a}$ atau $\mathbf{b}$ tidak mengubah $\theta$.

### 6.2 Alur perhitungan

```mermaid
flowchart LR
    A["Vektor a"] --> D["Dot product"]
    B["Vektor b"] --> D
    A --> NA["Norm a"]
    B --> NB["Norm b"]
    NA --> M["Kalikan kedua norm"]
    NB --> M
    D --> Q["Bagi"]
    M --> Q
    Q --> S["Cosine similarity"]
```

Jalur dot product membentuk pembilang. Jalur norm membentuk penyebut.

### 6.3 Arsitektur semantic search

```mermaid
flowchart TB
    subgraph OFF["Offline indexing"]
        DOC["Dokumen"] --> CH["Chunking"] --> E1["Embedding model"] --> N1["L2 normalization"] --> IDX[("Vector index")]
    end
    subgraph ON["Online query"]
        Q["Query"] --> E2["Embedding model yang sama"] --> N2["L2 normalization"]
    end
    N2 --> SEARCH["Pencarian top-k"]
    IDX --> SEARCH
    SEARCH --> OUT["Hasil terurut"]
```

Tahap offline dilakukan sekali per dokumen. Tahap online hanya meng-encode query, lalu mencari di index.

### 6.4 Interaksi saat query

```mermaid
sequenceDiagram
    actor U as Pengguna
    participant A as Aplikasi
    participant M as Embedding model
    participant V as Vector index
    U->>A: Kirim query
    A->>M: Encode query
    M-->>A: Vektor query
    A->>V: Minta top-k
    V-->>A: ID dokumen dan skor
    A-->>U: Tampilkan hasil
```

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Angka embedding di bawah ini **ilustratif**, dibuat agar mudah dihitung, bukan keluaran model nyata.

### 7.1 Contoh dasar 2D
$\mathbf{a}=(3,4)$, $\mathbf{b}=(4,3)$.

1. $\mathbf{a}\cdot\mathbf{b}=3(4)+4(3)=24$
2. $\lVert\mathbf{a}\rVert=\sqrt{9+16}=5$
3. $\lVert\mathbf{b}\rVert=\sqrt{16+9}=5$
4. $\cos=24/25=0{,}96$
5. $\theta=\arccos(0{,}96)\approx16{,}26^\circ$

Kedua vektor hampir searah. Jika $\mathbf{b}$ diganti $10\mathbf{b}$, hasilnya $240/(5\cdot50)=0{,}96$, tetap sama.

### 7.2 Nilai negatif
$\mathbf{a}=(1,2)$, $\mathbf{b}=(-2,-1)$: dot $=-4$, kedua norm $\sqrt5$, sehingga $\cos=-4/5=-0{,}8$. Arahnya cenderung berlawanan.

### 7.3 Semantic search: tiga ukuran, ranking berbeda
Query $\mathbf{q}=(2,1,0)$.

| Dokumen | Vektor | Dot | Norm | Cosine | Euclidean distance |
| --- | --- | --- | --- | --- | --- |
| D1 | $(4,2,0)$ | $10$ | $\sqrt{20}\approx4{,}472$ | $1{,}000$ | $\sqrt5\approx2{,}236$ |
| D2 | $(2,0,0)$ | $4$ | $2$ | $0{,}894$ | $1{,}000$ |
| D3 | $(6,0,6)$ | $12$ | $\sqrt{72}\approx8{,}485$ | $0{,}632$ | $\sqrt{53}\approx7{,}280$ |

Contoh perhitungan D3: $\lVert\mathbf{q}\rVert=\sqrt5\approx2{,}236$, lalu $12/(2{,}236\times8{,}485)\approx0{,}632$.

- **Cosine:** D1 > D2 > D3
- **Dot product:** D3 > D1 > D2
- **Euclidean (terdekat):** D2 > D1 > D3

D3 menang pada dot product karena panjangnya. D1 searah sempurna dengan query. Setelah semua vektor dinormalisasi, ketiga ukuran memberi urutan D1 > D2 > D3.

### 7.4 Dokumen bag-of-words
Vocabulary: (`data`, `model`, `resep`).

| Dokumen | Vektor frekuensi |
| --- | --- |
| A (artikel AI pendek) | $(2,1,0)$ |
| B (artikel AI panjang) | $(20,10,0)$ |
| C (artikel masak) | $(0,1,3)$ |

- $\cos(A,B)=50/(\sqrt5\cdot\sqrt{500})=50/50=1$
- $\cos(A,C)=1/(\sqrt5\cdot\sqrt{10})=1/\sqrt{50}\approx0{,}141$

A dan B memiliki proporsi kata identik. C hampir tidak berbagi topik.

### 7.5 Penskalaan dimensi (ilustrasi ide Steck et al.)
Item: $\mathbf{u}=(1,1)$, $\mathbf{v}=(1,0)$, sehingga $\cos\approx0{,}707$. Skalakan dimensi pertama item dengan $10$ dan dimensi pertama vektor user dengan $1/10$. Dot product user-item tidak berubah, tetapi item menjadi $(10,1)$ dan $(10,0)$:

$$
\cos=\frac{100}{\sqrt{101}\cdot10}\approx0{,}995
$$

Prediksi model sama, namun kemiripan antar-item berubah.[^steck] Ini contoh sederhana, bukan reproduksi eksperimen paper.

---

## 8. Ringkasan dan Poin Penting

- Cosine similarity mengukur **kesearahan**, bukan panjang.
- Rumusnya adalah dot product yang dinormalisasi oleh kedua norm.
- Rentang umumnya $[-1,1]$.
- Pada unit vector, cosine sama dengan dot product dan setara ranking-nya dengan Euclidean distance.
- Cosine distance bukan metric.
- Makna skor ditentukan oleh model embedding dan cara pelatihannya.
- Skor bukan probabilitas; threshold harus divalidasi.

**Keterhubungan konsep:** embedding menghasilkan vektor, normalisasi menyisakan arah, dot product mengukur kesearahan, dan ranking memakai skor tersebut untuk retrieval.

---

## 9. Quick Reference Card (Cheatsheet)

> [!tip] Inti
> Normalisasi dulu, lalu dot product.

| Konsep | Rumus atau arti |
| --- | --- |
| Dot product | $\sum_i a_ib_i$ |
| L2 norm | $\sqrt{\sum_i a_i^2}$ |
| Unit vector | $\mathbf{a}/\lVert\mathbf{a}\rVert$ |
| Cosine similarity | $\mathbf{a}\cdot\mathbf{b}/(\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert)$ |
| Cosine distance | $1-\cos$ |
| Angular distance | $\arccos(\cos)/\pi$ |
| Relasi Euclidean | $\lVert\hat{\mathbf{a}}-\hat{\mathbf{b}}\rVert^2=2(1-\cos)$ |

| Simbol atau parameter | Fungsi |
| --- | --- |
| $d$ | Dimensi embedding |
| $\theta$ | Sudut antar-vektor |
| $k$ | Jumlah hasil teratas yang diambil |
| Threshold | Batas skor untuk keputusan; bergantung pada model dan data |
| $\tau$ | Temperature pada contrastive loss |

**Algoritma:** encode → cek vektor nol → normalize → dot product → sort → top-$k$.

**Memilih ukuran:**

| Kondisi | Pilihan awal |
| --- | --- |
| Hanya arah yang penting | Cosine similarity |
| Magnitude bermakna, atau model dilatih dengan dot product | Dot product |
| Jarak absolut bermakna | Euclidean distance |

Selalu utamakan ukuran yang direkomendasikan oleh pembuat model.

---

## 10. Soal Evaluasi

1. **Konseptual.** Mengapa mengalikan sebuah vektor dokumen dengan $5$ tidak mengubah cosine similarity-nya terhadap query? Apa yang terjadi jika dikalikan $-5$?
2. **Numerik.** Untuk $\mathbf{a}=(1,2,2)$ dan $\mathbf{b}=(2,1,-2)$, hitung cosine similarity, cosine distance, dan sudutnya.
3. **Numerik-analitis.** Query $\mathbf{q}=(1,1)$, $\mathbf{x}=(5,0)$, $\mathbf{y}=(1,2)$. Bandingkan ranking menurut dot product dan cosine similarity, lalu jelaskan penyebab perbedaannya.
4. **Analitis.** Dua unit vector memiliki cosine similarity $0{,}5$. Berapa jarak Euclidean-nya? Apa implikasi hubungan ini untuk vector index yang hanya mendukung Euclidean distance?
5. **Analitis.** Sebuah tim memakai threshold $0{,}8$ untuk mendeteksi duplikat, lalu mengganti model embedding. Apakah threshold itu boleh dipertahankan? Jelaskan dan usulkan prosedurnya.

---

## 11. Jawaban dan Pembahasan

### Jawaban 1
Faktor $5$ muncul di pembilang dan juga di norm pada penyebut, sehingga saling menghapus. Dengan $-5$, dot product berganti tanda sedangkan norm memakai $\lvert-5\rvert=5$. Hasilnya berganti tanda.

### Jawaban 2
- Dot: $1(2)+2(1)+2(-2)=0$
- Norm: $\lVert\mathbf{a}\rVert=\sqrt9=3$, $\lVert\mathbf{b}\rVert=\sqrt9=3$
- $\cos=0/9=0$, $D_C=1$, $\theta=90^\circ$

Keduanya orthogonal, meskipun tidak ada komponen yang bernilai nol.

### Jawaban 3
- Dot: $\mathbf{q}\cdot\mathbf{x}=5$, $\mathbf{q}\cdot\mathbf{y}=3$, jadi $\mathbf{x}$ di atas $\mathbf{y}$.
- Cosine $\mathbf{x}$: $5/(\sqrt2\cdot5)\approx0{,}707$.
- Cosine $\mathbf{y}$: $3/(\sqrt2\cdot\sqrt5)\approx0{,}949$, jadi $\mathbf{y}$ di atas $\mathbf{x}$.

Dot product memberi keuntungan pada magnitude $\mathbf{x}$. Cosine hanya menilai arah, dan $\mathbf{y}$ lebih searah dengan query.

### Jawaban 4
$\lVert\hat{\mathbf{a}}-\hat{\mathbf{b}}\rVert=\sqrt{2(1-0{,}5)}=1$. Jika semua vektor dan query dinormalisasi, index Euclidean menghasilkan urutan tetangga yang sama dengan cosine similarity (untuk pencarian exact). Skornya dapat dikonversi dengan $\cos=1-\text{jarak}^2/2$.

### Jawaban 5
Tidak boleh langsung dipertahankan, karena distribusi skor berbeda antar-model. Prosedur yang disarankan:

1. Siapkan pasangan berlabel duplikat dan bukan duplikat.
2. Hitung skor dengan model baru.
3. Pilih threshold berdasarkan precision, recall, atau biaya kesalahan.
4. Uji pada data terpisah.
5. Hitung ulang seluruh embedding lama dengan model baru.

---

## Referensi dan Sumber

[^manning]: Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*, Cambridge University Press. [Bab Dot products](https://nlp.stanford.edu/IR-book/html/htmledition/dot-products-1.html)
[^salton]: Salton, G., Wong, A., & Yang, C. S. (1975). A vector space model for automatic indexing. *Communications of the ACM*. [DOI](https://doi.org/10.1145/361219.361220)
[^mikolov]: Mikolov, T. et al. (2013). Efficient Estimation of Word Representations in Vector Space. [arXiv](https://arxiv.org/abs/1301.3781)
[^sbert]: Reimers, N. & Gurevych, I. (2019). Sentence-BERT. [arXiv](https://arxiv.org/abs/1908.10084)
[^simcse]: Gao, T., Yao, X., & Chen, D. (2021). SimCSE. [arXiv](https://arxiv.org/abs/2104.08821)
[^hnsw]: Malkov, Y. A. & Yashunin, D. A. Efficient and robust approximate nearest neighbor search using HNSW graphs. [arXiv](https://arxiv.org/abs/1603.09320)
[^ethayarajh]: Ethayarajh, K. (2019). How Contextual are Contextualized Word Representations? [arXiv](https://arxiv.org/abs/1909.00512)
[^steck]: Steck, H., Ekanadham, C., & Kallus, N. (2024). Is Cosine-Similarity of Embeddings Really About Similarity? [arXiv](https://arxiv.org/abs/2403.05440)
[^sklearn]: scikit-learn. [Pairwise metrics, Affinities and Kernels](https://scikit-learn.org/stable/modules/metrics.html)

## Catatan Kepatuhan Format

Dokumen ini mengikuti struktur OKF v0.3.[^okf] Catatan batasannya:

- Body OKF adalah CommonMark dengan tabel dan footnote GFM. **LaTeX math, Mermaid rendering, dan callout** bergantung pada Obsidian; consumer OKF lain mungkin menampilkannya sebagai teks, code block, atau blockquote biasa.
- `[[WikiLinks]]` tidak diakui sebagai link oleh OKF, sehingga dipakai link Markdown standar yang juga didukung Obsidian.
- Status `draft` dan tidak adanya `verified` berarti isi belum ditinjau manusia.

[^okf]: [Open Knowledge Format Specification](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md)
