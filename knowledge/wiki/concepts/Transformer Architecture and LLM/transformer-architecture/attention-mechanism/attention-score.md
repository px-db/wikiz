---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-score
title: "Attention Score"
type: concept
status: active
confidence: 0.94
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - attention-score
  - compatibility-function
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:52:14Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Scaled Dot-Product Attention)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: depends_on
    note: Attention Score dihitung dengan mencocokkan vektor Query dan Key
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-weight
    type: relates_to
    note: Attention Score adalah logit mentah sebelum dinormalisasi softmax menjadi Attention Weight
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:dot-product-attention
    type: relates_to
    note: Dot-Product Attention menggunakan q^T k sebagai fungsi penghitung Attention Score
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: part_of
    note: Scaled Dot-Product Attention menskalakan Attention Score dengan 1/sqrt(d_k) sebelum softmax
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Attention Score

> [!ABSTRACT] Ringkasan Singkat
> **Attention Score** ($e_{ij}$) adalah nilai skalar riil tak ternormalisasi (*unnormalized compatibility logit*) yang mengukur seberapa cocok atau relevan suatu [[query-key-dan-value|Query ($\mathbf{q}_i$) dengan Key ($\mathbf{k}_j$)]] sebelum melalui tahap normalisasi [[softmax-function|Softmax]]. Sebagai keluaran dari **fungsi kecocokan (*compatibility / alignment function*)**, *Attention Score* dapat bernilai negatif, nol, maupun positif tanpa batas rentang, dan berfungsi menjadi masukan *logits* bagi pembentukan [[attention-weight|Attention Weight]] pada [[attention-matrix|Attention Matrix]].

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Attention Score** secara menyeluruh, pembaca perlu menguasai konsep dasar berikut:

1. **Vektor [[query-key-dan-value|Query ($\mathbf{q}_i$) dan Key ($\mathbf{k}_j$)]]**
   - $\mathbf{q}_i \in \mathbb{R}^{d_k}$ merepresentasikan kebutuhan informasi token target ke-$i$.
   - $\mathbf{k}_j \in \mathbb{R}^{d_k}$ merepresentasikan fitur pengenal token sumber ke-$j$.
   - Perhatikan bahwa vektor **Value ($\mathbf{v}_j$)** belum terlibat pada tahap penghitungan *Attention Score*.

2. **Fungsi Kesamaan (*Similarity*) dan *Logits***
   - Dalam *machine learning*, istilah *logit* merujuk pada skor mentah bernilai riil $(-\infty, +\infty)$ sebelum diubah menjadi probabilitas melalui fungsi *softmax* atau *sigmoid*.
   - Operasi dasar seperti *dot product* ($\mathbf{q}_i^\top \mathbf{k}_j$) menghasilkan ukuran keselarasan yang bersifat skalar.

3. **Tahapan [[scaled-dot-product-attention|Scaled Dot-Product Attention]]**
   - Pemahaman bahwa *attention* bekerja secara bertahap: pencocokan (*scoring*) $\to$ penskalaan (*scaling*) $\to$ penyaringan (*masking*) $\to$ normalisasi (*softmax*) $\to$ agregasi (*weighted sum*).

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Dalam sebuah sekuens sepanjang $n$ token, model harus menentukan token mana saja yang relevan bagi setiap token lainnya. Namun, sebelum bobot probabilitas dapat dihitung, model memerlukan **sebuah metrik kuantitatif awal** untuk membandingkan pasangan token $(i, j)$ secara independen dan terukur.

### Mengapa Tidak Langsung Menghasilkan Probabilitas?
- **Keterbatasan Normalisasi Langsung:** Menghasilkan probabilitas $\alpha_{ij} \in [0, 1]$ dengan $\sum_j \alpha_{ij} = 1$ secara langsung dari dua vektor $\mathbf{q}_i$ dan $\mathbf{k}_j$ sangat sulit karena nilai $\alpha_{ij}$ bergantung pada **seluruh** token lain dalam sekuens (konteks global penyebut).
- **Kebutuhan Komposabilitas (*Masking* & *Positional Bias*):** Dengan menghitung skor mentah $e_{ij}$ terlebih dahulu sebagai bilangan riil bebas:
  1. Model dapat menambahkan *bias* posisi relatif (seperti *ALiBi* atau *Relative Positional Bias*) secara aditif langsung ke $e_{ij}$.
  2. Model dapat memblokir posisi terlarang dengan menambahkan $-\infty$ ([[masking-mechanism|Masking Mechanism]]) sebelum normalisasi.
  3. Model dapat mengontrol ketajaman distribusi melalui *scaling* ($\frac{1}{\sqrt{d_k}}$) atau *temperature* ($\tau$).

---

## 3. Definisi dan Konsep Inti

**Attention Score** ($e_{ij}$, atau $S_{ij}$ dalam bentuk matriks) adalah keluaran skalar dari **fungsi kecocokan (*alignment / compatibility function*)** $f(\mathbf{q}_i, \mathbf{k}_j)$ yang memetakan pasangan vektor *Query* dan *Key* ke bilangan riil $(-\infty, +\infty)$:

$$e_{ij} = f(\mathbf{q}_i, \mathbf{k}_j) \in \mathbb{R}$$

### Taksonomi Fungsi Penghitung *Attention Score*
Dalam literatur *deep learning*, terdapat beberapa formulasi fungsi skor utama:
1. **Additive / Concat (Bahdanau et al., 2014):** $e_{ij} = \mathbf{v}_a^\top \tanh(W_q \mathbf{q}_i + W_k \mathbf{k}_j)$.
2. **Dot-Product / Multiplicative (Luong et al., 2015):** $e_{ij} = \mathbf{q}_i^\top \mathbf{k}_j$.
3. **Bilinear / General (Luong et al., 2015):** $e_{ij} = \mathbf{q}_i^\top W_a \mathbf{k}_j$.
4. **Scaled Dot-Product (Vaswani et al., 2017):** $e_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}}$.
5. **Scaled Dot-Product + Positional Bias (T5 / ALiBi):** $e_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + b(i - j)$.

### Perbedaan Kritis: *Attention Score* vs *Attention Weight*

| Aspek | *Attention Score* ($e_{ij}$) | *Attention Weight* ($\alpha_{ij}$) |
| :--- | :--- | :--- |
| **Tahap Pipeline** | Sebelum *Softmax* | Sesudah *Softmax* |
| **Rentang Nilai** | $(-\infty, +\infty)$ (bisa negatif) | $[0, 1]$ (selalu non-negatif) |
| **Jumlah per Baris** | Bebas (tidak ternormalisasi) | Selalu tepat $1$ ($\sum_j \alpha_{ij} = 1$) |
| **Sifat Ketergantungan** | **Lokal/berpasangan:** hanya bergantung pada $\mathbf{q}_i$ dan $\mathbf{k}_j$ | **Global per baris:** bergantung pada semua $\mathbf{k}_1, \dots, \mathbf{k}_{n_k}$ |
| **Peran di *Masking*** | Menerima penambahan $-\infty$ | Bernilai tepat $0$ pada posisi terlarang |

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Istilah Attention Score dan Attention Weight adalah sinonim yang bisa dipertukarkan."*  
  **Fakta:** Keduanya berbeda secara matematis dan fungsional. *Attention Score* adalah **logit mentah** hasil pencocokan $Q$ dan $K$, sedangkan *Attention Weight* adalah **probabilitas ternormalisasi** hasil *softmax*.
- **Miskonsepsi 2:** *"Attention Score yang bernilai negatif berarti token tersebut membuang atau mengurangi informasi dari Value."*  
  **Fakta:** Tidak! Skor negatif (misalnya $e_{ij} = -2{,}0$) hanya berarti kecocokannya relatif rendah dibanding skor positif. Setelah masuk ke *softmax*, $\exp(-2{,}0) \approx 0{,}1353 > 0$, sehingga *Attention Weight*-nya tetap positif (tidak pernah mengurangi vektor *Value* secara negatif).

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Tiga Sub-Tahap Skor pada Transformer Modern
Dalam satu lapisan *Transformer*, matriks skor berevolusi melalui tiga bentuk berurutan:
1. **Raw Attention Score ($S_{\text{raw}}$):** Hasil langsung $Q K^\top$. Nilai ini masih mengandung variansi sebesar $d_k$.
2. **Scaled Attention Score ($S_{\text{scaled}}$):** Hasil pembagian $S_{\text{raw}} / \sqrt{d_k}$ yang menormalkan variansi ke $1$.
3. **Masked / Biased Attention Score ($S_{\text{final}}$):** Setelah ditambahkan *positional bias* (seperti *ALiBi* atau *T5 relative bias*, bila arsitektur menggunakannya) dan *attention mask* $M$ (*Causal* / *Padding Mask*).

### 4.2 Sifat Lokalitas Pasangan (*Pairwise Independence*)
Salah satu properti arsitektural terpenting dari *Attention Score* adalah bahwa nilai $e_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}}$ **hanya bergantung pada token $i$ dan token $j$**, sama sekali tidak bergantung pada token ke-$m$ lainnya ($m \neq i, j$). Baru pada tahap *softmax*, skor-skor dalam satu baris saling bersaing melalui penyebut $\sum_m \exp(e_{im})$ untuk memperebutkan porsi bobot probabilitas.

### 4.3 Variasi Skor pada *Long-Context LLM* (*Logit Soft-Capping* & *ALiBi*)
Pada LLM modern seperti Gemma 2, *Attention Score* kadang dikenakan teknik **logit soft-capping** sebelum *softmax*:
$$e_{ij}^{\text{cap}} = c \cdot \tanh\left(\frac{e_{ij}}{c}\right)$$
(misalnya $c = 50{,}0$) agar skor tidak tumbuh terlalu ekstrem dan menjaga stabilitas pelatihan. Sementara pada metode *ALiBi* (Press et al., 2022), penalti jarak linier $-m \cdot |i - j|$ ditambahkan langsung ke *Attention Score* untuk membantu ekstrapolasi panjang konteks.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Bentuk Matriks *Attention Score* Terskala

$$S_{\text{raw}} = Q K^\top \in \mathbb{R}^{n_q \times n_k}, \qquad S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{n_q \times n_k}$$

Dengan *masking* (dan *bias* opsional $B$):

$$S_{\text{final}} = \frac{Q K^\top}{\sqrt{d_k}} + B + M$$

- **Cara membaca:** "Matriks Attention Score terskala $S$ diperoleh dari perkalian matriks Query $Q$ dengan transpose matriks Key $K$, lalu dibagi akar kuadrat dimensi $d_k$."

### 5.2 Bentuk Skalar per Pasangan Token

$$e_{ij}^{\text{raw}} = \sum_{m=1}^{d_k} q_{im} k_{jm}, \qquad e_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}}$$

- **Asumsi Validitas:** Vektor $\mathbf{q}_i$ dan $\mathbf{k}_j$ harus memiliki dimensi yang sama ($d_k$). Nilai $e_{ij}$ dapat berupa bilangan riil apa pun selama tidak mengalami *floating-point overflow* sebelum memasuki *Safe Softmax*.

### Tabel Simbol

| Simbol | Makna / Deskripsi | Dimensi / Domain |
| :--- | :--- | :--- |
| $S_{\text{raw}}$ ($e_{ij}^{\text{raw}}$) | *Attention Score* mentah ($Q K^\top$) | $n_q \times n_k$ ($\mathbb{R}$) |
| $S$ ($e_{ij}$) | *Attention Score* terskala ($\frac{Q K^\top}{\sqrt{d_k}}$) | $n_q \times n_k$ ($\mathbb{R}$) |
| $B$ | Matriks *relative positional bias* opsional (mis. T5/ALiBi) | $n_q \times n_k$ |
| $M$ | Matriks *masking* aditif ($\{0, -\infty\}$) | $n_q \times n_k$ |
| $d_k$ | Dimensi vektor *Query* dan *Key* | Skalar bulat $\ge 1$ |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Evolusi *Attention Score* Menuju *Attention Weight*

```mermaid
flowchart LR
    QK["Query Q dan Key K"] --> Raw["Raw Score: Q * K^T"]
    Raw --> Scaled["Scaled Score: / sqrt(d_k)"]
    Scaled --> Bias["Opsional: + Positional Bias B"]
    Bias --> Mask["Opsional: + Mask M (-inf)"]
    Mask --> Soft["Softmax -> Attention Weight"]
```

**Penjelasan Diagram 6.1:**
Diagram ini menunjukkan bahwa *Attention Score* melewati beberapa tahap modifikasi aditif dan skalatif di domain *logits* sebelum akhirnya dikonversi oleh *softmax* menjadi [[attention-weight|Attention Weight]].

### 6.2 Perbandingan Skor Mentah vs Bobot Probabilitas

```mermaid
flowchart TD
    S["Skor Baris: (1.5, 3.0, -1.0)"] --> Mean["Makna: Logit riil bebas (bisa negatif, jumlah = 3.5)"]
    S --> Soft["Proses Softmax"]
    Soft --> W["Bobot: (0.179, 0.806, 0.015)"]
    W --> MeanW["Makna: Probabilitas (non-negatif, jumlah = 1.0)"]
```

**Penjelasan Diagram 6.2:**
Skor negatif ($-1{,}0$) pada *Attention Score* tidak menghasilkan bobot negatif, melainkan dipetakan oleh fungsi eksponensial menjadi bobot kecil yang tetap positif ($0{,}015$).

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan terdapat $n = 3$ token dengan dimensi *Query/Key* $d_k = 4$:

$$Q = \begin{bmatrix} 2 & 0 & -1 & 1 \\ 1 & 1 & 0 & 2 \\ 0 & -1 & 2 & 1 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 1 & 0 & 1 \\ 2 & 0 & -1 & 1 \\ 0 & 1 & 1 & -1 \end{bmatrix}$$

### Langkah 1: Hitung *Raw Attention Score* ($S_{\text{raw}} = Q K^\top$)
- **Baris 1 ($\mathbf{q}_1 = [2, 0, -1, 1]$):**
  - $e_{11}^{\text{raw}} = 2(1) + 0(1) + (-1)(0) + 1(1) = 3$
  - $e_{12}^{\text{raw}} = 2(2) + 0(0) + (-1)(-1) + 1(1) = 6$
  - $e_{13}^{\text{raw}} = 2(0) + 0(1) + (-1)(1) + 1(-1) = -2$
- **Baris 2 ($\mathbf{q}_2 = [1, 1, 0, 2]$):**
  - $e_{21}^{\text{raw}} = 1(1) + 1(1) + 0(0) + 2(1) = 4$
  - $e_{22}^{\text{raw}} = 1(2) + 1(0) + 0(-1) + 2(1) = 4$
  - $e_{23}^{\text{raw}} = 1(0) + 1(1) + 0(1) + 2(-1) = -1$
- **Baris 3 ($\mathbf{q}_3 = [0, -1, 2, 1]$):**
  - $e_{31}^{\text{raw}} = 0(1) + (-1)(1) + 2(0) + 1(1) = 0$
  - $e_{32}^{\text{raw}} = 0(2) + (-1)(0) + 2(-1) + 1(1) = -1$
  - $e_{33}^{\text{raw}} = 0(0) + (-1)(1) + 2(1) + 1(-1) = 0$

$$S_{\text{raw}} = \begin{bmatrix} 3 & 6 & -2 \\ 4 & 4 & -1 \\ 0 & -1 & 0 \end{bmatrix}$$

### Langkah 2: Hitung *Scaled Attention Score* ($S = \frac{S_{\text{raw}}}{\sqrt{d_k}}$)
Karena $d_k = 4$, maka $\sqrt{d_k} = 2$:

$$S = \frac{1}{2} \begin{bmatrix} 3 & 6 & -2 \\ 4 & 4 & -1 \\ 0 & -1 & 0 \end{bmatrix} = \begin{bmatrix} 1{,}5 & 3{,}0 & -1{,}0 \\ 2{,}0 & 2{,}0 & -0{,}5 \\ 0{,}0 & -0{,}5 & 0{,}0 \end{bmatrix}$$

**Interpretasi Hasil:**
Pada baris 1, token ke-1 memiliki *Attention Score* tertinggi terhadap token ke-2 ($3{,}0$) dan terendah terhadap token ke-3 ($-1{,}0$). Perhatikan bahwa pada baris 3, skor terhadap token 1 dan token 3 sama-sama bernilai $0{,}0$; keduanya tetap akan mendapat probabilitas positif yang sama besar setelah melewati *softmax*, bukan bobot $0$.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Definisi Inti:** *Attention Score* adalah nilai skalar mentah hasil pencocokan *Query* dan *Key* sebelum normalisasi *softmax*.
2. **Sifat Logit:** Nilainya berada di $(-\infty, +\infty)$, bisa negatif, dan belum berjumlah $1$ per baris.
3. **Beda dengan *Attention Weight*:** *Score* adalah kecocokan berpasangan lokal sebelum *softmax*, sedangkan *Weight* adalah probabilitas kompetitif global per baris sesudah *softmax*.
4. **Titik Integrasi:** Posisi pra-*softmax* menjadikan *Attention Score* tempat ideal untuk menerapkan *scaling* ($\frac{1}{\sqrt{d_k}}$), *positional bias* (ALiBi/T5), dan *masking* ($-\infty$).

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Rumus Mentah:** $S_{\text{raw}} = Q K^\top$
- **Rumus Terskala:** $S = \frac{Q K^\top}{\sqrt{d_k}}$
- **Rentang Nilai:** $(-\infty, +\infty)$
- **Skor $0$ vs $-\infty$:** Skor $0 \xrightarrow{\text{softmax}} \exp(0)=1$ (bobot positif!); Skor $-\infty \xrightarrow{\text{softmax}} 0$ (diblokir).
- **Keterlibatan $V$:** Matriks *Value* ($V$) **tidak terlibat** dalam penghitungan *Attention Score*.

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Jelaskan perbedaan mendasar antara **Attention Score** dan **Attention Weight** ditinjau dari rentang nilai, normalisasi baris, dan tahap komputasinya!
2. **(Analitis)** Jika suatu pasangan token $(i, j)$ memiliki *Attention Score* $e_{ij} = 0$, apakah bobot perhatiannya ($\alpha_{ij}$) pasti sama dengan $0$? Berikan contoh singkat untuk membuktikan jawaban Anda!
3. **(Analitis - Arsitektur)** Mengapa *Attention Score* menjadi tempat yang tepat untuk menyisipkan *Relative Positional Bias* (seperti pada model T5 atau ALiBi) sebelum tahap *softmax*?
4. **(Numerik)** Diketahui $\mathbf{q}_1 = [3, -1, 2, 0]$ ($d_k = 4$) dan $\mathbf{k}_1 = [1, 1, 2, 4]$, $\mathbf{k}_2 = [-1, 3, 0, 2]$. Hitunglah *Raw Attention Score* dan *Scaled Attention Score* untuk pasangan $(\mathbf{q}_1, \mathbf{k}_1)$ serta $(\mathbf{q}_1, \mathbf{k}_2)$!
5. **(Konseptual)** Apakah mengubah nilai vektor **Value** ($V$) akan mengubah nilai **Attention Score** ($S$)? Jelaskan alasannya!

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   *Attention Score* adalah *logit* mentah sebelum *softmax* yang bernilai di $(-\infty, +\infty)$, tidak ternormalisasi per baris, dan hanya bergantung pada pasangan $(\mathbf{q}_i, \mathbf{k}_j)$. Sebaliknya, *Attention Weight* adalah probabilitas sesudah *softmax* yang bernilai di $[0, 1]$, berjumlah tepat $1$ pada setiap baris, dan bergantung pada seluruh *Key* dalam baris tersebut.

2. **Jawaban Soal 2:**
   **Tidak!** Skor $e_{ij} = 0$ tidak menghasilkan bobot $0$ karena $\exp(0) = 1 > 0$. Contoh: jika seluruh skor pada satu baris adalah $[0, 0, 0]$, maka *softmax* menghasilkan $[\frac{1}{3}, \frac{1}{3}, \frac{1}{3}] \approx [0{,}333; \; 0{,}333; \; 0{,}333]$, bukan nol. Agar bobot bernilai $0$, skor harus bernilai $-\infty$.

3. **Jawaban Soal 3:**
   Karena *Attention Score* masih berupa *logit* aditif sebelum normalisasi eksponensial. Menambahkan *bias* $b(i-j)$ (misalnya penalti jarak negatif untuk token yang jauh) di domain *logit* setara dengan mengalikan peluang relatif pada domain probabilitas ($\exp(e_{ij} + b) = \exp(e_{ij}) \cdot \exp(b)$) sambil tetap menjaga jumlah probabilitas seluruh baris tepat sama dengan $1$ setelah *softmax*.

4. **Jawaban Soal 4:**
   - **Raw Attention Score:**
     - $e_{11}^{\text{raw}} = 3(1) + (-1)(1) + 2(2) + 0(4) = 3 - 1 + 4 + 0 = 6$
     - $e_{12}^{\text{raw}} = 3(-1) + (-1)(3) + 2(0) + 0(2) = -3 - 3 + 0 + 0 = -6$
   - **Scaled Attention Score ($\sqrt{d_k} = \sqrt{4} = 2$):**
     - $e_{11} = \frac{6}{2} = \mathbf{3{,}0}$
     - $e_{12} = \frac{-6}{2} = \mathbf{-3{,}0}$

5. **Jawaban Soal 5:**
   **Tidak.** *Attention Score* hanya dihitung dari matriks *Query* ($Q$) dan *Key* ($K$) melalui $\frac{Q K^\top}{\sqrt{d_k}}$. Matriks *Value* ($V$) baru digunakan pada tahap akhir (*weighted sum* $A V$) setelah *Attention Score* selesai dinormalisasi menjadi *Attention Weight*.

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015.
3. Luong, M.-T., Pham, H., & Manning, C. D. (2015). *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP 2015.
4. Press, O., Smith, N. A., & Lewis, M. (2022). *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (ALiBi)*. ICLR 2022.
