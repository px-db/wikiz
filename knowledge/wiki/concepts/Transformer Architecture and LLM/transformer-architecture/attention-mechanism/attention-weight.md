---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-weight
title: "Attention Weight"
type: concept
status: active
confidence: 0.94
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - attention-weight
  - attention-dropout
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:53:19Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture (Scaled Dot-Product Attention)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-score
    type: relates_to
    note: Attention Weight merupakan hasil normalisasi softmax terhadap Attention Score
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:softmax-function
    type: depends_on
    note: Dibentuk langsung oleh fungsi softmax sehingga memenuhi aksioma probabilitas per baris
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:weighted-sum
    type: relates_to
    note: Attention Weight berperan sebagai koefisien skalar pada operasi Weighted Sum terhadap Value
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:attention-matrix
    type: part_of
    note: Kumpulan seluruh Attention Weight antar-pasangan token membentuk Attention Matrix
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Attention Weight

> [!ABSTRACT] Ringkasan Singkat
> **Attention Weight** ($\alpha_{ij}$) adalah skalar bobot probabilitas bernilai $[0, 1]$ yang menyatakan proporsi informasi dari token sumber (*Key/Value*) ke-$j$ yang dialokasikan kepada token target (*Query*) ke-$i$. Diperoleh dengan menerapkan [[softmax-function|fungsi Softmax]] pada [[attention-score|Attention Score]], kumpulan seluruh $\alpha_{ij}$ menyusun [[attention-matrix|Attention Matrix]] dan bertindak langsung sebagai koefisien pada [[weighted-sum|Weighted Sum]] untuk membentuk representasi kontekstual akhir.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Attention Weight** secara mendalam, pembaca perlu menguasai konsep dasar berikut:

1. **[[attention-score|Attention Score]] ($e_{ij}$)**
   - Skor kecocokan mentah (atau terskala) antara $\mathbf{q}_i$ dan $\mathbf{k}_j$ yang bernilai di $(-\infty, +\infty)$.
   - *Attention Weight* adalah langkah lanjut setelah skor tersebut dinormalisasi.

2. **[[softmax-function|Fungsi Softmax]] dan Distribusi Probabilitas**
   - *Softmax* mengubah himpunan skor bebas dalam satu baris menjadi bobot probabilitas $\alpha_{ij} \in [0, 1]$ dengan total jumlah tepat $1$.

3. **[[weighted-sum|Kombinasi Konveks (*Weighted Sum*)]]**
   - Skalar $\alpha_{ij}$ menentukan seberapa besar kontribusi vektor $\mathbf{v}_j$ dalam membentuk vektor keluaran $\mathbf{z}_i = \sum_j \alpha_{ij} \mathbf{v}_j$.

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Pada mekanisme *attention*, skor mentah $e_{ij} = \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}}$ tidak dapat langsung dikalikan dengan vektor *Value* ($V$) karena beberapa alasan kritis:
1. **Skala Tidak Terkendali:** Jika skor bernilai besar (misalnya $20$) atau negatif (misalnya $-5$), perkalian langsung dengan $V$ akan membalik arah vektor *Value* (akibat bobot negatif) atau meledakkan magnitudo aktivasi seiring bertambahnya panjang sekuens $n$.
2. **Tidak Adanya Pembanding Relatif:** Skor $e_{ij} = 3{,}0$ tidak bermakna jika kita tidak tahu apakah skor token lain di baris yang sama bernilai $0{,}1$ atau $10{,}0$.

### Mengapa *Attention Weight* Diperlukan
Dengan menormalisasi skor menjadi **bobot probabilitas** $\alpha_{ij}$:
- Setiap token *query* $i$ memiliki **"anggaran perhatian" tetap sebesar $1{,}0$ ($100\%$)** yang harus didistribusikan ke seluruh token *key* yang valid.
- Tercipta **kompetisi antar-token** (*soft competition*): menaikkan porsi perhatian ke satu token secara otomatis mengurangi porsi token lainnya.
- Skala keluaran tetap terjaga di dalam *convex hull* vektor-vektor *Value*, terlepas dari panjang kalimat ($n = 10$ maupun $n = 100\,000$).

---

## 3. Definisi dan Konsep Inti

**Attention Weight** ($\alpha_{ij}$) adalah nilai skalar hasil normalisasi *softmax* terhadap *Attention Score* pada baris ke-$i$ dan kolom ke-$j$:

$$\alpha_{ij} = \frac{\exp(e_{ij} + M_{ij})}{\sum_{m=1}^{n_k} \exp(e_{im} + M_{im})} \in [0, 1]$$

### Sifat-Sifat Fundamental $\alpha_{ij}$
1. **Non-Negatif ($\alpha_{ij} \ge 0$):** Setiap token sumber hanya dapat memberikan kontribusi positif atau nol; tidak ada pengurangan vektor negatif.
2. **Terbatas Atas ($\alpha_{ij} \le 1$):** Bobot maksimum yang dapat diterima satu token sumber adalah $1$ ($100\%$).
3. **Ternormalisasi per Baris ($\sum_{j=1}^{n_k} \alpha_{ij} = 1$):** Total bobot yang diberikan oleh satu token *query* $i$ ke seluruh token *key* selalu $1$ (selama minimal ada satu token yang tidak di-*mask*).
4. **Nol pada Posisi Terlarang:** Jika posisi $(i, j)$ di-*mask* oleh [[masking-mechanism|Causal atau Padding Mask]] ($M_{ij} = -\infty$), maka $\alpha_{ij} = 0$.

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Attention Weight $\alpha_{ij}$ adalah ukuran absolut seberapa besar kontribusi token $j$ terhadap output $\mathbf{z}_i$."*  
  **Fakta:** $\alpha_{ij}$ hanyalah koefisien pengali skalar. Kontribusi vektor aktual yang disumbangkan token $j$ adalah $\alpha_{ij} \mathbf{v}_j$, yang besarnya adalah **$\alpha_{ij} \|\mathbf{v}_j\|_2$** (Kobayashi et al., 2020). Jika $\alpha_{ij} = 0{,}8$ tetapi $\|\mathbf{v}_j\|_2 \approx 0$, maka pengaruh nyatanya terhadap $\mathbf{z}_i$ tetap sangat kecil.
- **Miskonsepsi 2:** *"Semakin banyak token dalam kalimat, rata-rata nilai Attention Weight $\alpha_{ij}$ tetap sama."*  
  **Fakta:** Karena anggaran total per baris tetap $1$, semakin panjang sekuens $n_k$, rata-rata bobot per token cenderung mengecil ($\approx 1/n_k$) apabila perhatian tersebar, atau tetap terfokus pada segelintir token penting (*sparse attention weights*).

---

## 4. Penjelasan Teknis Mendalam

### 4.1 *Attention Dropout* Selama Pelatihan
Dalam makalah *Attention Is All You Need* (Vaswani et al., 2017), setelah *Attention Weight* $\alpha_{ij}$ dihitung oleh *softmax*, diterapkan teknik regularisasi **Attention Dropout** sebelum perkalian dengan $V$:
- Dengan probabilitas $p_{\text{drop}}$ (misalnya $0{,}1$), sejumlah elemen $\alpha_{ij}$ secara acak dinolkan menggunakan masker Bernoulli $r_{ij} \sim \text{Bernoulli}(1 - p_{\text{drop}})$.
- Elemen yang bertahan diskalakan dengan $\frac{1}{1 - p_{\text{drop}}}$ (*inverted dropout*) agar nilai harapan (*expected value*) dari penjumlahan berbobot tetap sama dengan saat inferensi:
  $$\tilde{\alpha}_{ij} = \frac{r_{ij}}{1 - p_{\text{drop}}} \alpha_{ij}$$
- **Tujuan:** Mencegah model terlalu bergantung secara kaku pada satu atau dua token spesifik saat pelatihan, memaksanya memanfaatkan konteks yang lebih tangguh.

### 4.2 Perbedaan *Attention Weight* pada *Single-Head* vs *Multi-Head*
Pada *Multi-Head Attention* dengan $h$ kepala, setiap token memiliki **$h$ set *Attention Weight* yang independen** ($\alpha_{ij}^{(1)}, \alpha_{ij}^{(2)}, \dots, \alpha_{ij}^{(h)}$). Akibatnya, pada posisi kalimat yang sama, *head* ke-1 dapat memusatkan $\alpha_{ij}^{(1)}$ ke kata sebelumnya (relasi lokal), sedangkan *head* ke-2 memusatkan $\alpha_{ij}^{(2)}$ ke subjek kalimat yang berada jauh di awal paragraf.

### 4.3 Interpretasi *Effective Attention* ($\alpha_{ij} \|\mathbf{v}_j\|_2$)
Dalam analisis interpretabilitas Transformer modern, peneliti tidak lagi hanya memplot $\alpha_{ij}$, melainkan **norma kontribusi berbobot** $\|\alpha_{ij} \mathbf{v}_j\|_2 = \alpha_{ij} \|\mathbf{v}_j\|_2$. Pendekatan ini sering kali memfilter token fungsional seperti tanda baca atau `<BOS>` yang memiliki $\alpha_{ij}$ tinggi tetapi norma $\|\mathbf{v}_j\|_2$ kecil, sehingga menyingkap hubungan sintaksis/semantik yang jauh lebih akurat.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Persamaan Pembentukan *Attention Weight*

$$\alpha_{ij} = \frac{\exp\left(\dfrac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + M_{ij}\right)}{\sum_{m=1}^{n_k} \exp\left(\dfrac{\mathbf{q}_i^\top \mathbf{k}_m}{\sqrt{d_k}} + M_{im}\right)}$$

- **Cara membaca:** "Attention Weight alfa i-j adalah hasil bagi antara eksponensial skor terskala bermasker untuk pasangan i-j dengan jumlah eksponensial skor terskala bermasker di sepanjang seluruh key m pada baris i."

### 5.2 Persamaan *Attention Dropout* (Saat Pelatihan) dan Kontribusi Efektif

$$\tilde{\alpha}_{ij} = \frac{r_{ij}}{1 - p_{\text{drop}}} \alpha_{ij}, \qquad r_{ij} \sim \text{Bernoulli}(1 - p_{\text{drop}})$$

$$\text{Kontribusi Efektif}_{ij} = \|\alpha_{ij} \mathbf{v}_j\|_2 = \alpha_{ij} \|\mathbf{v}_j\|_2$$

- **Syarat Validitas:** $p_{\text{drop}} \in [0, 1)$, dan saat inferensi *dropout* dinonaktifkan ($p_{\text{drop}} = 0 \implies \tilde{\alpha}_{ij} = \alpha_{ij}$).

### Tabel Simbol

| Simbol | Makna / Deskripsi | Domain / Nilai |
| :--- | :--- | :--- |
| $\alpha_{ij}$ | *Attention Weight* dari *query* $i$ ke *key* $j$ | $[0, 1]$, dengan $\sum_j \alpha_{ij} = 1$ |
| $\tilde{\alpha}_{ij}$ | *Attention Weight* setelah *Attention Dropout* | $[0, \frac{1}{1-p_{\text{drop}}}]$ |
| $e_{ij}$ | *Attention Score* terskala sebelum *softmax* | $\mathbb{R}$ |
| $M_{ij}$ | Elemen matriks *masking* aditif | $\{0, -\infty\}$ |
| $p_{\text{drop}}$ | Probabilitas *dropout* pada bobot *attention* | $[0, 1)$ (umumnya $0{,}0 - 0{,}1$) |
| $r_{ij}$ | Variabel acak Bernoulli ($0$ = gugur, $1$ = dipertahankan) | $\{0, 1\}$ |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Siklus Hidup *Attention Weight* ($\alpha_{ij}$)

```mermaid
flowchart LR
    Score["Attention Score e_ij (Logit)"] --> Soft["Softmax per Baris"]
    Soft --> Weight["Attention Weight alpha_ij in [0, 1]"]
    Weight --> TrainCheck{"Mode Pelatihan?"}
    TrainCheck -- Ya --> Drop["Attention Dropout (p_drop)"]
    TrainCheck -- Tidak --> WSum["Weighted Sum: sum(alpha_ij * v_j)"]
    Drop --> WSum
```

**Penjelasan Diagram 6.1:**
*Attention Score* dikonversi oleh *softmax* menjadi *Attention Weight* $\alpha_{ij}$. Pada mode pelatihan (*training*), bobot ini dapat melewati lapisan *Attention Dropout* terlebih dahulu untuk regularisasi sebelum mengalikan vektor *Value* pada tahap *Weighted Sum*.

### 6.2 Perbedaan *Raw Weight* ($\alpha_{ij}$) vs *Effective Contribution* ($\alpha_{ij} \|\mathbf{v}_j\|_2$)

```mermaid
flowchart TD
    Tok1["Token A: alpha = 0.70, norm(V_A) = 0.1"] --> Eff1["Kontribusi Efektif = 0.07 (Kecil)"]
    Tok2["Token B: alpha = 0.30, norm(V_B) = 4.0"] --> Eff2["Kontribusi Efektif = 1.20 (Dominan)"]
```

**Penjelasan Diagram 6.2:**
Meskipun Token A memiliki *Attention Weight* lebih tinggi ($0{,}70$ vs $0{,}30$), karena norma vektor *Value*-nya sangat kecil ($0{,}1$), kontribusi aktualnya terhadap vektor keluaran $\mathbf{z}_i$ justru jauh lebih kecil dibandingkan Token B ($0{,}07$ vs $1{,}20$).

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan untuk satu token *query* $i$, skor terskala terhadap $4$ token *key* adalah $\mathbf{s} = [2{,}5; \; 1{,}0; \; -0{,}5; \; 0{,}0]$.

### Langkah 1: Hitung *Attention Weight* ($\alpha_{ij}$) dengan *Safe Softmax*
Nilai maksimum baris adalah $s_{\max} = 2{,}5$:
- Skor tergeser: $[0{,}0; \; -1{,}5; \; -3{,}0; \; -2{,}5]$.
- Eksponensial:
  - $\exp(0{,}0) = 1{,}0000$
  - $\exp(-1{,}5) \approx 0{,}2231$
  - $\exp(-3{,}0) \approx 0{,}0498$
  - $\exp(-2{,}5) \approx 0{,}0821$
- Jumlah penyebut: $S = 1{,}0000 + 0{,}2231 + 0{,}0498 + 0{,}0821 = 1{,}3550$.
- *Attention Weight*:
  - $\alpha_{i1} = \frac{1{,}0000}{1{,}3550} \approx 0{,}7380$
  - $\alpha_{i2} = \frac{0{,}2231}{1{,}3550} \approx 0{,}1647$
  - $\alpha_{i3} = \frac{0{,}0498}{1{,}3550} \approx 0{,}0367$
  - $\alpha_{i4} = \frac{0{,}0821}{1{,}3550} \approx 0{,}0606$

Verifikasi jumlah: $0{,}7380 + 0{,}1647 + 0{,}0367 + 0{,}0606 = 1{,}0000$.

### Langkah 2: Simulasi *Attention Dropout* ($p_{\text{drop}} = 0{,}2$)
Misalkan masker Bernoulli acak yang terpilih pada langkah pelatihan ini adalah $\mathbf{r} = [1, 0, 1, 1]$ (token ke-2 di-*drop*). Faktor skala *inverted dropout* adalah $\frac{1}{1 - 0{,}2} = 1{,}25$:
- $\tilde{\alpha}_{i1} = 1 \times 1{,}25 \times 0{,}7380 = 0{,}9225$
- $\tilde{\alpha}_{i2} = 0 \times 1{,}25 \times 0{,}1647 = 0{,}0000$
- $\tilde{\alpha}_{i3} = 1 \times 1{,}25 \times 0{,}0367 = 0{,}0459$
- $\tilde{\alpha}_{i4} = 1 \times 1{,}25 \times 0{,}0606 = 0{,}0758$

*(Perhatikan bahwa setelah *inverted dropout*, jumlah sampel tunggalnya adalah $1{,}0442 \neq 1$, namun nilai harapan statistiknya tetap $1{,}0$).*

### Langkah 3: Evaluasi Kontribusi Efektif
Jika $\|\mathbf{v}_1\|_2 = 0{,}2$ dan $\|\mathbf{v}_2\|_2 = 3{,}0$ (saat inferensi tanpa *dropout*):
- Kontribusi efektif token 1: $\alpha_{i1} \|\mathbf{v}_1\|_2 = 0{,}7380 \times 0{,}2 = 0{,}1476$.
- Kontribusi efektif token 2: $\alpha_{i2} \|\mathbf{v}_2\|_2 = 0{,}1647 \times 3{,}0 = 0{,}4941$.
Meskipun $\alpha_{i1} > \alpha_{i2}$, token 2 memberikan kontribusi vektor yang lebih besar pada output $\mathbf{z}_i$.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Proporsi Alokasi Informasi:** *Attention Weight* $\alpha_{ij} \in [0, 1]$ menunjukkan persentase kontribusi vektor *Value* ke-$j$ untuk membentuk representasi token ke-$i$.
2. **Kompetisi Anggaran Tetap:** Karena $\sum_j \alpha_{ij} = 1$, token-token sumber saling bersaing memperebutkan bobot di dalam satu baris.
3. **Regularisasi *Dropout*:** *Attention Dropout* menolkan sebagian $\alpha_{ij}$ secara acak saat pelatihan (dengan *inverted scaling* $\frac{1}{1-p}$) untuk mencegah *overfitting* pada pola perhatian tertentu.
4. **Kontribusi Aktual:** Besarnya pengaruh token $j$ pada keluaran tidak hanya ditentukan oleh $\alpha_{ij}$, tetapi oleh $\alpha_{ij} \|\mathbf{v}_j\|_2$.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Rumus:** $\alpha_{ij} = \text{softmax}(e_{i,:} + M_{i,:})_j$
- **Rentang Nilai:** $[0, 1]$ (saat inferensi), jumlah per baris $= 1$
- **Posisi Diblokir (*Masked*):** $\alpha_{ij} = 0$
- **Attention Dropout (Training):** $\tilde{\alpha}_{ij} = \frac{r_{ij}}{1 - p_{\text{drop}}} \alpha_{ij}$
- **Kontribusi Efektif:** $\|\alpha_{ij} \mathbf{v}_j\|_2 = \alpha_{ij} \|\mathbf{v}_j\|_2$

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Mengapa *Attention Weight* harus memenuhi syarat $\alpha_{ij} \ge 0$ dan $\sum_j \alpha_{ij} = 1$ sebelum digunakan untuk mengalikan matriks *Value*?
2. **(Analitis - Dropout)** Mengapa pada *Attention Dropout* saat pelatihan, bobot yang tidak di-*drop* harus dikalikan dengan $\frac{1}{1 - p_{\text{drop}}}$?
3. **(Interpretabilitas)** Dalam menganalisis model LLM, mengapa token seperti `<BOS>` atau tanda baca titik (`.`) sering memiliki *Attention Weight* $\alpha_{ij}$ yang tinggi namun tidak merusak makna semantik kalimat?
4. **(Numerik)** Diketahui skor terskala untuk 3 token adalah $\mathbf{s} = [1{,}0; \; 1{,}0; \; 0{,}0]$. Hitunglah ketiga *Attention Weight* $(\alpha_1, \alpha_2, \alpha_3)$! *(Petunjuk: $e^1 \approx 2{,}7183$)*
5. **(Analitis)** Pada kasus tertentu, apakah mungkin satu *Attention Weight* bernilai tepat $1{,}0$ ($\alpha_{ij} = 1{,}0$) meskipun seluruh skor bernilai riil hingga tanpa *masking*? Jelaskan secara matematis!

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   Syarat $\alpha_{ij} \ge 0$ dan $\sum_j \alpha_{ij} = 1$ memastikan bahwa *weighted sum* $\sum_j \alpha_{ij} \mathbf{v}_j$ membentuk **kombinasi konveks**. Secara praktis, ini menjamin magnitudo vektor keluaran selalu terbatas ($\|\mathbf{z}_i\|_2 \le \max_j \|\mathbf{v}_j\|_2$) sehingga aktivasi tidak meledak pada jaringan berlapis banyak, sekaligus mencegah bobot negatif membalik arah semantik vektor *Value*.

2. **Jawaban Soal 2:**
   Agar **nilai harapan (*expected value*)** dari keluaran $\tilde{\mathbf{z}}_i$ saat pelatihan tetap sama dengan keluaran $\mathbf{z}_i$ saat inferensi (ketika *dropout* dimatikan). Karena $\mathbb{E}[r_{ij}] = 1 - p_{\text{drop}}$, maka $\mathbb{E}\left[\frac{r_{ij}}{1 - p_{\text{drop}}} \alpha_{ij}\right] = \frac{1 - p_{\text{drop}}}{1 - p_{\text{drop}}} \alpha_{ij} = \alpha_{ij}$.

3. **Jawaban Soal 3:**
   Berdasarkan temuan Kobayashi et al. (2020) dan Xiao et al. (2023), model sering belajar membuat vektor *Value* ($\|\mathbf{v}_j\|_2$) untuk token tanda baca atau `<BOS>` berukuran sangat kecil mendekati nol. Akibatnya, meskipun $\alpha_{ij}$ besar (sebagai *no-op* / *attention sink* untuk membuang sisa probabilitas *softmax*), kontribusi efektif $\alpha_{ij} \|\mathbf{v}_j\|_2$ tetap kecil dan tidak mencemari representasi semantik.

4. **Jawaban Soal 4:**
   - $\exp(1{,}0) \approx 2{,}7183$, $\exp(1{,}0) \approx 2{,}7183$, $\exp(0{,}0) = 1{,}0000$.
   - Jumlah penyebut $= 2{,}7183 + 2{,}7183 + 1{,}0000 = 6{,}4366$.
   - Bobot *Attention*:
     - $\alpha_1 = \frac{2{,}7183}{6{,}4366} \approx \mathbf{0{,}4223}$
     - $\alpha_2 = \frac{2{,}7183}{6{,}4366} \approx \mathbf{0{,}4223}$
     - $\alpha_3 = \frac{1{,}0000}{6{,}4366} \approx \mathbf{0{,}1554}$

5. **Jawaban Soal 5:**
   Secara matematis eksak pada bilangan riil hingga tanpa *masking* (dengan $n_k \ge 2$), **tidak mungkin** karena untuk setiap bilangan riil hingga $e_{im}$, nilai $\exp(e_{im}) > 0$ selalu positif ketat, sehingga penyebut selalu lebih besar dari pembilang dan $\alpha_{ij} \in (0, 1)$. Nilai tepat $1{,}0$ secara matematis hanya terjadi jika $n_k = 1$ atau semua token lain di-*mask* dengan $-\infty$ (seperti pada baris pertama *Causal Attention*). *(Pada komputer *floating-point*, pembulatan dapat membulatkan $0{,}99999999$ menjadi $1{,}0$).*

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Kobayashi, G., Kuribayashi, T., Yokoi, S., & Inui, K. (2020). *Attention Is Not Only a Weight: Analyzing Transformers with Vector Norms*. EMNLP 2020.
3. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. Journal of Machine Learning Research (JMLR).
4. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient Streaming Language Models with Attention Sinks*. arXiv:2309.17453.
