---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:pengertian-attention
title: "Pengertian Attention"
type: concept
status: active
confidence: 0.95
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - seq2seq
  - deep-learning
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:59:15Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/why_self_attention.tex
    title: Why Self-Attention (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: relates_to
    note: Mekanisme attention modern direalisasikan melalui pemisahan peran Query, Key, dan Value
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:scaled-dot-product-attention
    type: relates_to
    note: Scaled Dot-Product Attention adalah implementasi standar mekanisme attention pada Transformer
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:biological-inspiration-vs-computational-attention
    type: relates_to
    note: Membandingkan konsep dasar attention komputasional dengan perhatian selektif biologis
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: Attention merupakan mekanisme inti yang menyusun seluruh blok encoder dan decoder Transformer
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Pengertian Attention

> [!ABSTRACT] Ringkasan Singkat
> **Attention Mechanism** (*Mekanisme Perhatian*) adalah teknik fundamental dalam *deep learning* yang memungkinkan jaringan saraf **menimbang dan memfokuskan komputasinya secara dinamis** pada bagian-bagian paling relevan dari suatu data masukan (seperti kata tertentu dalam kalimat atau wilayah tertentu dalam citra) saat menghasilkan representasi atau prediksi. Diperkenalkan untuk mengatasi *information bottleneck* pada arsitektur *Sequence-to-Sequence* berbasis RNN (Bahdanau et al., 2014), mekanisme ini kemudian berevolusi menjadi fondasi tunggal [[arsitektur-transformer|Arsitektur Transformer]] dan seluruh *Large Language Models* (LLM) modern melalui [[scaled-dot-product-attention|Scaled Dot-Product Attention]].

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami **Pengertian Attention** secara utuh, pembaca perlu memahami konsep dasar berikut:

1. **Representasi Vektor (*Embeddings*)**
   - Dalam pemrosesan bahasa alami, setiap kata atau token direpresentasikan sebagai vektor angka kontinu $\mathbf{x}_i \in \mathbb{R}^d$.
   - Namun, *embedding* statis awal belum memuat konteks kalimat (misalnya kata *"apel"* memiliki vektor awal yang sama entah muncul sebagai buah maupun merek teknologi).

2. **Pemodelan Sekuens (*Sequence-to-Sequence / Seq2Seq*)**
   - Tugas seperti penerjemahan mesin (*machine translation*) atau peringkasan teks memetakan sekuens input $(x_1, \dots, x_n)$ menjadi sekuens output $(y_1, \dots, y_m)$.

3. **Aljabar Linear & Probabilitas Dasar**
   - Kesamaan dua vektor dapat diukur melalui *dot product* ($\mathbf{a}^\top \mathbf{b}$), dan sekumpulan skor dapat dinormalisasi menjadi distribusi bobot probabilitas $[0, 1]$ menggunakan [[softmax-function|Softmax]].

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan: *The Information Bottleneck*
Sebelum adanya *Attention*, arsitektur penerjemah saraf klasik (*Encoder-Decoder RNN/LSTM* oleh Sutskever et al., 2014) bekerja dengan cara memadatkan **seluruh kalimat sumber** (sepanjang apa pun kalimat tersebut) ke dalam **satu vektor konteks berdimensi tetap** (*fixed-length context vector*) di akhir *encoder*.

Keterbatasan metode konvensional tersebut meliputi:
1. **Kehilangan Informasi pada Kalimat Panjang:** Memaksa kalimat 5 kata dan kalimat 100 kata ke dalam satu vektor berukuran sama (misalnya $512$ angka) menyebabkan informasi awal kalimat tergerus (*information bottleneck*).
2. **Ketidakmampuan Menyelaraskan Kata Secara Selektif:** Saat menerjemahkan kata ke-15 di bahasa target, *decoder* hanya melihat vektor ringkasan global, bukan merujuk kembali secara langsung ke kata sumber yang bersesuaian.
3. **Dependensi Jarak Jauh (*Long-Range Dependencies*):** Pada RNN, sinyal dari token awal harus melewati puluhan langkah rekuren untuk mencapai akhir kalimat, memicu pelemahan gradien (*vanishing gradient*).

### Mengapa *Attention* Diperlukan dan Signifikansinya
*Attention* memecahkan masalah ini dengan mengizinkan model **mengakses seluruh posisi masukan secara langsung** dan menghitung **bobot kepentingan dinamis** pada setiap langkah pemrosesan. Dampaknya sangat luas: dari penerjemahan mesin yang akurat, pemahaman konteks ribuan hingga jutaan token pada LLM (GPT, LLaMA, Claude), hingga pengenalan citra (*Vision Transformer*) dan model multimodal.

---

## 3. Definisi dan Konsep Inti

Secara akademis, **Attention Mechanism** adalah pemetaan dari sebuah kueri (*Query*) dan himpunan pasangan kunci-nilai (*Key-Value pairs*) menuju sebuah vektor keluaran, di mana keluaran tersebut dihitung sebagai **penjumlahan berbobot (*weighted sum*) dari seluruh nilai (*Values*)**, dan bobot untuk setiap nilai ditentukan oleh fungsi kecocokan (*compatibility function*) antara *Query* dengan *Key* pasangannya (Vaswani et al., 2017).

### Tiga Pilar Operasional *Attention*
Setiap mekanisme *attention* modern terdiri dari tiga langkah inti:
1. **Pencocokan (*Alignment / Scoring*):** Menghitung [[attention-score|Attention Score]] $e_{ij}$ antara elemen pencari ([[query-key-dan-value|Query]]) dan elemen sumber ([[query-key-dan-value|Key]]).
2. **Normalisasi (*Normalization*):** Mengonversi skor menjadi [[attention-weight|Attention Weight]] $\alpha_{ij} \in [0, 1]$ dengan $\sum_j \alpha_{ij} = 1$ menggunakan [[softmax-function|Softmax]].
3. **Agregasi (*Aggregation*):** Membentuk vektor konteks baru melalui [[weighted-sum|Weighted Sum]] $\mathbf{z}_i = \sum_j \alpha_{ij} \mathbf{v}_j$ terhadap vektor **Value**.

### Taksonomi Singkat Varian *Attention*
- **Soft Attention vs Hard Attention:** *Soft attention* memberi bobot kontinu $(0, 1)$ ke semua token dan terdiferensiasi penuh (*backpropagation*); *Hard attention* memilih satu lokasi secara diskrit (memerlukan *Reinforcement Learning* / REINFORCE).
- **Self-Attention vs Cross-Attention:** Pada *Self-Attention*, $Q, K, V$ berasal dari sekuens yang sama (memperkaya konteks internal); pada *Cross-Attention*, $Q$ berasal dari *decoder* sedangkan $K, V$ dari *encoder* (menghubungkan dua sekuens berbeda).
- **Global Attention vs Local / Sliding Window Attention:** *Global* memperhatikan semua token ($O(n^2)$); *Local* hanya memperhatikan jendela tetangga radius $r$ ($O(r \cdot n)$).

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Attention hanya berfungsi sebagai pelengkap tambahan di atas RNN."*  
  **Fakta:** Pada awalnya (2014–2016) memang demikian. Namun sejak *Attention Is All You Need* (2017), **Transformer membuktikan bahwa mekanisme *attention* saja sudah cukup** untuk memodelkan sekuens tanpa RNN maupun CNN sama sekali.
- **Miskonsepsi 2:** *"Attention bekerja seperti seleksi biner yang membuang kata-kata tidak penting."*  
  **Fakta:** *Soft attention* tidak membuang kata (kecuali jika di-*masking* dengan $-\infty$); ia melakukan **pencampuran halus (*soft blending*)** di mana kata paling relevan mendapat porsi besar dan kata lain mendapat porsi kecil.

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Dari *Context Vector* Statis ke *Context Vector* Dinamis
Pada Seq2Seq klasik tanpa *attention*, vektor konteks $\mathbf{c}$ bersifat **statis** (sama untuk setiap langkah *decoding* $t$). Dengan *attention*, vektor konteks $\mathbf{c}_t$ menjadi **dinamis**: pada $t = 1$ (misalnya menerjemahkan subjek), $\mathbf{c}_1$ memberi bobot tinggi pada kata-kata awal kalimat sumber; pada $t = 4$ (menerjemahkan kata kerja), $\mathbf{c}_4$ menggeser bobotnya ke kata kerja kalimat sumber.

### 4.2 Bagaimana *Attention* Membentuk Makna Kontekstual (*Contextualized Embeddings*)
Perhatikan kata *"bisa"* dalam dua kalimat:
1. *"Ular kobra memiliki **bisa** yang mematikan."*
2. *"Saya **bisa** menyelesaikan tugas ini."*

Sebelum melewati lapisan *attention*, token *"bisa"* memiliki vektor *embedding* yang identik pada kedua kalimat. Di dalam lapisan *Self-Attention*, token *"bisa"* pada kalimat 1 berinteraksi kuat dengan *"Ular"*, *"kobra"*, dan *"mematikan"*, sehingga *weighted sum* menarik vektornya ke arah makna **racun**. Pada kalimat 2, ia berinteraksi kuat dengan *"Saya"* dan *"menyelesaikan"*, sehingga vektor keluarannya bergeser ke makna **mampu/dapat**.

### 4.3 Mengapa *Multi-Head* Diperlukan
Satu mekanisme *attention* tunggal cenderung hanya fokus pada satu jenis relasi dominan per token. Dengan menjalankan $h$ mekanisme *attention* secara paralel (**Multi-Head Attention**), model dapat menangkap relasi sintaksis, semantik, dan koreferensi secara bersamaan dalam satu lapisan.

---

## 5. Formulasi Matematika dan Persamaan

### 5.1 Kerangka Umum *Attention*

$$\mathbf{z}_i = \sum_{j=1}^{n_k} \alpha_{ij} \mathbf{v}_j, \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{m=1}^{n_k} \exp(e_{im})}, \qquad e_{ij} = \text{score}(\mathbf{q}_i, \mathbf{k}_j)$$

- **Cara membaca:** "Representasi kontekstual z_i adalah jumlah berbobot dari seluruh vektor Value v_j dengan bobot alfa_ij; di mana alfa_ij adalah hasil normalisasi softmax dari skor kecocokan e_ij antara Query q_i dan Key k_j."

### 5.2 Realisasi Standar Transformer (*Scaled Dot-Product Attention*)

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

- **Intuisi:** Persamaan matriks tunggal ini mengeksekusi pencocokan semua-ke-semua ($Q K^\top$), menjaga kestabilan gradien ($\frac{1}{\sqrt{d_k}}$), menormalisasi probabilitas ($\text{softmax}$), dan mengagregasi informasi ($\cdot V$) dalam satu jalur komputasi GPU yang paralel penuh.

### Tabel Simbol

| Simbol | Makna / Deskripsi | Dimensi / Domain |
| :--- | :--- | :--- |
| $\mathbf{q}_i$ ($Q$) | Vektor (matriks) *Query* | $\mathbb{R}^{d_k}$ ($n_q \times d_k$) |
| $\mathbf{k}_j$ ($K$) | Vektor (matriks) *Key* | $\mathbb{R}^{d_k}$ ($n_k \times d_k$) |
| $\mathbf{v}_j$ ($V$) | Vektor (matriks) *Value* | $\mathbb{R}^{d_v}$ ($n_k \times d_v$) |
| $e_{ij}$ | [[attention-score\|Attention Score]] tak ternormalisasi | Skalar $\in \mathbb{R}$ |
| $\alpha_{ij}$ | [[attention-weight\|Attention Weight]] ternormalisasi | Skalar $\in [0, 1]$, $\sum_j \alpha_{ij} = 1$ |
| $\mathbf{z}_i$ ($Z$) | Vektor (matriks) representasi kontekstual keluaran | $\mathbb{R}^{d_v}$ ($n_q \times d_v$) |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Evolusi Paradigma: *Fixed Context* (RNN) vs *Dynamic Attention*

```mermaid
flowchart LR
    subgraph Classic["Seq2Seq Klasik (Tanpa Attention)"]
        direction LR
        X1["x_1, x_2, ..., x_n"] --> Enc1["Encoder RNN"]
        Enc1 --> Bot["1 Vektor Konteks Tetap c (Bottleneck)"]
        Bot --> Dec1["Decoder RNN"]
    end

    subgraph Attn["Dengan Attention Mechanism"]
        direction LR
        X2["Q, K, V dari Seluruh Sekuens"] --> Score["Skor Kecocokan (Q * K^T)"]
        Score --> Soft["Softmax -> Bobot Dinamis A"]
        Soft --> WSum["Weighted Sum (A * V) -> Konteks Dinamis Z"]
    end
```

**Penjelasan Diagram 6.1:**
Pada Seq2Seq klasik, seluruh informasi kalimat sumber harus melewati satu vektor konteks sempit $\mathbf{c}$. Dengan *Attention*, setiap langkah pemrosesan membangun vektor konteks dinamisnya sendiri secara langsung dari seluruh posisi *Value* yang relevan.

---

## 7. Contoh Numerik dan Ilustrasi Praktis

Misalkan terdapat kalimat 3 kata: `["Saya", "makan", "nasi"]`. Kita ingin menghitung representasi kontekstual baru bagi kata **"makan"** ($d_k = d_v = 2$):
- Vektor *Query* kata `"makan"`: $\mathbf{q}_{\text{makan}} = [1, 1]^\top$.
- Vektor *Key* seluruh kata: $\mathbf{k}_1 = [1, 0]^\top$ (`"Saya"`), $\mathbf{k}_2 = [0, 1]^\top$ (`"makan"`), $\mathbf{k}_3 = [1, 2]^\top$ (`"nasi"`).
- Vektor *Value* seluruh kata: $\mathbf{v}_1 = [2, 0]^\top$, $\mathbf{v}_2 = [0, 2]^\top$, $\mathbf{v}_3 = [1, 3]^\top$.

### Langkah 1: Hitung Skor Kecocokan Terskala ($e_j = \frac{\mathbf{q}^\top \mathbf{k}_j}{\sqrt{2}}$)
Dengan $\sqrt{d_k} = \sqrt{2} \approx 1{,}4142$:
- Ke `"Saya"`: $\mathbf{q}^\top \mathbf{k}_1 = 1(1) + 1(0) = 1 \implies e_1 = \frac{1}{1{,}4142} \approx 0{,}7071$
- Ke `"makan"`: $\mathbf{q}^\top \mathbf{k}_2 = 1(0) + 1(1) = 1 \implies e_2 = \frac{1}{1{,}4142} \approx 0{,}7071$
- Ke `"nasi"`: $\mathbf{q}^\top \mathbf{k}_3 = 1(1) + 1(2) = 3 \implies e_3 = \frac{3}{1{,}4142} \approx 2{,}1213$

### Langkah 2: Hitung Bobot *Softmax* ($\alpha_j$)
Dengan menggeser nilai maksimum $2{,}1213$:
- $\exp(0{,}7071 - 2{,}1213) = \exp(-1{,}4142) \approx 0{,}2431$
- $\exp(2{,}1213 - 2{,}1213) = \exp(0) = 1{,}0000$
- Jumlah $= 0{,}2431 + 0{,}2431 + 1{,}0000 = 1{,}4862$.
- Bobot *Attention*:
  - $\alpha_1 = \frac{0{,}2431}{1{,}4862} \approx 0{,}1636$ (`"Saya"`, $16{,}36\%$)
  - $\alpha_2 = \frac{0{,}2431}{1{,}4862} \approx 0{,}1636$ (`"makan"`, $16{,}36\%$)
  - $\alpha_3 = \frac{1{,}0000}{1{,}4862} \approx 0{,}6728$ (`"nasi"`, $67{,}28\%$)

### Langkah 3: Hitung Representasi Kontekstual ($\mathbf{z}_{\text{makan}} = \sum_{j=1}^3 \alpha_j \mathbf{v}_j$)
$$\mathbf{z}_{\text{makan}} = 0{,}1636 \begin{bmatrix} 2 \\ 0 \end{bmatrix} + 0{,}1636 \begin{bmatrix} 0 \\ 2 \end{bmatrix} + 0{,}6728 \begin{bmatrix} 1 \\ 3 \end{bmatrix} = \begin{bmatrix} 0{,}3272 + 0 + 0{,}6728 \\ 0 + 0{,}3272 + 2{,}0185 \end{bmatrix} = \begin{bmatrix} 1{,}0000 \\ 2{,}3457 \end{bmatrix}$$

**Interpretasi Hasil:**
Kata `"makan"` mengalokasikan $67{,}28\%$ perhatiannya kepada objek `"nasi"`, dan masing-masing $16{,}36\%$ kepada subjek `"Saya"` dan dirinya sendiri. Vektor keluaran $\mathbf{z}_{\text{makan}} = [1{,}0000; \; 2{,}3457]$ kini tidak lagi hanya merepresentasikan kata `"makan"` secara terisolasi, melainkan makna kontekstual *"makan nasi"*.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Solusi *Bottleneck*:** *Attention* menggantikan vektor konteks statis tunggal dengan akses dinamis langsung ke seluruh posisi sekuens.
2. **Tiga Tahap Inti:** Pencocokan skor (*Query-Key*), normalisasi probabilitas (*Softmax*), dan agregasi berbobot (*Weighted Sum* atas *Value*).
3. **Pembentuk Konteks:** Mengubah *embedding* token yang statis menjadi *contextualized embedding* yang peka terhadap polisemi dan struktur kalimat.
4. **Fondasi Transformer:** Dengan menggantikan RNN sepenuhnya lewat *Self-Attention*, Transformer mencapai paralelisme penuh $O(1)$ dan menjadi tulang punggung LLM modern.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Definisi:** Pemetaan $Q$ dan pasangan $(K, V)$ menjadi $\sum_j \alpha_{ij} \mathbf{v}_j$.
- **Alur Pipeline:** $X \xrightarrow{W^{Q,K,V}} (Q,K,V) \xrightarrow{QK^\top/\sqrt{d_k}} S \xrightarrow{+\text{Mask}} \text{Softmax} \to A \xrightarrow{\cdot V} Z$.
- **Varian Utama:** *Self-Attention* ($Q,K,V$ satu sumber), *Cross-Attention* ($Q$ dari target, $K,V$ dari sumber), *Causal Attention* (memblokir masa depan).
- **Kompleksitas Standar:** Waktu $O(n^2 d)$, Jalur maksimum $O(1)$.

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Masalah utama apa (*information bottleneck*) yang terjadi pada arsitektur *Encoder-Decoder* RNN klasik sebelum ditemukannya mekanisme *attention*, dan bagaimana *attention* menyelesaikannya?
2. **(Konseptual)** Jelaskan mengapa kata yang sama (misalnya *"bunga"* dalam *"bunga bank"* vs *"bunga mawar"*) menghasilkan vektor keluaran yang berbeda setelah melewati lapisan *Self-Attention*!
3. **(Komparatif)** Apa perbedaan mendasar antara **Soft Attention** dan **Hard Attention** dari sisi sifat bobot dan cara pelatihannya (*backpropagation*)?
4. **(Numerik)** Misalkan sebuah token *query* memiliki vektor *Value* $\mathbf{v}_1 = [10, 0]$ dan $\mathbf{v}_2 = [0, 10]$ dengan bobot *attention* masing-masing $\alpha_1 = 0{,}8$ dan $\alpha_2 = 0{,}2$. Hitunglah vektor konteks $\mathbf{z}$ yang dihasilkan!
5. **(Analitis)** Mengapa pada *Encoder-Decoder* Transformer (misalnya untuk penerjemahan mesin) dibutuhkan dua jenis *attention* sekaligus: *Self-Attention* dan *Cross-Attention*?

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   Pada *Encoder-Decoder* RNN klasik, seluruh kalimat sumber sepanjang apa pun harus dipadatkan ke dalam satu vektor konteks berdimensi tetap di akhir *encoder*, sehingga informasi dari awal kalimat sering hilang pada kalimat panjang (*information bottleneck*). *Attention* menyelesaikannya dengan membiarkan *decoder* mengakses seluruh posisi *hidden state* sumber secara langsung dan menghitung vektor konteks dinamis yang berbeda-beda pada setiap langkah prediksi.

2. **Jawaban Soal 2:**
   Meskipun token *"bisa"* atau *"bunga"* memiliki *embedding* awal yang sama, pada lapisan *Self-Attention* ia mencocokkan *Query*-nya dengan *Key* seluruh kata di kalimat tersebut. Karena konteks sekitarnya berbeda (*"bank"* vs *"mawar"*), bobot *attention* $\alpha_{ij}$ yang terbentuk pun berbeda, sehingga hasil *weighted sum* atas vektor *Value* menggeser representasi kata tersebut ke makna yang sesuai dengan konteks kalimatnya.

3. **Jawaban Soal 3:**
   **Soft Attention** memberikan bobot probabilitas kontinu $\alpha_{ij} \in (0, 1)$ ke seluruh elemen sehingga terdiferensiasi penuh dan dapat dilatih langsung dengan *backpropagation* standar. Sebaliknya, **Hard Attention** memilih satu indeks secara diskrit (bobot $1$ untuk satu posisi, $0$ lainnya), yang tidak terdiferensiasi sehingga umumnya memerlukan teknik *Reinforcement Learning* (seperti algoritma REINFORCE) atau estimator variansi untuk melatihnya.

4. **Jawaban Soal 4:**
   $$\mathbf{z} = 0{,}8 \begin{bmatrix} 10 \\ 0 \end{bmatrix} + 0{,}2 \begin{bmatrix} 0 \\ 10 \end{bmatrix} = \begin{bmatrix} 8{,}0 \\ 2{,}0 \end{bmatrix}$$

5. **Jawaban Soal 5:**
   **Self-Attention** (baik di *encoder* maupun *decoder*) bertugas memahami hubungan internal antar-kata di dalam masing-masing bahasa (misalnya koreferensi dan tata bahasa dalam kalimat sumber, atau koherensi kata yang sudah dihasilkan di target). Sementara **Cross-Attention** bertugas menghubungkan kedua bahasa tersebut: *Query* dari kalimat target menanyakan informasi yang sesuai kepada *Key* dan *Value* dari kalimat sumber agar terjemahan akurat terhadap teks asal.

---

## 12. Referensi

1. Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR 2015.
2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
3. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS 2014.
4. Xu, K., Ba, J., Kiros, R., Cho, K., Courville, A., Salakhutdinov, R., Zemel, R., & Bengio, Y. (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. ICML 2015.
