---
id: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:biological-inspiration-vs-computational-attention
title: "Biological Inspiration vs Computational Attention"
type: concept
status: active
confidence: 0.92
tags:
  - transformer
  - large-language-model
  - attention-mechanism
  - cognitive-science
  - computational-neuroscience
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T19:58:09Z"
sources:
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
relations:
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:pengertian-attention
    type: relates_to
    note: Membahas akar konseptual dan perbedaan antara perhatian biologis manusia dan mekanisme attention komputasional
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:query-key-dan-value
    type: relates_to
    note: Proyeksi Query dalam attention komputasional beranalogi dengan sinyal top-down pada perhatian kognitif
  - target: okf:concept:transformer-llm:transformer-architecture:attention-mechanism:softmax-function
    type: relates_to
    note: Softmax dalam attention komputasional memiliki paralel matematis dengan divisive normalization pada korteks biologis
generated:
  by: gemini:hydrogen
  at: "2026-12-20T00:00:00+07:00"
---

# Biological Inspiration vs Computational Attention

> [!ABSTRACT] Ringkasan Singkat
> **Biological Inspiration vs Computational Attention** mengkaji hubungan konseptual, kesamaan prinsipal, serta perbedaan arsitektural antara **perhatian selektif biologis** pada sistem saraf manusia (*selective cognitive attention*) dan **mekanisme *attention* komputasional** pada *deep learning* serta [[arsitektur-transformer|Arsitektur Transformer]]. Meskipun keduanya sama-sama memecahkan masalah pemfokusan informasi relevan di tengah kebisingan data, *attention* komputasional bukan sekadar simulasi otak biologis—ia membuang keterbatasan pemrosesan serial biologis demi paralelisme matriks penuh.

---

## 1. Prasyarat Pengetahuan dan Dasar-Dasar

Untuk memahami perbandingan antara **Biological Attention** dan **Computational Attention**, pembaca perlu memahami konsep dasar berikut:

1. **Konsep Dasar Pemrosesan Informasi dan Kapasitas Terbatas**
   - Baik sistem biologis (otak) maupun sistem komputasi (jaringan saraf) menghadapi situasi di mana jumlah sinyal masukan jauh lebih besar daripada kapasitas pemrosesan yang efisien pada satu waktu.
   - *Attention* bertindak sebagai mekanisme alokasi sumber daya (*resource allocation*) yang memprioritaskan sinyal bernilai tinggi dan menekan sinyal pengganggu (*noise*).

2. **[[pengertian-attention|Pengertian Attention]] dalam *Deep Learning***
   - Pemahaman dasar bahwa dalam [[scaled-dot-product-attention|Scaled Dot-Product Attention]], model menghitung bobot probabilitas $\alpha_{ij}$ menggunakan [[query-key-dan-value|Query, Key, dan Value]] untuk membentuk representasi kontekstual melalui [[weighted-sum|Weighted Sum]].

3. **Dasar Ilmu Kognitif (*Cognitive Science*): *Bottom-Up* vs *Top-Down***
   - ***Bottom-Up* (*Exogenous / Stimulus-Driven*):** Perhatian tertarik secara otomatis oleh rangsangan fisik yang mencolok (misalnya kilatan cahaya terang atau suara keras).
   - ***Top-Down* (*Endogenous / Goal-Driven*):** Perhatian diarahkan secara sadar berdasarkan tujuan atau pertanyaan internal (misalnya mencari teman berbaju merah di tengah kerumunan).

---

## 2. Pernyataan Masalah dan Motivasi

### Masalah Utama yang Diselesaikan
Setiap detik, mata dan telinga manusia menerima jutaan bit data sensorik, namun korteks sadar hanya mampu memproses sebagian kecilnya secara mendalam. Tanpa penyaringan selektif, organisme akan mengalami kelebihan beban kognitif (*cognitive overload*). Masalah serupa muncul pada kecerdasan buatan: ketika model bahasa membaca dokumen sepanjang ribuan kata atau gambar beresolusi tinggi, tidak semua token atau piksel memiliki bobot kepentingan yang sama untuk tugas tertentu.

### Mengapa Perbandingan Ini Penting secara Akademis dan Praktis
- **Menghindari Antropomorfisme Berlebihan:** Banyak pemula mengira *Transformer* bekerja persis seperti otak manusia saat membaca. Memahami batas analogi biologis membantu kita mengerti *mengapa* LLM memiliki kekuatan (paralelisme superhuman) sekaligus kelemahan (kompleksitas memori kuadratik $O(n^2)$) yang sangat berbeda dari manusia.
- **Inspirasi Riset Masa Depan:** Keterbatasan energi dan memori pada LLM modern (seperti biaya $O(n^2)$ pada konteks panjang) mendorong peneliti kembali melirik mekanisme biologis—seperti *sparse attention*, *working memory* terbatas, dan *predictive coding*—untuk merancang arsitektur AI yang lebih hemat energi.

---

## 3. Definisi dan Konsep Inti

### 3.1 *Biological Attention* (Perhatian Kognitif & Neurobiologis)
Dalam psikologi kognitif klasik (William James, 1890), *attention* adalah pengambilan kendali oleh pikiran secara jelas atas satu dari beberapa objek atau rangkaian pemikiran yang tampak hadir secara simultan, yang menuntut penarikan diri dari hal-hal lain agar dapat menangani objek fokus tersebut secara efektif.

Dalam neurosains modern, konsep ini dijelaskan oleh beberapa model utama:
- **Filter Bottleneck (Broadbent, 1958):** Saluran sensorik memiliki kapasitas terbatas sehingga hanya informasi yang lolos saringan (*selective filter*) yang diproses ke tahap semantik lanjut.
- **Spotlight Metaphor (Posner, 1980):** Perhatian bekerja seperti lampu sorot (*attentional spotlight*) yang menyorot satu wilayah ruang visual tertentu secara bergantian.
- **Biased Competition & Divisive Normalization (Desimone & Duncan, 1995; Reynolds & Heeger, 2009):** Neuron-neuron di korteks saling bersaing merepresentasikan stimulus; sinyal *top-down* memihak (*bias*) neuron yang relevan sambil menekan aktivitas neuron pesaing melalui normalisasi pembagian (*divisive normalization*).

### 3.2 *Computational Attention* (Mekanisme *Attention* pada AI)
Dalam pembelajaran mesin, *attention* adalah mekanisme matematis terdiferensiasi yang memetakan satu atau lebih *Query* terhadap himpunan pasangan *Key-Value* untuk menghasilkan kombinasi berbobot (*soft attention*) atau pemilihan indeks diskrit (*hard attention*).

### Tabel Perbandingan: *Biological Attention* vs *Computational Attention*

| Dimensi Perbandingan | *Biological Attention* (Otak Manusia) | *Computational Attention* (Transformer / LLM) |
| :--- | :--- | :--- |
| **Tujuan Fungsional** | Mengatasi keterbatasan kapasitas pemrosesan korteks dan energi metabolik | Menimbang relevansi konteks jarak jauh secara dinamis tanpa *bottleneck* RNN |
| **Sifat Pemrosesan** | Sebagian besar **serial / fokus tunggal** (*spotlight* berpindah berurutan) | **Paralel penuh** (*all-to-all* dalam satu matriks $Q K^\top$ per lapisan) |
| **Mekanisme Seleksi** | *Biased competition*, inhibisi lateral, dan gerakan mata (*saccades*) | Perkalian *dot product*, *scaling* $\frac{1}{\sqrt{d_k}}$, dan normalisasi *softmax* |
| **Sinyal *Top-Down* vs *Bottom-Up*** | Interaksi dua arah antara korteks prefrontal (*top-down*) dan sensorik (*bottom-up*) | *Query* ($Q$) bertindak mirip sinyal *top-down*; *Key* ($K$) mirip fitur stimulus *bottom-up* |
| **Kapasitas Memori Kerja** | Sangat terbatas ($\approx 4 \pm 1$ *chunks*, Cowan) | Terbatas hanya oleh VRAM GPU dan jendela konteks ($4\text{K} - 1\text{M}+$ token) |
| **Konsumsi Daya** | $\approx 20\text{ Watt}$ untuk seluruh otak | Ratusan hingga ribuan Watt per GPU klaster |
| **Bentuk Matematika** | *Divisive normalization* pada laju tembak (*firing rate*) neuron | Fungsi *Softmax* pada *logits* kontinu ($A = \text{softmax}(QK^\top / \sqrt{d_k})$) |

### Klarifikasi Miskonsepsi Umum
- **Miskonsepsi 1:** *"Self-Attention pada Transformer meniru cara neuron biologis berkomunikasi."*  
  **Fakta:** Tidak secara harfiah. *Self-Attention* menghitung interaksi berpasangan $n \times n$ secara serentak menggunakan aljabar matriks dan diperbarui lewat *backpropagation*—dua hal yang tidak memiliki padanan biologis langsung di sinapsis otak.
- **Miskonsepsi 2:** *"Otak manusia menggunakan Hard Attention, sedangkan AI hanya menggunakan Soft Attention."*  
  **Fakta:** Gerakan mata manusia (*foveation / saccades*) memang menyerupai *hard attention* karena hanya memfokuskan resolusi tinggi ke satu titik dalam satu waktu. Namun di tingkat korteks internal, penguatan sinaptik bersifat kontinu (mirip *soft weighting*), sedangkan di AI juga dikenal *Hard Attention* (misalnya pada model pengenalan visual berbasis *Reinforcement Learning* oleh Mnih et al., 2014).

---

## 4. Penjelasan Teknis Mendalam

### 4.1 Jembatan Konseptual: *Divisive Normalization* vs *Softmax*
Menariknya, meskipun dikembangkan secara independen, mekanisme normalisasi pada otak dan pada Transformer memiliki kemiripan matematis yang kuat:
- Pada **korteks visual biologis**, model *Normalization* (Carandini & Heeger, 2012) menyatakan bahwa respons akhir neuron ke-$i$ ($R_i$) adalah rasio antara eksitasi dorongan neuron tersebut terhadap jumlah aktivitas seluruh populasi neuron tetangganya (ditambah konstanta semi-saturasi $\sigma$):
  $$R_i = \gamma \frac{D_i^n}{\sigma^n + \sum_j D_j^n}$$
- Pada **Transformer**, [[softmax-function|fungsi Softmax]] juga membagi eksponensial skor satu token terhadap jumlah eksponensial seluruh token lain:
  $$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_m \exp(e_{im})}$$
Keduanya sama-sama menciptakan **kompetisi antar-kandidat (*winner-take-most*)**: ketika satu stimulus/token sangat dominan, penyebut membesar dan secara otomatis menekan respons terhadap kandidat lain yang lebih lemah.

### 4.2 Paralelisme *Multi-Head* vs *Bottleneck* Kesadaran Manusia
Manusia mengalami kesulitan berat jika harus memantau tiga percakapan berbeda secara bersamaan (*Cocktail Party Effect* memaksa kita memilih satu aliran suara dan menekan sisanya). Sebaliknya, **Multi-Head Attention** pada Transformer tidak memiliki *bottleneck* kesadaran tunggal: ia menjalankan $h$ kepala (misalnya $h = 32$ atau $96$) secara **paralel sempurna** di dalam satu lapisan, di mana setiap *head* dapat menyorot pola perhatian yang sama sekali berbeda secara bersamaan (satu *head* melacak kata ganti, *head* lain melacak tanda baca, *head* lain melacak relasi waktu).

### 4.3 Dari *Hard Attention* Biologis ke *Sparse/Efficient Attention*
Sistem visual biologis sangat hemat energi karena menggunakan *fovea* (resolusi tinggi hanya di pusat pandang seluas $\sim 2^\circ$, sisanya beresolusi rendah di perifer) dan menggerakkan mata hanya ke bagian informatif. Sebaliknya, *Self-Attention* standar memproses seluruh $n \times n$ pasangan pada resolusi penuh. Untuk meniru efisiensi biologis tersebut pada konteks raksasa, peneliti AI mengembangkan:
- **Sparse / Sliding Window Attention:** Hanya memfokuskan perhatian penuh pada tetangga dekat (mirip *fovea* lokal) dan beberapa token global.
- **Vision Transformer (ViT) dengan Token Pruning / Merging:** Membuang atau menggabungkan token gambar latar belakang yang tidak informatif, menyerupai penyaringan *bottom-up* pada sistem visual manusia.

---

## 5. Formulasi Matematika dan Persamaan

Untuk membandingkan kedua paradigma secara formal, perhatikan bentuk persamaan normalisasi kompetitifnya:

### 5.1 *Divisive Normalization* (Model Neurobiologis)

$$R_i = \gamma \frac{D_i^p}{\sigma^p + \sum_{j=1}^{n} w_j D_j^p}$$

- **Cara membaca:** "Respons ter-normalisasi neuron ke-$i$ sama dengan penguatan $\gamma$ dikali dorongan eksitasi $D_i$ berpangkat $p$, dibagi konstanta semi-saturasi $\sigma^p$ ditambah jumlah berbobot aktivitas seluruh populasi neuron $j$."
- **Intuisi:** Menjaga laju tembak neuron tidak jenuh saat kontras stimulus tinggi dan menciptakan kompetisi antar-stimulus.

### 5.2 *Computational Softmax Attention* (Model Transformer)

$$\mathbf{z}_i = \sum_{j=1}^{n} \left( \frac{\exp\left(\frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}}\right)}{\sum_{m=1}^{n} \exp\left(\frac{\mathbf{q}_i^\top \mathbf{k}_m}{\sqrt{d_k}}\right)} \right) \mathbf{v}_j$$

- **Analogi Struktural:**
  - $\mathbf{q}_i$ (Query) $\leftrightarrow$ sinyal kontrol *top-down* dari korteks prefrontal yang mencari informasi spesifik.
  - $\mathbf{k}_j$ (Key) $\leftrightarrow$ fitur selektif stimulus *bottom-up* yang ditawarkan oleh area sensorik.
  - Pembagi $\sum_m \exp(\dots)$ $\leftrightarrow$ inhibisi lateral / *divisive normalization* yang memastikan total sumber daya perhatian tetap konstan ($1$).

### Tabel Simbol

| Simbol | Konteks | Makna / Deskripsi |
| :--- | :--- | :--- |
| $D_i$ | Biologis | Dorongan eksitasi awal (*driving input*) pada neuron ke-$i$ |
| $\sigma, \gamma, p$ | Biologis | Konstanta semi-saturasi, faktor skala maksimum, dan eksponen non-linearitas |
| $R_i$ | Biologis | Respons keluaran neuron setelah normalisasi kompetitif |
| $\mathbf{q}_i, \mathbf{k}_j, \mathbf{v}_j$ | Komputasional | Vektor *Query*, *Key*, dan *Value* pada *Scaled Dot-Product Attention* |
| $\mathbf{z}_i$ | Komputasional | Representasi kontekstual hasil agregasi berbobot |

---

## 6. Diagram dan Penjelasan Visual

### 6.1 Perbandingan Alur *Biological Attention* vs *Computational Attention*

```mermaid
flowchart LR
    subgraph Bio["Biological Attention (Serial & Hemat Energi)"]
        direction TB
        Sens["Input Sensorik Masif"] --> Bot["Saliency Bottom-Up"]
        Goal["Tujuan Top-Down (Prefrontal)"] --> Comp["Biased Competition & Spotlight"]
        Bot --> Comp
        Comp --> Focus["Fokus Terbatas (Serial / 1-4 Chunks)"]
    end

    subgraph CompAttn["Computational Attention (Paralel & Matriks)"]
        direction TB
        Tok["Seluruh Token Input X"] --> QKV["Proyeksi Q, K, V"]
        QKV --> Mat["Matriks Skor Q*K^T / sqrt(d_k)"]
        Mat --> Soft["Softmax (Kompetisi per Baris)"]
        Soft --> Multi["Multi-Head Output Paralel (Semua Token)"]
    end
```

**Penjelasan Diagram 6.1:**
*Biological Attention* memadukan sinyal *bottom-up* dan *top-down* untuk menyaring input masif menjadi fokus sadar yang sempit namun sangat hemat daya. Sebaliknya, *Computational Attention* memproyeksikan seluruh token sekaligus dan mengevaluasi seluruh interaksi secara paralel melalui *Multi-Head Attention*.

---

## 7. Contoh Konkret dan Ilustrasi Praktis

### Ilustrasi 1: *The Cocktail Party Effect* vs *Multi-Head Self-Attention*
Bayangkan Anda berada di sebuah ruangan pesta yang bising (terdapat 5 orang berbicara serentak + musik latar):
- **Pada Manusia (*Biological Attention*):**  
  Jika Anda memfokuskan pendengaran (*top-down query*) pada teman A yang sedang bercerita, suara teman B, C, dan musik otomatis diredam (*filter bottleneck*). Apabila tiba-tiba seseorang di sudut ruangan menyebut nama Anda, sinyal *bottom-up* yang sangat menonjol itu membajak *spotlight* Anda—namun saat itu terjadi, Anda langsung kehilangan beberapa kata dari cerita teman A karena kapasitas fokus Anda **bersifat serial dan terbatas**.
- **Pada Transformer (*Computational Attention*):**  
  Jika transkrip kelima percakapan dimasukkan ke dalam *Multi-Head Attention* dengan 8 *head*, *Head 1* dapat memberi bobot tinggi pada percakapan A, *Head 2* secara bersamaan melacak percakapan B, *Head 3* memantau kata kunci nama Anda, dan seterusnya—**semuanya dievaluasi dalam satu langkah paralel** tanpa saling menghilangkan informasi di *head* lain.

### Ilustrasi 2: Membaca Kalimat Ambigu
Perhatikan kalimat: *"Ia meletakkan gelas di atas **meja** karena **itu** sudah penuh."*
- **Manusia:** Mata melakukan *regressive saccade* (melirik mundur secara fisik ke kata *"meja"* atau *"gelas"*) untuk memastikan rujukan kata *"itu"* ketika terjadi ambiguitas.
- **Transformer:** Tidak perlu "melirik mundur" secara sekuensial. Token *"itu"* langsung menghitung *dot product* terhadap seluruh kata sebelumnya sekaligus dalam satu matriks $Q K^\top$ dan mengagregasi konteksnya via *weighted sum*.

---

## 8. Ringkasan dan Poin-Poin Penting

1. **Akar Kesamaan:** Baik *biological attention* maupun *computational attention* sama-sama menyelesaikan masalah **alokasi fokus selektif** melalui mekanisme kompetisi antar-kandidat (*divisive normalization* vs *softmax*).
2. **Analogi Peran:** Sinyal *top-down* kognitif beranalogi dengan vektor **Query ($Q$)**, sedangkan fitur stimulus *bottom-up* beranalogi dengan **Key ($K$)**.
3. **Perbedaan Fundamental:** Perhatian sadar manusia bersifat **serial, berkapasitas sempit, dan hemat energi** ($\sim 20\text{ W}$), sedangkan *Self-Attention* Transformer bersifat **paralel penuh ($O(1)$ sekuensial), berkapasitas lebar, namun mahal secara kuadratik ($O(n^2)$)**.
4. **Arah Riset Terkini:** Upaya menekan biaya $O(n^2)$ pada LLM modern (seperti *Sparse Attention* dan *Token Pruning*) justru bergerak kembali mengadopsi prinsip efisiensi selektif sistem biologis.

---

## 9. Kartu Referensi Cepat (*Cheatsheet*)

- **Konsep Biologis Utama:** *Selective Filter* (Broadbent), *Spotlight* (Posner), *Biased Competition* (Desimone & Duncan), *Divisive Normalization* (Carandini & Heeger).
- **Paralel Komputasional:**
  - *Top-Down Goal* $\approx$ **Query ($Q$)**
  - *Bottom-Up Stimulus Feature* $\approx$ **Key ($K$)**
  - *Divisive Normalization* $\approx$ **Softmax**
  - *Foveated Vision / Saccades* $\approx$ **Hard / Sparse Attention**
- **Keunggulan Manusia:** Efisiensi energi ($\sim 20\text{ W}$), pemrosesan adaptif tanpa biaya $O(n^2)$.
- **Keunggulan Transformer:** Paralelisme *all-to-all* simultan lewat *Multi-Head Attention* tanpa kehilangan konteks paralel.

---

## 10. Evaluasi Pemahaman (*Knowledge Assessment*)

1. **(Konseptual)** Jelaskan perbedaan antara pemrosesan *top-down* dan *bottom-up* dalam *biological attention*, lalu sebutkan padanan konseptual terdekatnya pada mekanisme [[query-key-dan-value|Query, Key, dan Value]] di Transformer!
2. **(Analitis)** Mengapa sistem visual manusia menggunakan mekanisme mirip *hard attention* (gerakan mata *saccades* dan *fovea*), sedangkan arsitektur Transformer standar lebih memilih *soft attention* (*softmax*)?
3. **(Komparatif)** Bandingkan persamaan *Divisive Normalization* pada neurosains dengan fungsi *Softmax* pada *computational attention*. Apa kesamaan fungsional utama dari penyebut pada kedua persamaan tersebut?
4. **(Analitis - Keterbatasan)** Jelaskan mengapa fenomena *Cocktail Party Effect* menunjukkan keterbatasan *bottleneck* pada perhatian manusia yang tidak dialami oleh *Multi-Head Attention* pada Transformer!
5. **(Terapan - Riset AI)** Berikan satu contoh bagaimana prinsip efisiensi *biological attention* menginspirasi teknik optimasi pada *Transformer* atau *Vision Transformer* modern!

---

## 11. Kunci Jawaban dan Penjelasan

1. **Jawaban Soal 1:**
   *Bottom-up attention* dipicu secara pasif/otomatis oleh ciri fisik stimulus yang mencolok di lingkungan, sedangkan *top-down attention* diarahkan secara aktif berdasarkan tujuan atau pertanyaan internal. Pada Transformer, **Query ($Q$)** berperan mirip sinyal *top-down* (apa yang sedang dicari token untuk menyelesaikan tugas), sementara **Key ($K$)** berperan mirip fitur stimulus *bottom-up* yang ditawarkan oleh setiap token untuk dicocokkan.

2. **Jawaban Soal 2:**
   Manusia berevolusi dengan keterbatasan energi metabolik dan jumlah serabut saraf optik, sehingga hanya mampu memproses detail tinggi di titik pusat (*fovea*) secara bergantian (*hard selection*). Sebaliknya, dalam *deep learning* di GPU, pemilihan diskrit (`argmax` / *hard attention*) **tidak terdiferensiasi** sehingga sulit dilatih dengan *backpropagation*; *soft attention* berbasis *softmax* bersifat halus, terdiferensiasi penuh, dan dapat dieksekusi paralel pada matriks GPU.

3. **Jawaban Soal 3:**
   Penyebut pada *Divisive Normalization* ($\sigma^p + \sum_j w_j D_j^p$) dan penyebut pada *Softmax* ($\sum_m \exp(e_{im})$) sama-sama berfungsi sebagai **mekanisme inhibisi kompetitif**: keduanya menormalkan aktivitas satu elemen relatif terhadap total aktivitas seluruh kandidat di sekitarnya. Jika satu kandidat sangat kuat, penyebut membesar sehingga bobot kandidat lainnya otomatis tertekan (*winner-take-most*).

4. **Jawaban Soal 4:**
   Pada *Cocktail Party Effect*, kapasitas kesadaran serial manusia hanya sanggup memproses satu aliran percakapan secara mendalam pada satu waktu; ketika fokus berpindah ke stimulus baru, aliran lama terputus. Sebaliknya, *Multi-Head Attention* memiliki banyak *head* independen yang berjalan **paralel penuh** di GPU, sehingga model dapat melacak puluhan relasi atau aliran konteks yang berbeda secara bersamaan dalam satu lapisan.

5. **Jawaban Soal 5:**
   Salah satu contohnya adalah **Sparse / Sliding Window Attention** (pada Longformer / Mistral) atau **Token Pruning** pada *Vision Transformer* (ViT). Alih-alih memproses seluruh $n \times n$ interaksi dengan resolusi penuh seperti *Self-Attention* standar, metode ini hanya mengalokasikan komputasi penuh pada wilayah lokal atau token paling informatif—meniru cara *fovea* biologis menghemat energi dengan mengabaikan latar belakang yang redundan.

---

## 12. Referensi

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. NeurIPS, 30. Sumber lokal: `raw/papers/arXiv-1706.03762v7/ms.tex`.
2. Lindsay, G. W. (2020). *Attention in Psychology, Neuroscience, and Machine Learning*. Frontiers in Computational Neuroscience, 14, 29.
3. Carandini, M., & Heeger, D. J. (2012). *Normalization as a canonical neural computation*. Nature Reviews Neuroscience, 13(1), 51–62.
4. Desimone, R., & Duncan, J. (1995). *Neural mechanisms of selective visual attention*. Annual Review of Neuroscience, 18(1), 193–222.
5. Mnih, V., Heess, N., Graves, A., & Kavukcuoglu, K. (2014). *Recurrent Models of Visual Attention*. NeurIPS 2014.
