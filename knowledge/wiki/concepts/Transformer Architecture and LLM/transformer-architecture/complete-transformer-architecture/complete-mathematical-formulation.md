---
id: okf:concept:transformer-llm:transformer-architecture:complete-transformer-architecture:complete-mathematical-formulation
title: "Complete Mathematical Formulation"
type: concept
status: draft
confidence: 0.5
tags:
  - transformer
  - large-language-model
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-13T00:00:00Z"
sources: 
  - path: raw/papers/arXiv-1706.03762v7/ms.tex
    title: Attention Is All You Need (Vaswani et al., 2017)
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/model_architecture.tex
    title: Transformer Model Architecture
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/why_self_attention.tex
    title: Why Self-Attention
    credibility: high
  - path: raw/papers/arXiv-1706.03762v7/results.tex
    title: Transformer Machine Translation Results
    credibility: high
relations: 
  - target: okf:concept:mekanisme-self-attention
    type: depends_on
    note: Transformer menggantikan lapisan rekuren dan konvolusi sepenuhnya dengan mekanisme self-attention
  - target: okf:system:transformer-explainer
    type: relates_to
    note: Transformer Explainer memvisualisasikan varian decoder-only Transformer (GPT-2) secara interaktif
---

# Persamaan Matematika Arsitektur Transformer

# **Persamaan Matematika Arsitektur Transformer: Dari Teks hingga Prediksi**

Arsitektur Transformer dapat dijelaskan sebagai rangkaian transformasi matematika. Data awal berupa teks diubah menjadi token, kemudian menjadi representasi numerik (vector), diperkaya dengan informasi posisi (positional encoding), diproses melalui mekanisme Attention, dan akhirnya menghasilkan output.

Kita akan membahasnya secara berurutan, mulai dari input teks sampai output Transformer, termasuk encoder, decoder, dan proses prediksi.

## **1. Gambaran keseluruhan proses Transformer**

Secara konseptual, alurnya adalah:

**Input Text**

"Saya belajar Transformer"

**Tokenization**

[Saya, belajar, Trans, former]

**Token ID**

[125, 843, 2910, 517]

**Embedding**

Setiap token menjadi vector berdimensi d

**Positional Encoding**

Menambahkan informasi posisi token

**Transformer Blocks**

Multi-Head Attention → Feed Forward Network → Residual → Layer Normalization

**Output Projection + Softmax**

Menghasilkan probabilitas token berikutnya

**Output Text**

Token dipilih dan diubah kembali menjadi teks

Catatan: Ini merupakan gambaran umum Transformer berbasis token. Implementasi encoder-only seperti BERT, decoder-only seperti GPT, dan encoder-decoder seperti T5 memiliki perbedaan pada beberapa tahap.

# **BAGIAN I — INPUT DAN REPRESENTASI DATA**

## **2. Text Input — Input berupa teks**

Misalnya kita memberikan kalimat:

$$
X = \text{"Saya belajar AI"}
$$

Di sini:

| Simbol | Arti |
| --- | --- |
| $X$ | Input berupa teks |
| $\text{Saya belajar AI}$ | Isi kalimat yang diberikan |

Cara membaca:

"X adalah teks yang menjadi masukan bagi Transformer."

Pada tahap ini data masih berupa string atau rangkaian karakter. Neural network belum dapat langsung melakukan operasi matematika terhadap string tersebut.

Karena itu, teks harus diubah menjadi representasi numerik.

## **3. Tokenization — Memecah teks menjadi token**

Tokenization adalah proses memecah teks menjadi unit-unit yang dapat diproses model.

Contohnya:

$$
X \rightarrow T
$$

$$
T = [t_1,t_2,t_3]
$$

Misalnya:

$$
T = [\text{Saya},\text{belajar},\text{AI}]
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $X$ | Input teks |
| $T$ | Kumpulan token |
| $t_i$ | Token ke-$i$ |
| $i$ | Indeks atau urutan token |

Cara membaca:

"Input teks X ditransformasikan menjadi kumpulan token T yang terdiri dari token pertama, kedua, dan ketiga."

**Hal penting:** Token tidak selalu sama dengan kata. Token dapat berupa kata utuh, potongan kata (subword), karakter, atau simbol khusus.

## **4. Token ID — Mengubah token menjadi angka**

Setelah tokenization, setiap token dipetakan ke sebuah bilangan integer menggunakan vocabulary model.

Persamaannya:

$$
f:T\rightarrow \mathbb{N}^{L}
$$

Atau:

$$
I=[i_1,i_2,\ldots,i_L]
$$

Contoh:

$$
I=[125,843,2910]
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $f$ | Fungsi pemetaan token |
| $T$ | Kumpulan token |
| $I$ | Kumpulan Token ID |
| $i_j$ | ID untuk token ke-$j$ |
| $L$ | Jumlah token dalam input |
| $\mathbb{N}$ | Himpunan bilangan natural |

Cara membaca:

"Fungsi f memetakan setiap token menjadi sebuah bilangan integer yang mewakili indeks token tersebut di dalam vocabulary."

Misalnya:

| Token | Token ID |
| --- | --- |
| Saya | 125 |
| belajar | 843 |
| AI | 2910 |

Perlu diperhatikan bahwa Token ID bukan representasi makna kata. Angka 2910 tidak berarti AI lebih penting daripada token 125.

Token ID hanya merupakan indeks untuk mengambil embedding.

## **5. Word Embedding — Mengubah Token ID menjadi Vector**

Ini merupakan salah satu tahap paling penting.

Transformer tidak menggunakan Token ID secara langsung untuk menghitung Attention. Token ID digunakan untuk mengambil vector dari sebuah matriks embedding.

Misalkan:

- Vocabulary berjumlah 50.000 token.
- Dimensi embedding adalah 768.

Maka matriks embedding:

$$
E\in\mathbb{R}^{50000\times768}
$$

Setiap baris mewakili vector satu token.

Persamaan embedding:

$$
\boxed{X_{\text{emb}}=E[I]}
$$

Atau untuk satu token:

$$
\boxed{e_i=E_{i,:}}
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $E$ | Matriks embedding |
| $I$ | Kumpulan Token ID |
| $E[I]$ | Mengambil baris embedding sesuai Token ID |
| $e_i$ | Vector embedding token ke-$i$ |
| $\mathbb{R}$ | Himpunan bilangan real |
| $d$ | Dimensi embedding |

Hasilnya:

$$
X_{\text{emb}}\in\mathbb{R}^{L\times d}
$$

Contoh jika terdapat 3 token dan dimensi embedding 4:

$$
X_{\text{emb}}= \begin{bmatrix} 0.12&0.45&0.31&0.82\\ 0.22&0.18&0.71&0.56\\ 0.91&0.33&0.24&0.17 \end{bmatrix}
$$

Setiap baris adalah vector untuk satu token.

Cara membaca:

"X embedding diperoleh dengan mengambil baris-baris tertentu dari matriks E berdasarkan Token ID. Hasilnya adalah matriks yang berisi representasi numerik seluruh token."

**Hal yang perlu dipahami:** Embedding bukan sekadar mengubah angka menjadi angka lain. Embedding adalah representasi numerik yang bobotnya dipelajari selama training sehingga dapat membantu model menangkap hubungan dan karakteristik token.

## **6. Positional Encoding — Memberikan informasi posisi**

Masalahnya, embedding saja belum memberikan informasi eksplisit mengenai urutan token.

Contoh:

- Saya makan nasi.
- Nasi makan saya.

Kata-katanya sama, tetapi susunan dan maknanya berbeda.

Transformer membutuhkan informasi posisi.

Pada Transformer original, positional encoding sinusoidal menggunakan dua persamaan berikut:

Untuk posisi genap:

$$
PE(pos,2i)= \sin\left( \frac{pos}{10000^{2i/d}} \right)
$$

Untuk posisi ganjil:

$$
PE(pos,2i+1)= \cos\left( \frac{pos}{10000^{2i/d}} \right)
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $PE$ | Positional Encoding |
| $pos$ | Posisi token dalam urutan |
| $i$ | Indeks pasangan dimensi |
| $d$ | Dimensi embedding |
| $\sin$ | Fungsi sinus |
| $\cos$ | Fungsi cosinus |
| $10000$ | Konstanta untuk mengatur skala frekuensi |

Cara membaca:

"Nilai positional encoding untuk suatu posisi dan dimensi genap dihitung menggunakan sinus, sedangkan dimensi ganjil dihitung menggunakan cosinus dengan skala frekuensi yang ditentukan oleh indeks dimensi."

Setelah positional encoding diperoleh, kita menggabungkannya dengan embedding:

$$
\boxed{H_0=X_{\text{emb}}+PE}
$$

Penjelasan:

- $X_{\text{emb}}$: Representasi token.
- $PE$: Informasi posisi.
- $H_0$: Representasi awal yang masuk ke Transformer.

Cara membaca:

"H nol adalah hasil penjumlahan antara embedding token dan positional encoding."

Pada implementasi modern, posisi juga bisa menggunakan learned positional embedding atau RoPE (Rotary Position Embedding), sehingga persamaan positional encoding tidak selalu sama.

# **BAGIAN II — TRANSFORMER CORE**

## **7. Self-Attention — Menghitung hubungan antartoken**

Inilah inti dari arsitektur Transformer.

Self-Attention memungkinkan setiap token memperhatikan token-token lain untuk memperoleh informasi kontekstual.

Misalnya:

"Bank tersebut berada di tepi sungai."

Kata *bank* perlu memahami hubungannya dengan kata *sungai* agar konteksnya mengarah pada tepi sungai, bukan lembaga keuangan.

Untuk melakukan proses ini, Transformer membentuk tiga representasi:

- Query (Q)
- Key (K)
- Value (V)

### **7.1 Membentuk Query, Key, dan Value**

Dalam aljabar linear dan *deep learning*, mengalikan sebuah vektor/matriks input ($X$) dengan matriks bobot ($W$) tanpa fungsi aktivasi non-linear (seperti ReLU atau Sigmoid) disebut **Proyeksi Linear** (atau transformasi linear):

Persamaan:

$$
\boxed{Q=H_0W_Q}
$$

$$
\boxed{K=H_0W_K}
$$

$$
\boxed{V=H_0W_V}
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $H_0$ | Representasi token setelah positional encoding |
| $W_Q$ | Matriks bobot Query |
| $W_K$ | Matriks bobot Key |
| $W_V$ | Matriks bobot Value |
| $Q$ | Matriks Query |
| $K$ | Matriks Key |
| $V$ | Matriks Value |

Ketiga matriks bobot tersebut dipelajari melalui proses training.

<aside>
💡

(Catatan: Pada beberapa implementasi modern seperti `nn.Linear` di PyTorch, terkadang ditambahkan vektor bias ($+b$), namun secara konsep tetap merupakan transformasi/proyeksi linear).

</aside>

Dimensi umumnya:

$$
H_0\in\mathbb{R}^{L\times d}
$$

$$
W_Q,W_K\in\mathbb{R}^{d\times d_k}
$$

$$
W_V\in\mathbb{R}^{d\times d_v}
$$

Sehingga:

$$
Q,K\in\mathbb{R}^{L\times d_k}
$$

$$
V\in\mathbb{R}^{L\times d_v}
$$

**Cara memahami Q, K, dan V:**

| Komponen | Analogi | Fungsi |
| --- | --- | --- |
| Query | Pertanyaan | Informasi apa yang sedang dicari? |
| Key | Indeks atau label | Informasi apa yang tersedia? |
| Value | Isi informasi | Informasi apa yang akan diberikan? |

Dengan demikian, Query digunakan untuk mencari kecocokan terhadap Key. Setelah kecocokan diketahui, Value digunakan untuk membentuk informasi hasil Attention.

**Apa Tujuan Melakukan *Linear Projection* Ini?**

Jika hanya menggunakan ($X$) secara langsung untuk menghitung kemiripan kata ($X \cdot X^T$), sebuah kata hanya akan selalu merasa paling mirip dengan dirinya sendiri dan kurang fleksibel menangkap hubungan tata bahasa.

Dengan memproyeksikan ($X$) ke tiga ruang vektor berbeda menggunakan ($W_Q, W_K, W_V$):

- **($X$) diubah sudut pandangnya** menjadi tiga peran spesifik: sebagai penanya (*Query*), penanda (*Key*), dan pembawa isi (*Value*).
- **Dimensinya bisa disesuaikan** (misalnya dari ($d_{model} = 512$) diproyeksikan menjadi ($d_k = 64$) pada mekanisme *Multi-Head Attention* agar komputasi lebih ringan).

### **7.2 Menghitung Attention Score**

Setelah Q dan K terbentuk, Transformer menghitung kesesuaian antara setiap Query dan Key.

Persamaan:

$$
\boxed{S=QK^T}
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $S$ | Matriks Attention Score |
| $Q$ | Matriks Query |
| $K$ | Matriks Key |
| $K^T$ | Transpose matriks Key |

Dimensi:

$$
S\in\mathbb{R}^{L\times L}
$$

Artinya, setiap token memiliki skor hubungan dengan seluruh token lainnya.

Contoh:

$$
S= \begin{bmatrix} 2&1&3\\ 4&2&1\\ 1&5&2 \end{bmatrix}
$$

Baris pertama menunjukkan skor hubungan Query token pertama dengan Key seluruh token.

Cara membaca:

"Matriks S diperoleh dari perkalian matriks Query dengan transpose matriks Key. Hasilnya menunjukkan tingkat kecocokan antara setiap Query dan seluruh Key."

### **7.3 Scaled Dot-Product Attention**

Skor tadi perlu dinormalisasi berdasarkan dimensi Query dan Key agar nilainya tidak terlalu besar.

Persamaan:

$$
\boxed{ A=\operatorname{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right) }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $A$ | Matriks Attention Weight |
| $QK^T$ | Dot product Query dan Key |
| $d_k$ | Dimensi Key |
| $\sqrt{d_k}$ | Akar kuadrat dimensi Key |
| Softmax | Fungsi normalisasi probabilistik |

Softmax dihitung untuk setiap baris:

$$
\operatorname{softmax}(s_i)= \frac{e^{s_i}}{\sum_{j=1}^{L}e^{s_j}}
$$

Di sini:

- $s_i$ adalah skor pada posisi ke-$i$.
- $e$ adalah konstanta Euler.
- $L$ adalah jumlah elemen dalam baris.

Contoh:

$$
S=[2,1,3]
$$

Setelah Softmax:

$$
A\approx[0.245,0.090,0.665]
$$

Artinya, bobot perhatian terhadap token pertama sekitar 24,5%, token kedua 9%, dan token ketiga 66,5%.

Cara membaca persamaan Attention:

"Query dikalikan dengan transpose Key, kemudian hasilnya dibagi akar dimensi Key. Selanjutnya, Softmax mengubah skor tersebut menjadi bobot perhatian."

### **7.4 Menghasilkan Attention Output**

Setelah mendapatkan Attention Weight, Transformer menggunakannya untuk menggabungkan Value.

Persamaan:

$$
\boxed{O=AV}
$$

Atau secara lengkap:

$$
\boxed{ O= \operatorname{softmax} \left( \frac{QK^T}{\sqrt{d_k}} \right)V }
$$

Penjelasan:

| Simbol | Arti |
| --- | --- |
| $O$ | Output Attention |
| $A$ | Attention Weight |
| $V$ | Value |
| $AV$ | Penjumlahan berbobot seluruh Value |

Cara membaca:

"Output Attention diperoleh dengan mengalikan Attention Weight dengan Value. Dengan demikian, setiap token memperoleh kombinasi informasi dari token-token lain sesuai bobot perhatiannya."

**Ilustrasi proses Self-Attention**

Input $H_0$

**Q**

Query

**K**

Key

**V**

Value

**Q × Kᵀ → Softmax**

Menghitung bobot perhatian

**Attention Weight × V**

Menggabungkan informasi

**Attention Output**

## **8. Multi-Head Attention — Banyak perhatian sekaligus**

Satu Attention Head hanya menggunakan satu set proyeksi Q, K, dan V.

Transformer menggunakan beberapa Attention Head agar model dapat mempelajari hubungan token dari berbagai representasi.

Misalnya:

- Head 1 mempelajari hubungan subjek dan predikat.
- Head 2 mempelajari hubungan kata benda dan kata sifat.
- Head 3 mempelajari hubungan jarak jauh.
- Head 4 mempelajari hubungan lainnya.

Ini hanya ilustrasi kemungkinan pola yang dipelajari, bukan pembagian tugas yang dipaksakan.

Persamaan satu Head:

$$
head_i= \operatorname{Attention} (Q_i,K_i,V_i)
$$

Kemudian seluruh Head digabungkan:

$$
\boxed{ MHA= \operatorname{Concat} (head_1,\ldots,head_h)W_O }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $head_i$ | Output Attention Head ke-$i$ |
| $h$ | Jumlah Attention Head |
| $Q_i,K_i,V_i$ | Q, K, V untuk Head ke-$i$ |
| $Concat$ | Menggabungkan matriks secara horizontal |
| $W_O$ | Matriks proyeksi output |
| $MHA$ | Multi-Head Attention output |

Cara membaca:

"Setiap Head menghitung Attention secara independen. Seluruh hasilnya digabungkan menggunakan Concatenation, kemudian diproyeksikan dengan matriks bobot output."

Contoh:

$$
h=8,\quad d=512
$$

Jika pembagian dimensi sama rata:

$$
d_k=d_v=\frac{512}{8}=64
$$

Masing-masing Head bekerja dengan dimensi 64. Setelah delapan Head digabungkan, dimensinya kembali menjadi 512 sebelum proyeksi output.

## **9. Residual Connection — Mempertahankan informasi sebelumnya**

Setelah Multi-Head Attention, Transformer menggunakan Residual Connection.

Persamaan:

$$
\boxed{R_1=H_0+MHA(H_0)}
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $H_0$ | Input awal Transformer Block |
| $MHA(H_0)$ | Hasil Multi-Head Attention |
| $R_1$ | Hasil penjumlahan input dan output Attention |

Cara membaca:

"R satu adalah penjumlahan antara input awal dan output Multi-Head Attention."

Mengapa dilakukan?

- Mempertahankan jalur informasi input.
- Membantu aliran gradient saat training.
- Mengurangi kesulitan dalam melatih jaringan yang dalam.

## **10. Layer Normalization — Menormalkan representasi**

Selanjutnya Transformer menggunakan Layer Normalization.

Untuk satu token dengan vector berdimensi $d$:

$$
\mu=\frac{1}{d}\sum_{i=1}^{d}x_i
$$

$$
\sigma^2=\frac{1}{d} \sum_{i=1}^{d}(x_i-\mu)^2
$$

Kemudian:

$$
\boxed{ LN(x)= \gamma\odot \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} +\beta }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $x$ | Input vector |
| $\mu$ | Rata-rata elemen vector |
| $\sigma^2$ | Varians |
| $\epsilon$ | Nilai kecil untuk stabilitas numerik |
| $\gamma$ | Parameter skala yang dipelajari |
| $\beta$ | Parameter pergeseran yang dipelajari |
| $\odot$ | Perkalian elemen per elemen |
| $LN$ | Layer Normalization |

Cara membaca:

"Setiap elemen vector dikurangi rata-ratanya, kemudian dibagi akar varians ditambah epsilon. Hasilnya dikalikan gamma dan ditambahkan beta."

Pada konfigurasi Post-LayerNorm seperti Transformer original:

$$
\boxed{H_1=LN(H_0+MHA(H_0))}
$$

Catatan: Banyak Transformer modern menggunakan Pre-LayerNorm, yaitu normalisasi dilakukan sebelum sublayer Attention atau Feed Forward.

## **11. Feed Forward Network (FFN)**

Setelah Attention, Transformer memproses setiap token melalui jaringan neural network berbentuk Feed Forward.

Persamaannya:

$$
\boxed{ FFN(x)= W_2\phi(W_1x+b_1)+b_2 }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $x$ | Input vector |
| $W_1$ | Matriks bobot layer pertama |
| $W_2$ | Matriks bobot layer kedua |
| $b_1,b_2$ | Bias |
| $\phi$ | Fungsi aktivasi |
| $FFN$ | Feed Forward Network |

Salah satu fungsi aktivasi yang digunakan adalah GELU:

$$
GELU(x)=x\Phi(x)
$$

Di mana $\Phi(x)$ adalah fungsi distribusi kumulatif normal standar.

Pada Transformer original, aktivasi yang digunakan adalah ReLU:

$$
ReLU(x)=\max(0,x)
$$

Contoh dimensi:

$$
512\rightarrow2048\rightarrow512
$$

Artinya:

1. Input vector berdimensi 512.
2. Diperluas menjadi 2048.
3. Diproses fungsi aktivasi.
4. Dikembalikan menjadi 512.

Hal penting: FFN diterapkan secara terpisah pada setiap posisi token menggunakan parameter yang sama.

## **12. Residual Connection dan Layer Normalization kedua**

Setelah FFN, dilakukan penjumlahan residual dan normalisasi lagi.

Persamaan:

$$
\boxed{ H_2=LN(H_1+FFN(H_1)) }
$$

Penjelasan:

- $H_1$: Output setelah Attention dan normalisasi.
- $FFN(H_1)$: Hasil Feed Forward.
- $H_2$: Output Transformer Block.

Cara membaca:

"H dua diperoleh dengan menjumlahkan H satu dengan output Feed Forward, kemudian hasilnya dinormalisasi menggunakan Layer Normalization."

## **13. Transformer Block dan pengulangan layer**

Seluruh proses Attention, Residual, Layer Normalization, FFN, dan Residual kembali merupakan satu Transformer Block.

Pada Transformer dengan $N$ layer, blok ini diulang sebanyak $N$ kali.

Secara matematis:

$$
\boxed{ H_l=TransformerBlock_l(H_{l-1}) }
$$

Untuk seluruh layer:

$$
H_N= TransformerBlock_N( \cdots TransformerBlock_2( TransformerBlock_1(H_0)))
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $l$ | Indeks layer |
| $N$ | Jumlah Transformer Block |
| $H_{l-1}$ | Input layer ke-$l$ |
| $H_l$ | Output layer ke-$l$ |
| $H_N$ | Output dari Transformer terakhir |

Cara membaca:

"Output setiap Transformer Block menjadi input bagi Transformer Block berikutnya."

Inilah yang membuat Transformer mampu membangun representasi semakin kompleks dari satu layer ke layer berikutnya.

# **BAGIAN III — MENGUBAH REPRESENTASI MENJADI OUTPUT**

## **14. Linear Projection — Mengubah vector menjadi vocabulary score**

Setelah melewati seluruh Transformer Block, kita memperoleh representasi akhir:

$$
H_N\in\mathbb{R}^{L\times d}
$$

Namun, representasi ini belum merupakan kata atau token yang dapat ditampilkan.

Kita perlu mengubahnya menjadi skor untuk seluruh token dalam vocabulary.

Persamaannya:

$$
\boxed{Z=H_NW_{\text{vocab}}+b}
$$

Dimensi:

$$
W_{\text{vocab}}\in\mathbb{R}^{d\times V}
$$

$$
Z\in\mathbb{R}^{L\times V}
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $H_N$ | Output Transformer terakhir |
| $W_{\text{vocab}}$ | Matriks bobot proyeksi vocabulary |
| $b$ | Bias |
| $Z$ | Matriks Logits |
| $V$ | Ukuran vocabulary |
| $d$ | Dimensi hidden representation |

Cara membaca:

"Representasi akhir Transformer dikalikan dengan matriks bobot vocabulary dan ditambahkan bias untuk menghasilkan skor setiap kemungkinan token."

Misalnya vocabulary memiliki 50.000 token, maka untuk setiap posisi token, model menghasilkan 50.000 skor.

## **15. Softmax — Mengubah Logits menjadi probabilitas**

Logits merupakan skor mentah. Agar dapat diinterpretasikan sebagai distribusi probabilitas, kita menggunakan Softmax.

Persamaan:

$$
\boxed{ P(t_i\mid context)= \frac{e^{z_i}} {\sum_{j=1}^{V}e^{z_j}} }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $P(t_i\mid context)$ | Probabilitas token ke-$i$ berdasarkan konteks |
| $z_i$ | Logit token ke-$i$ |
| $V$ | Jumlah token dalam vocabulary |
| $e$ | Konstanta Euler |
| $\sum$ | Penjumlahan seluruh nilai |

Contoh:

Misalkan model menghasilkan:

| Token | Probabilitas |
| --- | --- |
| saham | 0,65 |
| obligasi | 0,20 |
| emas | 0,10 |
| lainnya | 0,05 |

Maka model memperkirakan bahwa token berikutnya adalah "saham" dengan probabilitas 65%.

Cara membaca:

"Probabilitas sebuah token diperoleh dengan membagi eksponensial logit token tersebut dengan jumlah eksponensial seluruh logits vocabulary."

## **16. Token Selection — Memilih token berikutnya**

Setelah mendapatkan probabilitas, model menentukan token berikutnya.

Salah satu metode sederhana adalah Greedy Decoding:

$$
\boxed{ t_{\text{next}}= \underset{t_i}{\operatorname{argmax}}\ P(t_i\mid context) }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $t_{\text{next}}$ | Token berikutnya |
| $\operatorname{argmax}$ | Mencari nilai dengan probabilitas terbesar |
| $P$ | Distribusi probabilitas token |

Cara membaca:

"Token berikutnya dipilih dari token yang memiliki probabilitas paling tinggi."

Selain Greedy Decoding, ada beberapa metode lain:

- Temperature Sampling.
- Top-K Sampling.
- Top-P atau Nucleus Sampling.
- Beam Search.

Jadi, pemilihan token tidak selalu mengambil probabilitas tertinggi.

## **17. Detokenization — Mengubah Token ID kembali menjadi teks**

Setelah token dipilih, Token ID dikembalikan menjadi token melalui vocabulary.

Persamaan:

$$
t_{\text{next}}=f^{-1}(i_{\text{next}})
$$

Kemudian token-token yang sudah dihasilkan digabungkan:

$$
Y=Detokenize([t_1,t_2,\ldots,t_n])
$$

Penjelasan:

- $f^{-1}$: Pemetaan balik dari Token ID menjadi token.
- $Y$: Output teks.
- $n$: Jumlah token output.

Cara membaca:

"Detokenization menggabungkan token-token hasil prediksi menjadi teks yang dapat dibaca manusia."

## **18. Autoregressive Generation — Menghasilkan teks secara berulang**

Pada model seperti GPT, proses prediksi dilakukan secara autoregressive.

Artinya, token yang sudah dihasilkan digunakan kembali sebagai bagian dari konteks untuk memprediksi token berikutnya.

Persamaannya:

$$
\boxed{ P(Y\mid X)= \prod_{t=1}^{n} P(y_t\mid X,y_1,\ldots,y_{t-1}) }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $X$ | Input atau prompt |
| $Y$ | Output yang dihasilkan |
| $y_t$ | Token output ke-$t$ |
| $n$ | Jumlah token output |
| $P$ | Probabilitas |
| $\prod$ | Perkalian seluruh probabilitas kondisional |

Cara membaca:

"Probabilitas seluruh rangkaian output merupakan hasil perkalian probabilitas setiap token berdasarkan input dan seluruh token sebelumnya."

Contoh:

**Ilustrasi autoregressive generation**

1. **Prompt**
    
    "Harga saham"
    
2. **Prediksi token 1**
    
    "Harga saham naik"
    
3. **Prediksi token 2**
    
    "Harga saham naik karena"
    
4. **Prediksi token 3**
    
    "Harga saham naik karena permintaan"
    
5. **Prediksi token 4**
    
    "Harga saham naik karena permintaan meningkat."
    

Setiap token baru ditambahkan ke konteks sebelum prediksi berikutnya dilakukan.

# **BAGIAN IV — PROSES TRAINING TRANSFORMER**

Sampai tahap sebelumnya, kita sudah memahami bagaimana Transformer melakukan inference atau menghasilkan prediksi.

Namun, dari mana model mendapatkan nilai matriks $W_Q$, $W_K$, $W_V$, embedding, dan parameter lainnya?

Jawabannya adalah melalui proses training.

## **19. Loss Function — Mengukur kesalahan prediksi**

Pada training, model membandingkan probabilitas prediksi dengan token sebenarnya.

Salah satu fungsi loss yang digunakan adalah Cross Entropy.

$$
\boxed{ \mathcal{L}= -\frac{1}{n} \sum_{t=1}^{n} \log P(y_t\mid context_t) }
$$

Penjelasan simbol:

| Simbol | Arti |
| --- | --- |
| $\mathcal{L}$ | Nilai Loss |
| $n$ | Jumlah token training |
| $y_t$ | Token sebenarnya |
| $P(y_t\mid context_t)$ | Probabilitas token sebenarnya |
| $\log$ | Logaritma natural |
| $\sum$ | Penjumlahan |

Cara membaca:

"Loss diperoleh dari negatif rata-rata logaritma probabilitas token yang benar menurut prediksi model."

Prinsipnya:

- Prediksi benar dengan probabilitas tinggi → Loss kecil.
- Prediksi benar dengan probabilitas rendah → Loss besar.

## **20. Backpropagation — Menghitung gradient**

Setelah Loss diperoleh, model menghitung gradient untuk mengetahui bagaimana setiap parameter memengaruhi kesalahan prediksi.

Persamaan:

$$
\boxed{ \nabla_{\theta}\mathcal{L} = \frac{\partial\mathcal{L}}{\partial\theta} }
$$

Penjelasan:

| Simbol | Arti |
| --- | --- |
| $\theta$ | Seluruh parameter model |
| $\mathcal{L}$ | Loss |
| $\nabla_\theta$ | Gradient terhadap parameter |
| $\partial$ | Turunan parsial |

Parameter $\theta$ mencakup:

- Embedding weights.
- Query weights.
- Key weights.
- Value weights.
- Output projection weights.
- FFN weights.
- Bias.
- Layer Normalization parameters.

Cara membaca:

"Gradient Loss terhadap parameter theta menunjukkan seberapa besar perubahan Loss apabila parameter tersebut berubah."

## **21. Optimizer — Memperbarui parameter model**

Setelah gradient dihitung, optimizer memperbarui parameter agar Loss semakin kecil.

Persamaan dasar Gradient Descent:

$$
\boxed{ \theta_{t+1}= \theta_t-\eta\nabla_\theta\mathcal{L} }
$$

Penjelasan:

| Simbol | Arti |
| --- | --- |
| $\theta_t$ | Parameter saat ini |
| $\theta_{t+1}$ | Parameter setelah diperbarui |
| $\eta$ | Learning Rate |
| $\nabla_\theta\mathcal{L}$ | Gradient Loss |

Cara membaca:

"Parameter berikutnya diperoleh dengan mengurangi parameter saat ini menggunakan learning rate dikalikan gradient Loss."

Pada Transformer modern, optimizer yang umum digunakan adalah Adam atau AdamW, bukan sekadar Gradient Descent sederhana.

Proses training kemudian diulang:

$$
Forward\rightarrow Loss\rightarrow Backward\rightarrow Update
$$

Sampai model memperoleh parameter yang mampu memprediksi pola data dengan baik.

# **BAGIAN V — PERBEDAAN ENCODER DAN DECODER**

Tidak semua Transformer memiliki struktur yang sama. Ada tiga keluarga arsitektur utama.

## **22. Encoder-only Transformer**

Input Tokens

**Encoder**

Bidirectional Self-Attention

FFN + Residual + LayerNorm

Contextual Representation

Task-specific Output

Contoh: BERT.

Encoder menggunakan Self-Attention yang memungkinkan token memperhatikan token sebelum dan sesudahnya.

Secara umum:

$$
H=Encoder(X)
$$

Cocok untuk:

- Klasifikasi teks.
- Sentiment analysis.
- Named Entity Recognition.
- Pemahaman konteks.

## **23. Decoder-only Transformer**

Input Tokens

**Decoder Blocks**

Causal Masked Self-Attention

FFN + Residual + LayerNorm

Logits + Softmax

Next Token Prediction

Contoh: GPT.

Decoder menggunakan Causal Mask agar sebuah token tidak dapat melihat token masa depan.

Persamaan Masked Attention:

$$
\boxed{ A= Softmax\left( \frac{QK^T+M}{\sqrt{d_k}} \right) }
$$

Di sini $M$ adalah causal mask.

Secara sederhana:

$$
M_{ij}= \begin{cases} 0 & j\leq i\\ -\infty & j>i \end{cases}
$$

Artinya:

- Token boleh memperhatikan dirinya sendiri dan token sebelumnya.
- Token tidak boleh memperhatikan token sesudahnya.

Cocok untuk:

- Text generation.
- Chatbot.
- Code generation.
- Time-series forecasting dengan pendekatan autoregressive.

## **24. Encoder-Decoder Transformer**

**Encoder**

Memahami input

**Decoder**

Menghasilkan output

Self-Attention

Encoder Output

Masked Self-Attention

Cross-Attention

Output

Contoh: T5.

Encoder memproses input, sedangkan decoder menghasilkan output dengan memanfaatkan informasi encoder melalui Cross-Attention.

Persamaan Cross-Attention:

$$
\boxed{ Q=H_DW_Q }
$$

$$
\boxed{ K=H_EW_K,\quad V=H_EW_V }
$$

$$
\boxed{ O=Softmax \left( \frac{QK^T}{\sqrt{d_k}} \right)V }
$$

Penjelasan:

- $H_D$: Representasi dari decoder.
- $H_E$: Representasi output encoder.
- $Q$: Query dari decoder.
- $K,V$: Key dan Value dari encoder.

Dengan demikian, decoder mencari informasi yang relevan dari hasil pemrosesan encoder.

# **BAGIAN VI — RINGKASAN SELURUH PERSAMAAN**

Berikut urutan persamaan matematika Transformer dari awal sampai akhir.

| No. | Tahapan | Persamaan utama |
| --- | --- | --- |
| 1 | Input Text | $X=\text{Text}$ |
| 2 | Tokenization | $X\rightarrow T$ |
| 3 | Token ID | $I=f(T)$ |
| 4 | Embedding | $X_{\text{emb}}=E[I]$ |
| 5 | Positional Encoding | $H_0=X_{\text{emb}}+PE$ |
| 6 | Query | $Q=H_0W_Q$ |
| 7 | Key | $K=H_0W_K$ |
| 8 | Value | $V=H_0W_V$ |
| 9 | Attention Score | $S=QK^T$ |
| 10 | Attention Weight | $A=Softmax(S/\sqrt{d_k})$ |
| 11 | Attention Output | $O=AV$ |
| 12 | Multi-Head Attention | $MHA=Concat(head_i)W_O$ |
| 13 | Residual | $R_1=H_0+MHA(H_0)$ |
| 14 | Layer Norm | $H_1=LN(R_1)$ |
| 15 | Feed Forward | $FFN(x)=W_2\phi(W_1x+b_1)+b_2$ |
| 16 | Residual + Layer Norm | $H_2=LN(H_1+FFN(H_1))$ |
| 17 | Transformer Layers | $H_l=Block_l(H_{l-1})$ |
| 18 | Linear Projection | $Z=H_NW_{\text{vocab}}+b$ |
| 19 | Softmax | $P=Softmax(Z)$ |
| 20 | Token Selection | $t=\operatorname{argmax}(P)$ |
| 21 | Detokenization | $Y=Detokenize(T)$ |

Tabel ini menggunakan bentuk konseptual Transformer dengan Post-LayerNorm untuk bagian Attention dan FFN. Implementasi aktual bisa memiliki variasi.

## **25. Kamus simbol matematika Transformer**

Agar ketika membaca paper atau source code PyTorch Anda tidak bingung, berikut kamus simbol yang paling sering ditemukan.

| Simbol | Nama | Makna |
| --- | --- | --- |
| $X$ | Input | Data masukan |
| $T$ | Tokens | Kumpulan token |
| $I$ | Token IDs | Indeks token |
| $E$ | Embedding Matrix | Matriks embedding |
| $d$ | Model Dimension | Dimensi representasi |
| $L$ | Sequence Length | Panjang urutan |
| $H$ | Hidden States | Representasi internal |
| $PE$ | Positional Encoding | Informasi posisi |
| $Q$ | Query | Representasi pencarian |
| $K$ | Key | Representasi kecocokan |
| $V$ | Value | Representasi informasi |
| $W$ | Weight | Matriks bobot |
| $b$ | Bias | Parameter bias |
| $S$ | Score | Skor Attention |
| $A$ | Attention Weight | Bobot perhatian |
| $O$ | Output | Hasil operasi |
| $h$ | Number of Heads | Jumlah Attention Head |
| $N$ | Number of Layers | Jumlah Transformer Block |
| $LN$ | Layer Norm | Normalisasi |
| $FFN$ | Feed Forward Network | Jaringan neural |
| $Z$ | Logits | Skor prediksi mentah |
| $P$ | Probability | Probabilitas |
| $\theta$ | Parameters | Parameter model |
| $\mathcal{L}$ | Loss | Kesalahan prediksi |
| $\eta$ | Learning Rate | Tingkat pembaruan parameter |

## **26. Cara memahami notasi matematika yang digunakan**

Ada beberapa notasi matematika yang perlu dikuasai karena sangat sering muncul dalam arsitektur Transformer.

| Notasi | Cara membaca | Arti |
| --- | --- | --- |
| $A+B$ | A ditambah B | Penjumlahan |
| $AB$ | A dikali B | Perkalian matriks |
| $A^T$ | A transpose | Membalik baris dan kolom |
| $A\in\mathbb{R}^{m\times n}$ | A anggota matriks real m kali n | Dimensi matriks |
| $f(x)$ | f dari x | Fungsi f terhadap x |
| $f^{-1}$ | f invers | Fungsi kebalikan |
| $\sqrt{x}$ | Akar x | Akar kuadrat |
| $\sum$ | Sigma | Penjumlahan |
| $\prod$ | Pi kapital | Perkalian berulang |
| $\partial$ | Turunan parsial | Perubahan terhadap satu variabel |
| $\nabla$ | Nabla | Operator gradient |
| $\operatorname{argmax}$ | Argumen maksimum | Mencari indeks nilai terbesar |
| $\odot$ | Hadamard product | Perkalian elemen per elemen |
| $\phi(x)$ | Phi dari x | Fungsi aktivasi |

# **27. Menghubungkan Transformer dengan prediksi saham OHLC**

Ada satu hal menarik: keseluruhan konsep Transformer di atas tidak terbatas pada teks.

Transformer dapat memproses data numerik, termasuk time series saham.

Misalnya, data Anda memiliki empat variabel:

$$
X_t= \begin{bmatrix} Open_t & High_t & Low_t & Close_t \end{bmatrix}
$$

Misalnya kita mengambil data 30 hari:

$$
X\in\mathbb{R}^{30\times4}
$$

Artinya:

- 30 adalah jumlah time steps.
- 4 adalah jumlah fitur OHLC.

Kita dapat memproyeksikannya menjadi embedding numerik:

$$
\boxed{H_0=XW_E+PE}
$$

Dengan:

$$
W_E\in\mathbb{R}^{4\times d}
$$

Kemudian proses berikutnya tetap menggunakan Attention, FFN, Residual, dan Layer Normalization.

Untuk prediksi OHLC 10 hari berikutnya, output model dapat dirancang:

$$
\boxed{ \hat{Y}\in\mathbb{R}^{10\times4} }
$$

Artinya model menghasilkan:

- 10 hari prediksi.
- Setiap hari memiliki Open, High, Low, dan Close.

Ada perbedaan penting: pada prediksi saham, output tidak harus menggunakan Softmax. Jika model melakukan regresi harga, output biasanya berupa nilai kontinu menggunakan Linear Projection.

Dengan demikian, arsitektur Transformer dapat digunakan untuk bahasa maupun data numerik. Yang berbeda terutama adalah cara membentuk input representation, positional information, dan output head.

## **28. Kesimpulan: Tiga proses fundamental Transformer**

Jika seluruh pembahasan diringkas menjadi tiga proses matematika utama:

1. Representation

**Mengubah data menjadi representasi numerik**

$$
X\rightarrow Token\rightarrow Embedding
$$

Model mendapatkan representasi numerik dari data input.

2. Contextualization

**Memahami hubungan antarrepresentasi**

$$
Attention(Q,K,V)\rightarrow FFN
$$

Model mempelajari hubungan dan membangun representasi kontekstual.

3. Prediction

**Menghasilkan output**

$$
H_N\rightarrow Linear\rightarrow Output
$$

Model mengubah representasi internal menjadi hasil yang dibutuhkan.

**Inti yang paling penting untuk dipahami:** Transformer pada dasarnya merupakan rangkaian operasi aljabar linear, perkalian matriks, fungsi aktivasi, normalisasi, dan optimisasi parameter yang disusun sedemikian rupa sehingga model dapat mempelajari representasi dan hubungan dalam data.

Saya menyarankan pembahasan berikutnya adalah melakukan **simulasi numerik Self-Attention secara manual menggunakan matriks kecil 3 × 4**, mulai dari Embedding, menghitung Q, K, V, Attention Score, Softmax, hingga menghasilkan Attention Output. Dengan begitu, setiap persamaan di atas tidak hanya dipahami secara teori, tetapi juga dapat dihitung langkah demi langkah.
