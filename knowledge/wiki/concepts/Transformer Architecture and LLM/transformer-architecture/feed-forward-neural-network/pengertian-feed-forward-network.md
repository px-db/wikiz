---
id: okf:concept:pengertian-feed-forward-network
title: "Pengertian Feed-Forward Network pada Transformer"
type: concept
status: draft
confidence: 0.9
tags:
  - transformer
  - feed-forward-network
  - neural-network
  - machine-learning
created_at: "2026-12-13T00:00:00Z"
updated_at: "2026-12-20T00:00:00+07:00"
sources:
  - path: https://arxiv.org/abs/1706.03762
    title: "Attention Is All You Need"
    credibility: high
  - path: https://arxiv.org/abs/2002.05202
    title: "GLU Variants Improve Transformer"
    credibility: high
  - path: https://arxiv.org/abs/2309.01826
    title: "One Wide Feedforward is All You Need"
    credibility: high
relations:
  - target: okf:concept:arsitektur-transformer
    type: part_of
    note: FFN adalah sublapisan di dalam blok Transformer.
  - target: okf:concept:mekanisme-self-attention
    type: relates_to
    note: Attention mencampur informasi lintas token, sedangkan FFN mentransformasikan fitur tiap posisi secara terpisah.
generated:
  by: codex
  at: "2026-12-20T00:00:00+07:00"
---

# Pengertian Feed-Forward Network pada Transformer

*Feed-forward network* (FFN), atau jaringan saraf *feed-forward*, adalah jaringan yang mengalirkan aktivasi dari masukan menuju keluaran tanpa siklus **feed-back** di dalam satu lintasan. Pada Transformer, istilah ini biasanya merujuk secara khusus pada sublapisan posisi-independen (*position-wise feed-forward network*): transformasi yang sama diterapkan pada representasi setiap token secara mandiri.

FFN melengkapi [[mekanisme-self-attention]]. Self-attention menggabungkan informasi dari posisi token lain; FFN kemudian mengolah fitur pada setiap posisi. Keduanya bekerja berurutan di dalam blok Transformer.

## 1. Prasyarat dan dasar

Vektor adalah susunan bilangan yang mewakili fitur. Dalam Transformer, setelah embedding dan sublapisan sebelumnya, satu token direpresentasikan oleh vektor berdimensi ($d_{model}$). Untuk urutan sepanjang (n), representasi token dapat ditulis sebagai matriks ($X\in\mathbb{R}^{n\times d_{model}}$), dengan setiap baris mewakili satu posisi.

Lapisan linear (atau affine) mengalikan vektor dengan matriks bobot dan menambahkan bias. Fungsi aktivasi nonlinier, misalnya ReLU atau GELU, membuat komposisi beberapa lapisan mampu memodelkan hubungan yang tidak dapat dinyatakan sebagai satu transformasi linear.

## 2. Masalah dan motivasi

Attention menyediakan komunikasi antarposisi: representasi sebuah token dapat mengambil informasi dari token lain. Namun, setelah informasi itu terkumpul, model tetap memerlukan transformasi yang lebih kaya untuk mengolah fitur lokal token tersebut. FFN menyediakan kapasitas komputasi ini melalui proyeksi ke ruang fitur tersembunyi, aktivasi nonlinier, lalu proyeksi kembali.

FFN bukan pengganti attention. Jika FFN diterapkan sendiri pada urutan, ia tidak memindahkan informasi dari satu posisi token ke posisi lain. Sebaliknya, attention tanpa transformasi FFN tidak memiliki sublapisan posisi-independen yang lazim dipakai untuk memperkaya fitur setiap token.

## 3. Definisi dan konsep inti

FFN Transformer klasik dua lapis untuk satu posisi ($x\in\mathbb{R}^{d_{model}}$) didefinisikan sebagai:

$$
\operatorname{FFN}(x)=\phi(xW_1+b_1)W_2+b_2.
$$

Di sini ($W_1\in\mathbb{R}^{d_{model}\times d_{ff}}), (W_2\in\mathbb{R}^{d_{ff}\times d_{model}}), (b_1\in\mathbb{R}^{d_{ff}}), dan (b_2\in\mathbb{R}^{d_{model}}$). Fungsi $\phi$ adalah aktivasi nonlinier. Dimensi tersembunyi ($d_{ff}$) pada Transformer awal lebih besar daripada ($d_{model}$), tetapi besar pastinya adalah pilihan desain model.

| Simbol | Arti |
|---|---|
| ($x$) | Representasi satu token yang masuk ke FFN |
| ($W_1,W_2$) | Matriks bobot yang dipelajari |
| ($b_1,b_2$) | Vektor bias yang dipelajari |
| ($d_{model}$) | Lebar representasi utama Transformer |
| ($d_{ff}$) | Lebar lapisan tersembunyi FFN |
| $\phi$ | Aktivasi, misalnya ReLU atau GELU |

Secara verbal: proyeksikan fitur token ke ruang tersembunyi, terapkan aktivasi, lalu proyeksikan hasilnya kembali ke lebar model.

## 4. Cara kerja di dalam Transformer

Untuk seluruh urutan ($X\in\mathbb{R}^{n\times d_{model}}$), operasi yang sama dilakukan pada setiap baris:

$$
\operatorname{FFN}(X)=\phi(XW_1+b_1)W_2+b_2.
$$

Bias disiarkan (*broadcast*) ke setiap posisi. Hasilnya tetap memiliki bentuk ($n\times d_{model}$). Parameter FFN dibagi antarposisi token, tetapi setiap posisi dihitung secara terpisah pada sublapisan ini. Dengan demikian, FFN bersifat posisi-independen, bukan berarti setiap token memiliki parameter FFN sendiri.

Alur ringkas blok post-normalization yang digunakan dalam formulasi Transformer awal:

```mermaid
flowchart LR
  A[Representasi token] --> B[Self-attention]
  B --> C[Residual dan normalisasi]
  C --> D[FFN yang sama pada setiap posisi]
  D --> E[Residual dan normalisasi]
  E --> F[Representasi untuk blok berikutnya]
```

Varian pre-normalization mengatur posisi LayerNorm secara berbeda. Karena itu, diagram di atas menggambarkan alur umum sublapisan, bukan satu-satunya susunan norm yang dipakai semua model.

Dalam implementasi Transformer klasik, FFN sering memakai ReLU. Model lain dapat memakai GELU atau aktivasi berpagar seperti SwiGLU; bentuk dan lebar lapisan dapat berubah, jadi formula dua lapis di atas adalah bentuk dasar, bukan definisi universal setiap FFN modern.

### Perbedaan dari MLP umum

*Multilayer perceptron* (MLP) adalah istilah umum bagi jaringan feed-forward yang terdiri dari beberapa lapisan. FFN Transformer adalah MLP yang ditempatkan sebagai sublapisan di blok Transformer dan diterapkan secara independen pada tiap posisi. Dalam percakapan teknis, “FFN” dan “MLP” kadang dipakai bergantian, tetapi konteks arsitektur menentukan maksudnya.

### Biaya komputasi dasar

Untuk satu token pada FFN dua proyeksi, jumlah operasi perkalian-akumulasi tumbuh sebanding dengan (d_{model}d_{ff}) pada tiap proyeksi. Untuk (n) token, biaya aritmetika utamanya berorde $O(nd_{model}d_{ff})$, dengan konstanta yang mencakup dua proyeksi. Parameter bobotnya berjumlah sekitar (2d_{model}d_{ff}), belum termasuk bias. Ini menjelaskan mengapa lebar FFN berpengaruh kuat pada kapasitas dan biaya model.

## 5. Contoh numerik

Ambil satu token (x=[1,2]), dengan:

$$
W_1=\begin{bmatrix}1&0&-1\\0&1&1\end{bmatrix},\quad b_1=[0,0,0],\quad
W_2=\begin{bmatrix}1&0\\0&1\\1&-1\end{bmatrix},\quad b_2=[0,0].
$$

Gunakan ReLU, $\phi(z)=\max(0,z)$, per elemen. Proyeksi pertama menghasilkan:

$$
xW_1=[1,2,1].
$$

Semua komponennya nonnegatif sehingga aktivasi ReLU tetap ([1,2,1]). Proyeksi kedua memberi:

$$
[1,2,1]W_2=[2,1].
$$

Jadi keluaran FFN adalah ([2,1]), masih berdimensi dua seperti masukan. Contoh ini hanya ilustrasi aritmetika; bobot nyata dipelajari selama pelatihan.

## 6. Kelebihan, batasan, dan penggunaan

- FFN menambahkan transformasi fitur nonlinier pada setiap posisi dan dapat dihitung paralel di sepanjang urutan.
- Pembagian parameter antarposisi membuat rancangan lebih hemat daripada memberi MLP terpisah untuk setiap posisi.
- FFN tidak melakukan pencampuran informasi lintas-token dengan sendirinya; fungsi itu ditangani attention atau mekanisme komunikasi lain.
- Proyeksi lebar dapat mengonsumsi bagian besar parameter dan komputasi blok. Riset mengeksplorasi aktivasi berpagar, pembagian bobot, serta perubahan lebar untuk menukar kapasitas, kualitas, memori, dan latensi.
- Pada beberapa arsitektur modern, FFN diganti varian seperti SwiGLU atau sparse mixture-of-experts. Detail tersebut merupakan pilihan arsitektur, bukan sifat wajib definisi FFN.

## 7. Ringkasan

FFN Transformer adalah sublapisan jaringan feed-forward yang menerapkan proyeksi, aktivasi nonlinier, dan proyeksi kembali pada setiap posisi token. Bobot yang sama digunakan pada seluruh posisi. Ia mengolah fitur lokal token setelah atau di antara tahap komunikasi seperti self-attention, dan keluaran biasanya dipertahankan pada dimensi (d_{model}) agar cocok dengan alur blok.

## 8. Kartu referensi cepat

- **Peran:** transformasi nonlinier per posisi token.
- **Bentuk dasar:** $\operatorname{FFN}(x)=\phi(xW_1+b_1)W_2+b_2$.
- **Dimensi:** (d_{model}\to d_{ff}\to d_{model}).
- **Berbagi parameter:** ya, antarposisi; komputasi posisi tetap terpisah.
- **Aktivasi:** ReLU pada formulasi awal; GELU dan aktivasi berpagar juga umum pada varian.
- **Kompleksitas utama:** $O(nd_{model}d_{ff})$ untuk urutan (n), mengabaikan konstanta.
- **Bukan fungsi FFN:** mengambil informasi token lain secara langsung.

## 9. Asesmen

1. Apa perbedaan fungsi FFN dan self-attention di dalam blok Transformer?
2. Jika (X) memiliki bentuk (n\times d_{model}), apa bentuk keluaran FFN dasar?
3. Mengapa istilah “posisi-independen” tidak berarti FFN memakai bobot berbeda untuk tiap posisi?
4. Hitung keluaran contoh numerik di atas jika aktivasi ReLU dihilangkan.
5. Bagaimana perubahan (d_{ff}) memengaruhi kapasitas dan biaya FFN secara umum?

## 10. Jawaban asesmen

1. Self-attention menggabungkan informasi antarposisi token; FFN menerapkan transformasi fitur nonlinier secara terpisah pada tiap posisi.
2. Bentuknya tetap (n\times d_{model}), karena proyeksi kedua memetakan kembali dari (d_{ff}) ke (d_{model}).
3. “Posisi-independen” berarti setiap baris diproses tanpa mencampur baris lain. Matriks bobot yang sama digunakan pada semua baris.
4. Tanpa ReLU, aktivasi tersembunyi tetap [1,2,1], sehingga hasilnya tetap [2,1] untuk angka contoh ini. Nilai kebetulan sama karena semua nilai sebelum aktivasi sudah positif.
5. (d_{ff}) yang lebih besar memberi ruang representasi tersembunyi lebih lebar dan biasanya meningkatkan parameter serta operasi komputasi secara kira-kira linear terhadap (d_{ff}), dengan faktor lain tetap.

## Referensi

- Vaswani, A. dkk. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Shazeer, N. (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).
- Pires, T. P. dkk. (2023). [One Wide Feedforward is All You Need](https://arxiv.org/abs/2309.01826).
