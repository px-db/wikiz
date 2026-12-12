---
id: okf:system:transformer-explainer
title: Transformer Explainer
type: system
status: verified
confidence: 0.94
tags:
  - visualisasi-interaktif
  - ai-education
  - gpt-2
  - transformer
created_at: "2026-12-04T14:48:00Z"
updated_at: "2026-12-12T11:14:00Z"
sources:
  - path: raw/papers/arXiv-2408.04619v2/main.tex
    title: "Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentation (Cho et al., CHI '26)"
    credibility: high
relations:
  - target: okf:concept:arsitektur-transformer
    type: relates_to
    note: Menjelaskan struktur decoder-only Transformer secara visual dan interaktif
  - target: okf:concept:mekanisme-self-attention
    type: depends_on
    note: Memvisualisasikan alur Query, Key, Value, serta skor atensi antar-token secara real-time
---

## Ringkasan

**Transformer Explainer** (Cho dkk., CHI '26) adalah alat bantu visualisasi interaktif berbasis peramban (*web-based*) yang menjalankan instansi model GPT-2 secara langsung (*live*) untuk membantu pembelajar non-ahli memahami cara kerja [[arsitektur-transformer|Transformer]] generatif.

## Masalah yang Diatasi

Sumber pembelajaran konvensional seperti artikel blog statis atau video tutorial sering kali gagal menggambarkan sifat dinamis, berdimensi tinggi, dan otoregresif pada LLM. Hal ini kerap menimbulkan *"illusory understanding"*: pembaca merasa paham alurnya, tetapi gagal mengingat detail mekanisme saat diuji.

## Pilar Desain Sistem

1. **Visualisasi Aliran Berpusat pada Token (*Token-Centric Flow*)**: Menelusuri perjalanan teks masukan menjadi token, *embedding*, lalu melewati blok *Transformer* berulang (*masked multi-head self-attention* + MLP + residual/normalisasi) hingga menjadi distribusi probabilitas token berikutnya.
2. **Transisi Abstraksi Bertingkat (*On-Demand Expansion*)**: Pengguna dapat mengeklik komponen seperti *embedding*, [[mekanisme-self-attention|self-attention]] ($Q, K, V$), atau proyeksi probabilitas akhir untuk melihat rincian operasi matematika langkah demi langkah tanpa kehilangan konteks aliran data.
3. **Eksperimen Hiperparameter Langsung**: Pengguna dapat memasukkan teks sendiri dan mengubah *temperature*, *top-k*, serta *top-p* secara langsung untuk mengamati perubahan distribusi probabilitas dan sifat deterministik/acak dari prediksi token berikutnya.
4. **Pembelajaran Terpandu (*Guided Learning*)**: Kartu panduan bertahap (dinilai paling bermanfaat dengan rerata $4{,}47/5$) yang menghubungkan penjelasan konseptual dengan aksi interaktif pada antarmuka.

## Hasil Evaluasi & Dampak

- **Studi Pengguna ($n = 90$, *between-subjects*)**: Peserta pengguna Transformer Explainer meraih akurasi kuis objektif rata-rata **73,3%**, unggul secara statistik dibandingkan kelompok pembaca blog ($p = 0{,}021$) maupun penonton video ($p = 0{,}021$), terutama pada topik arsitektur keseluruhan (LO2, $p = 0{,}026$) dan probabilitas keluaran (LO6, $p = 0{,}011$).
- **Pengalaman Pengguna & Beban Kognitif**: Skor *usability* dan *engagement* lebih tinggi secara signifikan, sementara beban mental (*mental demand*) justru lebih rendah dibandingkan membaca blog ($p = 0{,}044$).
- **Adopsi Publik**: Telah menjangkau lebih dari **490.000 pengguna** di lebih dari 200 negara tanpa memerlukan instalasi atau perangkat keras khusus.

## Halaman Terkait

- [[arsitektur-transformer|Arsitektur Transformer]]
- [[mekanisme-self-attention|Mekanisme Self-Attention]]
- [[evolusi-transformer-ke-kuantisasi-sub-1-bit|Sintesis: Dari Arsitektur Transformer hingga Kuantisasi Sub-1-Bit]]
