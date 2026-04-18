# Implementasi Optimasi Numerik dan Klastering Hirarkis
**Inspirasi Metodologis: Prof. Hyung-Chun An (Yonsei University)**

Dokumen ini merangkum penerapan prinsip-prinsip matematika dari riset Prof. An (Optimization & Inverse Problems) ke dalam algoritma bypass AI detektor pada sistem A-HUMANIZER.

## 1. AI Detection sebagai *Inverse Problem*
Dalam perspektif Prof. An, data yang teramati (teks) adalah hasil dari sebuah penyebab (mesin atau manusia). Sistem ini memandang bypass AI sebagai upaya memasukkan **Stochastic Perturbation** untuk menghancurkan kehalusan statistik (*regularization*) yang biasanya dimiliki oleh LLM.

## 2. Penerapan Algoritma Hierarchical Clustering (Algorithm 1 & 2)
Mengacu pada paper *"Handling LP-Rounding for Hierarchical Clustering and Fitting Distances by Ultrametrics"*, sistem ini menerapkan:

### A. Distance Matrix ($x_{uv}$) Semantik
Sistem menghitung jarak antar kalimat ($x_{uv}$) dalam sebuah paragraf. Jarak ditentukan sebagai $1.0 - \text{cosine similarity}$. 
- **Interpretasi**: Kalimat dengan jarak sangat kecil diidentifikasi sebagai klaster AI yang "terlalu mulus" (Smooth Transition).

### B. One-Third-Refine-Cut
Mengikuti *Algorithm 2* Prof. An, sistem mencari titik **Pivot** yang memiliki diameter statistik $< 1/3$. Kalimat pivot ini dianggap sebagai "pusat sidik jari AI" dan dipaksa untuk mengalami **Cut** (perombakan total) menggunakan struktur asimetris.

### C. Ultrametric Violation
AI cenderung menulis dalam pohon logika yang sempurna (*Ultrametric*). Sistem ini sengaja melakukan pelanggaran hirarki (Ultrametric Violation) dengan menyisipkan interupsi klausa teknis di tengah argumen umum, sehingga memutus aliran prediksi mesin tanpa merusak koherensi manusia.

## 3. Strategi LP-Rounding pada Leksikal
Sistem menghindari pemilihan kata dengan probabilitas "tengah" (jalur aman AI). Dengan logika **LP-Rounding**, sistem memaksa pemilihan diksi ke titik ekstrem:
- **Diksi Sangat Teknis**: Untuk menjaga *Core-Set* (Fakta/Sitasi).
- **Diksi Naratif Sederhana**: Untuk elemen pendukung, guna menaikkan skor *Perplexity*.

## 4. Core-Set Preservation
Konsep *Core Set* ($\Delta^+$) dari riset Prof. An digunakan untuk mengunci variabel-variabel kritis tesis (Istilah TI & Sitasi). Hanya bagian *Extended Part* dari teks yang diizinkan untuk mengalami evolusi radikal, memastikan integritas akademik tetap 100% terjaga.

---
## Developer Credits
Aplikasi A-HUMANIZER dan implementasi algoritma ini dikembangkan oleh:
**Muhammad Abiyyu Rahman**
- **Email**: rahmanabiyyu@gmail.com
- **GitHub**: [iuaiyuuu](https://github.com/iuaiyuuu)

*Penerapan ini membuktikan bahwa masalah linguistik (bypass AI) dapat diselesaikan menggunakan pendekatan optimasi numerik dan teori graf hirarkis.*
