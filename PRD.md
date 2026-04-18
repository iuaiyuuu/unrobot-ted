# Product Requirements Document (PRD) - Project: A-HUMANIZER

## 1. Vision
Membangun sistem "Adversarial Humanizer" lokal yang mampu mengubah teks buatan AI menjadi teks dengan profil statistik manusia guna menembus detektor AI premium (Turnitin, Originality.ai) tanpa merusak integritas semantik.

## 2. Core Features
- **Adversarial Loop:** Sistem regenerasi teks berbasis feedback loop dari detektor lokal.
- **Logit Rejection Engine:** Membajak proses prediksi kata untuk menghindari pola token "terlalu presisi" khas AI.
- **Semantic Guardrail:** Memastikan teks hasil modifikasi tetap memiliki makna yang sama dengan aslinya (Cosine Similarity > 0.85).
- **Industrial Dashboard:** UI minimalis (Industrial Neon) untuk monitoring skor AI secara real-time.

## 3. Success Metrics
- **Detection Bypass:** Skor probabilitas AI < 15% pada detektor berbasis RoBERTa.
- **Semantic Retention:** Skor similarity > 85% terhadap teks asli.
- **Latency:** Proses humanisasi < 10 detik per paragraf pada hardware lokal.

## 4. User Persona
- Peneliti/Mahasiswa yang ingin memastikan tulisan mereka tidak terkena false-positive detektor AI.
- AI Engineer yang melakukan riset tentang Adversarial NLP.