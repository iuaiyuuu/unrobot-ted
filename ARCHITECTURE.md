# System Architecture - A-HUMANIZER

## 1. Tech Stack
- **Language:** Python 3.10+
- **Backend Framework:** FastAPI
- **LLM Engine:** LM Studio API (Local)
- **Model:** Nemotron-3-Nano-4B (GGUF)
- **NLP Libraries:** - `sentence-transformers` (untuk Semantic Anchor)
    - `transformers` (untuk Local Detector RoBERTa)
    - `scikit-learn` (untuk Cosine Similarity)

## 2. Component Workflow
1. **Input Layer:** Menerima teks asli.
2. **Semantic Anchor:** Mengubah teks asli menjadi vektor (Embedding).
3. **Perturbation Engine (via LM Studio):** - Memanggil API Nemotron-3-Nano-4B.
    - Menggunakan parameter `temperature` tinggi (0.8 - 1.2) dan manipulasi `top_p`.
4. **Scoring Layer:** - Mengecek probabilitas AI via model RoBERTa lokal.
    - Mengecek kedekatan makna via Cosine Similarity.
5. **Feedback Loop:** Jika skor AI masih tinggi, sistem mengulang langkah 3 dengan parameter yang lebih agresif.

## 3. API Integration (LM Studio)
- **Base URL:** `http://localhost:1234/v1`
- **Model ID:** `nemotron-3-nano-4b`
- **Auth:** `sk-lm-drfBWozd:5Uf7LhSxQb2jdAgaWdhG`