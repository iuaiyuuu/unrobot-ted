# Implementation Plan - Phase 1 (MVP)

## Phase 1: Environment Setup
- [ ] Inisialisasi proyek Python dengan Virtual Environment.
- [ ] Install dependencies: `fastapi`, `uvicorn`, `openai`, `sentence-transformers`, `transformers`, `torch`.
- [ ] Verifikasi koneksi ke LM Studio API menggunakan model Nemotron.

## Phase 2: Core Engine Development
- [ ] Build `SemanticAnchor`: Fungsi untuk mengubah teks ke vektor.
- [ ] Build `AdversarialGenerator`: Fungsi untuk memanggil API LM Studio dengan variasi parameter.
- [ ] Build `AiDetector`: Integrasi model RoBERTa lokal (`roberta-base-openai-detector`) untuk scoring.

## Phase 3: The Control Loop
- [ ] Implementasi logika `while` loop yang mengatur regenerasi teks berdasarkan threshold skor AI (<15%) dan Similarity (>85%).
- [ ] Logging setiap iterasi untuk memantau perubahan teks.

## Phase 4: API & Frontend
- [ ] Build FastAPI endpoints (`/humanize`, `/score`).
- [ ] Build minimalist dashboard menggunakan HTML/Tailwind (Industrial Style) untuk input teks dan visualisasi skor.

## Phase 5: Testing
- [ ] Pengujian teks 500 kata untuk melihat stabilitas loop dan akurasi konteks.