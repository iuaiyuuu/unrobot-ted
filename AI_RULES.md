# AI Development Rules & Coding Standards

## 1. Logic Rules
- **No Prompt-Only Strategy:** Dilarang hanya mengandalkan "Prompt Engineering". Gunakan pendekatan algoritmik (looping & scoring).
- **Semantic First:** Jangan pernah mengembalikan teks yang memiliki Cosine Similarity < 0.80, meskipun skor AI-nya 0%.
- **Context Preservation:** Pastikan istilah teknis (seperti nama algoritma atau variabel) tidak ikut ter-paraphrase secara asal.
- **Scientific Term Lock:** Istilah ilmiah berbahasa Inggris (e.g., "Random Forest", "Convolutional Neural Networks", "Long Short-Term Memory") dan notasi sitasi (e.g., [1], [2]) DILARANG diterjemahkan, diparafrase, atau dihapus dalam kondisi apapun.

## 1a. Output Constraints (WAJIB — pelanggaran = output ditolak)
- **LANGUAGE LOCK:** Output WAJIB dalam Bahasa Indonesia Formal/Baku. Dilarang keras menghasilkan output dalam bahasa Inggris jika input berbahasa Indonesia.
- **TONE LOCK:** Nada wajib akademis, ilmiah, objektif. Dilarang menggunakan: bahasa kasual, slang internet, sapaan ("Hey", "Hei"), idiom percakapan ("fancy stuff", "did you ever think"), atau pertanyaan retoris informal.
- **FORMAT LOCK:** Struktur paragraf input HARUS dipertahankan. Dilarang memecah satu paragraf padat menjadi beberapa paragraf pendek. Dilarang menambah bullet point atau stanza jika tidak ada pada input.
- **BANNED PHRASES:** Frasa pembuka klise AI berikut DILARANG digunakan dalam output:
  - "Penting untuk dicatat bahwa"
  - "Secara keseluruhan"
  - "Tidak dapat disangkal"
  - "Dalam rangka"
  - "Perlu diperhatikan bahwa"
  - "Pada dasarnya"
  - "Dengan demikian, dapat disimpulkan"
  - "It is important to note"
  - "Overall," / "In conclusion,"

## 2. UI/UX Rules (Industrial Neon)
- **Color Palette:** Background `#0D0D0D`, Accent Neon Green `#39FF14` atau Cyan `#00F3FF`.
- **Layout:** High information density. Gunakan grid 8px. 
- **Typography:** Monospace fonts untuk area kode/data, Sans-serif minimalis untuk label.
- **Mode:** Hardcoded Dark Mode.

## 3. Coding Style
- Gunakan Type Hinting pada setiap fungsi Python.
- Gunakan pola Asynchronous (async/await) untuk setiap pemanggilan API LLM.
- Error handling harus menangkap kondisi jika LM Studio server offline.