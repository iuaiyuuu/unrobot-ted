# PANDUAN FINE-TUNING: Adversarial Academic Humanizer
### Platform: Google Colab (T4 GPU) | Framework: Unsloth | Model: nvidia/Nemotron-Mini-4B-Base
### Target Output: Model GGUF (q4_k_m) siap pakai di LM Studio

---

## Bagian 1: Ringkasan & Persiapan Environment

### Mengapa Fine-Tuning?

Pendekatan rekayasa prompt bertingkat pada model 4B terbukti menghasilkan dua masalah kritis:
1. **Halusinasi instruksi** — model mengikuti sebagian perintah secara acak, bukan konsisten.
2. **Noise sintaksis** — output tidak stabil antara run pertama dan berikutnya untuk input yang identik.

Fine-tuning dengan LoRA mengubah perilaku default model pada level bobot, sehingga menghasilkan respons yang deterministik, presisi, dan tidak memerlukan prompt panjang saat inferensi.

### Langkah Persiapan Google Colab

1. Buka [https://colab.research.google.com](https://colab.research.google.com) dan buat notebook baru.
2. Aktifkan GPU T4: `Menu Runtime → Change runtime type → T4 GPU → Save`.
3. Verifikasi GPU tersedia dengan menjalankan sel berikut:
   ```python
   !nvidia-smi
   ```
   Pastikan output menampilkan `Tesla T4` dengan VRAM 15360 MiB.

### Mengunggah Dataset ke Colab

Setelah menyiapkan file `dataset_akademik.jsonl` (lihat Bagian 2), unggah ke Colab dengan dua cara:

**Cara A — Panel Files (Disarankan untuk file kecil):**
Klik ikon folder di panel kiri Colab → klik tombol unggah → pilih `dataset_akademik.jsonl`.

**Cara B — Lewat kode (Disarankan untuk file besar):**
```python
from google.colab import files
uploaded = files.upload()
# Pilih file dataset_akademik.jsonl dari dialog yang muncul
```

---

## Bagian 2: Persiapan Dataset

### Format Dataset: Alpaca JSONL

Setiap baris dalam file `dataset_akademik.jsonl` harus mengikuti format JSON satu baris berikut.

**Penjelasan tiga kolom:**
- `instruction`: Perintah tetap yang diberikan kepada model (tidak berubah untuk semua baris).
- `input`: Teks sumber yang mengandung noise, gaya kasual, atau pola khas AI.
- `output`: Teks target — satu paragraf padat, Bahasa Indonesia formal tingkat jurnal, sintaksis asimetris.

**Contoh satu baris JSONL:**

```json
{"instruction": "Revisi teks berikut menjadi tulisan akademik formal Bahasa Indonesia tingkat jurnal ilmiah. Variasikan pola sintaksis kalimat secara asimetris, gunakan diksi ilmiah yang presisi dan tidak klise, pertahankan semua istilah teknis berbahasa Inggris serta notasi sitasi secara utuh.", "input": "Random Forest dan LSTM itu bagus banget buat prediksi. Hasil penelitian nunjukin akurasi yang lumayan tinggi [1]. Metode ini gabungin dua pendekatan yang berbeda buat dapetin hasil yang lebih oke dibanding metode biasa [2].", "output": "Algoritma Random Forest dan Long Short-Term Memory (LSTM) memperlihatkan kapabilitas prediktif yang superior dalam kerangka hibridisasi model, sebagaimana dibuktikan oleh sejumlah kajian empiris dengan akurasi yang signifikan [1]; integrasi kedua arsitektur tersebut secara efektif mengeksploitasi keunggulan komplementer masing-masing pendekatan, yakni robustisitas ensemble pada Random Forest dan kemampuan pemodelan dependensi temporal jangka panjang pada LSTM, sehingga menghasilkan performa yang melampaui metode konvensional secara konsisten [2]."}
```

### Panduan Membuat Dataset Berkualitas

| Kriteria | Buruk (jangan ditiru) | Baik (tiru pola ini) |
|---|---|---|
| Jumlah data minimum | < 50 baris | ≥ 200 baris |
| Variasi noise pada `input` | Hanya bahasa kasual | Kasual + pola AI klise + campuran |
| Panjang teks `output` | Satu kalimat pendek | 2–4 kalimat padat per paragraf |
| Konsistensi `instruction` | Berbeda-beda tiap baris | Identik untuk semua baris |
| Istilah teknis | Diterjemahkan ke Indonesia | Dipertahankan dalam bahasa asli |

> **Catatan penting:** Semakin besar dan beragam dataset, semakin baik generalisasi model. Targetkan minimal 300 pasang `input-output` yang mencakup berbagai subdomain (machine learning, statistika, rekayasa perangkat lunak, ilmu data).

---

## Bagian 3: Script Utama Unsloth

Salin **seluruh blok kode di bawah ini** ke dalam **satu sel Colab** dan jalankan. Script ini bersifat idempoten — aman dijalankan ulang jika terjadi gangguan koneksi.

```python
# =============================================================================
# SCRIPT FINE-TUNING ADVERSARIAL ACADEMIC HUMANIZER
# Platform : Google Colab T4 GPU
# Framework: Unsloth + TRL SFTTrainer
# Model    : nvidia/Nemotron-Mini-4B-Base
# Output   : Model GGUF q4_k_m siap untuk LM Studio
# =============================================================================

# --- TAHAP 0: INSTALASI DEPENDENSI ---
# Proses instalasi memakan waktu 3-5 menit pada run pertama.
import subprocess, sys

print(">>> Menginstal Unsloth dan dependensi pendukung...")
subprocess.run([
    sys.executable, "-m", "pip", "install",
    "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git",
    "-q", "--no-deps"
], check=True)
subprocess.run([
    sys.executable, "-m", "pip", "install",
    "--no-deps", "xformers<0.0.27", "trl<0.9.0",
    "peft", "accelerate", "bitsandbytes",
    "-q"
], check=True)
print(">>> Instalasi selesai.")

# --- TAHAP 1: KONFIGURASI GLOBAL ---
import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# Nama model dasar yang akan di-fine-tune
NAMA_MODEL_DASAR    = "nvidia/Nemotron-Mini-4B-Base"

# Panjang konteks maksimum — 2048 cukup untuk teks akademik satu paragraf
PANJANG_KONTEKS     = 2048

# Metode kuantisasi untuk loading model (menghemat VRAM T4)
KUANTISASI_4BIT     = True

# Nama file dataset yang sudah diunggah ke Colab
NAMA_FILE_DATASET   = "dataset_akademik.jsonl"

# Direktori penyimpanan hasil training dan model GGUF
DIREKTORI_OUTPUT    = "/content/output_training"
DIREKTORI_GGUF      = "/content/model_gguf"

print(f">>> Konfigurasi dimuat. Model target: {NAMA_MODEL_DASAR}")
print(f">>> CUDA tersedia: {torch.cuda.is_available()} | BF16 didukung: {is_bfloat16_supported()}")


# --- TAHAP 2: MEMUAT MODEL DASAR DALAM KUANTISASI 4-BIT ---
# FastLanguageModel.from_pretrained secara otomatis mendeteksi arsitektur
# dan menerapkan optimasi Unsloth (Flash Attention 2, kernel kustom).
print(">>> Memuat model dasar...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name      = NAMA_MODEL_DASAR,
    max_seq_length  = PANJANG_KONTEKS,
    dtype           = None,         # Otomatis: float16 untuk T4, bfloat16 untuk A100
    load_in_4bit    = KUANTISASI_4BIT,
)
print(">>> Model dasar berhasil dimuat.")


# --- TAHAP 3: MEMASANG ADAPTER LoRA ---
# r=16 dipilih sebagai keseimbangan antara kapasitas adaptasi dan efisiensi VRAM.
# Nilai r yang lebih tinggi (32, 64) meningkatkan kapasitas namun memperlambat training.
# use_rslora=True menerapkan Rank-Stabilized LoRA untuk konvergensi yang lebih stabil.
print(">>> Memasang adapter LoRA (r=16)...")
model = FastLanguageModel.get_peft_model(
    model,
    r                   = 16,
    target_modules      = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha          = 16,
    lora_dropout        = 0,        # Nilai 0 dioptimalkan oleh Unsloth
    bias                = "none",
    use_gradient_checkpointing = "unsloth",  # Menghemat 30% VRAM T4
    random_state        = 42,
    use_rslora          = True,     # Rank-Stabilized LoRA untuk stabilitas training
    loftq_config        = None,
)
print(f">>> Adapter LoRA terpasang. Parameter yang dilatih: {model.print_trainable_parameters()}")


# --- TAHAP 4: MEMFORMAT DATASET DENGAN TEMPLATE ALPACA ---
# Template Alpaca adalah format instruksi standar yang kompatibel dengan
# sebagian besar pipeline fine-tuning berbasis SFT.

TEMPLATE_ALPACA = """Di bawah ini adalah sebuah instruksi yang mendeskripsikan tugas, \
disertai input yang memberikan konteks tambahan. \
Tuliskan respons yang menyelesaikan permintaan tersebut dengan tepat.

### Instruksi:
{}

### Input:
{}

### Respons:
{}"""

# Token akhir teks — diperlukan agar model belajar kapan harus berhenti menghasilkan output
TOKEN_AKHIR = tokenizer.eos_token

def format_data_alpaca(contoh_data):
    """
    Mengubah setiap baris dataset JSONL menjadi string terformat
    yang siap dikonsumsi oleh SFTTrainer.
    """
    instruksi_list  = contoh_data["instruction"]
    input_list      = contoh_data["input"]
    output_list     = contoh_data["output"]
    teks_terformat  = []

    for instruksi, teks_input, teks_output in zip(instruksi_list, input_list, output_list):
        teks = TEMPLATE_ALPACA.format(instruksi, teks_input, teks_output) + TOKEN_AKHIR
        teks_terformat.append(teks)

    return {"text": teks_terformat}

# Memuat dataset dari file JSONL yang telah diunggah
print(f">>> Memuat dataset dari: {NAMA_FILE_DATASET}")
dataset_mentah = load_dataset("json", data_files=NAMA_FILE_DATASET, split="train")
dataset_siap   = dataset_mentah.map(format_data_alpaca, batched=True)
print(f">>> Dataset siap. Total sampel: {len(dataset_siap)}")


# --- TAHAP 5: KONFIGURASI TRAINER UNTUK T4 GPU ---
# Konfigurasi di bawah ini disetel khusus untuk memaksimalkan throughput
# pada T4 (16GB VRAM) tanpa menyebabkan Out-Of-Memory error.
#
# Penjelasan parameter kritis:
#   per_device_train_batch_size=2  : Batch kecil untuk T4 dengan teks panjang
#   gradient_accumulation_steps=8  : Batch efektif = 2 * 8 = 16 (mensimulasikan batch besar)
#   learning_rate=2e-4             : Learning rate standar untuk LoRA fine-tuning
#   num_train_epochs=3             : 3 epoch cukup untuk dataset < 1000 sampel
#   optim="adamw_8bit"             : Optimizer 8-bit menghemat ~40% VRAM dibanding Adam biasa
#   warmup_ratio=0.05              : 5% langkah pertama untuk pemanasan learning rate

trainer = SFTTrainer(
    model               = model,
    tokenizer           = tokenizer,
    train_dataset       = dataset_siap,
    dataset_text_field  = "text",
    max_seq_length      = PANJANG_KONTEKS,
    dataset_num_proc    = 2,
    packing             = False,    # False untuk menjaga integritas batas antar sampel
    args = TrainingArguments(
        per_device_train_batch_size     = 2,
        gradient_accumulation_steps     = 8,
        num_train_epochs                = 3,
        learning_rate                   = 2e-4,
        fp16                            = not is_bfloat16_supported(),
        bf16                            = is_bfloat16_supported(),
        logging_steps                   = 10,
        save_steps                      = 50,
        warmup_ratio                    = 0.05,
        weight_decay                    = 0.01,
        lr_scheduler_type               = "cosine",
        optim                           = "adamw_8bit",
        seed                            = 42,
        output_dir                      = DIREKTORI_OUTPUT,
        report_to                       = "none",   # Nonaktifkan WandB untuk kesederhanaan
    ),
)

# Tampilkan ringkasan memori sebelum training dimulai
gpu_stats  = torch.cuda.get_device_properties(0)
vram_mulai = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
vram_maks  = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
print(f">>> GPU: {gpu_stats.name} | VRAM Total: {vram_maks} GB | VRAM Terpakai: {vram_mulai} GB")


# --- TAHAP 6: EKSEKUSI TRAINING ---
print("=" * 60)
print(">>> MEMULAI TRAINING...")
print(">>> Estimasi waktu: ~15-40 menit tergantung ukuran dataset")
print("=" * 60)

hasil_training = trainer.train()

# Tampilkan statistik akhir training
vram_selesai = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
print(f"\n>>> TRAINING SELESAI!")
print(f">>> Waktu training: {hasil_training.metrics['train_runtime']:.2f} detik")
print(f">>> Loss akhir    : {hasil_training.metrics['train_loss']:.4f}")
print(f">>> VRAM puncak   : {vram_selesai} GB / {vram_maks} GB")


# --- TAHAP 7: EKSPOR KE FORMAT GGUF (q4_k_m) ---
# Metode q4_k_m adalah keseimbangan terbaik antara ukuran file dan kualitas output.
# File hasil ekspor akan tersedia di DIREKTORI_GGUF.
#
# Catatan: Proses ekspor memerlukan kompilasi llama.cpp secara otomatis.
# Durasi: ~5-10 menit pada Colab. Pastikan koneksi tidak terputus.

print("\n>>> Mengekspor model ke format GGUF (q4_k_m)...")
print(">>> Proses ini memerlukan kompilasi llama.cpp, harap tunggu...")

model.save_pretrained_gguf(
    DIREKTORI_GGUF,
    tokenizer,
    quantization_method = "q4_k_m",
)

print(f">>> EKSPOR BERHASIL!")
print(f">>> File GGUF tersimpan di: {DIREKTORI_GGUF}")

# Tampilkan daftar file hasil ekspor
import os
for nama_file in os.listdir(DIREKTORI_GGUF):
    ukuran_mb = os.path.getsize(os.path.join(DIREKTORI_GGUF, nama_file)) / 1024 / 1024
    print(f"    - {nama_file} ({ukuran_mb:.1f} MB)")
```

---

## Bagian 4: Langkah Pasca-Training

### 4.1 Mengunduh File GGUF dari Colab

Setelah script selesai berjalan, jalankan sel baru berikut untuk mengunduh file GGUF ke komputer lokal:

```python
# Sel terpisah — jalankan setelah training selesai
from google.colab import files
import os

DIREKTORI_GGUF = "/content/model_gguf"

# Temukan file GGUF dan unduh secara otomatis
for nama_file in os.listdir(DIREKTORI_GGUF):
    if nama_file.endswith(".gguf"):
        path_lengkap = os.path.join(DIREKTORI_GGUF, nama_file)
        print(f">>> Mengunduh: {nama_file}")
        files.download(path_lengkap)
        print(f">>> Unduhan dimulai. Cek folder Downloads di komputer Anda.")
```

> **Peringatan:** Sesi Google Colab akan otomatis terhapus setelah 12 jam (Colab gratis) atau saat runtime direset. Pastikan mengunduh file GGUF segera setelah training selesai. Untuk penyimpanan jangka panjang, unggah ke Google Drive:
> ```python
> from google.colab import drive
> drive.mount('/content/drive')
> import shutil
> shutil.copy(path_lengkap, "/content/drive/MyDrive/model_humanizer.gguf")
> ```

### 4.2 Memuat Model ke LM Studio

1. **Buka LM Studio** di komputer lokal.
2. Navigasi ke tab **My Models** (ikon model di panel kiri).
3. Klik **Import Model from file** (atau drag-and-drop file `.gguf` ke jendela LM Studio).
4. Pilih file `.gguf` yang sudah diunduh dari Colab.
5. Setelah import selesai, buka tab **Chat** atau **API Server**.
6. Pilih model yang baru diimpor dari dropdown menu model.

### 4.3 Konfigurasi Inferensi di LM Studio

Setelah model dimuat, sesuaikan parameter berikut di panel **Model Settings** untuk hasil optimal:

| Parameter | Nilai yang Disarankan | Alasan |
|---|---|---|
| Temperature | `0.65 – 0.75` | Lebih rendah = lebih deterministik, kurangi variasi tidak perlu |
| Top-P | `0.90` | Batasi distribusi token untuk output lebih koheren |
| Top-K | `40` | Standar untuk model 4B |
| Repeat Penalty | `1.1` | Cegah pengulangan frasa |
| Context Length | `2048` | Sesuai dengan panjang konteks saat training |
| System Prompt | *(kosongkan)* | Model sudah "tahu" tugasnya dari fine-tuning |

### 4.4 Cara Menggunakan Model via LM Studio API

Setelah model berjalan di LM Studio (port default: `1234`), gunakan endpoint berikut dari aplikasi A-HUMANIZER:

```python
# Contoh pemanggilan langsung tanpa system prompt panjang
# karena perilaku akademik sudah tertanam di bobot model
from openai import OpenAI

client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")

teks_input = "Teks AI yang perlu dihumanisasi..."

respons = client.chat.completions.create(
    model="nama-model-anda-di-lm-studio",  # Sesuaikan dengan nama yang muncul di LM Studio
    messages=[
        {
            "role": "user",
            "content": (
                f"Revisi teks berikut menjadi tulisan akademik formal Bahasa Indonesia "
                f"tingkat jurnal ilmiah. Variasikan pola sintaksis kalimat secara asimetris, "
                f"gunakan diksi ilmiah yang presisi, pertahankan semua istilah teknis "
                f"dan notasi sitasi secara utuh.\n\n{teks_input}"
            )
        }
    ],
    temperature=0.70,
    top_p=0.90,
    max_tokens=512,
)

print(respons.choices[0].message.content)
```

### 4.5 Checklist Validasi Hasil Fine-Tuning

Sebelum mengintegrasikan model ke pipeline A-HUMANIZER, validasi output dengan checklist berikut:

- [ ] Output selalu dalam Bahasa Indonesia Formal/Baku (tidak pernah Inggris untuk input Indonesia)
- [ ] Istilah teknis (Random Forest, LSTM, CNN, dll.) tidak diterjemahkan
- [ ] Notasi sitasi `[1]`, `[2]` tetap hadir di posisi yang tepat
- [ ] Tidak ada frasa klise AI: "Penting untuk dicatat", "Secara keseluruhan"
- [ ] Struktur paragraf dipertahankan (tidak pecah menjadi bullet points)
- [ ] Skor cosine similarity ≥ 0.85 terhadap teks input
- [ ] Skor AI detector (RoBERTa) ≤ 15% pada output model

---

*Panduan ini merupakan bagian dari proyek A-HUMANIZER. Lihat `ARCHITECTURE.md` untuk gambaran sistem secara keseluruhan.*
