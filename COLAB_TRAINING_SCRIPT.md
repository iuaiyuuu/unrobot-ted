```python
# =============================================================================
# ONE-CLICK FINE-TUNING: Adversarial Academic Humanizer
# Jalankan SELURUH sel ini sekaligus di Google Colab (T4 GPU)
# =============================================================================

import os

# --- INSTALASI: Unsloth via PyPI (otomatis install unsloth_zoo dan semua dependensi) ---
# Catatan: pip install dari PyPI lebih stabil dibanding git install dengan --no-deps
# karena --no-deps menyebabkan unsloth_zoo tidak ikut terinstall (PackageNotFoundError)
os.system("pip install unsloth unsloth_zoo -q")
os.system("pip install --upgrade xformers 'trl<0.9.0' peft accelerate bitsandbytes -q")

# --- IMPORT semua modul setelah instalasi selesai ---
import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import Dataset

# =============================================================================
# KONFIGURASI UTAMA — sesuaikan bagian ini sebelum menjalankan
# =============================================================================

# Model dasar yang digunakan: Llama-3.2-3B versi pre-quantized dari Unsloth.
# nvidia/Nemotron-Mini-4B-Base tidak tersedia secara publik di HuggingFace.
# Llama-3.2-3B dipilih karena: (1) ukuran parameter setara ~3-4B, (2) didukung
# penuh oleh Unsloth, (3) ekspor GGUF berjalan tanpa konfigurasi tambahan.
# Alternatif jika ingin model lebih besar: "unsloth/Llama-3.2-1B-bnb-4bit" (lebih ringan)
# atau "unsloth/mistral-7b-v0.2-bnb-4bit" (lebih besar, butuh T4 penuh ~14GB VRAM).
NAMA_MODEL       = "unsloth/Llama-3.2-3B-bnb-4bit"

# Panjang konteks — 2048 token cukup untuk satu paragraf akademik
PANJANG_KONTEKS  = 2048

# Direktori penyimpanan model GGUF hasil ekspor
DIR_GGUF         = "/content/model_humanizer_gguf"

# =============================================================================
# DATA TRAINING — ganti isi list ini dengan dataset asli Anda
# Format: setiap dict berisi 'instruction', 'input', dan 'output'
# Minimal 200 pasang data untuk hasil fine-tuning yang stabil
# =============================================================================

DATA_TRAINING = [
    {
        "instruction": (
            "Revisi teks berikut menjadi tulisan akademik formal Bahasa Indonesia tingkat jurnal "
            "ilmiah. Variasikan pola sintaksis kalimat secara asimetris, gunakan diksi ilmiah "
            "yang presisi, serta pertahankan semua istilah teknis berbahasa Inggris dan "
            "notasi sitasi secara utuh."
        ),
        "input": (
            "Random Forest sama LSTM itu bagus banget buat prediksi data. Hasil penelitian "
            "nunjukin akurasi yang lumayan tinggi [1]. Metode ini gabungin dua pendekatan "
            "yang beda buat dapetin hasil yang lebih oke dibanding cara biasa [2]."
        ),
        "output": (
            "Algoritma Random Forest dan Long Short-Term Memory (LSTM) memperlihatkan "
            "kapabilitas prediktif yang superior dalam kerangka hibridisasi model, "
            "sebagaimana dibuktikan oleh sejumlah kajian empiris dengan akurasi yang "
            "signifikan [1]; integrasi kedua arsitektur tersebut secara efektif "
            "mengeksploitasi keunggulan komplementer masing-masing pendekatan—yakni "
            "robustisitas ensemble pada Random Forest dan kemampuan pemodelan dependensi "
            "temporal jangka panjang pada LSTM—sehingga menghasilkan performa yang "
            "melampaui metode konvensional secara konsisten [2]."
        ),
    },
    # Tambahkan lebih banyak pasang data di sini mengikuti format yang sama
]

# =============================================================================
# TAHAP 1: MUAT MODEL DASAR DALAM KUANTISASI 4-BIT
# Kuantisasi 4-bit menurunkan kebutuhan VRAM dari ~8GB menjadi ~2.5GB
# sehingga training LoRA aman dilakukan di T4 (16GB VRAM)
# =============================================================================

print(">>> Memuat model dasar dalam 4-bit...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name    = NAMA_MODEL,
    max_seq_length= PANJANG_KONTEKS,
    dtype         = None,       # Otomatis: float16 untuk T4, bfloat16 untuk A100+
    load_in_4bit  = True,
)

# =============================================================================
# TAHAP 2: PASANG ADAPTER LoRA
# r=16 dipilih sebagai titik seimbang antara kapasitas adaptasi dan efisiensi VRAM.
# use_rslora=True menerapkan Rank-Stabilized LoRA untuk konvergensi lebih stabil
# dan mengurangi risiko halusinasi pada output akademik.
# lora_dropout=0 adalah rekomendasi Unsloth untuk kecepatan training optimal.
# =============================================================================

print(">>> Memasang LoRA adapter (r=16)...")
model = FastLanguageModel.get_peft_model(
    model,
    r                          = 16,
    target_modules             = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha                 = 16,
    lora_dropout               = 0,
    bias                       = "none",
    use_gradient_checkpointing = "unsloth",  # Hemat 30% VRAM tanpa kehilangan kecepatan
    random_state               = 42,
    use_rslora                 = True,
    loftq_config               = None,
)

# =============================================================================
# TAHAP 3: FORMAT DATASET DENGAN TEMPLATE ALPACA BERBAHASA INDONESIA
# Template Alpaca adalah format instruksi standar yang terbukti menghasilkan
# model yang mengikuti instruksi secara konsisten dan deterministik.
# EOS_TOKEN wajib ditambahkan agar model belajar kapan harus berhenti.
# =============================================================================

EOS_TOKEN = tokenizer.eos_token

TEMPLATE_ALPACA = (
    "Di bawah ini adalah sebuah instruksi yang mendeskripsikan tugas, "
    "disertai input yang memberikan konteks tambahan. "
    "Tuliskan respons yang menyelesaikan permintaan tersebut dengan tepat.\n\n"
    "### Instruksi:\n{instruksi}\n\n"
    "### Input:\n{teks_input}\n\n"
    "### Respons:\n{teks_output}"
)

def format_ke_alpaca(data_mentah):
    # Gabungkan instruction + input + output ke dalam satu string terformat
    teks_list = []
    for baris in data_mentah:
        teks = TEMPLATE_ALPACA.format(
            instruksi  = baris["instruction"],
            teks_input = baris["input"],
            teks_output= baris["output"],
        ) + EOS_TOKEN
        teks_list.append(teks)
    return teks_list

teks_terformat = format_ke_alpaca(DATA_TRAINING)
dataset_siap   = Dataset.from_dict({"text": teks_terformat})
print(f">>> Dataset siap. Total sampel: {len(dataset_siap)}")

# =============================================================================
# TAHAP 4: KONFIGURASI SFTTrainer UNTUK T4 GPU
#
# Parameter kritis yang disesuaikan untuk T4 (16GB VRAM):
#   per_device_train_batch_size=2  : Batch kecil agar tidak OOM dengan teks panjang
#   gradient_accumulation_steps=8  : Batch efektif = 16, mensimulasikan batch besar
#   learning_rate=2e-4             : LR standar untuk LoRA — terlalu tinggi = divergen
#   num_train_epochs=3             : Cukup untuk dataset < 1000 sampel
#   optim="adamw_8bit"             : Hemat ~40% VRAM vs Adam standar
#   lr_scheduler_type="cosine"     : Cosine decay mencegah overfitting di akhir training
# =============================================================================

trainer = SFTTrainer(
    model              = model,
    tokenizer          = tokenizer,
    train_dataset      = dataset_siap,
    dataset_text_field = "text",
    max_seq_length     = PANJANG_KONTEKS,
    dataset_num_proc   = 2,
    packing            = False,  # False agar batas antar sampel tidak saling kontaminasi
    args = TrainingArguments(
        per_device_train_batch_size  = 2,
        gradient_accumulation_steps  = 8,
        num_train_epochs             = 3,
        learning_rate                = 2e-4,
        fp16                         = not is_bfloat16_supported(),
        bf16                         = is_bfloat16_supported(),
        logging_steps                = 10,
        save_steps                   = 100,
        warmup_ratio                 = 0.05,
        weight_decay                 = 0.01,
        lr_scheduler_type            = "cosine",
        optim                        = "adamw_8bit",
        seed                         = 42,
        output_dir                   = "/content/output_training",
        report_to                    = "none",  # Nonaktifkan WandB
    ),
)

# =============================================================================
# TAHAP 5: EKSEKUSI TRAINING
# =============================================================================

print("=" * 60)
print(">>> TRAINING DIMULAI — estimasi waktu: 15–40 menit")
print("=" * 60)

hasil = trainer.train()

print(f"\n>>> TRAINING SELESAI")
print(f">>> Loss akhir : {hasil.metrics['train_loss']:.4f}")
print(f">>> Durasi     : {hasil.metrics['train_runtime']:.0f} detik")

# =============================================================================
# TAHAP 6: EKSPOR KE FORMAT GGUF (q4_k_m)
# q4_k_m adalah kuantisasi terbaik untuk keseimbangan ukuran vs kualitas:
#   - Ukuran file: ~2.5GB (dari ~8GB float16)
#   - Degradasi kualitas: < 1% dibanding model full-precision
# Unsloth secara otomatis mengkompilasi llama.cpp untuk proses ini.
# Durasi ekspor: 5–10 menit. Jangan tutup tab Colab.
# =============================================================================

print("\n>>> Mengekspor ke GGUF (q4_k_m) — harap tunggu ~5-10 menit...")
model.save_pretrained_gguf(DIR_GGUF, tokenizer, quantization_method="q4_k_m")
print(f">>> EKSPOR SELESAI. File tersimpan di: {DIR_GGUF}")

# =============================================================================
# TAHAP 7: UNDUH FILE GGUF KE KOMPUTER LOKAL
# Jalankan baris di bawah ini — browser akan memulai unduhan otomatis.
# Setelah selesai, muat file .gguf tersebut ke LM Studio via:
#   My Models → Import Model from file → pilih file .gguf
# =============================================================================

from google.colab import files
import os

for nama_file in os.listdir(DIR_GGUF):
    if nama_file.endswith(".gguf"):
        path_file = os.path.join(DIR_GGUF, nama_file)
        ukuran_gb = os.path.getsize(path_file) / 1024**3
        print(f">>> Mengunduh: {nama_file} ({ukuran_gb:.2f} GB)")
        files.download(path_file)
```
