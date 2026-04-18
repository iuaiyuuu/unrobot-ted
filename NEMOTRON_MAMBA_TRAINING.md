```python
# =============================================================================
# ONE-CLICK FINE-TUNING: Llama-3.2-3B → Pakar Akademik Bahasa Indonesia
# GPU   : Google Colab T4 (gratis)
# Stack : HuggingFace Vanilla — Transformers + PEFT + BitsAndBytes (NO TRL)
# =============================================================================

import os, sys, subprocess, importlib

def pip(*paket, flags=None):
    cmd = [sys.executable, "-m", "pip", "install"] + list(paket) + (flags or [])
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"Gagal install {paket}")

# --- Install semua dependensi — TRL SENGAJA TIDAK DIINSTALL ---
# TRL memiliki API yang tidak stabil di rentang versi 0.8-0.10:
#   0.8.x : SFTTrainer(tokenizer=...) ← valid
#   0.9.x : tokenizer= dihapus, SFTConfig belum ada
#   0.10.x: SFTConfig ada, tapi pakai processing_class=
# Solusi permanen: gunakan transformers.Trainer langsung — API-nya tidak pernah berubah.
pip("bitsandbytes", "transformers", "peft", "accelerate", "datasets", flags=["-q"])
importlib.invalidate_caches()
print(">>> Dependensi terinstall.")

import json, torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

# =============================================================================
# KONFIGURASI
# =============================================================================

NAMA_MODEL  = "unsloth/Llama-3.2-3B-bnb-4bit"
FOLDER_LORA = "llama_akademik_lora"
MAX_LENGTH  = 512

# =============================================================================
# DATASET DUMMY — ganti dengan data aslimu sebelum training serius
# =============================================================================

INSTRUKSI = (
    "Revisi teks berikut menjadi tulisan akademik formal Bahasa Indonesia tingkat jurnal ilmiah. "
    "Variasikan sintaksis kalimat secara asimetris, gunakan diksi ilmiah yang presisi, "
    "dan pertahankan semua istilah teknis berbahasa Inggris serta notasi sitasi."
)

DATA_DUMMY = [
    {
        "instruction": INSTRUKSI,
        "input": "Random Forest sama LSTM itu bagus banget buat prediksi. Hasilnya nunjukin akurasi tinggi [1]. Cara ini gabungin dua metode yang berbeda buat hasil lebih oke [2].",
        "output": "Algoritma Random Forest dan Long Short-Term Memory (LSTM) memperlihatkan kapabilitas prediktif yang superior dalam kerangka hibridisasi model [1]; integrasi kedua arsitektur tersebut secara efektif mengeksploitasi keunggulan komplementer masing-masing pendekatan sehingga menghasilkan akurasi yang melampaui metode konvensional [2].",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Deep learning bisa banget buat deteksi objek. CNN yang dipake di penelitian ini ngasih hasil bagus di dataset yang gede [3].",
        "output": "Deep learning mendemonstrasikan kapabilitas yang signifikan dalam domain deteksi objek; arsitektur Convolutional Neural Network (CNN) yang diadopsi menghasilkan performa superior pada dataset berskala besar [3].",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Metode ini pake attention mechanism buat ningkatin akurasi. Hasilnya lebih bagus dari model sebelumnya [4][5].",
        "output": "Mekanisme attention yang diadopsi berkontribusi secara substansial terhadap peningkatan akurasi model [4][5]; kemampuan selektif memfokuskan komputasi pada fitur yang relevan menjadi faktor penentu keunggulannya dibandingkan arsitektur pendahulu.",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Transfer learning dipake buat ngurangin kebutuhan data. Model pretrained bisa di-fine-tune ke task spesifik [6].",
        "output": "Transfer learning dimanfaatkan sebagai strategi mitigasi ketergantungan terhadap volume data yang besar; model yang telah menjalani pralatih pada korpus berskala masif dapat diadaptasi melalui fine-tuning ke domain tugas yang lebih spesifik [6].",
    },
    {
        "instruction": INSTRUKSI,
        "input": "BERT ngebuktiin transformer itu powerful buat NLP. Banyak task NLP jadi lebih baik setelah pake BERT [7][8].",
        "output": "Arsitektur BERT membuktikan superioritas representasi berbasis Transformer dalam Natural Language Processing (NLP) [7]; adopsinya sebagai backbone menghasilkan peningkatan performa yang konsisten di berbagai benchmark utama [8].",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Overfitting jadi masalah waktu data trainingnya sedikit. Makanya dipake dropout sama regularisasi L2 [9].",
        "output": "Overfitting merupakan tantangan kritis yang muncul ketika volume data pelatihan terbatas; penerapan teknik dropout dikombinasikan dengan regularisasi L2 terbukti efektif menekan generalisasi yang buruk [9].",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Hasil eksperimen nunjukin model hibrida lebih baik dari model tunggal. Perbedaannya signifikan secara statistik [10].",
        "output": "Hasil eksperimen secara konsisten mendemonstrasikan keunggulan model hibrida atas pendekatan model tunggal; perbedaan performa yang diamati terkonfirmasi signifikan secara statistik [10].",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Dataset terdiri dari 10.000 sampel. Dibagi 80% buat training dan 20% buat testing [11].",
        "output": "Dataset yang digunakan terdiri dari 10.000 sampel dengan partisi 80% untuk pelatihan dan 20% untuk evaluasi [11]; rasio ini memaksimalkan kapasitas pembelajaran sekaligus mempertahankan reliabilitas estimasi performa.",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Adam optimizer dipilih karena adaptif dan cepat konvergennya. Learning rate-nya 0.001 [12].",
        "output": "Optimizer Adam dipilih berdasarkan karakteristik adaptivitasnya dalam penyesuaian learning rate per-parameter serta efisiensi konvergensinya [12]; laju pembelajaran ditetapkan pada 0.001 sesuai rekomendasi empiris publikasi orisinalnya.",
    },
    {
        "instruction": INSTRUKSI,
        "input": "Encoder-decoder dipake buat sequence-to-sequence. Cocok buat machine translation dan text summarization [13][14].",
        "output": "Arsitektur encoder-decoder diadopsi sebagai kerangka utama untuk tugas sequence-to-sequence, mengingat kapabilitasnya memetakan representasi input ke ruang output dengan panjang sekuens yang bervariasi [13][14].",
    },
]

NAMA_DATASET = "dataset_akademik.jsonl"
with open(NAMA_DATASET, "w", encoding="utf-8") as f:
    for baris in DATA_DUMMY:
        f.write(json.dumps(baris, ensure_ascii=False) + "\n")
print(f">>> Dataset: {len(DATA_DUMMY)} sampel → {NAMA_DATASET}")

# =============================================================================
# LOAD MODEL 4-BIT
# =============================================================================

bnb_config = BitsAndBytesConfig(
    load_in_4bit              = True,
    bnb_4bit_quant_type       = "nf4",
    bnb_4bit_compute_dtype    = torch.float16,
    bnb_4bit_use_double_quant = True,
)

print(">>> Memuat tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(NAMA_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print(">>> Memuat model 4-bit (~1-2 menit)...")
model = AutoModelForCausalLM.from_pretrained(
    NAMA_MODEL,
    quantization_config = bnb_config,
    device_map          = "auto",
)
print(">>> Model berhasil dimuat.")

# =============================================================================
# LORA ADAPTER
# =============================================================================

model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r              = 16,
    lora_alpha     = 32,
    target_modules = "all-linear",
    lora_dropout   = 0.05,
    bias           = "none",
    task_type      = TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# =============================================================================
# FORMAT DATASET KE TEMPLATE ALPACA + TOKENISASI
# DataCollatorForLanguageModeling membutuhkan dataset yang sudah di-tokenisasi.
# Label = input_ids (causal LM: prediksi token berikutnya dari seluruh sequence).
# =============================================================================

EOS = tokenizer.eos_token
TEMPLATE = (
    "Di bawah ini adalah instruksi yang mendeskripsikan tugas, "
    "disertai input yang memberikan konteks tambahan. "
    "Tuliskan respons yang menyelesaikan permintaan tersebut.\n\n"
    "### Instruksi:\n{i}\n\n### Input:\n{inp}\n\n### Respons:\n{out}"
)

def format_alpaca(contoh):
    return {"text": [
        TEMPLATE.format(i=ins, inp=inp, out=out) + EOS
        for ins, inp, out in zip(contoh["instruction"], contoh["input"], contoh["output"])
    ]}

def tokenize(contoh):
    return tokenizer(
        contoh["text"],
        truncation  = True,
        max_length  = MAX_LENGTH,
        padding     = False,
    )

dataset_raw       = Dataset.from_json(NAMA_DATASET).map(format_alpaca, batched=True)
dataset_tokenized = dataset_raw.map(tokenize, batched=True, remove_columns=["text", "instruction", "input", "output"])
print(f">>> Dataset siap: {len(dataset_tokenized)} sampel")

# =============================================================================
# TRAINER — transformers.Trainer (API stabil, tidak berubah antar versi)
# DataCollatorForLanguageModeling(mlm=False): causal LM, bukan masked LM.
#   mlm=False wajib untuk decoder-only model seperti Llama.
# batch_size=1 + grad_accum=8 → batch efektif 8, aman untuk T4.
# fp16=True karena T4 tidak support bfloat16.
# max_steps=10 untuk testing — ganti ke num_train_epochs=3 untuk training penuh.
# =============================================================================

data_collator = DataCollatorForLanguageModeling(
    tokenizer = tokenizer,
    mlm       = False,
)

trainer = Trainer(
    model         = model,
    args          = TrainingArguments(
        output_dir                  = "./output_training",
        max_steps                   = 10,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 8,
        optim                       = "paged_adamw_8bit",
        fp16                        = True,
        bf16                        = False,
        learning_rate               = 2e-4,
        weight_decay                = 0.01,
        lr_scheduler_type           = "cosine",
        warmup_ratio                = 0.03,
        logging_steps               = 1,
        save_steps                  = 50,
        seed                        = 42,
        report_to                   = "none",
    ),
    train_dataset = dataset_tokenized,
    data_collator = data_collator,
)

# =============================================================================
# TRAINING
# =============================================================================

print("=" * 60)
print(">>> TRAINING DIMULAI (max_steps=10 untuk testing)")
print("=" * 60)

hasil = trainer.train()
print(f"\n>>> SELESAI | Loss: {hasil.training_loss:.4f} | Durasi: {hasil.metrics.get('train_runtime', 0):.1f}s")

# =============================================================================
# SIMPAN LORA ADAPTER
# =============================================================================

model.save_pretrained(FOLDER_LORA)
tokenizer.save_pretrained(FOLDER_LORA)
print(f"\n>>> Adapter disimpan di: {FOLDER_LORA}/")
for f in os.listdir(FOLDER_LORA):
    print(f"    {f} ({os.path.getsize(os.path.join(FOLDER_LORA, f)) / 1024:.0f} KB)")
```
