```python
# =============================================================================
# CELL 2 — EKSPOR GGUF: Merge LoRA + Konversi + Download
# Jalankan setelah Cell 1 (training) selesai
# GPU : Google Colab T4 (gratis)
# =============================================================================

import os, subprocess, sys, gc
import torch

subprocess.check_call([sys.executable, "-m", "pip", "install", "gguf", "-q"])

FOLDER_LORA  = "llama_akademik_lora"
FOLDER_MERGE = "llama_akademik_merged"
DIR_GGUF     = "llama_akademik_gguf"

# =============================================================================
# BERSIHKAN MEMORI DARI CELL 1
# Model training dari Cell 1 masih hidup di RAM/VRAM saat Cell 2 dijalankan.
# Menghapusnya sebelum load base model baru membebaskan ~4-6GB RAM.
# =============================================================================

print(">>> Membersihkan memori dari Cell 1...")
for var in ["model", "trainer", "base", "tokenizer", "dataset_tokenized",
            "dataset_raw", "data_collator"]:
    if var in dir():
        del globals()[var]
torch.cuda.empty_cache()
gc.collect()
print(">>> Memori dibersihkan.")

# =============================================================================
# TAHAP 1: MERGE LORA KE BASE MODEL
# Gunakan versi NON-quantized (unsloth/Llama-3.2-3B) sebagai base.
# bnb-4bit tidak bisa di-save_pretrained setelah merge karena layer
# Linear4bit tidak punya serializer standar HuggingFace.
# low_cpu_mem_usage=True: load layer per-layer ke RAM, bukan semua sekaligus
# → menghemat ~30% peak RAM selama loading.
# =============================================================================

print(">>> Tahap 1/4 — Merge LoRA adapter ke base model...")
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(FOLDER_LORA)
base = AutoModelForCausalLM.from_pretrained(
    "unsloth/Llama-3.2-3B",
    torch_dtype        = torch.float16,
    device_map         = "cpu",
    low_cpu_mem_usage  = True,
)
model = PeftModel.from_pretrained(base, FOLDER_LORA)
model = model.merge_and_unload()
model.save_pretrained(FOLDER_MERGE, safe_serialization=True, max_shard_size="2GB")
tokenizer.save_pretrained(FOLDER_MERGE)
print(f">>> Merge selesai → {FOLDER_MERGE}/")

# Bebaskan model merge dari RAM setelah disimpan ke disk
del model, base
gc.collect()

# =============================================================================
# TAHAP 2: CLONE LLAMA.CPP
# =============================================================================

print(">>> Tahap 2/4 — Clone llama.cpp...")
if not os.path.exists("llama.cpp"):
    os.system("git clone https://github.com/ggerganov/llama.cpp --depth 1 -q")
os.makedirs(DIR_GGUF, exist_ok=True)
print(">>> Clone selesai.")

# =============================================================================
# TAHAP 3: KONVERSI KE GGUF f16
# convert_hf_to_gguf.py membaca model dari disk sehingga RAM aman.
# Durasi: ~2-3 menit.
# =============================================================================

print(">>> Tahap 3/4 — Konversi ke GGUF f16...")
os.system(
    f"python llama.cpp/convert_hf_to_gguf.py {FOLDER_MERGE} "
    f"--outfile {DIR_GGUF}/llama3-akademik-f16.gguf --outtype f16"
)
print(f">>> GGUF f16 tersimpan.")

# =============================================================================
# TAHAP 4: KUANTISASI q4_K_M
# q4_K_M: ~2GB dari ~6GB, degradasi kualitas < 1%.
# Setelah selesai, hapus f16 untuk hemat disk Colab (15GB limit).
# =============================================================================

print(">>> Tahap 4/4 — Kuantisasi q4_K_M...")
os.system("cd llama.cpp && make quantize -j4 -s 2>/dev/null")
ret = os.system(
    f"llama.cpp/quantize {DIR_GGUF}/llama3-akademik-f16.gguf "
    f"{DIR_GGUF}/llama3-akademik-q4_K_M.gguf q4_K_M"
)
if ret == 0:
    os.remove(f"{DIR_GGUF}/llama3-akademik-f16.gguf")
    print(">>> GGUF q4_K_M tersimpan, f16 dihapus untuk hemat disk.")
else:
    print(">>> Kuantisasi gagal — f16.gguf tetap bisa digunakan di LM Studio.")

# =============================================================================
# TAHAP 5: RINGKASAN FILE + DOWNLOAD
# Setelah diunduh, muat ke LM Studio:
#   My Models → Import Model from file → pilih llama3-akademik-q4_K_M.gguf
# Lalu update config.py di project A-HUMANIZER:
#   LM_STUDIO_MODEL = "llama3-akademik-q4_K_M"
# =============================================================================

from google.colab import files

print("\n>>> File GGUF yang tersedia:")
for nama in sorted(os.listdir(DIR_GGUF)):
    if nama.endswith(".gguf"):
        path   = os.path.join(DIR_GGUF, nama)
        ukuran = os.path.getsize(path) / 1024**3
        print(f"    {nama} ({ukuran:.2f} GB)")

print("\n>>> Memulai unduhan...")
for nama in sorted(os.listdir(DIR_GGUF)):
    if nama.endswith(".gguf"):
        path = os.path.join(DIR_GGUF, nama)
        print(f">>> Mengunduh {nama}...")
        files.download(path)

print("\n>>> SELESAI. Muat file .gguf ke LM Studio, lalu set:")
print("    LM_STUDIO_MODEL = \"llama3-akademik-q4_K_M\"  # di config.py")
```
