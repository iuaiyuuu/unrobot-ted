import httpx
import re
from openai import AsyncOpenAI, APIConnectionError
from config import LM_STUDIO_BASE_URL, LM_STUDIO_API_KEY, LM_STUDIO_MODEL

_client: AsyncOpenAI | None = None

def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            base_url=LM_STUDIO_BASE_URL,
            api_key=LM_STUDIO_API_KEY,
            http_client=httpx.AsyncClient(timeout=120.0),
        )
    return _client

async def generate_variants(sentence: str, dna_map: str) -> list[str]:
    """ML Step: Menghasilkan 3 variasi kandidat tanpa label sampah."""
    client = _get_client()
    ref_match = re.findall(r'\[\d+\]', sentence)
    protected = sentence
    for r in ref_match: protected = protected.replace(r, f"[[REF_{r[1:-1]}]]")

    prompt = (
        f"DATA DNA: {dna_map}\n"
        f"KALIMAT ASLI: {protected}\n\n"
        "TUGAS: Berikan 3 variasi akademik berbeda (Inversi, Kompleks, Peneliti). "
        "ATURAN: DILARANG memberi nomor. DILARANG memberi label seperti 'Kompleks:'. "
        "DILARANG memberikan salam/komentar. HANYA teks variasi.\n"
        "### VARIASI:"
    )

    try:
        res = await client.chat.completions.create(
            model=LM_STUDIO_MODEL,
            messages=[{"role": "system", "content": "Anda adalah Senior Academic Editor. Gunakan Bahasa Indonesia formal tingkat tinggi."},
                      {"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=600
        )
        raw_variants = res.choices[0].message.content.strip().split("\n")
        
        cleaned = []
        for v in raw_variants:
            v = v.strip()
            if not v or len(v) < 10: continue
            
            # --- ALGORITMA PEMBERSIH (NOISE REMOVAL) ---
            v = re.sub(r'^\d+[\.\)\-\s]+', '', v)
            v = re.sub(r'(?i)^(inversi|kompleks|tajam|variasi|peneliti|akademik|hasil)[:\s\*]+', '', v)
            v = v.replace("**", "").replace("*", "")
            
            for r in ref_match:
                v = v.replace(f"[[REF_{r[1:-1]}]]", r)
            cleaned.append(v)
            
        return cleaned[:3]
    except:
        return [sentence]

async def train_pattern_discovery(text: str) -> str:
    """Fase Training Singkat."""
    client = _get_client()
    try:
        res = await client.chat.completions.create(
            model=LM_STUDIO_MODEL,
            messages=[{"role": "system", "content": "Analisis pola AI pada teks ini."},
                      {"role": "user", "content": text}],
            temperature=0.2, max_tokens=150
        )
        return res.choices[0].message.content or "Pola linear."
    except:
        return "Pola robotik."
