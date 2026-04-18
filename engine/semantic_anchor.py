from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        # Menggunakan model multilingual untuk akurasi Bahasa Indonesia yang lebih baik
        _model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _model


def encode(text: str) -> np.ndarray:
    return _get_model().encode(text, convert_to_numpy=True)


def compute_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(cosine_similarity(emb1.reshape(1, -1), emb2.reshape(1, -1))[0][0])
