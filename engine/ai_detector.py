from transformers import pipeline
import torch

_classifier = None


def _get_classifier():
    global _classifier
    if _classifier is None:
        device = 0 if torch.cuda.is_available() else -1
        _classifier = pipeline(
            "text-classification",
            model="openai-community/roberta-base-openai-detector",
            device=device,
        )
    return _classifier


def score(text: str) -> float:
    """Returns probability (0-1) that text is AI-generated."""
    clf = _get_classifier()
    # Truncate to 512 tokens to fit model limit
    result = clf(text[:2000], truncation=True, max_length=512)[0]
    label: str = result["label"]
    raw_score: float = result["score"]
    # "Fake" = AI-generated, "Real" = human
    return raw_score if label == "Fake" else 1.0 - raw_score
