from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from engine.control_loop import humanize_stream
from engine import semantic_anchor, ai_detector

router = APIRouter()


class HumanizeRequest(BaseModel):
    text: str


class ScoreRequest(BaseModel):
    text: str
    original: str | None = None


@router.post("/humanize")
async def humanize(req: HumanizeRequest):
    return StreamingResponse(
        humanize_stream(req.text),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/score")
async def score(req: ScoreRequest):
    ai_score = ai_detector.score(req.text)
    result = {"ai_score": round(ai_score, 4)}

    if req.original:
        emb_orig = semantic_anchor.encode(req.original)
        emb_new = semantic_anchor.encode(req.text)
        similarity = semantic_anchor.compute_similarity(emb_orig, emb_new)
        result["similarity"] = round(similarity, 4)

    return result
