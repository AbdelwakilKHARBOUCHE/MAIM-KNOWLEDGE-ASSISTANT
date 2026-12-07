
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.dependencies import get_current_user
from app.db.models import User


router = APIRouter()
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )
    language: str = "auto"


@router.post("/chat")
def chat(
    payload: ChatRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
):
    pipeline = getattr(
        request.app.state,
        "pipeline",
        None,
    )

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not initialized",
        )

    question = payload.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty",
        )

    try:
        result = pipeline.ask(
            question=question,
            language=payload.language,
        )

        return {
            "status": "success",
            "data": result,
        }

    except Exception:
        logger.exception("Chat endpoint failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the answer",
        )
