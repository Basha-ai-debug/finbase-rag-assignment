from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from rag import LLMProviderError, RAGPipeline

BASE_DIR = Path(__file__).resolve().parent
pipeline = None


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ConversationMessage] = Field(default_factory=list, max_length=8)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value):
        question = value.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


@asynccontextmanager
async def lifespan(_app):
    global pipeline
    pipeline = RAGPipeline()
    yield
    pipeline = None


app = FastAPI(
    title="FinBase Customer Support Assistant",
    description="Grounded financial customer support with citations to the source PDFs.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok" if pipeline is not None else "starting",
        "indexed_chunks": len(pipeline.chunks) if pipeline else 0,
        "generation_mode": (
            "llm" if pipeline and pipeline.llm_api_key else "extractive"
        ),
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The document index is not ready.")
    try:
        return pipeline.answer(
            request.question.strip(),
            [message.model_dump() for message in request.history],
        )
    except LLMProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"RAG processing failed: {exc}") from exc
