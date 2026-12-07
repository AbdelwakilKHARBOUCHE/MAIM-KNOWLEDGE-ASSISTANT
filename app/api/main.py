
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.rag.pipeline import RAGPipeline
from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router

from app.api.routes.auth import router as auth_router

PDF_PATH = "data/documents/mit18_05_s22_lec01.pdf"


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting MAIM Knowledge Assistant...")

    pipeline = RAGPipeline(PDF_PATH)
    pipeline.initialize()

    app.state.pipeline = pipeline

    print("RAG Pipeline ready!")

    yield

    print("Shutting down MAIM Knowledge Assistant...")


app = FastAPI(
    title="MAIM Knowledge Assistant API",
    description="Academic AI Research Assistant using Hybrid RAG",
    version="0.1.0",
    lifespan=lifespan
)
app.include_router(
    auth_router,
    prefix="/api/v1/auth",
    tags=["Authentication"]
)

app.include_router(
    chat_router,
    prefix="/api/v1",
    tags=["Chat"]
)

app.include_router(
    documents_router,
    prefix="/api/v1/documents",
    tags=["Documents"]
)
@app.get("/")
def root():
    return {
        "message": "MAIM Knowledge Assistant API",
        "status": "running"
    }


@app.get("/health")
def health(request: Request):

    pipeline = getattr(
        request.app.state,
        "pipeline",
        None
    )

    return {
        "status": "healthy",
        "pipeline_initialized": pipeline is not None
    }
