
import logging
from pathlib import Path
from uuid import uuid4

import pymupdf

from fastapi import (
    APIRouter,
    Depends,
    UploadFile,
    File,
    HTTPException,
    Request,
)

from app.api.dependencies import get_current_user, get_admin_user
from app.db.models import User


router = APIRouter()
logger = logging.getLogger(__name__)

DOCUMENTS_DIR = Path("data/documents")
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


def get_pipeline(request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="RAG pipeline is not initialized",
        )

    return pipeline


@router.post("/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_admin_user),
):
    try:
        pipeline = get_pipeline(request)

        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="Filename is required",
            )

        original_filename = file.filename.replace("\\", "/").split("/")[-1]

        if Path(original_filename).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported",
            )

        content = await file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Maximum file size is 20 MB",
            )

        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file",
            )

        try:
            with pymupdf.open(
                stream=content,
                filetype="pdf",
            ) as pdf:
                if len(pdf) == 0:
                    raise ValueError("PDF has no pages")

        except Exception as error:
            raise HTTPException(
                status_code=400,
                detail="The uploaded PDF is invalid or unreadable",
            ) from error

        DOCUMENTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        stored_name = f"{uuid4().hex}.pdf"
        destination = DOCUMENTS_DIR / stored_name

        destination.write_bytes(content)

        try:
            stats = pipeline.rebuild_index()

        except Exception as error:
            logger.exception("Index rebuild failed after upload")

            destination.unlink(missing_ok=True)

            try:
                pipeline.rebuild_index()
            except Exception:
                logger.exception("Index rollback failed")

                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Upload failed and index rollback failed. "
                        "Pipeline reinitialization is required."
                    ),
                ) from error

            raise HTTPException(
                status_code=500,
                detail="PDF was not indexed. The previous index was restored.",
            ) from error

        return {
            "status": "success",
            "message": "PDF uploaded and indexed successfully",
            "document": {
                "filename": stored_name,
                "original_filename": original_filename,
                "size_bytes": len(content),
            },
            "index": stats,
        }

    finally:
        await file.close()


@router.get("/")
def list_documents(
    request: Request,
    current_user: User = Depends(get_current_user),
):
    pipeline = get_pipeline(request)

    DOCUMENTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    documents = []

    for path in sorted(DOCUMENTS_DIR.glob("*.pdf")):
        documents.append({
            "filename": path.name,
            "size_bytes": path.stat().st_size,
        })

    return {
        "status": "success",
        "documents": documents,
        "total": len(documents),
        "indexed_documents": pipeline.document_count,
        "indexed_chunks": pipeline.chunk_count,
    }


@router.delete("/{filename}")
def delete_document(
    filename: str,
    request: Request,
    current_user: User = Depends(get_admin_user),
):
    pipeline = get_pipeline(request)

    if (
        Path(filename).name != filename
        or "\\" in filename
        or not filename.lower().endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename",
        )

    target = DOCUMENTS_DIR / filename

    if not target.is_file():
        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

    if len(pdf_files) <= 1:
        raise HTTPException(
            status_code=409,
            detail="At least one PDF must remain in the knowledge base",
        )

    temporary_path = DOCUMENTS_DIR / (
        f".{filename}.{uuid4().hex}.deleting"
    )

    target.rename(temporary_path)

    try:
        stats = pipeline.rebuild_index()

    except Exception as error:
        logger.exception("Index rebuild failed after document deletion")

        temporary_path.rename(target)

        try:
            pipeline.rebuild_index()
        except Exception:
            logger.exception("Index restoration failed")

            raise HTTPException(
                status_code=500,
                detail=(
                    "Deletion was rolled back, "
                    "but pipeline restoration failed."
                ),
            ) from error

        raise HTTPException(
            status_code=500,
            detail="Deletion cancelled. The previous index was restored.",
        ) from error

    temporary_path.unlink(missing_ok=True)

    return {
        "status": "success",
        "message": "Document deleted and index rebuilt successfully",
        "index": stats,
    }
