
from pathlib import Path

import pymupdf
import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.documents import (
    router,
    DOCUMENTS_DIR
)

import app.api.routes.documents as documents_module


class FakePipeline:
    """Mock RAG pipeline without AI model dependencies."""

    def __init__(self):
        self.document_count = 0
        self.chunk_count = 0
        self.fail_next = False

    def rebuild_index(self):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("Simulated indexing failure")

        pdf_files = list(
            documents_module.DOCUMENTS_DIR.glob("*.pdf")
        )

        self.document_count = len(pdf_files)
        self.chunk_count = self.document_count * 10

        return {
            "documents": self.document_count,
            "chunks": self.chunk_count
        }


def create_test_pdf():
    """Generate a small valid PDF in memory."""

    doc = pymupdf.open()

    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "MAIM Knowledge Assistant Test PDF"
    )

    pdf_bytes = doc.tobytes()
    doc.close()

    return pdf_bytes


@pytest.fixture
def client(tmp_path, monkeypatch):

    test_documents_dir = tmp_path / "documents"

    monkeypatch.setattr(
        documents_module,
        "DOCUMENTS_DIR",
        test_documents_dir
    )

    test_documents_dir.mkdir()

    app = FastAPI()
    app.include_router(
        router,
        prefix="/api/v1/documents"
    )

    pipeline = FakePipeline()
    app.state.pipeline = pipeline

    with TestClient(app) as test_client:
        yield test_client, pipeline, test_documents_dir


def test_upload_pdf_success(client):

    test_client, pipeline, documents_dir = client

    response = test_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.pdf",
                create_test_pdf(),
                "application/pdf"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["document"]["original_filename"] == "sample.pdf"
    assert data["index"]["documents"] == 1
    assert pipeline.document_count == 1

    assert len(list(documents_dir.glob("*.pdf"))) == 1


def test_upload_rejects_non_pdf(client):

    test_client, _, _ = client

    response = test_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "document.txt",
                b"Not a PDF",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_list_documents(client):

    test_client, pipeline, documents_dir = client

    (documents_dir / "first.pdf").write_bytes(
        create_test_pdf()
    )

    (documents_dir / "second.pdf").write_bytes(
        create_test_pdf()
    )

    pipeline.rebuild_index()

    response = test_client.get(
        "/api/v1/documents/"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert data["indexed_documents"] == 2
    assert len(data["documents"]) == 2


def test_delete_document_success(client):

    test_client, pipeline, documents_dir = client

    first = documents_dir / "first.pdf"
    second = documents_dir / "second.pdf"

    first.write_bytes(create_test_pdf())
    second.write_bytes(create_test_pdf())

    pipeline.rebuild_index()

    response = test_client.delete(
        "/api/v1/documents/first.pdf"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["index"]["documents"] == 1

    assert not first.exists()
    assert second.exists()

    assert pipeline.document_count == 1


def test_cannot_delete_last_document(client):

    test_client, pipeline, documents_dir = client

    document = documents_dir / "only.pdf"
    document.write_bytes(create_test_pdf())

    pipeline.rebuild_index()

    response = test_client.delete(
        "/api/v1/documents/only.pdf"
    )

    assert response.status_code == 409

    assert response.json()["detail"] == (
        "At least one PDF must remain in the knowledge base"
    )

    assert document.exists()
    assert pipeline.document_count == 1


def test_upload_index_failure_rolls_back(client):

    test_client, pipeline, documents_dir = client

    pipeline.fail_next = True

    response = test_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.pdf",
                create_test_pdf(),
                "application/pdf"
            )
        }
    )

    assert response.status_code == 500

    assert len(list(documents_dir.glob("*.pdf"))) == 0
    assert pipeline.document_count == 0


def test_delete_index_failure_restores_document(client):

    test_client, pipeline, documents_dir = client

    first = documents_dir / "first.pdf"
    second = documents_dir / "second.pdf"

    first.write_bytes(create_test_pdf())
    second.write_bytes(create_test_pdf())

    pipeline.rebuild_index()

    pipeline.fail_next = True

    response = test_client.delete(
        "/api/v1/documents/first.pdf"
    )

    assert response.status_code == 500

    assert first.exists()
    assert second.exists()

    assert len(list(documents_dir.glob("*.pdf"))) == 2
    assert pipeline.document_count == 2
