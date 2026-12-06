
import requests
from urllib.parse import quote


class APIClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = 120

    def check_health(self) -> dict:
        response = requests.get(
            f"{self.base_url}/health",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def ask_question(
        self,
        question: str,
        language: str = "auto",
    ) -> dict:
        response = requests.post(
            f"{self.base_url}/api/v1/chat",
            json={
                "question": question,
                "language": language,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def list_documents(self) -> dict:
        response = requests.get(
            f"{self.base_url}/api/v1/documents/",
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def upload_document(self, file) -> dict:
        response = requests.post(
            f"{self.base_url}/api/v1/documents/upload",
            files={
                "file": (
                    file.name,
                    file.getvalue(),
                    "application/pdf",
                )
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def delete_document(self, filename: str) -> dict:
        safe_filename = quote(filename, safe="")

        response = requests.delete(
            f"{self.base_url}/api/v1/documents/{safe_filename}",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()
