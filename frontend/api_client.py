
import requests
from urllib.parse import quote


class APIClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = 120

    def _headers(self, access_token: str | None = None) -> dict:
        headers = {}

        if access_token:
            headers["Authorization"] = f"Bearer {access_token}"

        return headers

    # -------------------------
    # Health
    # -------------------------

    def check_health(self) -> dict:
        response = requests.get(
            f"{self.base_url}/health",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    # -------------------------
    # Authentication
    # -------------------------

    def register(self, email: str, password: str) -> dict:
        response = requests.post(
            f"{self.base_url}/api/v1/auth/register",
            json={
                "email": email,
                "password": password,
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def login(self, email: str, password: str) -> dict:
        response = requests.post(
            f"{self.base_url}/api/v1/auth/login",
            json={
                "email": email,
                "password": password,
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def get_current_user(self, access_token: str) -> dict:
        response = requests.get(
            f"{self.base_url}/api/v1/auth/me",
            headers=self._headers(access_token),
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def logout(self, access_token: str) -> dict:
        response = requests.post(
            f"{self.base_url}/api/v1/auth/logout",
            headers=self._headers(access_token),
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    # -------------------------
    # Chat
    # -------------------------

    def ask_question(
        self,
        question: str,
        language: str = "auto",
        access_token: str | None = None,
    ) -> dict:
        response = requests.post(
            f"{self.base_url}/api/v1/chat",
            json={
                "question": question,
                "language": language,
            },
            headers=self._headers(access_token),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    # -------------------------
    # Documents
    # -------------------------

    def list_documents(
        self,
        access_token: str | None = None,
    ) -> dict:
        response = requests.get(
            f"{self.base_url}/api/v1/documents/",
            headers=self._headers(access_token),
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def upload_document(
        self,
        file,
        access_token: str | None = None,
    ) -> dict:
        response = requests.post(
            f"{self.base_url}/api/v1/documents/upload",
            files={
                "file": (
                    file.name,
                    file.getvalue(),
                    "application/pdf",
                )
            },
            headers=self._headers(access_token),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def delete_document(
        self,
        filename: str,
        access_token: str | None = None,
    ) -> dict:
        safe_filename = quote(filename, safe="")

        response = requests.delete(
            f"{self.base_url}/api/v1/documents/{safe_filename}",
            headers=self._headers(access_token),
            timeout=30,
        )
        response.raise_for_status()
        return response.json()
