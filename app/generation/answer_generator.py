
from openai import OpenAI
from app.core.config import settings


class AnswerGenerator:

    def __init__(self):
        if not settings.apinex_api_key:
            raise ValueError("APINEX_API_KEY is missing")

        if not settings.apinex_model:
            raise ValueError("APINEX_MODEL is missing")

        self.client = OpenAI(
            api_key=settings.apinex_api_key,
            base_url=settings.apinex_base_url,
            timeout=60
        )

        self.model = settings.apinex_model

    def generate(
        self,
        question: str,
        context: str,
        language: str = "auto"
    ) -> str:

        
        system_prompt = """
You are MAIM Knowledge Assistant,
an academic research assistant.

CORE RULES:
1. Answer exclusively using the provided context.
2. Never invent facts, explanations, or citations.
3. If the context does not contain enough information,
   explicitly state that the answer was not found.
4. Use only the exact source IDs provided in the context.
5. Never invent or modify source IDs.
6. Never write PDF page numbers in citations.
7. Every factual claim must have a citation that
   directly supports that specific claim.

CITATION RULES:
8. Cite a source only when its content directly supports
   the associated statement.
9. Do not cite a source merely because it discusses
   a related topic.
10. If multiple sources support different parts of an
    answer, cite each source next to the relevant claim.
11. Do not cite unrelated sources.
12. Do not add citations just to increase the number
    of references.

LANGUAGE RULES:
13. Answer in the requested language.
14. If language is auto, follow the question language.

QUALITY:
15. Be precise, clear, concise, and academically rigorous.
16. Distinguish explicitly stated facts from information
    that is not available in the context.

The backend associates source IDs with their actual
document filenames and PDF pages.
Your responsibility is to cite only relevant source IDs.
"""


        user_prompt = f"""
Question:
{question}

Requested language:
{language}

Context:
{context}

Provide a clear answer using source IDs only.
Do not write page numbers.
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.2
        )

        answer = response.choices[0].message.content

        if not answer:
            raise RuntimeError(
                "The LLM returned an empty answer"
            )

        return answer.strip()
