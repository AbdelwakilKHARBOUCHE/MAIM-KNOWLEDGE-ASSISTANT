
from sentence_transformers import SentenceTransformer


class MultilingualEncoder:
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-base"
    ):
        self.model = SentenceTransformer(model_name)

    def encode_passages(self, texts: list[str]):
        prepared_texts = [
            f"passage: {text}" for text in texts
        ]

        return self.model.encode(
            prepared_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

    def encode_query(self, query: str):
        prepared_query = f"query: {query}"

        return self.model.encode(
            [prepared_query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )
