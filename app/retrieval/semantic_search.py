
import faiss
import numpy as np

from app.embeddings.encoder import MultilingualEncoder


class SemanticSearch:
    def __init__(self, encoder: MultilingualEncoder):
        self.encoder = encoder
        self.index = None
        self.documents = []

    def build_index(self, documents: list[dict]):
        if not documents:
            raise ValueError("No documents provided")

        texts = [doc["text"] for doc in documents]

        embeddings = self.encoder.encode_passages(texts)

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.documents = documents

        print(f"FAISS index created with {self.index.ntotal} vectors")

    def search(self, query: str, top_k: int = 3):
        if self.index is None:
            raise RuntimeError("Index has not been built")

        query_embedding = self.encoder.encode_query(query)

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            document = self.documents[int(index)]

            results.append({
                "source": document["source"],
                "page": document["page"],
                "chunk_index": document["chunk_index"],
                "text": document["text"],
                "score": float(score)
            })

        return results
