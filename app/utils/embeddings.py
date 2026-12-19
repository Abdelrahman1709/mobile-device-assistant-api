from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class DenseIndex:
    def __init__(self, documents: List[str], model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        self.doc_embeddings = self.model.encode(
            documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def search(self, query: str) -> List[int]:
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        scores = np.dot(self.doc_embeddings, query_embedding)
        return np.argsort(scores)[::-1].tolist()
