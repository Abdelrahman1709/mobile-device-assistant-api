from typing import Dict, List, Tuple

from app.data.devices import DEVICE_DOCUMENTS
from app.utils.bm25_index import BM25Index
from app.utils.embeddings import DenseIndex

bm25_index = BM25Index(DEVICE_DOCUMENTS)
dense_index = DenseIndex(DEVICE_DOCUMENTS)


def reciprocal_rank_fusion(
    sparse_ranks: List[int],
    dense_ranks: List[int],
    k: int = 60,
) -> List[Tuple[int, float]]:
    scores: Dict[int, float] = {}

    for rank, doc_id in enumerate(sparse_ranks, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    for rank, doc_id in enumerate(dense_ranks, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(query: str, k: int = 3) -> List[Tuple[str, float]]:
    sparse_ranks = bm25_index.search(query)
    dense_ranks = dense_index.search(query)
    fused = reciprocal_rank_fusion(sparse_ranks, dense_ranks, k=60)
    return [(DEVICE_DOCUMENTS[doc_id], float(score)) for doc_id, score in fused[:k]]
