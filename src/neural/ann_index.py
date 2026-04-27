"""Approximate Nearest Neighbor index for item retrieval.

Wraps FAISS to provide fast similarity search over precomputed item
embeddings. Supports both flat (exact) and IVF (approximate) indices
with configurable recall-latency tradeoffs via nlist and nprobe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


@dataclass
class ANNConfig:
    """Configuration for the ANN index.

    Attributes:
        index_type: 'flat' for exact search, 'ivf' for approximate.
        nlist: Number of Voronoi cells for IVF index.
        nprobe: Number of cells to search at query time.
        metric: Distance metric ('ip' for inner product, 'l2' for L2).
    """

    index_type: str = "flat"
    nlist: int = 100
    nprobe: int = 10
    metric: str = "ip"


class ANNIndex:
    """FAISS-backed approximate nearest neighbor index.

    Indexes item embeddings for fast retrieval. At query time,
    takes a user embedding and returns the top-k most similar items.

    Args:
        config: ANNConfig with index parameters.
    """

    def __init__(self, config: Optional[ANNConfig] = None) -> None:
        self.config = config or ANNConfig()
        self._index: Optional[object] = None
        self._item_ids: Optional[np.ndarray] = None
        self._dim: int = 0
        self._use_faiss = FAISS_AVAILABLE

    def build(self, embeddings: np.ndarray, item_ids: Optional[np.ndarray] = None) -> None:
        """Build the index from item embeddings.

        Args:
            embeddings: Float32 array of shape (n_items, dim).
            item_ids: Optional mapping from index position to item ID.
                      If None, uses sequential IDs.
        """
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        n_items, self._dim = embeddings.shape
        self._item_ids = item_ids if item_ids is not None else np.arange(n_items)

        if self._use_faiss:
            self._build_faiss(embeddings)
        else:
            # Fallback: brute-force numpy search
            self._embeddings = embeddings

    def _build_faiss(self, embeddings: np.ndarray) -> None:
        """Build a FAISS index."""
        if self.config.metric == "ip":
            metric = faiss.METRIC_INNER_PRODUCT
        else:
            metric = faiss.METRIC_L2

        if self.config.index_type == "ivf":
            nlist = min(self.config.nlist, len(embeddings))
            quantizer = faiss.IndexFlat(self._dim, metric)
            self._index = faiss.IndexIVFFlat(quantizer, self._dim, nlist, metric)
            self._index.train(embeddings)
            self._index.nprobe = self.config.nprobe
        else:
            if self.config.metric == "ip":
                self._index = faiss.IndexFlatIP(self._dim)
            else:
                self._index = faiss.IndexFlatL2(self._dim)

        self._index.add(embeddings)

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Search for the k nearest items to a query embedding.

        Args:
            query: Float32 array of shape (dim,) or (1, dim).
            k: Number of nearest neighbors to return.

        Returns:
            List of (item_id, score) tuples sorted by relevance.
        """
        query = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)

        if self._use_faiss and self._index is not None:
            distances, indices = self._index.search(query, k)
            results = []
            for idx, dist in zip(indices[0], distances[0]):
                if idx < 0:
                    continue
                item_id = int(self._item_ids[idx])
                results.append((item_id, float(dist)))
            return results

        # Numpy fallback
        return self._numpy_search(query.squeeze(0), k)

    def _numpy_search(self, query: np.ndarray, k: int) -> List[Tuple[int, float]]:
        """Brute-force search using numpy (fallback when FAISS unavailable)."""
        if self.config.metric == "ip":
            scores = self._embeddings @ query
            top_k = np.argsort(scores)[-k:][::-1]
            return [(int(self._item_ids[i]), float(scores[i])) for i in top_k]
        else:
            dists = np.linalg.norm(self._embeddings - query, axis=1)
            top_k = np.argsort(dists)[:k]
            return [(int(self._item_ids[i]), float(dists[i])) for i in top_k]

    @property
    def size(self) -> int:
        """Number of items in the index."""
        if self._item_ids is not None:
            return len(self._item_ids)
        return 0


if __name__ == "__main__":
    print("=== ANN Index Demo ===\n")

    rng = np.random.RandomState(42)
    n_items = 10000
    dim = 64

    # Random normalized embeddings
    embeddings = rng.randn(n_items, dim).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    config = ANNConfig(index_type="flat", metric="ip")
    index = ANNIndex(config)
    index.build(embeddings)
    print(f"Index built with {index.size} items, dim={dim}")
    print(f"Using FAISS: {index._use_faiss}")

    query = rng.randn(dim).astype(np.float32)
    query = query / np.linalg.norm(query)

    results = index.search(query, k=5)
    print(f"\nTop-5 nearest items:")
    for item_id, score in results:
        print(f"  Item {item_id:5d}: score = {score:.4f}")

    # Benchmark
    import time
    n_queries = 100
    queries = rng.randn(n_queries, dim).astype(np.float32)
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)

    start = time.perf_counter()
    for q in queries:
        index.search(q, k=10)
    elapsed = time.perf_counter() - start
    print(f"\n{n_queries} queries in {elapsed:.3f}s ({elapsed / n_queries * 1000:.2f}ms/query)")
