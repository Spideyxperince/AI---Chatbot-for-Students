"""
Thin wrapper around the FAISS index + chunk metadata, so both the
retriever and the RAG pipeline share a single, testable interface
instead of duplicating file-loading code.
"""

import json
import os

import faiss
import numpy as np
from google import genai

from settings import settings


class VectorStore:
    def __init__(self):
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self._index = None
        self._chunks = None

    # Lazy-load so importing this module doesn't require the index to
    # already exist on disk (useful for tests / first-time setup).
    @property
    def index(self):
        if self._index is None:
            path = os.path.join(settings.index_dir, settings.index_file)
            self._index = faiss.read_index(path)
        return self._index

    @property
    def chunks(self) -> list[dict]:
        if self._chunks is None:
            path = os.path.join(settings.index_dir, settings.meta_file)
            with open(path, "r", encoding="utf-8") as f:
                self._chunks = json.load(f)
        return self._chunks

    def _embed_query(self, text: str) -> np.ndarray:
        result = self.client.models.embed_content(
            model=settings.embedding_model,
            contents=text,
        )
        return np.array([result.embeddings[0].values], dtype="float32")

    def similarity_search(
        self,
        query: str,
        top_k: int = settings.top_k,
        max_distance: float | None = settings.max_distance,
    ) -> list[dict]:
        """Returns the top_k nearest chunks to `query`, optionally
        filtered by a maximum L2 distance so unrelated questions don't
        pull in irrelevant policy text."""

        query_vector = self._embed_query(query)
        distances, positions = self.index.search(query_vector, top_k)

        matches = []
        for distance, position in zip(distances[0], positions[0]):
            if position < 0:
                continue
            if max_distance is not None and distance > max_distance:
                continue

            chunk = self.chunks[position]
            matches.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "distance": float(distance),
                }
            )

        return matches
