"""
Builds the FAISS vector index for the campus knowledge base.

Run this whenever a .txt file under knowledge_base/ is added, removed,
or edited:

    python build_index.py
"""

import json
import os
import re

import faiss
import numpy as np
from google import genai

from settings import settings


class KnowledgeBaseIndexer:
    """Reads plain-text policy docs, splits them into chunks, embeds
    them with Gemini, and writes a FAISS index + chunk metadata to disk."""

    def __init__(self):
        self.client = genai.Client(api_key=settings.gemini_api_key)

    # ---- Step 1: load raw documents -----------------------------------

    def load_documents(self) -> list[dict]:
        docs = []
        for filename in sorted(os.listdir(settings.docs_dir)):
            if not filename.endswith(".txt"):
                continue

            path = os.path.join(settings.docs_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                docs.append({"source": filename, "text": f.read()})

        return docs

    # ---- Step 2: chunk on sentence boundaries --------------------------

    def _split_sentences(self, text: str) -> list[str]:
        # Split on sentence-ending punctuation followed by whitespace,
        # but keep the punctuation attached to the sentence.
        raw = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in raw if s.strip()]

    def chunk_document(self, text: str) -> list[str]:
        """Groups sentences into chunks up to max_chunk_chars, carrying
        a small overlap forward so context isn't lost at chunk edges."""

        sentences = self._split_sentences(text)
        chunks = []
        current = ""

        for sentence in sentences:
            candidate = f"{current} {sentence}".strip()

            if len(candidate) <= settings.max_chunk_chars:
                current = candidate
                continue

            if current:
                chunks.append(current)

            # start new chunk, optionally seeded with overlap from the tail
            # of the previous chunk for continuity
            overlap = current[-settings.chunk_overlap_chars:] if current else ""
            current = f"{overlap} {sentence}".strip()

        if current:
            chunks.append(current)

        return chunks

    def build_chunks(self, documents: list[dict]) -> list[dict]:
        chunks = []
        for doc in documents:
            for piece in self.chunk_document(doc["text"]):
                chunks.append({"text": piece, "source": doc["source"]})
        return chunks

    # ---- Step 3: embed --------------------------------------------------

    def embed_chunks(self, chunks: list[dict]) -> list[list[float]]:
        texts = [c["text"] for c in chunks]
        result = self.client.models.embed_content(
            model=settings.embedding_model,
            contents=texts,
        )
        return [e.values for e in result.embeddings]

    # ---- Step 4: persist --------------------------------------------------

    def write_index(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        dim = len(vectors[0])
        index = faiss.IndexFlatL2(dim)
        index.add(np.array(vectors, dtype="float32"))

        os.makedirs(settings.index_dir, exist_ok=True)

        faiss.write_index(index, os.path.join(settings.index_dir, settings.index_file))

        with open(
            os.path.join(settings.index_dir, settings.meta_file), "w", encoding="utf-8"
        ) as f:
            json.dump(chunks, f, indent=2)

        print(f"Index built: {len(chunks)} chunks, {dim}-dim embeddings.")

    # ---- Orchestration ----------------------------------------------------

    def run(self) -> None:
        print("Loading knowledge base documents...")
        documents = self.load_documents()
        print(f"  found {len(documents)} document(s)")

        print("Chunking...")
        chunks = self.build_chunks(documents)
        print(f"  produced {len(chunks)} chunk(s)")

        print("Embedding chunks with Gemini...")
        vectors = self.embed_chunks(chunks)

        print("Writing FAISS index and metadata...")
        self.write_index(chunks, vectors)


if __name__ == "__main__":
    KnowledgeBaseIndexer().run()
