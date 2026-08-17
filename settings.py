"""
Central configuration for the Campus Assist chatbot.

Keeping every tunable value in one place makes it easy to swap models,
adjust chunking behaviour, or point the app at a different knowledge base
without hunting through multiple files.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # Paths
    docs_dir: str = "knowledge_base"
    index_dir: str = "vector_store"
    index_file: str = "campus.index"
    meta_file: str = "campus_meta.json"

    # Gemini models
    embedding_model: str = "gemini-embedding-001"
    chat_model: str = "gemini-3.5-flash-lite"

    # Chunking
    max_chunk_chars: int = 800
    chunk_overlap_chars: int = 100

    # Retrieval
    top_k: int = 3
    max_distance: float = 0.70

    # API key
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")


settings = Settings()
