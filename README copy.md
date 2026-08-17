# Campus Assist

A RAG-based chatbot that answers student questions using a local knowledge
base of campus policy documents. Functionally equivalent to the original
project, rebuilt with a cleaner structure.

## Structure

```
campus-assist/
├── settings.py        # all config in one place (was scattered constants)
├── build_index.py      # builds the FAISS index (was ingest.py)
├── vector_store.py      # shared FAISS + embedding wrapper (new)
├── search_cli.py       # CLI retrieval debug tool (was retrieve.py)
├── rag_engine.py        # question -> answer pipeline (was rag.py)
├── app.py                # Streamlit UI
├── knowledge_base/       # source .txt policy documents
├── vector_store/         # generated index + metadata (after build_index.py)
└── requirements.txt
```

## What changed vs. the original

- **Sentence-aware chunking** instead of raw character slicing, so chunks
  no longer cut off mid-word.
- **Shared `VectorStore` class** used by both the CLI tool and the RAG
  engine, instead of duplicating FAISS-loading code in two files.
- **Distance threshold now applied consistently** in both the debug CLI
  and the main pipeline (originally only the RAG script filtered by
  distance).
- **All config centralized** in `settings.py` (paths, model names,
  chunk size, top_k, threshold) instead of being repeated as constants
  in every file.
- **Streamlit UI** now has a sidebar with example questions and a
  "clear conversation" button, wide layout, and a different visual
  identity.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_key_here
```

Build the index (run once, or after editing knowledge_base/*.txt):

```bash
python build_index.py
```

Run the app:

```bash
streamlit run app.py
```
