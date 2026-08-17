"""
Command-line tool for inspecting what the retriever pulls back for a
given question, without generating an LLM answer. Useful for debugging
the knowledge base and tuning top_k / max_distance.

    python search_cli.py
"""

from vector_store import VectorStore


def main():
    store = VectorStore()
    question = input("Ask a student support question: ")

    results = store.similarity_search(question)

    print("\n--- Retrieved Chunks ---\n")

    if not results:
        print("No chunks matched within the distance threshold.")
        return

    for i, result in enumerate(results, start=1):
        print(f"[{i}] source: {result['source']}  distance: {result['distance']:.3f}")
        print(result["text"])
        print("-" * 60)


if __name__ == "__main__":
    main()
