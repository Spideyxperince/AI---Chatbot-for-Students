"""
Ties retrieval and generation together: given a student's question,
pull relevant policy chunks and ask Gemini to answer using only that
context.
"""

from google import genai

from settings import settings
from vector_store import VectorStore

NO_MATCH_REPLY = (
    "I couldn't find anything on that in the current knowledge base. "
    "Try rephrasing, or reach out to the relevant campus office directly."
)

ANSWER_PROMPT = """You are Campus Assist, a helpful assistant for university students.

Answer the student's question using ONLY the context provided below.

Guidelines:
- Never invent a policy detail that isn't in the context.
- If the context doesn't fully answer the question, say so plainly and
  suggest the student contact the relevant office.
- Keep the answer short, friendly, and easy to scan.
- Don't mention "context", "retrieval", or any internal system detail.
- Don't restate the entire context back to the student.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""


class RagEngine:
    def __init__(self, store: VectorStore | None = None):
        self.store = store or VectorStore()
        self.client = genai.Client(api_key=settings.gemini_api_key)

    def _format_context(self, chunks: list[dict]) -> str:
        blocks = [f"[{c['source']}]\n{c['text']}" for c in chunks]
        return "\n\n".join(blocks)

    def answer(self, question: str) -> tuple[str, list[dict]]:
        chunks = self.store.similarity_search(question)

        if not chunks:
            return NO_MATCH_REPLY, []

        prompt = ANSWER_PROMPT.format(
            context=self._format_context(chunks),
            question=question,
        )

        response = self.client.models.generate_content(
            model=settings.chat_model,
            contents=prompt,
        )

        return response.text, chunks


if __name__ == "__main__":
    engine = RagEngine()
    question = input("Ask a student support question: ")
    reply, sources = engine.answer(question)

    print("\n===== Campus Assist =====\n")
    print(reply)

    if sources:
        print("\nSources:")
        for s in sources:
            print(f"- {s['source']}")
