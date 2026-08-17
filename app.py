import streamlit as st

from rag_engine import RagEngine

EXAMPLE_QUESTIONS = [
    "What's the minimum attendance requirement?",
    "How do I apply for a scholarship?",
    "What happens if I miss an exam?",
    "How do I get a replacement student ID?",
]

st.set_page_config(
    page_title="Campus Assist",
    page_icon="🧭",
    layout="wide",
)

# -----------------------------
# Session state
# -----------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "engine" not in st.session_state:
    st.session_state.engine = RagEngine()

# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:
    st.header("🧭 Campus Assist")
    st.caption("Answers grounded in official campus policy documents.")

    st.markdown("**Covers:**")
    st.markdown(
        "- Academic rules\n"
        "- Attendance\n"
        "- Examinations\n"
        "- Scholarships\n"
        "- Student services"
    )

    st.divider()

    st.markdown("**Try asking:**")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.history = []
        st.rerun()

# -----------------------------
# Main chat area
# -----------------------------

st.title("Campus Assist")
st.caption("Ask about academics, attendance, exams, scholarships, or student services.")

if not st.session_state.history:
    st.info("👋 Hi! Ask me anything about campus policies to get started.")

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("sources"):
            with st.expander("Sources"):
                for source in turn["sources"]:
                    st.write(f"- {source}")

typed_question = st.chat_input("Type your question...")

pending = st.session_state.pop("pending_question", None)
question = pending or typed_question

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking campus policies..."):
            try:
                reply, retrieved = st.session_state.engine.answer(question)
                sources = list(dict.fromkeys(item["source"] for item in retrieved))

                st.markdown(reply)
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            st.write(f"- {source}")

                st.session_state.history.append(
                    {"role": "assistant", "content": reply, "sources": sources}
                )

            except Exception:
                error_msg = "Sorry, something went wrong answering that. Please try again."
                st.error(error_msg)
                st.session_state.history.append(
                    {"role": "assistant", "content": error_msg}
                )
