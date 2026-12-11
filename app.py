import streamlit as st
from rag import answer

st.set_page_config(page_title="Document Q&A Assistant")
st.title("📄 Document Q&A Assistant")
st.caption("RAG with FAISS + Ollama (Llama 3.2), fully local")

if "history" not in st.session_state:
    st.session_state.history = []

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.markdown(msg)

question = st.chat_input("Ask a question about the documents...")

if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            ans, hits = answer(question)
        st.markdown(ans)
        with st.expander("Sources"):
            for h in hits:
                st.markdown(f"**{h['source']}** (chunk {h['chunk_id']}, score {h['score']:.2f})")
                st.caption(h["text"][:300] + "...")
    st.session_state.history.append(("assistant", ans))