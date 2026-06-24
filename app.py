import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Markgrid AI Assistant",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Markgrid AI Assistant")
st.caption("Powered by RAG · Ask anything about Markgrid's AI marketing platform.")

# ── API key guard ─────────────────────────────────────────────────────────────
if not os.getenv("GROQ_API_KEY"):
    st.error("⚠️ GROQ_API_KEY not configured. Set it in your .env file.")
    st.stop()

# ── Load RAG chain ────────────────────────────────────────────────────────────
# FIX 1: Added @st.cache_resource — prevents reloading on every interaction
@st.cache_resource
def load_rag_chain():
    # FIX 2: Replaced TfidfEmbeddings with HuggingFaceEmbeddings
    # TF-IDF produces sparse vectors; FAISS needs dense vectors → retrieval was broken
    # HuggingFace embeddings are FREE and run locally with no API key needed
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    db = FAISS.load_local(
        "vectorstore/faiss_index", embeddings, allow_dangerous_deserialization=True
    )
    retriever = db.as_retriever(search_kwargs={"k": 4})

    # FIX 3: Wrong model name — "mixtral-8x7b" doesn't exist on Groq
    # Correct name is "llama-3.1-8b-instant" (fast, free, reliable)
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2)

    system_prompt = (
        "You are the official Markgrid AI Assistant — professional, concise, and brand-aligned.\n\n"
        "RULES:\n"
        "1. For greetings (e.g. 'Hi', 'Hello'), respond warmly and explain how you can help.\n"
        "2. Answer ONLY using the context below. Never fabricate information.\n"
        "3. If the question is unrelated to Markgrid, marketing, or SEO, respond with:\n"
        "   'I can only answer questions related to Markgrid.ai and its services.'\n"
        "4. Keep answers concise and factual.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    rag_chain = (
        RunnableParallel(
            context=retriever | format_docs,
            input=RunnablePassthrough()
        )
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


# FIX 4: Show the REAL error instead of swallowing it silently
try:
    rag_chain = load_rag_chain()
except FileNotFoundError:
    st.warning("⚠️ Vector store not found. Run `python ingest.py` first to build it.")
    st.stop()
except Exception as e:
    st.error(f"⚠️ Failed to load RAG chain: {e}")
    st.stop()

# ── Session state init ────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 Hello! I'm the Markgrid AI Assistant.\n\n"
                "Ask me about Markgrid's AI-powered marketing platform — "
                "Model Share, Neuro-Marketing, SEO Intelligence, pricing, and more."
            ),
        }
    ]

if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

# ── Suggested questions ───────────────────────────────────────────────────────
st.markdown("**Suggested Questions**")
col1, col2, col3 = st.columns(3)

if col1.button("What is Markgrid?", use_container_width=True):
    st.session_state.pending_query = "What is Markgrid?"
if col2.button("What is Model Share?", use_container_width=True):
    st.session_state.pending_query = "What is Model Share?"
if col3.button("What modules are offered?", use_container_width=True):
    st.session_state.pending_query = "What modules does Markgrid provide?"

st.divider()

# ── Render chat history ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Resolve query ─────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask anything about Markgrid...")

query = user_input
if not query and st.session_state.pending_query:
    query = st.session_state.pending_query
    st.session_state.pending_query = None

# ── Generate response ─────────────────────────────────────────────────────────
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            for chunk in rag_chain.stream(query):
                full_response += chunk
                placeholder.markdown(full_response + "▌")
            placeholder.markdown(full_response)
        except Exception as e:
            full_response = f"⚠️ Error: {str(e)}"
            placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
