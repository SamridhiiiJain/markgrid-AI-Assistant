
# 🤖 Markgrid AI Chatbot

A RAG-based (Retrieval-Augmented Generation) AI assistant built specifically for [Markgrid.ai](https://markgrid.ai). It answers questions about Markgrid's AI-powered marketing platform using live-scraped content from their public website.

---

## 🧱 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Groq — Llama 3.1 8B Instant |
| Embeddings | HuggingFace — sentence-transformers/all-MiniLM-L6-v2 (local, free) |
| Vector Store | FAISS (local) |
| Scraping | BeautifulSoup + Requests |
| Orchestration | LangChain |
| Language | Python 3.10+ |

> **Zero paid API cost for embeddings** — the embedding model runs locally on CPU with no API key required.

---

## 🗂️ Project Structure

```
markgrid-chatbot/
├── app.py                  # Streamlit chat interface
├── ingest.py               # Scraper + FAISS vector DB builder
├── requirements.txt        # Python dependencies
├── .env.example            # API key template
├── .gitignore
├── README.md
├── data/
│   └── markgrid_context.txt   # Auto-generated scraped content
├── vectorstore/
│   └── faiss_index/           # Auto-generated vector store
└── screenshots/               # Demo screenshots
```

---

## ⚙️ Architecture

```
User Question
     ↓
Streamlit UI (app.py)
     ↓
HuggingFace Embeddings (local) → FAISS Retriever → Top-4 relevant chunks
     ↓
Llama 3.1 8B via Groq API (with system guardrails)
     ↓
Streamed Answer
```

**Key decisions:**

- **HuggingFace embeddings over OpenAI** — `sentence-transformers/all-MiniLM-L6-v2` runs fully locally, produces dense vectors compatible with FAISS, and requires no API key or cost.
- **Groq over OpenAI** — Groq offers a generous free tier with extremely fast inference on Llama 3.1, making it ideal for a prototype evaluation.
- **`@st.cache_resource`** — wraps the vector DB and LLM chain so they load once and are reused across all interactions, keeping the UI fast.
- **`temperature=0.2`** — keeps responses deterministic and factual, minimising hallucination risk during evaluation.
- **Dual-layer guardrails** — system prompt rules handle off-topic queries gracefully without breaking the conversation flow.
- **Streaming via `rag_chain.stream()`** — tokens render progressively for a natural typing feel.

---

## 🚀 Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/markgrid-chatbot.git
cd markgrid-chatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your API key

Get a free Groq API key at [console.groq.com](https://console.groq.com), then:

```bash
cp .env.example .env
```

Edit `.env`:

```
GROQ_API_KEY=gsk_your_groq_key_here
```

### 4. Build the vector index

Scrapes Markgrid's public pages and builds the local FAISS database:

```bash
python ingest.py
```

> ⚠️ The first run downloads the embedding model (~90MB). This is a one-time download — subsequent runs are instant.

### 5. Launch the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 💬 Example Interactions

| Query | Behaviour |
|---|---|
| `"What is Markgrid?"` | Answers from scraped context |
| `"What is Model Share?"` | Explains the module |
| `"How many AI agents does Markgrid have?"` | Answers: 650+ |
| `"What pricing plans are available?"` | Answers from pricing page |
| `"What's the weather today?"` | Politely declines |
| `"Who won the IPL?"` | Politely declines |

---

## 🌐 Live Demo

> [https://markgrid-chatbot.streamlit.app](https://markgrid-chatbot.streamlit.app)

---

## 📌 Notes

- `vectorstore/` and `data/` are auto-generated at runtime and excluded from Git via `.gitignore`
- Re-run `python ingest.py` anytime to refresh the knowledge base with the latest Markgrid content
- Add more URLs to the `URLS` list in `ingest.py` to expand content coverage
- The embedding model is cached locally by HuggingFace after the first download
=======
