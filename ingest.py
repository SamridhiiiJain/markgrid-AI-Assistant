import os
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from embeddings_tfidf import TfidfEmbeddings
from dotenv import load_dotenv

load_dotenv()

URLS = [
    "https://markgrid.ai",
    "https://markgrid.ai/about",
    "https://markgrid.ai/pricing",
    "https://markgrid.ai/solutions/cmo",
    "https://markgrid.ai/features",
    "https://markgrid.ai/contact",
]

def scrape_clean_text(urls):
    combined = []
    for url in urls:
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            if resp.status_code != 200:
                print(f"  ⚠ Skipping {url} (HTTP {resp.status_code})")
                continue
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "meta", "link"]):
                tag.decompose()
            lines = [ln.strip() for ln in soup.get_text(separator="\n").splitlines() if ln.strip()]
            combined.append(f"\n\n--- Source: {url} ---\n" + "\n".join(lines))
            print(f"  ✔ Scraped: {url}")
        except Exception as e:
            print(f"  ✘ Failed {url}: {e}")
    return "\n".join(combined)


def build_vector_store():
    print("🔍 Scraping Markgrid.ai...")
    content = scrape_clean_text(URLS)
    if not content.strip():
        raise ValueError("No content scraped. Check URLs or your network.")

    os.makedirs("data", exist_ok=True)
    with open("data/markgrid_context.txt", "w", encoding="utf-8") as f:
        f.write(content)
    print("📄 Raw content saved → data/markgrid_context.txt")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_text(content)
    print(f"📦 {len(chunks)} chunks created")

    embeddings = TfidfEmbeddings()
    db = FAISS.from_texts(chunks, embeddings)
    os.makedirs("vectorstore/faiss_index", exist_ok=True)
    db.save_local("vectorstore/faiss_index")
    embeddings.save_vectorizer("vectorstore/faiss_index/vectorizer.pkl")
    print("✅ Vector store saved → vectorstore/faiss_index")
    print("✅ Vectorizer saved → vectorstore/faiss_index/vectorizer.pkl")


if __name__ == "__main__":
    build_vector_store()
