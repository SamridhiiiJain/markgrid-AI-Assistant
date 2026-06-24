"""Pure-Python TF-IDF embeddings (no C++ dependencies)."""
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_core.embeddings import Embeddings
from typing import List


class TfidfEmbeddings(Embeddings):
    """TF-IDF-based embeddings for lightweight, dependency-free retrieval."""

    def __init__(self, vectorizer_path: str = None):
        self.vectorizer = None
        self.fitted = False
        self.vectorizer_path = vectorizer_path
        if vectorizer_path and os.path.exists(vectorizer_path):
            self.load_vectorizer(vectorizer_path)

    def fit(self, texts: List[str]):
        """Fit the TF-IDF vectorizer on texts."""
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words="english",
            lowercase=True,
            ngram_range=(1, 2),
        )
        self.vectorizer.fit(texts)
        self.fitted = True

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        if not self.fitted:
            self.fit(texts)
        vectors = self.vectorizer.transform(texts).toarray()
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        if not self.fitted:
            if self.vectorizer_path and os.path.exists(self.vectorizer_path):
                self.load_vectorizer(self.vectorizer_path)
            else:
                raise ValueError("Vectorizer not fitted. Call fit() first.")
        vector = self.vectorizer.transform([text]).toarray()[0]
        return vector.tolist()

    def save_vectorizer(self, path: str):
        """Save the fitted vectorizer to disk."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        self.vectorizer_path = path

    def load_vectorizer(self, path: str):
        """Load a fitted vectorizer from disk."""
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)
        self.fitted = True
        self.vectorizer_path = path
