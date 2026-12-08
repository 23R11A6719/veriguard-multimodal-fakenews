import re
from typing import Any, Dict, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.database import get_all_fact_checks


class FactCheckMatcher:
    """Matches incoming claims against known verified/debunked claims via TF-IDF cosine similarity."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.claims: List[Dict[str, Any]] = []
        self.fact_vectors = None
        self.reload_cache()

    def reload_cache(self) -> None:
        try:
            self.claims = get_all_fact_checks()
        except Exception:
            self.claims = []

        if self.claims:
            texts = [c["claim"] for c in self.claims]
            try:
                self.fact_vectors = self.vectorizer.fit_transform(texts)
            except Exception:
                self.fact_vectors = None
        else:
            self.fact_vectors = None

    def match(self, text: str, threshold: float = 0.32) -> Optional[Dict[str, Any]]:
        if not self.claims or self.fact_vectors is None or not text or not text.strip():
            return None

        clean_query = re.sub(r"[^\w\s]", " ", text).strip()
        if not clean_query:
            return None

        try:
            query_vector = self.vectorizer.transform([clean_query])
            similarities = cosine_similarity(query_vector, self.fact_vectors).flatten()
            best_idx = int(similarities.argmax())
            max_sim = float(similarities[best_idx])

            if max_sim >= threshold:
                matched = self.claims[best_idx]
                return {
                    "matched": True,
                    "similarity": round(max_sim * 100, 1),
                    "claim": matched["claim"],
                    "verdict": matched["verdict"],
                    "source": matched["source"],
                    "category": matched.get("category", "General"),
                    "explanation": matched.get("explanation", ""),
                    "url": matched.get("url", ""),
                }
        except Exception as exc:
            print(f"Fact-check matching warning: {exc}")

        return None


matcher = FactCheckMatcher()
