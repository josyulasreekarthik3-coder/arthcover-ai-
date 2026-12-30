from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class PolicySearch:
    def __init__(self, pages):
        self.pages = pages
        self.texts = [p["text"] for p in pages]
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, question, top_k=5):
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = scores.argsort()[-top_k:][::-1]
        results = []
        for idx in top_indices:
            if scores[idx] > 0.01:
                results.append({
                    "page": self.pages[idx]["page"],
                    "text": self.pages[idx]["text"],
                    "score": float(scores[idx])
                })
        return results