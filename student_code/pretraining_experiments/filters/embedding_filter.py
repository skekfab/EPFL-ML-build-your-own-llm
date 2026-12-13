import json
from pathlib import Path

import numpy as np
from model2vec import StaticModel


class EmbeddingFilter():
    def __init__(self, threshold: float, k: int, gold_examples: Path, embedding_model: str | StaticModel):
        self.threshold = threshold
        self.k = k
        self.embedding_model = StaticModel.from_pretrained(embedding_model) if isinstance(embedding_model, str) else embedding_model

        texts = self.load_gold_texts(gold_examples)
        self.gold_norm = self.embed_and_normalize(texts)

    @staticmethod
    def load_gold_texts(path: Path) -> list[str]:
        with open(path, encoding="utf-8") as f:
            return [ex["text"] for ex in json.load(f)]

    def embed_and_normalize(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(self.embedding_model.encode(texts, show_progress_bar=False), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms

    def __call__(self, document: str, record) -> bool:
        doc_norm = self.embed_and_normalize([document])  # (1, dim)
        sims = doc_norm @ self.gold_norm.T  # (1, num_gold)
        top_k = np.sort(sims[0])[-self.k:]
        similarity_score = float(top_k.mean())
        return similarity_score >= self.threshold
