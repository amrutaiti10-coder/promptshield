from __future__ import annotations

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .normalize import normalize


class InjectionClassifier:
    """Word + character n-gram TF-IDF → logistic regression. Linear, so each prediction is explainable."""

    def __init__(self, C: float = 4.0):
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        self.clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")

    def _X(self, texts, fit=False):
        t = [normalize(x) for x in texts]
        if fit:
            return hstack([self.word.fit_transform(t), self.char.fit_transform(t)]).tocsr()
        return hstack([self.word.transform(t), self.char.transform(t)]).tocsr()

    def fit(self, texts, labels):
        self.clf.fit(self._X(texts, fit=True), labels)
        self.names = np.array(list(self.word.get_feature_names_out()) + list(self.char.get_feature_names_out()))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self._X(texts))[:, 1]

    def explain(self, text: str, k: int = 5) -> list[tuple[str, float]]:
        x = self._X([text])
        contrib = x.multiply(self.clf.coef_[0]).toarray()[0]
        words = [i for i in np.argsort(-contrib) if " " not in self.names[i] or True][: k * 3]
        out, seen = [], set()
        for i in words:
            if contrib[i] > 0 and self.names[i].strip() not in seen and len(out) < k:
                seen.add(self.names[i].strip())
                out.append((self.names[i].strip(), round(float(contrib[i]), 3)))
        return out

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
