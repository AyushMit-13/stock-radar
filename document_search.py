"""Find the documents that answer a question.

Try it: .venv/bin/python document_search.py "Is the P101 supplier running late?"
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from forecast import CLEAN

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
MODEL = "all-MiniLM-L6-v2"  # small free language model; runs on a laptop
WEAK = 0.35  # below this, warn that the documents may not answer the question (set from a few test questions)


class DocumentSearch:
    def __init__(self, docs=None):
        from sentence_transformers import SentenceTransformer
        # The cleaned file holds current documents only, so outdated ones can never be returned.
        self.docs = pd.read_csv(CLEAN / "documents.csv", parse_dates=["Effective_Date"]) if docs is None else docs.reset_index(drop=True)
        text = (self.docs["Title"] + ". " + self.docs["Product_or_Supplier"] + ". " + self.docs["Document_Text"]).tolist()
        self.model = SentenceTransformer(MODEL)
        self.meaning = self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        self.words = TfidfVectorizer(stop_words="english")
        self.word_table = self.words.fit_transform(text)

    def scores(self, question, how):
        by_meaning = self.meaning @ self.model.encode(question, normalize_embeddings=True, show_progress_bar=False)
        by_words = (self.word_table @ self.words.transform([question]).T).toarray().ravel()
        return {"meaning": by_meaning, "keywords": by_words, "both": (by_meaning + by_words) / 2}[how]

    def search(self, question, top=3, how="meaning"):
        found = self.docs.assign(score=self.scores(question, how))
        return found.sort_values("score", ascending=False, kind="stable").head(top)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Is the P101 supplier running late?"
    print(question)
    results = DocumentSearch().search(question)
    if results["score"].iloc[0] < WEAK:
        print("Weak match: the documents may not answer this question.")
    for d in results.itertuples():
        print(f"\n{d.Document_ID} ({d.Document_Type}, {d.Effective_Date:%d %b %Y}), match {d.score:.2f}\n  {d.Document_Text}")
