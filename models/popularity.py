"""
Popularity baseline: the same most-interacted list for every user.

This is the bar every personalized model must clear. Without it, a good
NDCG number is impossible to interpret. (Moved here from
scripts/compare_models.py so the pipeline can train it like any model.)
"""

import os
import pickle
from collections import Counter

from evaluation.eval_harness import ModelInterface


class PopularityBaseline(ModelInterface):

    def __init__(self):
        self.popular_movies = []

    def name(self):
        return "Popularity Baseline"

    def train(self, train_data):
        counts = Counter()
        for _, mid, _ in train_data.get("ratings", []):
            counts[mid] += 1
        for _, mid, _ in train_data.get("watches", []):
            counts[mid] += 1
        self.popular_movies = [m for m, _ in counts.most_common(200)]

    def recommend(self, user_id, n=20):
        return self.popular_movies[:n]

    def save(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"popular_movies": self.popular_movies}, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.popular_movies = pickle.load(f)["popular_movies"]
