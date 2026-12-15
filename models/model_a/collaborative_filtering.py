"""
Model A: Collaborative Filtering via Implicit Alternating Least Squares (iALS)

Author: dgarodia
Technique: Matrix Factorization for Implicit Feedback (Hu, Koren, Volinsky 2008)
Library: implicit 0.7.3

Key characteristics:
- Maps user interactions (ratings + watch time) into user-item latent factors.
- Fast sub-millisecond inference using dot product over latent embeddings.
- Automatic fallback to high-confidence popularity rankings for unseen/cold-start users.
"""

import os
import pickle
from collections import Counter
import numpy as np
import scipy.sparse as sp
import implicit

from evaluation.eval_harness import ModelInterface


class CollaborativeFilteringALS(ModelInterface):
    def __init__(self, factors=64, regularization=0.05, iterations=15, random_state=42):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.random_state = random_state

        self.model = None
        self.user2idx = {}
        self.idx2user = {}
        self.movie2idx = {}
        self.idx2movie = {}
        self.user_items = None
        self.popular_movies = []

    def name(self) -> str:
        return "Collaborative Filtering (ALS)"

    def train(self, train_data: dict):
        # 1. Compute baseline popular movies for cold-start fallback
        movie_counts = Counter()
        for _, mid, _ in train_data.get('ratings', []):
            movie_counts[mid] += 1
        for _, mid, _ in train_data.get('watches', []):
            movie_counts[mid] += 1
        self.popular_movies = [m for m, _ in movie_counts.most_common(50)]

        # 2. Build index mappings
        user_set = set()
        movie_set = set()
        for uid, mid, _ in train_data.get('ratings', []):
            user_set.add(uid)
            movie_set.add(mid)
        for uid, mid, _ in train_data.get('watches', []):
            user_set.add(uid)
            movie_set.add(mid)

        self.user2idx = {uid: i for i, uid in enumerate(sorted(user_set))}
        self.idx2user = {i: uid for uid, i in self.user2idx.items()}
        self.movie2idx = {mid: i for i, mid in enumerate(sorted(movie_set))}
        self.idx2movie = {i: mid for mid, i in self.movie2idx.items()}

        n_users = len(self.user2idx)
        n_items = len(self.movie2idx)

        if n_users == 0 or n_items == 0:
            return

        # 3. Construct user-item interaction weights
        interactions = {}
        # Ratings: weight scaled by rating score
        for uid, mid, rating in train_data.get('ratings', []):
            u_i = self.user2idx[uid]
            m_i = self.movie2idx[mid]
            interactions[(u_i, m_i)] = interactions.get((u_i, m_i), 0.0) + float(rating)

        # Watches: weight by log(minutes + 1)
        for uid, mid, minutes in train_data.get('watches', []):
            u_i = self.user2idx[uid]
            m_i = self.movie2idx[mid]
            interactions[(u_i, m_i)] = interactions.get((u_i, m_i), 0.0) + np.log1p(float(minutes))

        rows = []
        cols = []
        data = []
        for (u_i, m_i), weight in interactions.items():
            rows.append(u_i)
            cols.append(m_i)
            data.append(weight)

        self.user_items = sp.csr_matrix(
            (data, (rows, cols)), shape=(n_users, n_items), dtype=np.float32
        )

        # 4. Train Alternating Least Squares model
        self.model = implicit.als.AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.random_state,
        )
        self.model.fit(self.user_items, show_progress=False)

    def recommend(self, user_id: str, n: int = 20) -> list:
        user_id_str = str(user_id)
        if self.model is None or user_id_str not in self.user2idx:
            # Cold-start fallback
            return self.popular_movies[:n]

        u_idx = self.user2idx[user_id_str]
        try:
            ids, scores = self.model.recommend(
                u_idx,
                self.user_items[u_idx],
                N=n,
                filter_already_liked_items=False
            )
            # Deduplicate, keeping ALS's order. implicit pads its result with
            # index 0 when the catalog holds fewer than N items, so the same
            # movie can come back many times: on a 6-movie catalog, N=20
            # returned 20 ids with only 6 distinct. The real catalog is ~20k
            # so this does not bite in production, but recommend() promises
            # unique IDs and a smaller catalog (a short --since window, a
            # genre-filtered rebuild) would break that promise silently.
            recs = []
            for idx in ids:
                mid = self.idx2movie.get(idx)
                if mid is not None and mid not in recs:
                    recs.append(mid)
            if len(recs) < n:
                for pop in self.popular_movies:
                    if pop not in recs:
                        recs.append(pop)
                    if len(recs) >= n:
                        break
            return recs[:n]
        except Exception:
            return self.popular_movies[:n]

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        state = {
            'user2idx': self.user2idx,
            'idx2user': self.idx2user,
            'movie2idx': self.movie2idx,
            'idx2movie': self.idx2movie,
            'popular_movies': self.popular_movies,
            'user_factors': self.model.user_factors if self.model else None,
            'item_factors': self.model.item_factors if self.model else None,
            'factors': self.factors,
            'regularization': self.regularization,
            'iterations': self.iterations,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.user2idx = state['user2idx']
        self.idx2user = state['idx2user']
        self.movie2idx = state['movie2idx']
        self.idx2movie = state['idx2movie']
        self.popular_movies = state['popular_movies']
        self.factors = state['factors']
        self.regularization = state['regularization']
        self.iterations = state['iterations']

        if state.get('user_factors') is not None:
            self.model = implicit.als.AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                iterations=self.iterations,
                random_state=self.random_state,
            )
            self.model.user_factors = state['user_factors']
            self.model.item_factors = state['item_factors']
            # Reconstruct empty csr_matrix shape for query compatibility
            n_users = len(self.user2idx)
            n_items = len(self.movie2idx)
            self.user_items = sp.csr_matrix((n_users, n_items), dtype=np.float32)
