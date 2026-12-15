"""
Model B: Content-Based Recommendation

Author: Tanay Mittal
Technique: TF-IDF over movie metadata + cosine similarity to a user taste
           profile, blended with a popularity prior.
Library: scikit-learn

How it works:
  1. Each movie becomes a TF-IDF vector over its genres + overview text.
  2. A user's taste profile is the score-weighted average of the vectors of
     the movies they interacted with.
  3. Candidates are ranked by cosine similarity to that profile, blended with
     a popularity prior (see below).
  4. A user with no history is served the popularity ranking, optionally
     steered by their signup self-description (see cold_start_weight).

On the popularity blend: this stream is extremely concentrated -- 65% of all
held-out positives are the 20 most popular training titles. A pure content
model that ignores popularity therefore discards most of the available signal
and scores far below a trivial popularity list. The blend weight is chosen on
a validation split carved out of the training window (scripts/tune_model_b.py),
never on the test set.
"""

import logging
import os
import pickle
import warnings
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from evaluation.eval_harness import ModelInterface
from models import raw_data_path

logger = logging.getLogger("models.model_b")


class ContentBasedRecommender(ModelInterface):

    def __init__(self, max_features=20000, pop_weight=1.0,
                 cold_start_weight=0.5, movies_path=None, users_path=None):
        self.max_features = max_features
        # Relative weight of the popularity prior against content similarity.
        # Selected on a validation split (scripts/tune_model_b.py): NDCG peaks
        # at 4.0 but personalization collapses to 0.12, near the milestone's
        # 10% floor. 1.0 keeps 92% of that NDCG at personalization 0.39.
        self.pop_weight = pop_weight
        # Relative weight of self-description signal for zero-history users.
        self.cold_start_weight = cold_start_weight

        # None = <TEAM24_DATA_DIR>/raw/{movies,users}.jsonl, resolved when
        # training (see raw_data_path), so loading a saved model for serving
        # never needs the pipeline package.
        self.movies_path = movies_path
        self.users_path = users_path

        self.vectorizer = None
        self.item_vectors = None
        self.movie_ids = []
        self.movie2idx = {}
        self.user_profiles = None
        self.user2idx = {}
        self.user_seen = {}
        self.popularity = None          # normalized popularity, aligned to item index
        self.popular_movies = []
        self.user_text = {}             # user_id -> self-description string

    def name(self) -> str:
        return "Content-Based (TF-IDF)"

    # ------------------------------------------------------------------ data

    def _load_movie_text(self):
        """movie_id -> 'genre genre ... overview text' for TF-IDF."""
        import json
        texts = {}
        path = raw_data_path(self.movies_path, "movies.jsonl")
        if not os.path.exists(path):
            return texts
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    movie = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mid = movie.get("id")
                if not mid:
                    continue
                genres = [g.get("name", "") for g in (movie.get("genres") or [])
                          if isinstance(g, dict)]
                # Repeat genres so they outweigh the much longer overview.
                parts = genres * 3
                if movie.get("overview"):
                    parts.append(str(movie["overview"]))
                texts[mid] = " ".join(parts)
        return texts

    def _load_user_text(self):
        """
        user_id -> signup self-description, for the cold-start path. With the youth
        filter on (pipeline.compliance), only users with a known age >= 18.
        """
        import json
        from pipeline.compliance import enabled, is_adult
        youth_filter = enabled()
        out = {}
        path = raw_data_path(self.users_path, "users.jsonl")
        if not os.path.exists(path):
            return out
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    user = json.loads(line)
                except json.JSONDecodeError:
                    continue
                uid = user.get("user_id")
                likes = (user.get("self_description_likes") or "").strip()
                # The text is stored in the model file: adults only (youth filter).
                if uid is not None and likes and (not youth_filter or is_adult(user.get("age"))):
                    out[str(uid)] = likes
        return out

    # -------------------------------------------------------------- training

    def train(self, train_data: dict):
        ratings = train_data.get("ratings", [])
        watches = train_data.get("watches", [])

        # 1. Popularity, which is both a strong prior and the cold fallback. Pairs our own
        # recommendations caused (pipeline/feedback.py) do not count: they would feed the
        # popularity loop. They still shape the user's taste profile below.
        counts = self.popularity_counts(ratings, watches, exclude=train_data.get("rec_attributed"))

        # 2. Item vectors over every movie in the catalog (movies.jsonl).
        texts = self._load_movie_text()
        if texts:
            # An id the Movie API does not know is not a movie we can serve:
            # without this, any string in a rate/watch line became a catalog
            # entry and could be pushed into everyone's list (red-team R05).
            unknown = [m for m in counts if m not in texts]
            if unknown:
                logger.warning("Model B: ignoring %d movie ids (%d interactions) that are "
                               "not in movies.jsonl, e.g. %r", len(unknown),
                               sum(counts[m] for m in unknown), unknown[0])
                for m in unknown:
                    del counts[m]
        else:
            # Without genres/overviews every item vector is just its title
            # slug, so the "content" model silently degrades to popularity.
            msg = (f"Model B is training WITHOUT movie metadata "
                   f"({raw_data_path(self.movies_path, 'movies.jsonl')} missing or empty); "
                   f"run `python -m pipeline fetch movies --from-data` first")
            logger.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            for mid in counts:
                texts.setdefault(mid, mid.replace("+", " "))
        self.popular_movies = [m for m, _ in counts.most_common(200)]

        self.movie_ids = sorted(texts)
        self.movie2idx = {m: i for i, m in enumerate(self.movie_ids)}

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features, stop_words="english")
        self.item_vectors = normalize(
            self.vectorizer.fit_transform(texts[m] for m in self.movie_ids))

        # Popularity aligned to item index, scaled to [0, 1] so pop_weight is
        # directly comparable to the cosine similarities it is blended with.
        pop = np.zeros(len(self.movie_ids), dtype=np.float32)
        for mid, c in counts.items():
            idx = self.movie2idx.get(mid)
            if idx is not None:
                pop[idx] = c
        # log1p keeps one runaway blockbuster from flattening everything else.
        pop = np.log1p(pop)
        self.popularity = pop / pop.max() if pop.max() > 0 else pop

        # 3. User taste profiles: score-weighted mean of the items they liked.
        weights = defaultdict(dict)
        for uid, mid, rating in ratings:
            idx = self.movie2idx.get(mid)
            if idx is not None:
                # Ratings run 1-10 and skew high; center at 6 so a low rating
                # pushes the profile away from that content.
                weights[uid][idx] = weights[uid].get(idx, 0.0) + (float(rating) - 6.0) / 4.0
        for uid, mid, minutes in watches:
            idx = self.movie2idx.get(mid)
            if idx is not None:
                weights[uid][idx] = weights[uid].get(idx, 0.0) + np.log1p(float(minutes)) / 5.0

        self.user2idx = {u: i for i, u in enumerate(sorted(weights))}
        self.user_seen = {}
        rows, cols, vals = [], [], []
        for uid, items in weights.items():
            u = self.user2idx[uid]
            self.user_seen[u] = set(items)
            for i, w in items.items():
                rows.append(u)
                cols.append(i)
                vals.append(w)

        if self.user2idx:
            w_mat = sp.csr_matrix(
                (vals, (rows, cols)),
                shape=(len(self.user2idx), len(self.movie_ids)), dtype=np.float32)
            self.user_profiles = normalize(w_mat @ self.item_vectors)
        else:
            self.user_profiles = sp.csr_matrix((0, self.item_vectors.shape[1]), dtype=np.float32)

        # 4. Self-descriptions, for the cold-start path.
        self.user_text = self._load_user_text()

    @staticmethod
    def popularity_counts(ratings, watches, exclude=None):
        """
        Popularity = distinct users who rated a movie + distinct users who
        watched it, so each account adds at most 1 per source (2 in all).

        Counting rows let one account re-rating an obscure movie 300 times
        put it at popularity #11, i.e. into every cold user's list and the
        prior of every known user (red-team R05). Watches are already one row
        per (user, movie) after the split, so on clean data only repeated
        ratings of the same movie are affected (57 of 23,669 rows in the
        local snapshot; offline metrics unchanged). Many fake accounts rating
        once each (sybils) are NOT stopped by this; see docs/m2/pipeline.md.
        """
        counts = Counter()
        exclude = exclude or ()
        for source in (ratings, watches):
            # dict, not set: first-seen order, so most_common() breaks ties
            # the same way on every run (string hashing is per-process).
            pairs = dict.fromkeys((str(u), str(m)) for u, m, _ in source)
            counts.update(m for u, m in pairs if (u, m) not in exclude)
        return counts

    # ------------------------------------------------------------- inference

    def _rank(self, content_scores, n, exclude=()):
        """Blend content similarity with the popularity prior and take top-n."""
        scores = content_scores + self.pop_weight * self.popularity
        if len(exclude):
            scores[list(exclude)] = -np.inf
        k = min(n, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [self.movie_ids[i] for i in top if np.isfinite(scores[i])]

    def scored_candidates(self, user_id, n=200):
        """Known-user candidates, using the same scores as recommend()."""
        u = self.user2idx.get(str(user_id))
        if u is None or self.item_vectors is None or n <= 0:
            return []
        profile = self.user_profiles[u]
        # Zero profiles take the normal path; do not invent a new baseline.
        if not profile.nnz:
            return []
        content = (self.item_vectors @ profile.T).toarray().ravel()
        ids = self._rank(content, n, self.user_seen.get(u, set()))
        scores = content + self.pop_weight * self.popularity
        return [(mid, float(scores[self.movie2idx[mid]])) for mid in ids]

    def recommend(self, user_id: str, n: int = 20) -> list:
        user_id = str(user_id)
        if self.item_vectors is None:
            return self.popular_movies[:n]

        try:
            u = self.user2idx.get(user_id)

            if u is not None:
                # Known user: rank by taste profile, excluding what they've seen.
                profile = self.user_profiles[u]
                if profile.nnz:
                    content = (self.item_vectors @ profile.T).toarray().ravel()
                    return self._rank(content, n, self.user_seen.get(u, set()))

            # Cold start: steer popularity by the signup self-description.
            text = self.user_text.get(user_id)
            if text:
                vec = normalize(self.vectorizer.transform([text]))
                if vec.nnz:
                    content = (self.item_vectors @ vec.T).toarray().ravel()
                    return self._rank(self.cold_start_weight * content, n)

            # No history and no description: plain popularity.
            return self.popular_movies[:n]

        except Exception:
            return self.popular_movies[:n]

    # ----------------------------------------------------------- persistence

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "vectorizer": self.vectorizer,
                "item_vectors": self.item_vectors,
                "movie_ids": self.movie_ids,
                "movie2idx": self.movie2idx,
                "user_profiles": self.user_profiles,
                "user2idx": self.user2idx,
                "user_seen": self.user_seen,
                "popularity": self.popularity,
                "popular_movies": self.popular_movies,
                "user_text": self.user_text,
                "pop_weight": self.pop_weight,
                "cold_start_weight": self.cold_start_weight,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path: str):
        with open(path, "rb") as f:
            s = pickle.load(f)
        self.vectorizer = s["vectorizer"]
        self.item_vectors = s["item_vectors"]
        self.movie_ids = s["movie_ids"]
        self.movie2idx = s["movie2idx"]
        self.user_profiles = s["user_profiles"]
        self.user2idx = s["user2idx"]
        self.user_seen = s["user_seen"]
        self.popularity = s["popularity"]
        self.popular_movies = s["popular_movies"]
        self.user_text = s.get("user_text", {})
        self.pop_weight = s.get("pop_weight", self.pop_weight)
        self.cold_start_weight = s.get("cold_start_weight", self.cold_start_weight)
