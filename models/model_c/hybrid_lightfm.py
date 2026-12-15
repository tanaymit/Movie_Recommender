"""
Model C: Hybrid Matrix Factorization (LightFM)

Author: Vincent Chiang
Technique: Hybrid collaborative filtering. Every user and movie embedding is
           the sum of the embeddings of its features, trained with a WARP
           ranking loss, blended with a popularity prior.
Library: lightfm (training only -- inference is plain numpy)

How it works:
  1. Movie features: an identity feature plus its genres.
  2. User features: a shared bias feature, optionally an identity feature,
     plus signup-profile features from the User API -- age bucket, gender,
     occupation, and the genres named in self_description_likes/dislikes.
  3. LightFM learns an embedding per *feature*, so a user's representation
     is the (normalized) sum of their feature embeddings. A brand-new user
     with no history still has profile features, and therefore a real
     embedding: cold start is handled by the model itself rather than by a
     separate fallback.
  4. Ranking = min-max scaled LightFM score + pop_weight * popularity prior,
     excluding titles the user has already engaged with.

Why a popularity prior at all: 65% of held-out positives are the 20 most
popular training titles (see docs/m1/model_comparison.md), so every model on
this stream has to carry popularity to be competitive. pop_weight and
user_identity are chosen on a validation split carved out of the training
window (scripts/tune_model_c.py), never on the test set.

Only training needs lightfm. After train(), the learned feature embeddings
are folded into numpy arrays, so save()/load()/recommend() work without it.
"""

import json
import os
import pickle
import re
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from evaluation.eval_harness import ModelInterface
from models import raw_data_path

AGE_BUCKETS = [(0, 17, "<18"), (18, 24, "18-24"), (25, 34, "25-34"),
               (35, 44, "35-44"), (45, 54, "45-54"), (55, 200, "55+")]

# Words users write for genres that don't match the TMDB genre name directly.
GENRE_ALIASES = {
    "sci-fi": "science fiction",
    "scifi": "science fiction",
    "romantic": "romance",
    "animated": "animation",
    "documentaries": "documentary",
    "musical": "music",
}


def age_bucket(age):
    try:
        age = int(age)
    except (TypeError, ValueError):
        return None
    for lo, hi, label in AGE_BUCKETS:
        if lo <= age <= hi:
            return label
    return None


def genres_in_text(text, genre_vocab):
    """Genres (lowercase TMDB names) mentioned in a free-text description."""
    if not text:
        return set()
    text = text.lower()
    for alias, genre in GENRE_ALIASES.items():
        text = text.replace(alias, genre)
    return {g for g in genre_vocab if re.search(r"\b" + re.escape(g) + r"\b", text)}


def profile_features(profile, genre_vocab):
    """Feature names for one User API record. Empty list if nothing usable."""
    if not profile:
        return []
    feats = []
    bucket = age_bucket(profile.get("age"))
    if bucket:
        feats.append(f"age:{bucket}")
    if profile.get("gender"):
        feats.append(f"gender:{str(profile['gender']).strip().lower()}")
    if profile.get("occupation"):
        feats.append(f"occ:{str(profile['occupation']).strip().lower()}")
    likes = genres_in_text(profile.get("self_description_likes"), genre_vocab)
    dislikes = genres_in_text(profile.get("self_description_dislikes"), genre_vocab)
    feats += [f"like:{g}" for g in sorted(likes)]
    feats += [f"dislike:{g}" for g in sorted(dislikes - likes)]
    return feats


class HybridLightFM(ModelInterface):

    def __init__(self, no_components=48, loss="warp", epochs=20,
                 learning_rate=0.05, item_alpha=1e-6, user_alpha=1e-6,
                 pop_weight=0.25, user_identity=True, num_threads=4,
                 random_state=42, movies_path=None, users_path=None):
        self.no_components = no_components
        self.loss = loss
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.item_alpha = item_alpha
        self.user_alpha = user_alpha
        # Relative weight of the popularity prior against the (0-1 scaled)
        # LightFM score. Selected on validation by scripts/tune_model_c.py:
        # NDCG is nearly flat across weights (0.079-0.084) while
        # personalization falls from 0.42 to 0.10, so 0.25 is the most
        # accurate setting that stays above the 0.3 personalization floor.
        self.pop_weight = pop_weight
        # Whether known users also get a per-user identity embedding.
        # Tuned on validation: identity embeddings keep more personalization
        # at the same NDCG, so they stay on.
        self.user_identity = user_identity
        self.num_threads = num_threads
        self.random_state = random_state

        # None = <TEAM24_DATA_DIR>/raw/{movies,users}.jsonl, resolved when
        # training (see raw_data_path), so loading a saved model for serving
        # never needs the pipeline package.
        self.movies_path = movies_path
        self.users_path = users_path

        self.movie_ids = []
        self.genre_vocab = set()
        self.user_feature2idx = {}      # feature name -> row of user_feature_emb
        self.user_feature_emb = None    # (n_user_features, k)
        self.item_emb = None            # (n_items, k), features already folded in
        self.item_bias = None           # (n_items,)
        self.train_users = {}           # user_id -> row index in known_user_rows
        self.known_user_rows = None     # csr (n_train_users, n_user_features), l1-normalized
        self.user_seen = {}             # train row -> set of item indices
        self.profiles = {}              # user_id -> list of profile feature names
        self.popularity = None
        self.popular_movies = []

    def name(self) -> str:
        return "Hybrid MF (LightFM)"

    # ------------------------------------------------------------------ data

    def _load_movie_genres(self):
        """movie_id -> list of lowercase genre names."""
        out = {}
        path = raw_data_path(self.movies_path, "movies.jsonl")
        if not os.path.exists(path):
            return out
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
                out[mid] = [g.get("name", "").strip().lower()
                            for g in (movie.get("genres") or [])
                            if isinstance(g, dict) and g.get("name")]
        return out

    def _load_profiles(self):
        """user_id -> profile feature names, for every user the API returned."""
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
                if uid is None:
                    continue
                feats = profile_features(user, self.genre_vocab)
                if feats:
                    out[str(uid)] = feats
        return out

    # -------------------------------------------------------------- training

    def train(self, train_data: dict):
        from lightfm import LightFM  # training-only dependency

        ratings = train_data.get("ratings", [])
        watches = train_data.get("watches", [])

        # 1. Popularity: blend prior and last-resort fallback (same as Model B).
        counts = Counter()
        for _, mid, _ in ratings:
            counts[mid] += 1
        for _, mid, _ in watches:
            counts[mid] += 1
        self.popular_movies = [m for m, _ in counts.most_common(200)]

        # 2. Items: every movie seen in training, with genres where known.
        movie_genres = self._load_movie_genres()
        self.genre_vocab = {g for gs in movie_genres.values() for g in gs}
        self.movie_ids = sorted(counts)
        movie2idx = {m: i for i, m in enumerate(self.movie_ids)}
        n_items = len(self.movie_ids)

        genre2col = {g: n_items + j for j, g in enumerate(sorted(self.genre_vocab))}
        rows, cols = [], []
        for i, mid in enumerate(self.movie_ids):
            rows.append(i)
            cols.append(i)                  # identity feature
            for g in movie_genres.get(mid, []):
                rows.append(i)
                cols.append(genre2col[g])
        item_features = normalize(sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_items, n_items + len(genre2col))), norm="l1")

        pop = np.array([counts[m] for m in self.movie_ids], dtype=np.float32)
        pop = np.log1p(pop)
        self.popularity = pop / pop.max() if n_items and pop.max() > 0 else pop

        # 3. Interactions. Ratings below 6 are the user saying "no", so they
        #    are not positives; watches are weighted by log minutes.
        weights = defaultdict(float)
        for uid, mid, rating in ratings:
            if float(rating) >= 6:
                weights[(uid, mid)] += float(rating) / 10.0
        for uid, mid, minutes in watches:
            weights[(uid, mid)] += float(np.log1p(float(minutes))) / 5.0

        seen = defaultdict(set)
        for uid, mid, _ in ratings:
            seen[uid].add(movie2idx[mid])
        for uid, mid, _ in watches:
            seen[uid].add(movie2idx[mid])

        user_ids = sorted(seen)
        self.train_users = {u: i for i, u in enumerate(user_ids)}
        self.user_seen = {self.train_users[u]: s for u, s in seen.items()}

        # 4. User features. Column layout: [bias, profile features..., identities...]
        self.profiles = self._load_profiles()
        vocab = ["bias"] + sorted({f for fs in self.profiles.values() for f in fs})
        self.user_feature2idx = {f: j for j, f in enumerate(vocab)}
        n_shared = len(vocab)
        n_user_cols = n_shared + (len(user_ids) if self.user_identity else 0)

        rows, cols = [], []
        for u, uid in enumerate(user_ids):
            for f in ["bias"] + self.profiles.get(uid, []):
                rows.append(u)
                cols.append(self.user_feature2idx[f])
            if self.user_identity:
                rows.append(u)
                cols.append(n_shared + u)
        user_features = normalize(sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(user_ids), n_user_cols)), norm="l1")

        r_rows, r_cols, r_vals = [], [], []
        for (uid, mid), w in weights.items():
            r_rows.append(self.train_users[uid])
            r_cols.append(movie2idx[mid])
            r_vals.append(w)
        shape = (len(user_ids), n_items)
        interactions = sp.coo_matrix(
            (np.ones(len(r_vals), dtype=np.float32), (r_rows, r_cols)), shape=shape)
        sample_weight = sp.coo_matrix(
            (np.array(r_vals, dtype=np.float32), (r_rows, r_cols)), shape=shape)

        if not user_ids or not n_items or not r_vals:
            return

        model = LightFM(
            no_components=self.no_components, loss=self.loss,
            learning_rate=self.learning_rate, item_alpha=self.item_alpha,
            user_alpha=self.user_alpha, random_state=self.random_state)
        model.fit(interactions, user_features=user_features,
                  item_features=item_features, sample_weight=sample_weight,
                  epochs=self.epochs, num_threads=self.num_threads)

        # 5. Fold features into plain arrays so inference needs no lightfm.
        self.item_bias, self.item_emb = model.get_item_representations(item_features)
        self.user_feature_emb = model.user_embeddings.astype(np.float32)
        self.known_user_rows = user_features

    # ------------------------------------------------------------- inference

    def _feature_row(self, feature_names):
        """l1-normalized feature row for a user who was not in training."""
        idx = [self.user_feature2idx[f] for f in ["bias"] + feature_names
               if f in self.user_feature2idx]
        row = np.zeros(self.user_feature_emb.shape[0], dtype=np.float32)
        row[idx] = 1.0 / len(idx)
        return row

    def _rank(self, user_vec, n, exclude=()):
        """Scale LightFM scores to [0, 1], add the popularity prior, take top-n."""
        scores = self.item_emb @ user_vec + self.item_bias
        lo, hi = scores.min(), scores.max()
        scores = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
        scores = scores + self.pop_weight * self.popularity
        if len(exclude):
            scores[list(exclude)] = -np.inf
        k = min(n, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [self.movie_ids[i] for i in top if np.isfinite(scores[i])]

    def recommend_for_profile(self, profile: dict, n: int = 20) -> list:
        """Cold start for a user fetched live from the User API."""
        if self.item_emb is None:
            return self.popular_movies[:n]
        feats = profile_features(profile, self.genre_vocab)
        return self._rank(self._feature_row(feats) @ self.user_feature_emb, n)

    def recommend(self, user_id: str, n: int = 20) -> list:
        user_id = str(user_id)
        if self.item_emb is None:
            return self.popular_movies[:n]

        try:
            u = self.train_users.get(user_id)
            if u is not None:
                # Known user: features (+ identity) embedding, skip seen titles.
                row = self.known_user_rows[u]
                vec = row.data @ self.user_feature_emb[row.indices]
                return self._rank(vec, n, self.user_seen.get(u, ()))

            feats = self.profiles.get(user_id)
            if feats:
                # Cold start: embedding built from signup profile alone.
                return self._rank(self._feature_row(feats) @ self.user_feature_emb, n)

            # No history and no profile: plain popularity.
            return self.popular_movies[:n]

        except Exception:
            return self.popular_movies[:n]

    # ----------------------------------------------------------- persistence

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "movie_ids": self.movie_ids,
                "genre_vocab": self.genre_vocab,
                "user_feature2idx": self.user_feature2idx,
                "user_feature_emb": self.user_feature_emb,
                "item_emb": self.item_emb,
                "item_bias": self.item_bias,
                "train_users": self.train_users,
                "known_user_rows": self.known_user_rows,
                "user_seen": self.user_seen,
                "profiles": self.profiles,
                "popularity": self.popularity,
                "popular_movies": self.popular_movies,
                "pop_weight": self.pop_weight,
                "user_identity": self.user_identity,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path: str):
        with open(path, "rb") as f:
            s = pickle.load(f)
        for key, value in s.items():
            setattr(self, key, value)
