"""Cold-start ranking from profile preferences and movie popularity."""
from collections import defaultdict
import json
from pathlib import Path
import pickle
import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


GENRE_PATTERNS = {
    "Action": r"\baction\b", "Adventure": r"\badventur(?:e|es|ous)\b",
    "Animation": r"\b(?:animation|animated|cartoons?|anime)\b",
    "Comedy": r"\b(?:comed(?:y|ies|ic)|funny|rom\s?coms?|sitcoms?)\b",
    "Crime": r"\b(?:crime|gangsters?|mafia|heist)\b",
    "Documentary": r"\bdocumentar(?:y|ies)\b", "Drama": r"\bdram(?:a|as|atic|e)\b",
    "Family": r"\b(?:family|families|kids|children)\b", "Fantasy": r"\bfantas(?:y|ies)\b",
    "History": r"\b(?:histor(?:y|ical|cal)|histry|period pieces?)\b",
    "Horror": r"\b(?:horror|scary|slasher)\b", "Music": r"\b(?:music|musicals?)\b",
    "Mystery": r"\bmyster(?:y|ies)\b", "Romance": r"\b(?:romance|romantic|rom\s?coms?)\b",
    "Science Fiction": r"\b(?:sci\s?fi|science fiction)\b",
    "Thriller": r"\b(?:thrillers?|suspense|suspenseful)\b",
    "War": r"\bwar\b", "Western": r"\bwesterns?\b", "TV Movie": r"\btv movies?\b",
}
NEGATION = re.compile(r"\b(?:no|not|never|hate|dislike|avoid|without)\b")


def normalize(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    text = text.replace("'", "").replace("’", "")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def description(profile, key):
    value = (profile or {}).get(key)
    return value[:8000] if isinstance(value, str) else ""


class ColdStartRecommender:
    VERSION = 1

    def __init__(self, weight=0.1, dislike_weight=0.5, use_titles=True, popularity_transform="log"):
        self.weight = weight
        self.dislike_weight = dislike_weight
        self.use_titles = use_titles
        self.popularity_transform = popularity_transform

    def fit(self, movies, counts):
        """Fit movie features using unique training-user counts per movie."""
        by_id = {str(m["id"]): m for m in movies}
        # Only recommend movies that existed in the training behavior catalog.
        self.movie_ids = sorted(mid for mid, count in counts.items() if count > 0 and mid in by_id)
        if not self.movie_ids:
            raise ValueError("Cold-start fitting needs movies with training counts and metadata")
        self.movie2idx = {mid: i for i, mid in enumerate(self.movie_ids)}
        self.genre_names = list(GENRE_PATTERNS)
        self.genre_matrix = np.array([
            [float(name in {g["name"] for g in by_id[mid].get("genres", [])}) for name in self.genre_names]
            for mid in self.movie_ids], dtype=np.float32)
        self.counts = np.array([counts[mid] for mid in self.movie_ids], dtype=np.float32)
        documents = []
        self.title_index = defaultdict(set)
        for i, mid in enumerate(self.movie_ids):
            movie = by_id[mid]
            genres = " ".join(g["name"] for g in movie.get("genres", []))
            documents.append((genres + " ") * 3 + (movie.get("overview") or ""))
            for name in {movie.get("title", ""), movie.get("original_title", "")}:
                title = normalize(name)
                # Quotes distinguish single-word titles from ordinary prose.
                if title and len(title) >= 4:
                    self.title_index[title].add(i)
        self.max_title_words = min(15, max(map(lambda t: len(t.split()), self.title_index), default=1))
        self.vectorizer = TfidfVectorizer(max_features=20000, stop_words="english", dtype=np.float32)
        try:
            self.item_vectors = self.vectorizer.fit_transform(documents).tocsr()
        except ValueError:
            self.item_vectors = self.vectorizer.fit_transform(["unknownmovie"] * len(documents)).tocsr()
        return self

    def popularity(self, transform=None):
        values = self.counts if (transform or self.popularity_transform) == "linear" else np.log1p(self.counts)
        return values / max(float(values.max()), 1.0)

    def match_titles(self, text):
        words = normalize(text).split()
        quoted = {normalize(s) for s in re.findall(r"[\"'‘“]([^\"'’”]+)[\"'’”]", text)}
        found = set()
        position = 0
        while position < len(words):
            matched = 0
            for length in range(min(self.max_title_words, len(words)-position), 0, -1):
                title = " ".join(words[position:position+length])
                if title in self.title_index and (length > 1 or title in quoted):
                    found.update(self.title_index[title])
                    matched = length
                    break
            position += matched or 1
        return sorted(found)

    def genre_preferences(self, text, allow_negation=True):
        # A negation in the preceding four words cancels a positive genre match.
        normalized = normalize(text)
        result = np.zeros(len(self.genre_names), dtype=np.float32)
        for i, name in enumerate(self.genre_names):
            for match in re.finditer(GENRE_PATTERNS[name], normalized):
                preceding = normalized[:match.start()].split()[-4:]
                if allow_negation and NEGATION.search(" ".join(preceding)):
                    continue
                result[i] = 1
        return result

    def components(self, profile):
        likes = description(profile, "self_description_likes")
        dislikes = description(profile, "self_description_dislikes")
        positive_genres = self.genre_preferences(likes)
        negative_genres = self.genre_preferences(dislikes, allow_negation=False)
        genre_positive = self.genre_matrix @ (positive_genres / max(positive_genres.sum(), 1))
        genre_negative = self.genre_matrix @ (negative_genres / max(negative_genres.sum(), 1))
        titles_positive, titles_negative = self.match_titles(likes), self.match_titles(dislikes)

        def title_similarity(indices):
            if not indices:
                return np.zeros(len(self.movie_ids), dtype=np.float32)
            centroid = np.asarray(self.item_vectors[indices].mean(axis=0)).ravel()
            norm = np.linalg.norm(centroid)
            return np.asarray(self.item_vectors @ (centroid / max(norm, 1e-9))).ravel()

        return genre_positive, genre_negative, title_similarity(titles_positive), title_similarity(titles_negative)

    def scores(self, profile, components=None):
        gp, gn, tp, tn = self.components(profile) if components is None else components
        title_weight = 0.5 if self.use_titles else 0.0
        return self.popularity() + self.weight * (gp + title_weight * tp - self.dislike_weight * (gn + title_weight * tn))

    def rank(self, scores, n=20):
        if n <= 0:
            return []
        # Stable full ordering avoids nondeterministic tie behavior at the cutoff.
        indices = np.argsort(-scores, kind="stable")[:n]
        return [self.movie_ids[i] for i in indices]

    def recommend(self, profile=None, n=20):
        if n <= 0:
            return []
        if self.weight == 0 or not (description(profile, "self_description_likes") or description(profile, "self_description_dislikes")):
            return self.rank(self.popularity(), n)
        return self.rank(self.scores(profile), n)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"version": self.VERSION, "model": self}, f, protocol=5)

    @classmethod
    def load(cls, path):
        # Pickle artifacts must come from a trusted build.
        with open(path, "rb") as f:
            state = pickle.load(f)
        if state["version"] != cls.VERSION:
            raise ValueError("Unsupported cold-start artifact version")
        return state["model"]


def read_profiles(path, stats=None, max_chars=None):
    """
    user_id -> profile from a JSONL file. Lines that aren't valid JSON objects
    with a user_id are skipped and counted, so one bad line can't take down
    every cached profile. Pass a dict as stats to get {"loaded", "bad_lines"};
    max_chars caps each self-description (serving uses this to bound memory).
    """
    profiles = {}
    bad = 0
    if path and Path(path).exists():
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    row = row.get("data", row)  # Also accepts downloaded wrapper rows.
                except (ValueError, AttributeError):
                    bad += 1
                    continue
                if not (isinstance(row, dict) and "user_id" in row):
                    bad += 1
                    continue
                likes = description(row, "self_description_likes")
                dislikes = description(row, "self_description_dislikes")
                profiles[str(row["user_id"])] = {
                    "user_id": str(row["user_id"]),
                    "self_description_likes": likes[:max_chars] if max_chars else likes,
                    "self_description_dislikes": dislikes[:max_chars] if max_chars else dislikes,
                }
    if stats is not None:
        stats.update(loaded=len(profiles), bad_lines=bad)
    return profiles
