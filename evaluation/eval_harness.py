"""
Evaluation harness for comparing recommendation models.

Every candidate model must implement the ModelInterface.
The harness runs all models through the same evaluation pipeline
and produces a comparison table.
"""

import time
import os
import numpy as np
from abc import ABC, abstractmethod
from collections import defaultdict

# A held-out rating at or above this is a positive.
RELEVANT_RATING = 6
# A held-out watch of at least this many minutes is a positive.
RELEVANT_WATCH_MINUTES = 30


class ModelInterface(ABC):
    """Interface that every candidate model must implement."""

    @abstractmethod
    def name(self) -> str:
        """Return a human-readable model name."""
        pass

    @abstractmethod
    def train(self, train_data: dict):
        """
        Train the model.

        Args:
            train_data: dict with keys:
                - 'ratings': list of (user_id, movie_id, rating) tuples
                - 'watches': list of (user_id, movie_id, minutes_watched) tuples
        """
        pass

    @abstractmethod
    def recommend(self, user_id: str, n: int = 20) -> list:
        """
        Generate top-N movie recommendations for a user.

        Args:
            user_id: the user ID (string)
            n: number of recommendations to return

        Returns:
            Ordered list of movie_id strings, from highest to lowest recommendation.
        """
        pass

    @abstractmethod
    def save(self, path: str):
        """Serialize the trained model to disk."""
        pass

    @abstractmethod
    def load(self, path: str):
        """Load a trained model from disk."""
        pass


def dcg_at_k(relevance_scores, k):
    """Compute DCG@k given a list of relevance scores."""
    if k <= 0:
        return 0.0
    relevance_scores = np.array(relevance_scores[:k])
    if len(relevance_scores) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(relevance_scores) + 2))
    return np.sum(relevance_scores / discounts)


def ndcg_at_k(recommended, relevant_set, k=20):
    """
    Compute NDCG@k for a single user.

    Args:
        recommended: ordered list of recommended movie IDs
        relevant_set: set of movie IDs the user actually liked/watched
        k: cutoff

    Returns:
        NDCG score between 0 and 1.
    """
    if k <= 0 or not relevant_set:
        return 0.0
    # Duplicate recommendations consume a position but cannot earn credit twice.
    seen = set()
    relevance = []
    for item in recommended[:k]:
        relevance.append(float(item in relevant_set and item not in seen))
        seen.add(item)

    # Ideal DCG includes relevant items missed by the recommendation list.
    ideal_relevance = [1.0] * min(k, len(relevant_set))

    actual_dcg = dcg_at_k(relevance, k)
    ideal_dcg = dcg_at_k(ideal_relevance, k)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def hit_rate_at_k(recommended, relevant_set, k=20):
    """1 if any recommended item is in relevant set, else 0."""
    return 1.0 if len(set(recommended[:k]) & relevant_set) > 0 else 0.0


def precision_at_k(recommended, relevant_set, k=20):
    """Fraction of recommended items that are relevant."""
    rec_set = set(recommended[:k])
    if len(rec_set) == 0:
        return 0.0
    return len(rec_set & relevant_set) / len(rec_set)


def relevant_items(test_data):
    """
    Per-user ground-truth positives: ratings >= RELEVANT_RATING, plus watches
    >= RELEVANT_WATCH_MINUTES if the set has any.

    The one relevance rule for test AND validation (carry-over C3). The split
    puts no watches in held-out sets, so in practice positives are ratings.
    """
    relevant = defaultdict(set)
    for user_id, movie_id, rating in test_data.get('ratings', []):
        if rating >= RELEVANT_RATING:
            relevant[user_id].add(movie_id)
    for user_id, movie_id, minutes in test_data.get('watches', []):
        if minutes >= RELEVANT_WATCH_MINUTES:
            relevant[user_id].add(movie_id)
    return relevant


def evaluate_accuracy(model, test_data, k=20):
    """
    Evaluate a model's prediction accuracy on test data.

    Metric: NDCG@k
    Data: held-out test set of user ratings/watches
    Operationalization: For each user in the test set, generate top-k
        recommendations, compute NDCG against the user's actual test
        interactions, and report the mean across all test users.

    Args:
        model: a ModelInterface instance (already trained)
        test_data: dict with 'ratings' and/or 'watches' keys
        k: cutoff for ranking metrics

    Returns:
        dict with metric names and their values
    """
    user_relevant = relevant_items(test_data)

    ndcg_scores = []
    hit_rates = []
    precision_scores = []

    for user_id, relevant_set in user_relevant.items():
        if len(relevant_set) == 0:
            continue
        try:
            recs = model.recommend(user_id, n=k)
        except Exception:
            recs = []

        ndcg_scores.append(ndcg_at_k(recs, relevant_set, k))
        hit_rates.append(hit_rate_at_k(recs, relevant_set, k))
        precision_scores.append(precision_at_k(recs, relevant_set, k))

    return {
        f'ndcg@{k}': np.mean(ndcg_scores) if ndcg_scores else 0.0,
        f'hit_rate@{k}': np.mean(hit_rates) if hit_rates else 0.0,
        f'precision@{k}': np.mean(precision_scores) if precision_scores else 0.0,
        'num_users_evaluated': len(ndcg_scores),
    }


def segment_of(activity_count):
    """cold_start: no training interactions; light: 1-4; heavy: 5+."""
    if activity_count == 0:
        return "cold_start"
    return "light" if activity_count < 5 else "heavy"


def user_activity(train_data):
    """Distinct training items per user (ratings and watches together)."""
    seen = defaultdict(set)
    for key in ("ratings", "watches"):
        for uid, mid, _ in train_data.get(key, []):
            seen[uid].add(mid)
    return {u: len(v) for u, v in seen.items()}


def evaluate_segments(model, relevant, activity, k=20):
    """NDCG@k and Hit Rate@k for cold-start / light / heavy users."""
    buckets = {"cold_start": [], "light": [], "heavy": []}
    for uid in relevant:
        buckets[segment_of(activity.get(uid, 0))].append(uid)

    out = {}
    for seg, uids in buckets.items():
        ndcgs, hits = [], []
        for uid in uids:
            try:
                recs = model.recommend(uid, n=k)
            except Exception:
                recs = []
            ndcgs.append(ndcg_at_k(recs, relevant[uid], k))
            hits.append(hit_rate_at_k(recs, relevant[uid], k))
        out[seg] = {
            f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
            f"hit_rate@{k}": float(np.mean(hits)) if hits else 0.0,
            "num_users": len(ndcgs),
        }
    return out


def personalization(lists, pairs=500, seed=42):
    """1 - mean Jaccard overlap between random pairs of non-empty top-k sets."""
    lists = [set(x) for x in lists if x]
    if len(lists) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    overlaps = []
    for _ in range(pairs):
        a, b = rng.choice(len(lists), size=2, replace=False)
        union = len(lists[a] | lists[b])
        overlaps.append(len(lists[a] & lists[b]) / union if union else 0.0)
    return 1.0 - float(np.mean(overlaps))


def measure_beyond_accuracy(model, user_ids, catalog_size, k=20, pairs=500, seed=42):
    """Coverage@k and personalization (1 - mean pairwise Jaccard overlap)."""
    lists, distinct = [], set()
    for uid in user_ids:
        try:
            recs = model.recommend(uid, n=k)
        except Exception:
            recs = []
        lists.append(set(recs))
        distinct.update(recs)

    return {
        f"coverage@{k}": len(distinct) / catalog_size if catalog_size else 0.0,
        "distinct_items_recommended": len(distinct),
        "personalization": personalization(lists, pairs=pairs, seed=seed),
    }


def measure_training_cost(model, train_data, num_runs=3):
    """
    Measure training cost.

    Metric: wall-clock training time in seconds
    Data: timed end-to-end training run on full training data
    Operationalization: run training num_runs times on the same data,
        report the median wall-clock time.

    Returns:
        dict with training time stats
    """
    times = []
    for i in range(num_runs):
        start = time.time()
        model.train(train_data)
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"  Training run {i+1}/{num_runs}: {elapsed:.2f}s")

    return {
        'training_time_median_s': np.median(times),
        'training_time_mean_s': np.mean(times),
        'training_time_std_s': np.std(times),
        'num_runs': num_runs,
    }


def measure_inference_cost(model, user_ids, k=20):
    """
    Measure inference latency and throughput.

    Metric: p50 and p95 latency in ms; throughput in requests/second
    Data: timed inference calls for a sample of user IDs
    Operationalization: call recommend() for each user, measure
        individual call latency, report p50/p95 and throughput.

    Args:
        model: a trained ModelInterface
        user_ids: list of user IDs to test with

    Returns:
        dict with latency and throughput stats
    """
    latencies = []

    overall_start = time.time()
    for uid in user_ids:
        start = time.time()
        try:
            model.recommend(uid, n=k)
        except Exception:
            pass
        latencies.append((time.time() - start) * 1000)  # ms
    overall_elapsed = time.time() - overall_start

    latencies = np.array(latencies)
    return {
        'latency_p50_ms': np.percentile(latencies, 50),
        'latency_p95_ms': np.percentile(latencies, 95),
        'latency_mean_ms': np.mean(latencies),
        'throughput_req_per_s': len(user_ids) / overall_elapsed if overall_elapsed > 0 else 0,
        'num_requests': len(user_ids),
    }


def measure_model_size(model, path):
    """
    Measure model disk footprint.

    Metric: total disk size of serialized model files in MB
    Data: serialized model artifacts on disk
    Operationalization: serialize the model to the given path, then
        measure total size of all files with du -sh.

    Returns:
        dict with model size info
    """
    model.save(path)

    total_bytes = 0
    if os.path.isfile(path):
        total_bytes = os.path.getsize(path)
    elif os.path.isdir(path):
        for dirpath, _, filenames in os.walk(path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                total_bytes += os.path.getsize(fp)

    return {
        'model_size_mb': total_bytes / (1024 * 1024),
        'model_size_bytes': total_bytes,
        'path': path,
    }


def compare_models(models, train_data, test_data, model_dir='data/models',
                   sample_user_ids=None, k=20):
    """
    Run full comparison of multiple models.

    Args:
        models: list of ModelInterface instances
        train_data: training data dict
        test_data: test data dict
        model_dir: directory to save model artifacts
        sample_user_ids: list of user IDs for inference benchmarking
        k: cutoff for ranking metrics

    Returns:
        dict mapping model name -> dict of all measurements
    """
    os.makedirs(model_dir, exist_ok=True)
    results = {}

    for model in models:
        name = model.name()
        print(f"\n{'='*60}")
        print(f"Evaluating: {name}")
        print(f"{'='*60}")

        # 1. Training cost
        print("\n[1/4] Measuring training cost...")
        training = measure_training_cost(model, train_data, num_runs=3)
        print(f"  Median training time: {training['training_time_median_s']:.2f}s")

        # 2. Prediction accuracy
        print("\n[2/4] Measuring prediction accuracy...")
        accuracy = evaluate_accuracy(model, test_data, k=k)
        print(f"  NDCG@{k}: {accuracy[f'ndcg@{k}']:.4f}")
        print(f"  Hit Rate@{k}: {accuracy[f'hit_rate@{k}']:.4f}")

        # 3. Inference cost
        print("\n[3/4] Measuring inference cost...")
        if sample_user_ids is None:
            # Use first 1000 users from test data
            test_users = list({r[0] for r in test_data.get('ratings', [])})[:1000]
        else:
            test_users = sample_user_ids
        inference = measure_inference_cost(model, test_users, k=k)
        print(f"  p50 latency: {inference['latency_p50_ms']:.2f}ms")
        print(f"  p95 latency: {inference['latency_p95_ms']:.2f}ms")
        print(f"  Throughput: {inference['throughput_req_per_s']:.1f} req/s")

        # 4. Model size
        print("\n[4/4] Measuring model size...")
        model_path = os.path.join(model_dir, name.replace(' ', '_').lower())
        size = measure_model_size(model, model_path)
        print(f"  Model size: {size['model_size_mb']:.2f} MB")

        results[name] = {
            'accuracy': accuracy,
            'training': training,
            'inference': inference,
            'size': size,
        }

    return results


def print_comparison_table(results, k=20):
    """Print a formatted comparison table."""
    models = list(results.keys())

    print(f"\n{'='*80}")
    print("MODEL COMPARISON TABLE")
    print(f"{'='*80}")
    print(f"{'Metric':<30} " + " ".join(f"{m:<20}" for m in models))
    print("-" * 80)

    rows = [
        (f"NDCG@{k}", lambda r: f"{r['accuracy'][f'ndcg@{k}']:.4f}"),
        (f"Hit Rate@{k}", lambda r: f"{r['accuracy'][f'hit_rate@{k}']:.4f}"),
        (f"Precision@{k}", lambda r: f"{r['accuracy'][f'precision@{k}']:.4f}"),
        ("Training time (s)", lambda r: f"{r['training']['training_time_median_s']:.2f}"),
        ("Latency p50 (ms)", lambda r: f"{r['inference']['latency_p50_ms']:.2f}"),
        ("Latency p95 (ms)", lambda r: f"{r['inference']['latency_p95_ms']:.2f}"),
        ("Throughput (req/s)", lambda r: f"{r['inference']['throughput_req_per_s']:.1f}"),
        ("Model size (MB)", lambda r: f"{r['size']['model_size_mb']:.2f}"),
    ]

    for label, extractor in rows:
        vals = " ".join(f"{extractor(results[m]):<20}" for m in models)
        print(f"{label:<30} {vals}")

    print(f"{'='*80}")
